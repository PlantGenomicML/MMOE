# multi_task_optimized.py
import os
import time
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

# 导入模型与 graph_process（保持与原来接口兼容）
from MTGNN import MMoE_GTransformer
#from MTGNN_x import MMoE_GTransformer
import graph_process

# ---------------- 配置 ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 随机种子与 deterministic 设置（可选）
torch.manual_seed(42)
if device.type == 'cuda':
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

epochs =500
lr = 0.0005
weight_decay = 1e-4
patience = 50
min_delta = 1e-5
total_fold = 5
batch_size = 16

# ---------------- 数据加载 ----------------
pheno = pd.read_csv("data/Rapeseed/rapeseed520phe.csv")
pheno = pheno.iloc[:, :]   # 自适 应全部 phenotype 列
gene = pd.read_csv("data/Rapeseed/rapesees520gene.csv")

assert pheno.shape[0] == gene.shape[0], "样本数量不一致：pheno 与 gene 行数应相等"

# 表型归一化
scaler = MinMaxScaler()
pheno = pd.DataFrame(scaler.fit_transform(pheno), columns=pheno.columns)

# 合并数据（pheno 在左，gene 在右）
task_num = pheno.shape[1]
whole_set = pd.concat([pheno, gene], axis=1, ignore_index=True)
task_cols = list(range(0, task_num))
print(f"Loaded data shape: {whole_set.shape}, Task number: {task_num}")

kf = KFold(n_splits=total_fold, shuffle=True, random_state=42)

# 记录结果
total_mse = np.zeros(task_num)
total_pearson = np.zeros(task_num)
start_time = time.time()

# ---------- 主循环（五折） ----------
for fold, (train_idx, test_idx) in enumerate(kf.split(whole_set)):
    print(f"\n========== Fold {fold + 1} ==========")
    train_set = whole_set.iloc[train_idx].reset_index(drop=True)
    test_set = whole_set.iloc[test_idx].reset_index(drop=True)

    # ========== 只构建一次完整训练全局图 & 测试图 ==========
    train_full_graph = graph_process.getGraph(train_set)
    test_data_full = graph_process.getGraph(test_set)

    if train_full_graph is None or test_data_full is None:
        raise RuntimeError("graph_process.getGraph 返回 None，请检查实现和输入 DataFrame")

    # 字段合法性检查
    for name, d in [("train", train_full_graph), ("test", test_data_full)]:
        if not hasattr(d, "x") or not hasattr(d, "edge_index"):
            raise RuntimeError(f"{name}_data_full 必须包含 .x 和 .edge_index")

    # 统一转为float32 tensor
    train_full_graph.x = torch.as_tensor(train_full_graph.x, dtype=torch.float32) \
        if not isinstance(train_full_graph.x, torch.Tensor) else train_full_graph.x
    test_data_full.x = torch.as_tensor(test_data_full.x, dtype=torch.float32) \
        if not isinstance(test_data_full.x, torch.Tensor) else test_data_full.x

    # 迁移到cuda
    train_full_graph = train_full_graph.to(device)

    # ========== 生成当前折训练集重叠子图索引（仅这里改3块、重叠0.4） ==========
    node_indices = np.arange(len(train_set))
    subgraph_indices = graph_process.overlapping_partition(
        node_indices, n_splits=3, overlap_ratio=0.4
    )

    # ========== 模型初始化不变 ==========
    in_dim = train_full_graph.x.shape[1]
    model = MMoE_GTransformer(
        in_dim=in_dim,
        hidden_dim=128,
        task_num=task_num,
        num_experts=6,
        expert_heads=3,
        expert_layers=1,
        tower_hidden=64,
        dropout=0.5,
        use_uncertainty_weighting=True
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=10, factor=0.5)

    best_mse = np.ones(task_num) * float("inf")
    best_pearson = np.ones(task_num) * -float("inf")
    no_improve_counter = 0

    best_preds = None
    best_targets = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_sample_num = 0
        # 每epoch打乱子图顺序，避免固定分块顺序过拟合
        np.random.shuffle(subgraph_indices)

        for sub_idx in subgraph_indices:
            # 从全局大图截取子图，不重新KNN构图
            sub_graph = graph_process.extract_subgraph(train_full_graph, sub_idx).to(device)
            sub_df = train_set.iloc[sub_idx]
            target = torch.tensor(sub_df.iloc[:, task_cols].values, dtype=torch.float32).to(device)

            # 边界检查edge_index
            if sub_graph.edge_index.numel() > 0:
                max_idx = int(sub_graph.edge_index.max().item())
                if max_idx >= sub_graph.x.size(0):
                    raise RuntimeError(f"子图 edge_index 索引越界")

            outputs = model(sub_graph.x, sub_graph.edge_index)
            preds = torch.cat(outputs, dim=1)
            if preds.size(0) != target.size(0):
                raise RuntimeError(f"预测样本数与标签不匹配")

            if hasattr(model, "compute_mtl_loss"):
                loss, _ = model.compute_mtl_loss(outputs, target, reduction='mean')
            else:
                loss = F.mse_loss(preds, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 按样本数量加权累计loss
            n_sub_samples = len(sub_idx)
            total_loss += loss.item() * n_sub_samples
            total_sample_num += n_sub_samples

        # 加权平均损失，消除子图样本不均衡影响
        avg_loss = total_loss / max(1, total_sample_num)
        scheduler.step(avg_loss)

        # ---------- 验证 ----------
        model.eval()
        with torch.no_grad():
            # test_data_full 可能代表整个 test 集的图（或按 batch），先保证 x/edge_index 在 device
            test_data_full.x = torch.as_tensor(test_data_full.x, dtype=torch.float32).to(device) \
                                if not isinstance(test_data_full.x, torch.Tensor) else test_data_full.x.to(device)
            test_data_full.edge_index = test_data_full.edge_index.to(device) \
                                        if isinstance(test_data_full.edge_index, torch.Tensor) else torch.as_tensor(test_data_full.edge_index, dtype=torch.long).to(device)
            # 自动生成 batch（若整张图表示一个 batch）
            if not hasattr(test_data_full, "batch") or test_data_full.batch is None:
                # 这里我们假设 test_set 每一行对应一个 graph；如果 getGraph 把整个 test 作为单个 big graph，你需要调整
                # 为兼容最常见情形（getGraph 返回整图对应 test_set 中所有样本），我们尝试按 sample-level 聚合：
                test_batch = torch.zeros(test_data_full.x.size(0), dtype=torch.long, device=device)
                test_data_full.batch = test_batch

            # 再次检查 edge_index 合法性
            if test_data_full.edge_index.numel() > 0:
                max_idx = int(test_data_full.edge_index.max().item())
                if max_idx >= test_data_full.x.size(0):
                    raise RuntimeError(f"[验证集] edge_index 最大索引 {max_idx} >= 节点数 {test_data_full.x.size(0)}")

            # 得到预测（list）
            outputs = model(test_data_full.x, test_data_full.edge_index)
            preds = torch.cat(outputs, dim=1)  # shape (batch_size, task_num)  or (1, task_num)

            # 生成目标
            target_tensor = torch.tensor(test_set.iloc[:, task_cols].values, dtype=torch.float32).to(device)

            # 对齐：如果 preds 是 (1, task_num) 而 test_set 有多行，则可能 getGraph 的行为不匹配
            if preds.size(0) != target_tensor.size(0):
                # 给出清晰错误提示，用户需要确认 getGraph 的语义（是每个样本一个 node 还是整个 test 合并）
                raise RuntimeError(
                    f"预测数量与测试标签数量不一致：preds.shape={preds.shape}, target.shape={target_tensor.shape}。\n"
                    "这通常意味着 graph_process.getGraph 的语义与预测聚合方式不一致。\n"
                    "常见修复：让 getGraph 返回每个 sample/图的合并 Data 并提供正确的 data.batch；\n"
                    "或者在验证时按 batch 逐个构建子图并合并预测。"
                )

            # MSE 与 Pearson
            mse_values = F.mse_loss(preds, target_tensor, reduction='none').mean(dim=0).cpu().numpy()
            pearsons = []
            for i in range(task_num):
                x = preds[:, i].cpu().numpy()
                y = target_tensor[:, i].cpu().numpy()
                if np.std(x) == 0 or np.std(y) == 0:
                    pearsons.append(0.0)
                else:
                    pearsons.append(stats.pearsonr(x, y)[0])

            # 早停判定（任一任务改进视为改进）
            improved = False
            for i in range(task_num):
                if mse_values[i] < best_mse[i] - min_delta:
                    best_mse[i] = mse_values[i]
                    improved = True
                if pearsons[i] > best_pearson[i] + min_delta:
                    best_pearson[i] = pearsons[i]
                    improved = True

            if not improved:
                no_improve_counter += 1
            else:
                no_improve_counter = 0

                best_preds = preds.detach().cpu().numpy()
                best_targets = target_tensor.detach().cpu().numpy()

            if epoch % 50 == 0:
                print(f"Epoch {epoch} | train loss: {avg_loss:.6f} | val MSE: {np.round(mse_values,4)} | val PCC: {np.round(pearsons,4)}")

            if no_improve_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

                # 保存当前fold最佳预测结果
            if best_preds is not None:

                result_df = pd.DataFrame()

                for i in range(task_num):
                    result_df[f"task{i + 1}_true"] = best_targets[:, i]
                    result_df[f"task{i + 1}_pred"] = best_preds[:, i]

                save_dir = "hxy_result/multi_task/wheat2000_epoch150"
                os.makedirs(save_dir, exist_ok=True)

                result_df.to_csv(
                    os.path.join(save_dir, f"best_fold_{fold + 1}_predictions.csv"),
                    index=False
                )
    # end epoch loop

    total_mse += best_mse
    total_pearson += best_pearson
    print(f"Fold {fold + 1} done. Best MSE: {np.round(best_mse,4)}, Best PCC: {np.round(best_pearson,4)}")

# 汇总
end_time = time.time()
total_time = int(end_time - start_time)

avg_mse = total_mse / total_fold
avg_pearson = total_pearson / total_fold

print("\n=========== Final Results ===========")
print(f"Total time: {total_time}s")
for i in range(task_num):
    print(f"Task {i+1}: Avg MSE={avg_mse[i]:.4f}, Avg Pearson={avg_pearson[i]:.4f}")
