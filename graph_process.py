import torch
import numpy as np
import pandas as pd
from torch_geometric.utils import subgraph
from torch_geometric.data import Data
from torch_sparse import SparseTensor,mul
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from torch_geometric.utils import k_hop_subgraph
from torch_geometric.loader import ClusterData, ClusterLoader


def split_dataset(data, batches, shuffle=True, **_):
    if shuffle:
        data = data.sample(frac=1).reset_index(drop=True)
    if isinstance(batches, int):
        batches = [len(data) // batches] * batches
    start = 0
    retval = []
    for batch in batches:
        retval.append(data.iloc[start : start + batch, :])
        start += batch
    return tuple(retval)


def extract_subgraph(global_data, node_idx):
    if isinstance(node_idx, torch.Tensor):
        node_idx = node_idx.cpu()
    else:
        node_idx = torch.from_numpy(node_idx).long()

    edge_index = global_data.edge_index.cpu()
    x = global_data.x.cpu()
    y = global_data.y.cpu() if hasattr(global_data, 'y') else None

    sub_edge_index, _ = subgraph(
        node_idx,
        edge_index,
        relabel_nodes=True
    )

    sub_x = x[node_idx]
    sub_y = y[node_idx] if y is not None else None

    return Data(
        x=sub_x,
        edge_index=sub_edge_index,
        y=sub_y
    )


def partition_graph(data, num_parts):
    node_indices = torch.randperm(data.num_nodes)
    partition_size = data.num_nodes // num_parts

    subgraphs = []
    for i in range(num_parts):
        start_idx = i * partition_size
        end_idx = (i + 1) * partition_size if i < num_parts - 1 else data.num_nodes
        sub_nodes = node_indices[start_idx:end_idx]

        sub_node_idx, sub_edge_index, _, _ = k_hop_subgraph(node_idx=sub_nodes, num_hops=1,
                                                            edge_index=data.edge_index, relabel_nodes=True)

        sub_x = data.x[sub_node_idx]
        sub_y = data.y[sub_node_idx]
        subgraphs.append(Data(x=sub_x, edge_index=sub_edge_index, y=sub_y))

    return subgraphs


def overlapping_partition(node_indices, n_splits=5, overlap_ratio=0.2):

    total_nodes = len(node_indices)
    partition_size = int(total_nodes / n_splits)
    overlap_size = int(partition_size * overlap_ratio)

    partitions = []
    for i in range(n_splits):
        start = max(0, i * partition_size - overlap_size)
        end = min(total_nodes, (i + 1) * partition_size + overlap_size)
        partitions.append(node_indices[start:end])
    return partitions



def getGraph(data, k=5, device='cuda'):
    if isinstance(data, torch.Tensor):
        gene = data[:, 1:]
        label = data[:, 0].view(-1,1)
    else:
        gene = torch.tensor(data.iloc[:, 1:].values, dtype=torch.float)
        label = torch.tensor(data.iloc[:, 0].values, dtype=torch.float).view(-1, 1)
    Graph = dis_graph_f(gene, label, k, device=device)
    return Graph

def dis_graph_f(nodes_features, label, k, device):
    nodes_features = nodes_features.to(device)
    label = label.to(device)
    dist_matrix = torch.cdist(nodes_features, nodes_features, p=2)
    distances, indices = dist_matrix.topk(k, largest=False, dim=1)
    edge_index = []
    edge_weight = []

    for i in range(nodes_features.shape[0]):
        for j in range(k):
            neighbor = indices[i][j].item()
            dist = distances[i][j].item()
            weight = 1.0 / (dist + 1e-6)
            # 添加边 i->j
            edge_index.append([i, neighbor])
            edge_weight.append(weight)
            # 添加边 j->i（对称边）
            edge_index.append([neighbor, i])
            edge_weight.append(weight)

    edge_index = torch.tensor(edge_index, dtype=torch.long, device=device).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float, device=device)
    data = Data(x=nodes_features, y=label,
                edge_index=edge_index, edge_weight=edge_weight)
    return data

def dis_graph(nodes_features, label, k, device):
    X_cpu = nodes_features.cpu().numpy()
    knn = NearestNeighbors(n_neighbors=k)
    knn.fit(X_cpu)
    distances, indices = knn.kneighbors(X_cpu)

    edge_index = []
    edge_weight = []
    for i in range(X_cpu.shape[0]):
        for j in range(k):
            edge_index.append([i, indices[i][j]])
            edge_weight.append(1.0 / (distances[i][j] + 1e-6))

    edge_index = torch.tensor(edge_index, dtype=torch.long, device=device).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float, device=device)
    X = nodes_features.to(device)
    label = label.to(device)

    data = Data(x=X.clone().detach().float(), y=label,
                edge_index=edge_index, edge_weight=edge_weight)
    return data


def dis_graph_ppr(nodes_features, label, alpha=0.1, k=10, device='cuda'):
    nodes_features = nodes_features.to(device)
    label = label.to(device)

    # 欧氏距离构图（同 dis_graph）获取初始邻接矩阵
    dist_matrix = torch.cdist(nodes_features, nodes_features, p=2)
    _, indices = dist_matrix.topk(k, largest=False, dim=1)
    edge_index = []
    for i in range(nodes_features.shape[0]):
        for j in range(k):
            neighbor = indices[i][j].item()
            edge_index.append([i, neighbor])
            edge_index.append([neighbor, i])

    edge_index = torch.tensor(edge_index, dtype=torch.long, device=device).t().contiguous()
    num_nodes = nodes_features.size(0)

    # 构建稀疏邻接矩阵
    edge_weight = torch.ones(edge_index.size(1), device=device)
    adj = SparseTensor(row=edge_index[0], col=edge_index[1],
                       value=edge_weight, sparse_sizes=(num_nodes, num_nodes))

    # PPR计算：I - (1 - alpha) * A_norm
    deg = adj.sum(dim=1).to(torch.float32)
    deg_inv = 1.0 / (deg + 1e-6)
    deg_inv_mat = torch.diag(deg_inv)
    A = adj.to_dense()
    A_norm = deg_inv_mat @ A
    ppr_matrix = alpha * torch.inverse(torch.eye(num_nodes, device=device) - (1 - alpha) * A_norm)

    # 选择 top-k 边
    topk = torch.topk(ppr_matrix, k=k, dim=1)
    new_edge_index = []
    new_edge_weight = []
    for i in range(num_nodes):
        for j, w in zip(topk.indices[i], topk.values[i]):
            new_edge_index.append([i, j.item()])
            new_edge_index.append([j.item(), i])
            new_edge_weight.append(w.item())
            new_edge_weight.append(w.item())

    new_edge_index = torch.tensor(new_edge_index, dtype=torch.long, device=device).t().contiguous()
    new_edge_weight = torch.tensor(new_edge_weight, dtype=torch.float, device=device)

    return Data(x=nodes_features, y=label, edge_index=new_edge_index, edge_weight=new_edge_weight)


def dis_graph_manhattan(nodes_features, label, k, device):
    nodes_features = nodes_features.to(device)
    label = label.to(device)
    dist_matrix = torch.cdist(nodes_features, nodes_features, p=1)  # L1 曼哈顿距离
    distances, indices = dist_matrix.topk(k, largest=False, dim=1)
    edge_index = []
    edge_weight = []

    for i in range(nodes_features.shape[0]):
        for j in range(k):
            neighbor = indices[i][j].item()
            dist = distances[i][j].item()
            weight = 1.0 / (dist + 1e-6)
            edge_index.append([i, neighbor])
            edge_index.append([neighbor, i])
            edge_weight.append(weight)
            edge_weight.append(weight)

    edge_index = torch.tensor(edge_index, dtype=torch.long, device=device).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float, device=device)

    return Data(x=nodes_features, y=label, edge_index=edge_index, edge_weight=edge_weight)

# 每个节点构建邻接子图


def get_subgraphs(data, method='ppr', k=5, alpha=0.1, device='cuda'):
    if isinstance(data, torch.Tensor):
        gene = data[:, 1:]
        label = data[:, 0].view(-1, 1)
    else:
        gene = torch.tensor(data.iloc[:, 1:].values, dtype=torch.float)
        label = torch.tensor(data.iloc[:, 0].values, dtype=torch.float).view(-1, 1)

    subgraphs = []
    for i in range(gene.size(0)):
        if method == 'euclidean':
            g = dis_subgraph_knn(gene, label, i, k, device)
        elif method == 'manhattan':
            g = dis_subgraph_manhattan(gene, label, i, k, device)
        elif method == 'ppr':
            g = dis_subgraph_ppr(gene, label, i, k, alpha, device)
        else:
            raise ValueError("Invalid method")
        subgraphs.append(g)
    return subgraphs


def dis_subgraph_knn(nodes_features, label, center_idx, k, device):
    dist = torch.cdist(nodes_features[center_idx:center_idx+1], nodes_features, p=2).squeeze()
    topk = torch.topk(dist, k + 1, largest=False).indices  # 包括自己

    return build_subgraph(nodes_features, label, topk, center_idx, device, dist[topk])


def dis_subgraph_manhattan(nodes_features, label, center_idx, k, device):
    dist = torch.cdist(nodes_features[center_idx:center_idx+1], nodes_features, p=1).squeeze()
    topk = torch.topk(dist, k + 1, largest=False).indices

    return build_subgraph(nodes_features, label, topk, center_idx, device, dist[topk])

def dis_subgraph_ppr(nodes_features, label, center_idx, k, alpha=0.1, device='cuda'):
    center = nodes_features[center_idx:center_idx+1]
    sim = F.cosine_similarity(center, nodes_features)
    topk = torch.topk(sim, k + 1).indices  # 包含自己

    # 将相似度转为边权
    weights = sim[topk]
    return build_subgraph(nodes_features, label, topk, center_idx, device, weights)


def build_subgraph(nodes_features, label, node_ids, center_idx, device, weights):
    X = nodes_features[node_ids].to(device)
    y = label[center_idx].view(1, -1).to(device)

    idx_map = {old.item(): new for new, old in enumerate(node_ids)}
    edge_index = []
    edge_weight = []

    for i in range(len(node_ids)):
        for j in range(len(node_ids)):
            if i != j:
                edge_index.append([i, j])
                dist = torch.norm(X[i] - X[j], p=2)
                edge_weight.append(1.0 / (dist + 1e-6))

    edge_index = torch.tensor(edge_index, dtype=torch.long, device=device).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float, device=device)

    return Data(x=X, y=y, edge_index=edge_index, edge_weight=edge_weight)


if __name__ == '__main__':
    pheno = pd.read_csv('data/example-data/wheat599/SNP_origin/wheat1.Y.csv')
    gene = pd.read_csv('data/example-data/wheat599/SNP_origin/wheat599.csv')
    whole_data = pd.concat([pheno, gene], axis=1, ignore_index=True)
    train_size = int(0.8 * whole_data.shape[0])
    test_size = whole_data.shape[0] - train_size
    train_data, test_set = split_dataset(whole_data, (train_size, test_size), True)

    G = getGraph(train_data)
    cluster_data = ClusterData(G, 16)
    train_loader = ClusterLoader(cluster_data, batch_size=1, shuffle=True)
    print('good')





