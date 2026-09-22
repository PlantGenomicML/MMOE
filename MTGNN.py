import torch
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv


class Expert(nn.Module):
    """单个专家（节点级）：TransformerConv 堆叠"""
    def __init__(self, in_dim, hidden_dim, heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList()
        conv_in = in_dim
        for i in range(num_layers):
            conv = TransformerConv(conv_in, hidden_dim, heads=heads, concat=False)
            self.layers.append(conv)
            conv_in = hidden_dim
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(hidden_dim)

    def forward(self, x, edge_index):
        h = x
        for conv in self.layers:
            h = F.relu(conv(h, edge_index))
        try:
            h = self.norm(h)
        except Exception:
            pass
        return self.dropout(h)


class MMoE_GTransformer(nn.Module):
    """节点级多任务 GTransformer + MMoE"""
    def __init__(self,
                 in_dim,
                 hidden_dim,
                 task_num,
                 num_experts=6,
                 expert_heads=4,
                 expert_layers=2,
                 tower_hidden=64,
                 dropout=0.3,
                 use_uncertainty_weighting=True):
        super().__init__()
        self.task_num = task_num
        self.num_experts = num_experts
        self.use_uncertainty_weighting = use_uncertainty_weighting

        # 多个专家
        self.experts = nn.ModuleList([
            Expert(in_dim, hidden_dim, heads=expert_heads, num_layers=expert_layers, dropout=dropout)
            for _ in range(num_experts)
        ])

        # 每个任务一个 gate 网络
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, num_experts)
            ) for _ in range(task_num)
        ])

        # 每个任务的输出塔
        self.task_towers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, tower_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(tower_hidden, 1)
            ) for _ in range(task_num)
        ])

        # 不确定性权重
        if use_uncertainty_weighting:
            self.log_vars = nn.Parameter(torch.zeros(task_num))
        else:
            self.log_vars = None

    def forward(self, x, edge_index):
        """节点级任务"""
        # 1) 所有专家提取节点表示
        expert_outputs = [expert(x, edge_index) for expert in self.experts]  # list of (N, hidden_dim)
        expert_stack = torch.stack(expert_outputs, dim=1)  # (N, num_experts, hidden_dim)

        # 2) 每个任务的门控融合
        task_outputs = []
        gate_input = torch.mean(expert_stack, dim=1)  # (N, hidden_dim)
        for t in range(self.task_num):
            gate_logits = self.gates[t](gate_input)  # (N, num_experts)
            gate_scores = torch.softmax(gate_logits, dim=-1).unsqueeze(-1)  # (N, num_experts, 1)
            fused = torch.sum(expert_stack * gate_scores, dim=1)  # (N, hidden_dim)
            out = self.task_towers[t](fused)  # (N, 1)
            task_outputs.append(out)
        return task_outputs  # list of (N,1)

    def compute_mtl_loss(self, outputs, targets, reduction='mean'):
        """多任务 Smooth L1（Huber）加权损失"""
        loss_list = []
        for i in range(self.task_num):
            pred = outputs[i].view(-1)
            tgt = targets[:, i].view(-1)
            loss = F.smooth_l1_loss(pred, tgt, reduction=reduction)
            loss_list.append(loss)

        if self.use_uncertainty_weighting:
            total_loss = 0.0
            for i in range(self.task_num):
                precision = torch.exp(-self.log_vars[i])
                total_loss += precision * loss_list[i] + self.log_vars[i]
            return total_loss, loss_list
        else:
            return sum(loss_list) / self.task_num, loss_list
