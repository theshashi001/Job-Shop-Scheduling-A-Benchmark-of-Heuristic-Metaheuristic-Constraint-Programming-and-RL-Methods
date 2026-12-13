import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from scheduling_data_loader import load_instance
from scheduling_graph import DisjunctiveGraph

class GraphConvLayer(nn.Module):
    """Simple graph convolution layer"""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear     = nn.Linear(in_dim, out_dim)
        self.linear_agg = nn.Linear(in_dim, out_dim)

    def forward(self, x, edge_index):
        n        = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        # Aggregate neighbor features
        agg = torch.zeros(n, x.size(1), device=x.device)
        agg.index_add_(0, dst, x[src])

        # Count neighbors for normalization
        deg = torch.zeros(n, device=x.device)
        deg.index_add_(0, dst,
                        torch.ones(src.size(0), device=x.device))
        deg = deg.clamp(min=1).unsqueeze(1)

        agg   = agg / deg
        out   = self.linear(x) + self.linear_agg(agg)
        return F.relu(out)


class GNNScheduler(nn.Module):
    """
    GNN-based state encoder for JSS.
    Encodes the disjunctive graph into node embeddings
    used by the PPO policy.
    """
    def __init__(self, node_dim=7, hidden_dim=64,
                 n_layers=3, out_dim=64):
        super().__init__()
        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.layers     = nn.ModuleList([
            GraphConvLayer(hidden_dim, hidden_dim)
            for _ in range(n_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, out_dim)
        self.layer_norm  = nn.LayerNorm(hidden_dim)

    def forward(self, node_feats, edge_index):
        x = F.relu(self.input_proj(node_feats))
        for layer in self.layers:
            x = layer(x, edge_index)
            x = self.layer_norm(x)
        x = self.output_proj(x)
        return x

    def get_graph_embedding(self, node_feats, edge_index):
        """Global graph embedding — mean of all node embeddings"""
        node_emb = self.forward(node_feats, edge_index)
        return node_emb.mean(dim=0)

    def get_op_embeddings(self, node_feats, edge_index, op_ids):
        """Get embeddings for specific operations"""
        node_emb = self.forward(node_feats, edge_index)
        return node_emb[op_ids]


class GNNPolicyNetwork(nn.Module):
    """
    Full policy network combining GNN encoder
    with action selection head.
    """
    def __init__(self, node_dim=7, hidden_dim=64,
                 n_gnn_layers=3, n_jobs=10):
        super().__init__()
        self.gnn = GNNScheduler(
            node_dim   = node_dim,
            hidden_dim = hidden_dim,
            n_layers   = n_gnn_layers,
            out_dim    = hidden_dim
        )
        # Policy head — scores each eligible operation
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Value head — estimates state value
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, node_feats, edge_index, eligible_op_ids):
        node_emb  = self.gnn(node_feats, edge_index)
        graph_emb = node_emb.mean(dim=0)

        # Score each eligible operation
        scores = []
        for op_id in eligible_op_ids:
            op_emb  = node_emb[op_id]
            concat  = torch.cat([op_emb, graph_emb], dim=-1)
            score   = self.policy_head(concat)
            scores.append(score)

        scores     = torch.cat(scores, dim=0)
        action_probs = F.softmax(scores, dim=0)
        value        = self.value_head(graph_emb)

        return action_probs, value


if __name__ == "__main__":
    INSTANCES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"

    print("=" * 55)
    print("Phase 3 — GNN Scheduler")
    print("=" * 55)

    inst   = load_instance(os.path.join(INSTANCES, "ft06"))
    graph  = DisjunctiveGraph(inst)
    model  = GNNPolicyNetwork(
        node_dim    = 7,
        hidden_dim  = 64,
        n_gnn_layers= 3,
        n_jobs      = inst["n_jobs"]
    )

    # Forward pass test
    node_feats, edge_index = graph.build_graph()
    eligible = graph.get_eligible_ops({})
    eligible_ids = [graph.op_id(j, op) for j, op in eligible]

    probs, value = model(node_feats, edge_index, eligible_ids)

    print(f"\nInstance      : ft06 ({inst['n_jobs']}x{inst['n_machines']})")
    print(f"Node features : {node_feats.shape}")
    print(f"Edge index    : {edge_index.shape}")
    print(f"Eligible ops  : {len(eligible)}")
    print(f"Action probs  : {probs.detach().numpy().round(4)}")
    print(f"State value   : {value.item():.4f}")

    # Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {total_params:,}")
    print("GNN policy network ready!")
    print("=" * 55)