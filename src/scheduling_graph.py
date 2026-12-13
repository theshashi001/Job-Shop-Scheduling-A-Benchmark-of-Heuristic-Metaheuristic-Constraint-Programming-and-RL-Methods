import numpy as np
import torch
from scheduling_data_loader import load_instance

class DisjunctiveGraph:
    """
    Disjunctive graph representation for JSS.
    Nodes: operations + source + sink
    Conjunctive edges: precedence within jobs
    Disjunctive edges: same machine operations
    """
    def __init__(self, inst):
        self.inst      = inst
        self.n_jobs    = inst["n_jobs"]
        self.n_mach    = inst["n_machines"]
        self.machines  = inst["machines"]
        self.proc      = inst["proc_times"]
        self.n_ops     = self.n_jobs * self.n_mach
        self.n_nodes   = self.n_ops + 2   # +source +sink
        self.source    = self.n_ops
        self.sink      = self.n_ops + 1

    def op_id(self, job, op):
        return job * self.n_mach + op

    def build_graph(self, partial_schedule=None):
        """
        Build graph tensors for GNN input.
        Returns node features and edge indices.
        """
        n      = self.n_nodes
        n_jobs = self.n_jobs
        n_mach = self.n_mach

        # Node features:
        # [proc_time, machine_id, job_id, op_idx,
        #  is_scheduled, start_time, remaining_time]
        node_feats = np.zeros((n, 7), dtype=np.float32)

        # Max values for normalization
        max_proc   = self.proc.max() + 1e-8
        max_time   = self.proc.sum() + 1e-8

        for j in range(n_jobs):
            for op in range(n_mach):
                node_id = self.op_id(j, op)
                m       = self.machines[j][op]
                pt      = self.proc[j][op]

                node_feats[node_id][0] = pt / max_proc
                node_feats[node_id][1] = m  / n_mach
                node_feats[node_id][2] = j  / n_jobs
                node_feats[node_id][3] = op / n_mach

                # Remaining processing time for this job
                remaining = self.proc[j][op:].sum()
                node_feats[node_id][6] = remaining / max_time

        # Source and sink features
        node_feats[self.source] = [0, 0, 0, 0, 1, 0, 1]
        node_feats[self.sink]   = [0, 0, 1, 1, 1, 0, 0]

        # Update scheduled nodes
        if partial_schedule:
            for (j, op), start in partial_schedule.items():
                node_id = self.op_id(j, op)
                node_feats[node_id][4] = 1.0
                node_feats[node_id][5] = start / max_time

        # Build edges
        edges_src, edges_dst = [], []

        # Source → first op of each job
        for j in range(n_jobs):
            edges_src.append(self.source)
            edges_dst.append(self.op_id(j, 0))

        # Last op of each job → sink
        for j in range(n_jobs):
            edges_src.append(self.op_id(j, n_mach-1))
            edges_dst.append(self.sink)

        # Conjunctive edges (precedence within job)
        for j in range(n_jobs):
            for op in range(n_mach - 1):
                edges_src.append(self.op_id(j, op))
                edges_dst.append(self.op_id(j, op+1))

        # Disjunctive edges (same machine)
        machine_ops = {m: [] for m in range(n_mach)}
        for j in range(n_jobs):
            for op in range(n_mach):
                m = self.machines[j][op]
                machine_ops[m].append(self.op_id(j, op))

        for m, ops in machine_ops.items():
            for i in range(len(ops)):
                for k in range(len(ops)):
                    if i != k:
                        edges_src.append(ops[i])
                        edges_dst.append(ops[k])

        edge_index = torch.tensor(
            [edges_src, edges_dst], dtype=torch.long
        )
        node_feats = torch.tensor(node_feats, dtype=torch.float32)

        return node_feats, edge_index

    def get_eligible_ops(self, scheduled):
        """
        Get operations eligible to be scheduled next.
        An op is eligible if all previous ops of its job are scheduled.
        """
        eligible = []
        for j in range(self.n_jobs):
            for op in range(self.n_mach):
                if (j, op) not in scheduled:
                    if op == 0 or (j, op-1) in scheduled:
                        eligible.append((j, op))
                    break
        return eligible


if __name__ == "__main__":
    import os
    INSTANCES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"

    print("=" * 55)
    print("Phase 3 — Disjunctive Graph Builder")
    print("=" * 55)

    inst  = load_instance(os.path.join(INSTANCES, "ft06"))
    graph = DisjunctiveGraph(inst)

    node_feats, edge_index = graph.build_graph()

    print(f"\nInstance    : ft06 ({inst['n_jobs']}x{inst['n_machines']})")
    print(f"Nodes       : {graph.n_nodes}")
    print(f"  Operations: {graph.n_ops}")
    print(f"  Source    : {graph.source}")
    print(f"  Sink      : {graph.sink}")
    print(f"\nNode features shape : {node_feats.shape}")
    print(f"Edge index shape    : {edge_index.shape}")
    print(f"Total edges         : {edge_index.shape[1]}")

    # Test eligible ops
    scheduled = {}
    eligible  = graph.get_eligible_ops(scheduled)
    print(f"\nInitial eligible ops: {eligible}")

    # Schedule first op of job 0
    scheduled[(0, 0)] = 0
    eligible = graph.get_eligible_ops(scheduled)
    print(f"After scheduling (0,0): {eligible}")

    print("\nGraph builder ready!")
    print("=" * 55)