# model.py  (v0.2-nodectx, host GCN/GAT switchable)
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn import GraphConv, GATConv


# ========== TreeLSTM：简化 Child-Sum Readout ==========
class ChildSumTreeLSTMOp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.W_iouf = nn.Linear(dim, 4 * dim, bias=False)
        self.U_iou  = nn.Linear(dim, 3 * dim, bias=False)
        self.b_iou  = nn.Parameter(torch.zeros(1, 3 * dim))
        self.U_f    = nn.Linear(dim, dim)

    def message(self, edges):
        return {"h": edges.src["h"], "c": edges.src["c"]}

    def reduce(self, nodes):
        h_sum = torch.sum(nodes.mailbox["h"], 1)
        f = torch.sigmoid(self.U_f(nodes.mailbox["h"]))
        c = torch.sum(f * nodes.mailbox["c"], 1)
        return {"sum": self.U_iou(h_sum), "c": c}

    def apply(self, nodes):
        iou = nodes.data["iou"] + nodes.data["sum"] + self.b_iou
        i, o, u = torch.chunk(iou, 3, dim=-1)
        i, o, u = torch.sigmoid(i), torch.sigmoid(o), torch.tanh(u)
        c = i * u + nodes.data["c"]
        h = o * torch.tanh(c)
        return {"h": h, "c": c}


class TreeLSTMReadout(nn.Module):
    def __init__(self, dim: int, out: int):
        super().__init__()
        self.cell = ChildSumTreeLSTMOp(dim)
        self.out  = nn.Linear(dim, out)

    def forward(self, g: dgl.DGLGraph, x: torch.Tensor):
        g = dgl.reverse(dgl.remove_self_loop(g))
        g.ndata["iou"], g.ndata["f"] = torch.split(
            self.cell.W_iouf(x), [3 * x.size(-1), x.size(-1)], dim=-1
        )
        g.ndata["sum"] = torch.zeros_like(g.ndata["iou"])
        g.ndata["h"]   = torch.zeros_like(x)
        g.ndata["c"]   = torch.zeros_like(x)
        dgl.prop_nodes_topo(g, self.cell.message, self.cell.reduce, apply_node_func=self.cell.apply)
        h = g.ndata["h"]
        return self.out(F.relu(h))


# ========== 主模型：GCN(调用图) + Host-GCN/GAT(共址) + TreeLSTM + Ctx ==========
class TraceClassifier(nn.Module):
    def __init__(
        self,
        api_vocab,
        status_vocab,
        node_vocab,
        n_types,
        emb: int = 32,
        gc_hidden: int = 64,
        tlstm_out: int = 64,
        ctx_dim: int = 7,
        cls_hidden: int = 128,
        host_conv: str = "gcn",           # "gcn" 或 "gat"：主机共址通道类型
        host_heads: int = 4,
        host_feat_drop: float = 0.20,
        host_attn_drop: float = 0.10,
        host_state_dim: int = 0,
        isolate_host_graph: bool = True,
        enable_host_coloc: bool = True,
    ):
        super().__init__()
        self.isolate_host_graph = bool(isolate_host_graph)
        self.enable_host_coloc = bool(enable_host_coloc)
        # Embeddings
        self.api_emb    = nn.Embedding(api_vocab + 1, emb)
        self.status_emb = nn.Embedding(status_vocab + 1, emb)
        self.node_emb   = nn.Embedding(node_vocab + 1, emb)
        self.depth_emb  = nn.Embedding(64, emb)
        self.pos_emb    = nn.Embedding(512, emb)
        self.lat_mlp    = nn.Sequential(nn.Linear(1, emb), nn.ReLU(), nn.Linear(emb, emb))
        in_dim = emb * 5 + emb  # api/status/node/depth/pos + latency
        self.merge = nn.Linear(in_dim, gc_hidden)

        # optional host_state projection (padded/truncated cleanly across 3-metric/6-metric/7-metric datasets)
        self.host_state_dim = int(host_state_dim) if host_state_dim is not None else 0
        fixed_dim = self.host_state_dim if self.host_state_dim > 0 else 24
        self.host_state_mlp = nn.Linear(int(fixed_dim), gc_hidden)

        # 调用图：固定使用 GCN
        self.gcn1 = GraphConv(gc_hidden, gc_hidden, allow_zero_in_degree=True)
        self.gcn2 = GraphConv(gc_hidden, gc_hidden, allow_zero_in_degree=True)

        # Host 共址分支：支持 GCN / GAT（同 node 的 span 用链式连接）
        self.host_kind = host_conv.lower()
        if self.host_kind == "gat":
            # 兼容旧版 DGL：不使用 concat 参数
            self.h_host1 = GATConv(
                gc_hidden,
                gc_hidden,
                num_heads=host_heads,
                feat_drop=host_feat_drop,
                attn_drop=host_attn_drop,
                residual=True,
                allow_zero_in_degree=True,
            )
            self.h_host2 = GATConv(
                gc_hidden * host_heads,
                gc_hidden,
                num_heads=1,
                feat_drop=host_feat_drop,
                attn_drop=host_attn_drop,
                residual=True,
                allow_zero_in_degree=True,
            )
        else:
            self.h_host1 = GraphConv(gc_hidden, gc_hidden, allow_zero_in_degree=True)
            self.h_host2 = GraphConv(gc_hidden, gc_hidden, allow_zero_in_degree=True)

        # TreeLSTM
        self.tlstm = TreeLSTMReadout(gc_hidden, tlstm_out)

        # 上下文通道
        self.ctx_mlp = (
            nn.Sequential(nn.Linear(ctx_dim, cls_hidden // 2), nn.ReLU(), nn.Dropout(0.1))
            if ctx_dim and ctx_dim > 0
            else None
        )

        # 融合三路输出
        fuse_in = gc_hidden + gc_hidden + tlstm_out  # call + host + tree
        if self.ctx_mlp is not None:
            fuse_in += cls_hidden // 2
        self.fuse = nn.Sequential(nn.Linear(fuse_in, cls_hidden), nn.ReLU(), nn.Dropout(0.2))
        self.head_bin  = nn.Linear(cls_hidden, 1)
        self.head_c3   = nn.Linear(cls_hidden, 3)
        self.head_type = nn.Linear(cls_hidden, n_types if n_types > 0 else 1)

    def _make_host_graph(self, node_ids: torch.Tensor, batch_num_nodes=None) -> dgl.DGLGraph:
        """Build host co-location graph.
        When isolate_host_graph=True (default), co-location edges are built strictly
        within each individual Trace in a batch so batch size never alters predictions.
        Missing/unknown hosts (node_id <= 0) receive self-loops only.
        """
        device = node_ids.device
        N = node_ids.size(0)
        loop = torch.arange(N, device=device, dtype=torch.long)

        if not self.enable_host_coloc or N == 0:
            return dgl.graph((loop, loop), num_nodes=N, idtype=torch.int64, device=device)

        nid_list = node_ids.tolist()
        if self.isolate_host_graph and batch_num_nodes is not None:
            slices = []
            offset = 0
            for cnt in batch_num_nodes:
                c = int(cnt)
                slices.append((offset, offset + c))
                offset += c
        else:
            slices = [(0, N)]

        src_list, dst_list = [], []
        for start, end in slices:
            groups = {}
            for i in range(start, end):
                nid = int(nid_list[i])
                if nid <= 0:
                    continue
                groups.setdefault(nid, []).append(i)
            for _, idxs in groups.items():
                if len(idxs) <= 1:
                    continue
                for a, b in zip(idxs[:-1], idxs[1:]):
                    src_list.extend([a, b])
                    dst_list.extend([b, a])

        if len(src_list) == 0:
            src = loop
            dst = loop
        else:
            src = torch.tensor(src_list, dtype=torch.long, device=device)
            dst = torch.tensor(dst_list, dtype=torch.long, device=device)
            src = torch.cat([src, loop], dim=0)
            dst = torch.cat([dst, loop], dim=0)

        return dgl.graph((src, dst), num_nodes=N, idtype=torch.int64, device=device)

    def forward(self, g: dgl.DGLGraph):
        api    = self.api_emb(g.ndata["api_id"])
        status = self.status_emb(g.ndata["status_id"])
        nodev  = self.node_emb(g.ndata["node_id"])
        depth  = self.depth_emb(torch.clamp(g.ndata["depth"], 0, 63))
        pos    = self.pos_emb(torch.clamp(g.ndata["pos"],   0, 511))
        lat    = self.lat_mlp(g.ndata["lat"])
        x = torch.cat([api, status, nodev, depth, pos, lat], dim=-1)
        x = F.relu(self.merge(x))

        device = g.device
        x = x.to(device).contiguous()

        # fuse host_state features if available (pad/truncate cleanly across datasets)
        if self.host_state_mlp is not None and "host_state" in g.ndata:
            hs = g.ndata["host_state"].to(device).float()
            if hs.dim() == 2 and hs.size(0) == x.size(0):
                if isinstance(self.host_state_mlp, nn.Linear):
                    in_dim = int(self.host_state_mlp.in_features)
                    if hs.size(1) < in_dim:
                        hs = F.pad(hs, (0, in_dim - int(hs.size(1))), value=0.0)
                    elif hs.size(1) > in_dim:
                        hs = hs[:, :in_dim]
                hs_proj = self.host_state_mlp(hs)
                x = x + hs_proj

        # 调用图：在原图基础上加双向边 + 自环
        src, dst = g.edges()
        src = src.to(torch.long)
        dst = dst.to(torch.long)
        N = g.num_nodes()
        loop = torch.arange(N, device=device, dtype=torch.long)

        src2 = torch.cat([src, dst, loop], dim=0)
        dst2 = torch.cat([dst, src, loop], dim=0)

        g_call = dgl.graph((src2, dst2), num_nodes=N, idtype=torch.int64, device=device)
        h_call = F.relu(self.gcn1(g_call, x))
        h_call = self.gcn2(g_call, h_call)

        # Host 共址图（按 Trace 边界隔离，消除批内跨 Trace 泄漏）
        batch_sizes = g.batch_num_nodes().tolist() if g.batch_size > 1 else [g.num_nodes()]
        g_host = self._make_host_graph(g.ndata["node_id"], batch_num_nodes=batch_sizes)
        if self.host_kind == "gat":
            h_host = self.h_host1(g_host, x)
            if h_host.dim() == 3:
                h_host = h_host.flatten(1)  # [N, heads*D] → [N, H]
            h_host = F.elu(h_host)

            h_host = self.h_host2(g_host, h_host)
            if h_host.dim() == 3 and h_host.size(1) == 1:
                h_host = h_host[:, 0, :]
        else:
            h_host = F.relu(self.h_host1(g_host, x))
            h_host = self.h_host2(g_host, h_host)

        # --- TreeLSTM：基于父→子 DAG。注意：batch 后 parent 仍是局部索引，需按子图构树 ---
        if "parent" in g.ndata:
            # 拆成子图
            sub_graphs = dgl.unbatch(g)
            sizes = [sg.num_nodes() for sg in sub_graphs]
            # x 按节点数切分（顺序与 unbatch 一致）
            x_splits = torch.split(x, sizes, dim=0)

            tree_list = []
            for sg, xi in zip(sub_graphs, x_splits):
                p = sg.ndata["parent"]
                m = p >= 0
                if m.any():
                    s = p[m].to(torch.long)
                    d = torch.nonzero(m, as_tuple=False).squeeze(1).to(torch.long)
                    t = dgl.graph((s, d), num_nodes=sg.num_nodes(),
                                  idtype=torch.int64, device=sg.device)
                else:
                    t = dgl.graph(
                        (torch.tensor([], dtype=torch.long, device=sg.device),
                         torch.tensor([], dtype=torch.long, device=sg.device)),
                        num_nodes=sg.num_nodes(), idtype=torch.int64, device=sg.device,
                    )
                tree_list.append(t)

            g_tree = dgl.batch(tree_list)
        else:
            g_tree = dgl.graph(
                (torch.tensor([], dtype=torch.long, device=g.device),
                 torch.tensor([], dtype=torch.long, device=g.device)),
                num_nodes=g.num_nodes(), idtype=torch.int64, device=g.device,
            )

        h_tl = self.tlstm(g_tree, x)

        # 节点级 / 图级 readout（均值池化）
        g.ndata["call"] = h_call
        g.ndata["host"] = h_host
        g.ndata["tl"]   = h_tl
        mean_call = dgl.mean_nodes(g, "call")
        mean_host = dgl.mean_nodes(g, "host")
        mean_tl   = dgl.mean_nodes(g, "tl")

        parts = [mean_call, mean_host, mean_tl]
        if "ctx" in g.ndata:
            ctx = dgl.mean_nodes(g, "ctx")  # 节点级 ctx 一致时，mean 等价于原值
            if self.ctx_mlp is not None:
                parts.append(self.ctx_mlp(ctx))

        fused = self.fuse(torch.cat(parts, dim=-1))

        return {
            "logit_bin":  self.head_bin(fused).squeeze(-1),
            "logits_c3":  self.head_c3(fused),
            "logits_type": self.head_type(fused),
        }
