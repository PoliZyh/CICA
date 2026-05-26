"""
Query-Aware Graph Attention Network V8

V8延续V7的Query-Aware传播机制：
1. 边类型感知注意力
2. 类型特定注意力偏置
3. 稀疏性感知增强
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from typing import Optional, Tuple


class FeatureDecorrelation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(dim))
        self.scale = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_transformed = F.linear(x, self.weight)
        return x_transformed * self.scale + self.bias


class EdgeTypeEncoder(nn.Module):
    def __init__(self, num_types: int, num_heads: int):
        super().__init__()
        self.num_types = num_types
        self.num_heads = num_heads
        self.type_embedding = nn.Embedding(num_types, num_heads)
        self.type_scale = nn.Parameter(torch.ones(num_types, num_heads))

    def forward(self, edge_type: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        type_bias = self.type_embedding(edge_type)
        type_scale = self.type_scale[edge_type]
        return type_bias, type_scale


class QueryAwareGATConvV8(MessagePassing):
    def __init__(
            self,
            context_dim: int,
            heads: int = 4,
            dropout: float = 0.2,
            attention_dropout: float = 0.1,
            use_edge_type: bool = True,
            **kwargs
    ):
        super().__init__(node_dim=0, aggr='add', **kwargs)

        self.context_dim = context_dim
        self.heads = heads
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.head_dim = context_dim // heads
        self.scale = self.head_dim ** -0.5
        self.use_edge_type = use_edge_type

        self.pre_norm = nn.LayerNorm(context_dim)

        self.W_q = nn.Linear(context_dim, context_dim, bias=False)
        self.W_k = nn.Linear(context_dim, context_dim, bias=False)
        self.W_v = nn.Linear(context_dim, context_dim, bias=False)

        self.edge_gate = nn.Sequential(
            nn.Linear(1, heads * 2),
            nn.GELU(),
            nn.Linear(heads * 2, heads),
            nn.Sigmoid()
        )

        if use_edge_type:
            self.edge_type_encoder = EdgeTypeEncoder(num_types=2, num_heads=heads)

        self.out_proj = nn.Linear(context_dim, context_dim)
        self.out_dropout = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(context_dim)
        self.ffn = nn.Sequential(
            nn.Linear(context_dim, context_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(context_dim * 4, context_dim),
            nn.Dropout(dropout)
        )

        self._reset_parameters()

    def _reset_parameters(self):
        for module in [self.W_q, self.W_k, self.W_v, self.out_proj]:
            nn.init.xavier_uniform_(module.weight)

    def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            query: torch.Tensor,
            edge_attr: Optional[torch.Tensor] = None,
            edge_type: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        N = x.size(0)
        B = query.size(0)

        x_normed = self.pre_norm(x)

        k = self.W_k(x_normed).view(N, self.heads, self.head_dim)
        v = self.W_v(x_normed).view(N, self.heads, self.head_dim)
        q = self.W_q(query).view(B, self.heads, self.head_dim)

        if edge_attr is not None:
            edge_gate = self.edge_gate(edge_attr.unsqueeze(-1))
        else:
            edge_gate = None

        if self.use_edge_type and edge_type is not None:
            type_bias, type_scale = self.edge_type_encoder(edge_type)
        else:
            type_bias, type_scale = None, None

        out_list = []
        for b in range(B):
            out_b = self._propagate_single(
                edge_index, k, v, q[b], edge_gate, type_bias, type_scale
            )
            out_list.append(out_b)

        out = torch.stack(out_list, dim=0)
        out = self.out_proj(out)
        out = self.out_dropout(out)

        residual = x.unsqueeze(0).expand(B, -1, -1)
        out = out + residual
        out = out + self.ffn(self.ffn_norm(out))

        return out

    def _propagate_single(self, edge_index, k, v, q_b, edge_gate, type_bias, type_scale):
        row, col = edge_index

        k_j = k[row]
        v_j = v[row]
        q_exp = q_b.unsqueeze(0).expand(k_j.size(0), -1, -1)

        attn = (q_exp * k_j).sum(dim=-1) * self.scale

        if type_bias is not None and type_scale is not None:
            attn = attn * type_scale + type_bias

        if edge_gate is not None:
            attn = attn * edge_gate

        attn = softmax(attn, col, num_nodes=k.size(0))
        attn = F.dropout(attn, p=self.attention_dropout, training=self.training)

        out = torch.zeros(k.size(0), self.heads, v.size(-1), device=k.device)
        attn_v = attn.unsqueeze(-1) * v_j
        out.scatter_add_(0, col.view(-1, 1, 1).expand(-1, self.heads, v.size(-1)), attn_v)

        return out.view(k.size(0), -1)


class SparsityAwareEnhancer(nn.Module):
    def __init__(self, context_dim: int):
        super().__init__()

        self.sparsity_encoder = nn.Sequential(
            nn.Linear(1, context_dim // 4),
            nn.GELU(),
            nn.Linear(context_dim // 4, context_dim),
            nn.Sigmoid()
        )

        self.sparse_enhancer = nn.Sequential(
            nn.Linear(context_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor, node_degree: torch.Tensor) -> torch.Tensor:
        max_degree = node_degree.max().clamp(min=1)
        sparsity = 1.0 - node_degree.float() / max_degree

        gate = self.sparsity_encoder(sparsity.unsqueeze(-1))

        if x.dim() == 3:
            gate = gate.unsqueeze(0)

        enhanced = self.sparse_enhancer(x)
        output = x + gate * (enhanced - x)

        return output


class QueryAwareGNNV8(nn.Module):
    def __init__(
            self,
            context_dim: int,
            num_layers: int = 2,
            heads: int = 4,
            dropout: float = 0.2,
            use_edge_type: bool = True
    ):
        super().__init__()

        self.num_layers = num_layers
        self.context_dim = context_dim

        self.input_norm = nn.LayerNorm(context_dim)

        self.convs = nn.ModuleList()
        for i in range(num_layers):
            layer_dropout = dropout * (i + 1) / num_layers
            self.convs.append(
                QueryAwareGATConvV8(
                    context_dim=context_dim,
                    heads=heads,
                    dropout=layer_dropout,
                    use_edge_type=use_edge_type
                )
            )

        self.sparsity_enhancer = SparsityAwareEnhancer(context_dim)
        self.scale_weights = nn.Parameter(torch.ones(num_layers + 1) / (num_layers + 1))
        self.out_norm = nn.LayerNorm(context_dim)
        self.decorr = FeatureDecorrelation(context_dim)

    def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            query: torch.Tensor,
            edge_attr: Optional[torch.Tensor] = None,
            edge_type: Optional[torch.Tensor] = None,
            node_degree: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_norm(x)
        B = query.size(0)
        N = x.size(0)

        layer_outputs = [x.unsqueeze(0).expand(B, -1, -1)]

        for i, conv in enumerate(self.convs):
            if i == 0:
                h = conv(x, edge_index, query, edge_attr, edge_type)
            else:
                h_list = []
                for b in range(B):
                    h_b = conv(layer_outputs[-1][b], edge_index, query[b:b + 1], edge_attr, edge_type)
                    h_list.append(h_b.squeeze(0))
                h = torch.stack(h_list, dim=0)
            layer_outputs.append(h)

        weights = F.softmax(self.scale_weights, dim=0)
        out = sum(w * layer_outputs[i] for i, w in enumerate(weights))

        if node_degree is not None:
            out = self.sparsity_enhancer(out, node_degree)
            max_degree = node_degree.max().clamp(min=1)
            sparsity_score = 1.0 - node_degree.float() / max_degree
        else:
            sparsity_score = torch.zeros(N, device=x.device)

        out = self.out_norm(out)
        out = self.decorr(out)

        return out, sparsity_score
