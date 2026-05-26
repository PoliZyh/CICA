"""
CoCA Query-Aware V8

V8核心改进：
1. 共现边构图采用“最小支持度 + 归一化关联强度”双条件筛选
2. 图拓扑与共现边权统一基于相同的归一化统计量
3. 语义边补充与稀疏性感知机制沿用V7
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
import os
from typing import Dict, Tuple

from src.config import Config
from src.dataset.dataset import ApiDataset, MashupDataset
from .QueryAwareGAT_v8 import QueryAwareGNNV8
from .InteractionMLP import InteractionMLP


class FeaturePerturbation(nn.Module):
    def __init__(self, dim: int, noise_scale: float = 0.1):
        super().__init__()
        self.noise_scale = noise_scale
        self.noise_gate = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, dim),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        if training and self.noise_scale > 0:
            gate = self.noise_gate(x)
            noise = torch.randn_like(x) * self.noise_scale
            x = x + gate * noise
        return x


class SemanticEdgeBuilder:
    def __init__(
            self,
            topk: int = 5,
            sim_threshold: float = 0.3,
            weight_scale: float = 0.8
    ):
        self.topk = topk
        self.sim_threshold = sim_threshold
        self.weight_scale = weight_scale

    @torch.no_grad()
    def build_semantic_edges(
            self,
            features: torch.Tensor,
            node_degree: torch.Tensor,
            isolated_threshold: int,
            existing_edges: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = features.size(0)
        device = features.device

        is_sparse = node_degree < isolated_threshold
        sparse_indices = torch.where(is_sparse)[0]

        if len(sparse_indices) == 0:
            return (
                torch.empty(2, 0, dtype=torch.long, device=device),
                torch.empty(0, device=device),
                is_sparse
            )

        features_norm = F.normalize(features, dim=-1)
        sim_matrix = torch.matmul(features_norm, features_norm.t())

        edge_set = set()
        for i in range(existing_edges.size(1)):
            src, dst = existing_edges[0, i].item(), existing_edges[1, i].item()
            edge_set.add((src, dst))
            edge_set.add((dst, src))

        semantic_edges = []
        semantic_weights = []

        for sparse_idx in sparse_indices:
            idx = sparse_idx.item()

            sims = sim_matrix[idx].clone()
            sims[idx] = -1

            for other in range(N):
                if (idx, other) in edge_set:
                    sims[other] = -1

            topk_sims, topk_indices = sims.topk(self.topk)
            valid = topk_sims > self.sim_threshold

            for sim_val, neighbor in zip(topk_sims[valid], topk_indices[valid]):
                neighbor = neighbor.item()
                weight = sim_val.item() * self.weight_scale

                semantic_edges.extend([[idx, neighbor], [neighbor, idx]])
                semantic_weights.extend([weight, weight])

        if len(semantic_edges) == 0:
            return (
                torch.empty(2, 0, dtype=torch.long, device=device),
                torch.empty(0, device=device),
                is_sparse
            )

        semantic_edges = torch.tensor(semantic_edges, dtype=torch.long, device=device).t()
        semantic_weights = torch.tensor(semantic_weights, dtype=torch.float, device=device)

        return semantic_edges, semantic_weights, is_sparse


class HybridGraph:
    def __init__(
            self,
            num_nodes: int,
            cooccur_edges: torch.Tensor,
            cooccur_weights: torch.Tensor,
            semantic_edges: torch.Tensor,
            semantic_weights: torch.Tensor
    ):
        self.num_nodes = num_nodes

        if semantic_edges.size(1) > 0:
            self.edge_index = torch.cat([cooccur_edges, semantic_edges], dim=1)
            self.edge_attr = torch.cat([cooccur_weights, semantic_weights], dim=0)
            self.edge_type = torch.cat([
                torch.zeros(cooccur_edges.size(1), dtype=torch.long),
                torch.ones(semantic_edges.size(1), dtype=torch.long)
            ], dim=0)
        else:
            self.edge_index = cooccur_edges
            self.edge_attr = cooccur_weights
            self.edge_type = torch.zeros(cooccur_edges.size(1), dtype=torch.long)

        self.node_degree = torch.zeros(num_nodes, dtype=torch.long)
        for i in range(self.edge_index.size(1)):
            self.node_degree[self.edge_index[0, i]] += 1

        self.num_cooccur_edges = cooccur_edges.size(1)
        self.num_semantic_edges = semantic_edges.size(1) if semantic_edges.size(1) > 0 else 0

    def to(self, device):
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        self.edge_type = self.edge_type.to(device)
        self.node_degree = self.node_degree.to(device)
        return self

    def get_data(self) -> Dict[str, torch.Tensor]:
        return {
            "edge_index": self.edge_index,
            "edge_attr": self.edge_attr,
            "edge_type": self.edge_type,
            "node_degree": self.node_degree
        }


class CoCAQueryAwareV8(nn.Module):
    def __init__(
            self,
            config: Config,
            api_dataset: ApiDataset,
            mashup_dataset: MashupDataset,
            train_indices: list
    ):
        super().__init__()
        self.config = config
        self.api_dataset = api_dataset
        self.mashup_dataset = mashup_dataset
        self.train_indices = set(train_indices)

        self.num_mashup = len(mashup_dataset)
        self.num_api = len(api_dataset)
        self.num_category = api_dataset.num_category
        embedding_dim = mashup_dataset.embedding_dim

        self.mashup_embedding = nn.Parameter(
            torch.tensor(mashup_dataset.data["embeddings"], dtype=torch.float)
        )
        self.api_embedding = nn.Parameter(
            torch.tensor(api_dataset.data["embeddings"], dtype=torch.float)
        )

        self.shared_encoder = nn.Sequential(
            nn.Linear(embedding_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.encoder_dropout)
        )

        self.func_proj = nn.Sequential(
            nn.Linear(config.hidden_dim, config.func_dim),
            nn.LayerNorm(config.func_dim),
            nn.Dropout(config.proj_dropout)
        )

        self.context_proj = nn.Sequential(
            nn.Linear(config.hidden_dim, config.context_dim),
            nn.LayerNorm(config.context_dim),
            nn.Dropout(config.proj_dropout)
        )

        self.func_perturb = FeaturePerturbation(config.func_dim, config.noise_scale)
        self.context_perturb = FeaturePerturbation(config.context_dim, config.noise_scale)

        self.semantic_edge_builder = SemanticEdgeBuilder(
            topk=config.semantic_edge_topk,
            sim_threshold=config.semantic_edge_threshold,
            weight_scale=config.semantic_edge_weight_scale
        )

        self.hybrid_graph = self._build_hybrid_graph(train_indices)

        self.qa_gnn = QueryAwareGNNV8(
            context_dim=config.context_dim,
            num_layers=config.context_gnn_layers,
            heads=config.num_heads,
            dropout=config.gnn_dropout,
            use_edge_type=config.use_edge_type_encoding
        )

        self.func_matcher = InteractionMLP(config.func_dim, config.func_dim)
        self.context_matcher = InteractionMLP(config.context_dim, config.context_dim)

        gate_input_dim = config.context_dim * 2
        if config.sparsity_aware_gate:
            gate_input_dim += 1

        self.fusion_gate = nn.Sequential(
            nn.Linear(gate_input_dim, config.hidden_dim // 2),
            nn.LayerNorm(config.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(config.gate_dropout),
            nn.Linear(config.hidden_dim // 2, config.hidden_dim // 4),
            nn.GELU(),
            nn.Linear(config.hidden_dim // 4, 1)
        )
        self.gate_temperature = nn.Parameter(torch.tensor(1.0))

        self.context_classifier = nn.Sequential(
            nn.Dropout(config.classifier_dropout),
            nn.Linear(config.context_dim, self.num_category)
        )

        self.difficulty_predictor = nn.Sequential(
            nn.Linear(config.func_dim, config.func_dim // 2),
            nn.GELU(),
            nn.Linear(config.func_dim // 2, 1),
            nn.Sigmoid()
        )

        self._print_graph_stats()

    def _build_hybrid_graph(self, train_indices: list) -> HybridGraph:
        cache_path = self._get_cache_path()

        if os.path.exists(cache_path):
            print(f"[INFO] Loading hybrid graph from cache: {cache_path}")
            data = torch.load(cache_path, weights_only=True, map_location='cpu')
            return HybridGraph(
                num_nodes=data["num_nodes"],
                cooccur_edges=data["cooccur_edges"],
                cooccur_weights=data["cooccur_weights"],
                semantic_edges=data["semantic_edges"],
                semantic_weights=data["semantic_weights"]
            )

        print("[INFO] Building hybrid graph V8 (normalized cooccurrence + semantic edges)...")

        cooccur_edges, cooccur_weights, node_degree = self._build_cooccur_graph(train_indices)

        with torch.no_grad():
            api_hidden = self.shared_encoder(self.api_embedding)
            api_context = self.context_proj(api_hidden)

        semantic_edges, semantic_weights, is_sparse = self.semantic_edge_builder.build_semantic_edges(
            features=api_context,
            node_degree=node_degree,
            isolated_threshold=self.config.isolated_degree_threshold,
            existing_edges=cooccur_edges
        )

        print(f"[INFO] Sparse nodes: {is_sparse.sum().item()}/{self.num_api}")
        print(f"[INFO] Semantic edges added: {semantic_edges.size(1)}")

        torch.save({
            "num_nodes": self.num_api,
            "cooccur_edges": cooccur_edges,
            "cooccur_weights": cooccur_weights,
            "semantic_edges": semantic_edges,
            "semantic_weights": semantic_weights
        }, cache_path)

        return HybridGraph(
            num_nodes=self.num_api,
            cooccur_edges=cooccur_edges,
            cooccur_weights=cooccur_weights,
            semantic_edges=semantic_edges,
            semantic_weights=semantic_weights
        )

    def _build_cooccur_graph(self, train_indices: list) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        api_name_to_idx = {name: idx for idx, name in enumerate(self.api_dataset.data["names"])}

        cooccur_count = torch.zeros(self.num_api, self.num_api)
        api_count = torch.zeros(self.num_api)

        for idx in tqdm(train_indices, desc="Building normalized cooccurrence graph"):
            used_apis = self.mashup_dataset.data["used_apis"][idx]
            api_indices = [api_name_to_idx.get(api, -1) for api in used_apis]
            api_indices = [i for i in api_indices if i >= 0]

            for i in api_indices:
                api_count[i] += 1
                for j in api_indices:
                    if i != j:
                        cooccur_count[i, j] += 1

        edge_list = []
        edge_weights = []
        support_threshold = self.config.cooccur_support_threshold
        score_threshold = self.config.cooccur_score_threshold

        candidate_pairs = 0
        retained_pairs = 0

        for i in range(self.num_api):
            for j in range(i + 1, self.num_api):
                nij = cooccur_count[i, j]
                if nij >= support_threshold:
                    candidate_pairs += 1
                    weight = nij / (torch.sqrt(api_count[i] * api_count[j]) + 1e-8)
                    if weight >= score_threshold:
                        retained_pairs += 1
                        edge_list.extend([[i, j], [j, i]])
                        edge_weights.extend([weight.item(), weight.item()])

        node_degree = torch.zeros(self.num_api, dtype=torch.long)
        for edge in edge_list:
            node_degree[edge[0]] += 1

        if len(edge_list) == 0:
            edge_list = [[i, i] for i in range(self.num_api)]
            edge_weights = [1.0] * self.num_api

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_weights, dtype=torch.float)
        edge_attr = edge_attr / (edge_attr.max() + 1e-8)

        print(
            "[INFO] Cooccurrence graph V8: "
            f"{self.num_api} nodes, {edge_index.shape[1]} edges | "
            f"candidate pairs={candidate_pairs}, retained pairs={retained_pairs}"
        )
        return edge_index, edge_attr, node_degree

    def _get_cache_path(self) -> str:
        cache_dir = Path(self.config.graph_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_name = (
            f"hybrid_v8"
            f"_sup{self.config.cooccur_support_threshold}"
            f"_score{self.config.cooccur_score_threshold}"
            f"_k{self.config.semantic_edge_topk}"
            f"_thresh{self.config.semantic_edge_threshold}"
            f"_iso{self.config.isolated_degree_threshold}"
            f".pt"
        )
        return str(cache_dir / cache_name)

    def _print_graph_stats(self):
        g = self.hybrid_graph
        total = g.edge_index.size(1)

        print(f"\n{'=' * 50}")
        print("[V8 Hybrid Graph Statistics]")
        print(f"  Total edges: {total}")
        print(f"  - Cooccurrence edges: {g.num_cooccur_edges} ({100 * g.num_cooccur_edges / total:.1f}%)")
        print(f"  - Semantic edges: {g.num_semantic_edges} ({100 * g.num_semantic_edges / total:.1f}%)")
        print(f"  Node degree: avg={g.node_degree.float().mean():.2f}, max={g.node_degree.max().item()}")
        print(f"{'=' * 50}\n")

    def forward(self, batch_indices: torch.Tensor, is_training: bool = True) -> Dict[str, torch.Tensor]:
        device = batch_indices.device
        B = batch_indices.shape[0]

        m_emb = self.mashup_embedding[batch_indices]
        a_emb = self.api_embedding

        m_hidden = self.shared_encoder(m_emb)
        a_hidden = self.shared_encoder(a_emb)

        m_func = self.func_proj(m_hidden)
        a_func = self.func_proj(a_hidden)
        m_context = self.context_proj(m_hidden)
        a_context = self.context_proj(a_hidden)

        m_func = self.func_perturb(m_func, is_training)
        m_context = self.context_perturb(m_context, is_training)

        base_dot = torch.matmul(F.normalize(m_func, dim=-1), F.normalize(a_func, dim=-1).t())
        base_mlp = self.func_matcher(m_func, a_func)

        graph_data = self.hybrid_graph.get_data()
        edge_index = graph_data["edge_index"].to(device)
        edge_attr = graph_data["edge_attr"].to(device)
        edge_type = graph_data["edge_type"].to(device)
        node_degree = graph_data["node_degree"].to(device)

        a_context_enhanced, sparsity_score = self.qa_gnn(
            a_context, edge_index, m_context, edge_attr, edge_type, node_degree
        )

        context_scores = []
        for b in range(B):
            dot_b = torch.matmul(
                F.normalize(m_context[b:b + 1], dim=-1),
                F.normalize(a_context_enhanced[b], dim=-1).t()
            )
            mlp_b = self.context_matcher(m_context[b:b + 1], a_context_enhanced[b])
            context_scores.append((dot_b + mlp_b) / 2)

        m_context_exp = m_context.unsqueeze(1).expand(-1, self.num_api, -1)

        if self.config.sparsity_aware_gate:
            sparsity_indicator = sparsity_score.unsqueeze(0).unsqueeze(-1).expand(B, -1, 1)
            gate_input = torch.cat([m_context_exp, a_context_enhanced, sparsity_indicator], dim=-1)
        else:
            gate_input = torch.cat([m_context_exp, a_context_enhanced], dim=-1)

        base_logit = (base_dot + base_mlp) / 2
        context_logit = torch.cat(context_scores, dim=0)

        base_score = torch.sigmoid(base_logit)
        context_score = torch.sigmoid(context_logit)

        raw_gate = torch.sigmoid(
            self.fusion_gate(gate_input).squeeze(-1) /
            self.gate_temperature.clamp(min=0.1)
        )

        gate = 0.5 * raw_gate

        final_score = torch.clamp(
            base_score + gate * (context_score - base_score),
            0.0, 1.0
        )

        context_pred = self.context_classifier(m_context)
        difficulty = self.difficulty_predictor(m_func)

        return {
            "prediction": final_score,
            "base_score": base_score,
            "context_score": context_score,
            "gate": gate,
            "context_pred": context_pred,
            "difficulty": difficulty,
            "m_func": m_func,
            "m_context": m_context,
            "a_func": a_func,
            "a_context": a_context,
            "a_context_enhanced": a_context_enhanced,
            "sparsity_score": sparsity_score,
            "edge_type": edge_type
        }

    def forward_pretrain(self, batch_indices: torch.Tensor) -> Dict[str, torch.Tensor]:
        m_emb = self.mashup_embedding[batch_indices]
        m_hidden = self.shared_encoder(m_emb)
        m_func = self.func_proj(m_hidden)
        m_context = self.context_proj(m_hidden)

        a_hidden = self.shared_encoder(self.api_embedding)
        a_func = self.func_proj(a_hidden)
        a_context = self.context_proj(a_hidden)

        return {
            "context_pred": self.context_classifier(m_context),
            "m_func": m_func,
            "m_context": m_context,
            "a_func": a_func,
            "a_context": a_context
        }
