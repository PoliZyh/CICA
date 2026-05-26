"""
CoCA Query-Aware V8 - Main Entry

V8核心改进：
1. 共现边采用“双条件构图”：最小支持度 + 归一化关联强度
2. 边构建与边权计算统一使用归一化共现强度
3. 在不改变V7整体架构的前提下，减少高频API带来的弱噪声边

运行方式：
    cd src
    python main_qa_v8.py
"""

import os
from utils.seed import set_seed
from utils.indices import get_indices
from config_qa_v8 import Config
from infrastructure.embedding import preprocess_embeddings
from dataset.dataset import ApiDataset, MashupDataset
from torch.utils.data import DataLoader, SubsetRandomSampler
from core.CoCAQueryAware_v8 import CoCAQueryAwareV8
from core.CoCAQueryAwareTrainer_v8 import CoCAQueryAwareTrainerV8

os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"


def main():
    config = Config()
    print(config)

    set_seed(config.seed)

    print("\n[Step 1] Loading data...")
    preprocess_embeddings(config)

    api_dataset = ApiDataset(config)
    mashup_dataset = MashupDataset(config, api_dataset)

    print(f"  APIs: {len(api_dataset)}")
    print(f"  Mashups: {len(mashup_dataset)}")
    print(f"  Categories: {api_dataset.num_category}")

    print("\n[Step 2] Splitting dataset...")
    train_indices, val_indices, test_indices = get_indices(mashup_dataset)

    print(f"  Train: {len(train_indices)}")
    print(f"  Val: {len(val_indices)}")
    print(f"  Test: {len(test_indices)}")

    train_loader = DataLoader(
        mashup_dataset,
        batch_size=config.batch_size,
        sampler=SubsetRandomSampler(train_indices)
    )
    val_loader = DataLoader(
        mashup_dataset,
        batch_size=config.batch_size,
        sampler=SubsetRandomSampler(val_indices)
    )
    test_loader = DataLoader(
        mashup_dataset,
        batch_size=config.test_batch_size,
        sampler=SubsetRandomSampler(test_indices)
    )

    print("\n[Step 3] Initializing model V8...")
    model = CoCAQueryAwareV8(config, api_dataset, mashup_dataset, train_indices)
    trainer = CoCAQueryAwareTrainerV8(model, config, train_loader, val_loader, test_loader)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")

    print("\n[Step 4] Training V8...")

    print("\n--- Phase 1: Pre-training ---")
    trainer.pretrain(epochs=config.pretrain_epoch)

    print("\n--- Phase 2: Joint Training ---")
    trainer.train()

    print("\n[Step 5] Testing...")
    _, test_metrics = trainer.test()

    save_results(config, test_metrics)


def save_results(config, metrics):
    import json
    from pathlib import Path

    results = {
        "model": config.model_name,
        "version": "V8",
        "description": "Normalized Co-occurrence Graph Construction with Joint Support-Strength Filtering",
        "architecture": {
            "branches": ["Func", "Context"],
            "graph": "Hybrid (Normalized Cooccurrence + Semantic)",
            "edge_types": ["Cooccurrence (0)", "Semantic (1)"],
            "gnn_query": "Mashup Context"
        },
        "v8_improvements": [
            "Joint edge construction using support threshold and normalized co-occurrence strength",
            "Unified criterion for graph topology and co-occurrence edge weighting",
            "Reduced noisy edges induced by high-frequency APIs",
            "Preserved semantic edge augmentation for sparse nodes"
        ],
        "metrics": {k: [float(v) for v in vals] for k, vals in metrics.items()},
        "topk": config.topk_list,
        "key_params": {
            "cooccur_support_threshold": config.cooccur_support_threshold,
            "cooccur_score_threshold": config.cooccur_score_threshold,
            "cooccur_weight_formula": "N_ij / sqrt(N_i * N_j)",
            "semantic_edge_topk": config.semantic_edge_topk,
            "semantic_edge_threshold": config.semantic_edge_threshold,
            "isolated_degree_threshold": config.isolated_degree_threshold,
            "semantic_edge_weight_scale": config.semantic_edge_weight_scale,
            "use_edge_type_encoding": config.use_edge_type_encoding,
            "sparsity_aware_gate": config.sparsity_aware_gate
        }
    }

    results_path = Path(config.exp_dir) / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == '__main__':
    main()
