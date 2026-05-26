import json
import time
import shutil
from pathlib import Path
import torch
from infrastructure.loss import FocalLoss
from utils.device import get_freest_device


class Config:
    def __init__(self):
        # === 基础参数 ===
        self.model_name = "CoCA_QueryAware_V8"
        self.seed = 2025
        self.device = f"cuda:{get_freest_device()}" if torch.cuda.is_available() else "cpu"

        # === LLM 模型 ===
        self.embedding_model_name = "Llama-3.1-8B-Instruct"
        self.embedding_model_path = f"../models/{self.embedding_model_name}"

        # === 实验信息 ===
        self.exp_id = time.strftime("%Y%m%d-%H%M%S")
        self.exp_desc = "V8_NormalizedCooccurrenceGraph"
        self.exp_name = f"{self.model_name}_{self.exp_id}"
        if self.exp_desc:
            self.exp_name += f"_{self.exp_desc}"

        # === 路径配置 ===
        self.mashup_data_path = "../data/PWDataset/mashup.csv"
        self.api_data_path = "../data/PWDataset/api.csv"
        self.category_data_path = "../data/PWDataset/category.json"

        self.cache_dir = f"../cache/{self.model_name}"
        self.embedding_output_dir = f"{self.cache_dir}/embedding_data/{self.embedding_model_name}"
        self.embedding_api_path = f"{self.embedding_output_dir}/api_outputs.pkl"
        self.embedding_mashup_path = f"{self.embedding_output_dir}/mashup_outputs.pkl"
        self.graph_cache_dir = f"{self.cache_dir}/graph_cache"

        self.exp_dir = f"../experiments/{self.exp_name}"
        self.model_save_dir = f"{self.exp_dir}/checkpoints"
        self.model_save_path = f"{self.model_save_dir}/best_model.pt"
        self.log_dir = f"{self.exp_dir}/logs"
        self.log_path = f"{self.log_dir}/train.log"
        self.tb_path = f"{self.log_dir}/tensorboard"
        self.config_save_path = f"{self.exp_dir}/config.json"

        # === 训练参数 ===
        self.epoch = 300
        self.pretrain_epoch = 40
        self.batch_size = 64
        self.test_batch_size = 64
        self.lr = 8e-5
        self.weight_decay = 1e-4
        self.grad_clip = 1.0
        self.patience = 15
        self.val_interval = 1
        self.topk_list = [1, 2, 3, 4, 5, 10, 15, 20]

        # 早停配置
        self.early_stop_metric = "NDCG"
        self.early_stop_k = 5

        # 优化器与损失函数
        self.optimizer = torch.optim.AdamW
        self.optimizer_params = {}
        self.loss_fn = FocalLoss
        self.loss_fn_params = {"alpha": 0.25, "gamma": 2.0}

        # === 模型维度 ===
        self.hidden_dim = 1024
        self.func_dim = 256
        self.context_dim = 256

        # === Query-Aware GAT V8 参数 ===
        self.context_gnn_layers = 2
        self.num_heads = 4

        # === V8 新增：双条件共现构图参数 ===
        self.cooccur_support_threshold = 2
        self.cooccur_score_threshold = 0.05

        # 保留兼容字段，方便复用旧逻辑或日志
        self.cooccur_min_count = self.cooccur_support_threshold

        # === 语义边补充参数 ===
        self.semantic_edge_topk = 5
        self.semantic_edge_threshold = 0.6
        self.isolated_degree_threshold = 2
        self.semantic_edge_weight_scale = 0.8
        self.use_edge_type_encoding = True
        self.sparsity_aware_gate = True

        # === Dropout 参数 ===
        self.encoder_dropout = 0.1
        self.proj_dropout = 0.15
        self.gnn_dropout = 0.2
        self.gate_dropout = 0.1
        self.classifier_dropout = 0.2

        # === 特征扰动参数 ===
        self.noise_scale = 0.05

        # === 损失权重 ===
        self.lambda_context = 1.0
        self.lambda_orth = 0.3
        self.lambda_diversity = 0.1
        self.lambda_gate_smooth = 0.05
        self.lambda_gate_div = 0.0
        self.lambda_semantic_reg = 0.05

        # === 特征多样性参数 ===
        self.diversity_margin = 0.3

        # === Mixup 参数 ===
        self.mixup_alpha = 0.0

        # === 兼容性参数 ===
        self.edge_threshold = 0.2
        self.gcn_layers = 2

        self._setup_directories()
        self._save_config()
        self._save_code_copy()

    def _setup_directories(self):
        dirs = [self.model_save_dir, self.log_dir, self.cache_dir, self.graph_cache_dir]
        for path in dirs:
            Path(path).mkdir(parents=True, exist_ok=True)

    def _save_config(self):
        config_dict = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_") and isinstance(v, (str, int, float, list, dict, bool))
        }
        with open(self.config_save_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=4, ensure_ascii=False)

    def _save_code_copy(self):
        try:
            current_file = Path(__file__)
            code_copy_path = Path(self.exp_dir) / f"{current_file.stem}_backup.py"
            shutil.copy2(current_file, code_copy_path)
        except NameError:
            pass

    def __str__(self):
        return f"""
{'='*60}
Experiment: {self.exp_name}
{'='*60}

[Model Dimensions]
- hidden_dim: {self.hidden_dim}
- func_dim: {self.func_dim}
- context_dim: {self.context_dim}

[Architecture V8 - Normalized Co-occurrence Graph]
- Branches: Func + Context (2 branches)
- Graph: Normalized Co-occurrence + Semantic edges
- Edge Types: Cooccur (0) / Semantic (1)

[Co-occurrence Construction]
- support_threshold: {self.cooccur_support_threshold}
- score_threshold: {self.cooccur_score_threshold}
- weight_formula: N_ij / sqrt(N_i * N_j)

[Semantic Edge Parameters]
- semantic_edge_topk: {self.semantic_edge_topk}
- semantic_edge_threshold: {self.semantic_edge_threshold}
- isolated_degree_threshold: {self.isolated_degree_threshold}
- semantic_edge_weight_scale: {self.semantic_edge_weight_scale}
- use_edge_type_encoding: {self.use_edge_type_encoding}
- sparsity_aware_gate: {self.sparsity_aware_gate}

[Query-Aware GAT V8]
- num_layers: {self.context_gnn_layers}
- num_heads: {self.num_heads}
- gnn_dropout: {self.gnn_dropout}

[Loss Weights]
- lambda_context: {self.lambda_context}
- lambda_orth: {self.lambda_orth}
- lambda_diversity: {self.lambda_diversity}
- lambda_semantic_reg: {self.lambda_semantic_reg}

[Training]
- batch_size: {self.batch_size}
- lr: {self.lr}
- patience: {self.patience}
{'='*60}
"""
