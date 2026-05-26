import os.path
import pickle
from typing import List
from pathlib import Path
import torch
from torch import Tensor
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM
import pandas as pd
import numpy as np
from tqdm import tqdm
from src.config import Config

class EmbeddingGenerator:
    def __init__(self, config: Config):
        self.device = config.device
        self.model_path = config.embedding_model_path

        # 初始化Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            padding_side="left"
        )
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.pad_token_id

        # 配置4bit量化参数
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )

        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            quantization_config=quantization_config,
            device_map={"": self.device}
        )

    def generate_embedding(self, texts: List[str]) -> Tensor:
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded, output_hidden_states=True)
            # 使用最后一层的隐藏状态平均值作为embedding
            hidden_states = outputs.hidden_states[-1]
            attention_mask = encoded["attention_mask"]
            embeddings = (hidden_states * attention_mask.unsqueeze(-1)).sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)

            return embeddings.cpu()


def preprocess_embeddings(config: Config) -> None:
    Path(config.embedding_output_dir).mkdir(parents=True, exist_ok=True)

    # 检查是否已存在处理后的数据
    if os.path.exists(config.embedding_api_path) and os.path.exists(config.embedding_mashup_path):
        print("[INFO] Embedding API and MSHUP already exists, skipping.")
        return

    # 读取数据
    api_data = pd.read_csv(config.api_data_path)
    mashup_data = pd.read_csv(config.mashup_data_path)

    # 初始化embedding层
    embedding_generator = EmbeddingGenerator(config)

    def generate_batch_embeddings(
            texts: List[str],
            batch_size: int,
    ) -> np.ndarray:
        '''
        分批生成 embeddings
        '''
        all_embeddings = []
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i : i + batch_size]
            embeddings = embedding_generator.generate_embedding(batch_texts)
            all_embeddings.append(embeddings)
        return np.vstack(all_embeddings)

    print("[INFO] Generating APIs embeddings...")
    api_texts = api_data["api_description"].fillna("").astype(str).tolist()
    api_embeddings = generate_batch_embeddings(api_texts, 5)
    # api_embeddings = []

    print("[INFO] Generating Mashups embeddings...")
    mashup_texts = mashup_data["mashup_description"].fillna("").astype(str).tolist()
    mashup_embeddings = generate_batch_embeddings(mashup_texts, 2)
    # mashup_embeddings = []

    print("[INFO] Saving embeddings...")
    api_processed = {
        "names": api_data["api_name"].tolist(),
        "descriptions": api_data["api_description"].tolist(),
        "embeddings": api_embeddings,
        "categories": [eval(x) if isinstance(x, str) else [] for x in api_data["api_category"]]
    }

    with open(config.embedding_api_path, "wb") as f:
        pickle.dump(api_processed, f)

    mashup_processed = {
        "names": mashup_data["mashup_name"].tolist(),
        "descriptions": mashup_data["mashup_description"].tolist(),
        "used_apis": [eval(x) if isinstance(x, str) else [] for x in mashup_data["mashup_used_api"]],
        "categories": [eval(x) if isinstance(x, str) else [] for x in mashup_data["mashup_category"]],
        "used_api_categories": [eval(x) if isinstance(x, str) else [] for x in mashup_data["used_api_category"]],
        "embeddings": mashup_embeddings,
    }

    with open(config.embedding_mashup_path, "wb") as f:
        pickle.dump(mashup_processed, f)

    print(f"[INFO] Fishing embeddings, saved to {config.embedding_output_dir}")





















