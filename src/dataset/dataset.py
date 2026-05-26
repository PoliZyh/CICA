from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from sklearn.preprocessing import MultiLabelBinarizer
import pickle
import json
import torch

from src.config import Config


class ApiDataset(Dataset):
    def __init__(self, config: Config):
        super().__init__()

        # 从预处理文件中加载数据
        with open(config.embedding_api_path, "rb") as f:
            self.data = pickle.load(f)

        # 初始化类别编码器
        with open(config.category_data_path, "r") as f:
            category_list = json.load(f)
        self.category_mlb = MultiLabelBinarizer(classes=category_list)
        self.category_mlb.fit(self.data["categories"])

        self.num_api = len(self.data["names"])
        self.num_category = len(category_list)
        self.embedding_dim = self.data["embeddings"].shape[1]

    def __len__(self):
        return self.num_api

    def __getitem__(self, index):
        category = torch.tensor(self.category_mlb.transform([self.data["categories"][index]]),
                                dtype=torch.float).squeeze()
        embedding = torch.tensor(self.data["embeddings"][index], dtype=torch.float)

        return {
            "index": index,
            "name": self.data["names"][index],
            "description": self.data["descriptions"][index],
            "category": category,
            "embedding": embedding,
        }


class MashupDataset(Dataset):
    def __init__(self, config: Config, api_dataset: ApiDataset):
        super().__init__()

        # 从预处理结果中加载数据
        with open(config.embedding_mashup_path, "rb") as f:
            self.data = pickle.load(f)

        # 初始化 API 编码器
        api_list = api_dataset.data["names"]
        self.used_api_mlb = MultiLabelBinarizer(classes=api_list)
        self.used_api_mlb.fit(self.data["used_apis"])

        # 初始化类别编码器
        with open(config.category_data_path, "r") as f:
            category_list = json.load(f)
        self.category_mlb = MultiLabelBinarizer(classes=category_list)
        self.category_mlb.fit(self.data["categories"])

        self.num_api = len(api_list)
        self.num_category = len(category_list)
        self.embedding_dim = self.data["embeddings"].shape[1]

    def __len__(self):
        return len(self.data["names"])

    def __getitem__(self, index):
        used_api = torch.tensor(self.used_api_mlb.transform([self.data["used_apis"][index]]),
                                dtype=torch.float).squeeze()
        category = torch.tensor(self.category_mlb.transform([self.data["categories"][index]]),
                                dtype=torch.float).squeeze()
        embedding = torch.tensor(self.data["embeddings"][index], dtype=torch.float)

        return {
            "index": index,
            "name": self.data["names"][index],
            "description": self.data["descriptions"][index],
            "used_api": used_api,
            "category": category,
            "embedding": embedding,
        }













