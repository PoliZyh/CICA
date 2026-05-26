from src.config import Config
import random

def get_indices(dataset, split_ratio=[0.8, 0.1, 0.1], seed=2025):
    """
    将数据集划分为 Train / Val / Test 索引。
    """
    length = len(dataset)
    indices = list(range(length))

    # 随机打乱
    random.seed(seed)
    random.shuffle(indices)

    train_split = int(length * split_ratio[0])
    val_split = int(length * (split_ratio[0] + split_ratio[1]))

    train_indices = indices[:train_split]
    val_indices = indices[train_split:val_split]
    test_indices = indices[val_split:]

    return train_indices, val_indices, test_indices