import numpy as np
import torch


class EarlyStopping:
    """
    当验证集指标不再提升时，停止训练并保存最佳模型。
    """
    def __init__(self, patience=10, verbose=True, delta=0, path='checkpoint.pt', trace_func=print, mode='max'):
        """
        Args:
            patience (int): 容忍多少个 epoch 指标不提升。
            verbose (bool): 是否打印日志。
            delta (float): 指标提升的最小阈值。
            path (str): 模型保存路径。
            mode (str): 'max' 表示指标越大越好 (如 NDCG)，'min' 表示越小越好 (如 Loss)。
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        self.mode = mode

    def __call__(self, score, model):
        if self.mode == 'min':
            score = -score  # 转换为越大越好处理

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(score, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'[INFO] EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(score, model)
            self.counter = 0

    def save_checkpoint(self, score, model):
        """保存模型"""
        if self.verbose:
            self.trace_func(f'[INFO] Validation score improved ({self.best_score:.6f} --> {score:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)