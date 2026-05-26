import torch
import numpy as np
import math


class Metric:
    """
    计算 Top-K 推荐指标：NDCG, Recall, Precision, MAP。
    [Update] compute() 返回 list 结构，且增加了 MAP 指标。
    """

    def __init__(self, topk_list):
        self.topk_list = topk_list
        self.reset()

    def reset(self):
        # 增加 'MAP'
        self.results = {
            'NDCG': {k: 0.0 for k in self.topk_list},
            'Recall': {k: 0.0 for k in self.topk_list},
            'Precision': {k: 0.0 for k in self.topk_list},
            'HR': {k: 0.0 for k in self.topk_list},
            'MAP': {k: 0.0 for k in self.topk_list}
        }
        self.count = 0

    def update(self, targets, predictions):
        targets = targets.cpu()
        predictions = predictions.cpu()
        batch_size = targets.size(0)
        self.count += batch_size

        max_k = max(self.topk_list)
        _, indices = torch.topk(predictions, max_k, dim=1)

        pred_indices = indices.numpy()
        target_matrix = targets.numpy()

        for k in self.topk_list:
            pred_k = pred_indices[:, :k]

            # 初始化本轮 batch 的累计值
            metrics_sum = {
                'NDCG': 0.0, 'Recall': 0.0, 'Precision': 0.0, 'HR': 0.0, 'MAP': 0.0
            }

            for i in range(batch_size):
                true_positives = set(np.where(target_matrix[i] == 1)[0])
                if len(true_positives) == 0:
                    continue

                hits = 0
                dcg = 0.0
                idcg = 0.0
                ap_sum = 0.0  # 用于计算 MAP

                # 遍历前 K 个预测结果
                for rank, item_id in enumerate(pred_k[i]):
                    if item_id in true_positives:
                        hits += 1
                        dcg += 1.0 / math.log2(rank + 2)

                        # MAP 计算：累加 (当前命中数 / 当前排名)
                        ap_sum += hits / (rank + 1)

                # --- IDCG 计算 ---
                min_len = min(len(true_positives), k)
                for rank in range(min_len):
                    idcg += 1.0 / math.log2(rank + 2)

                # --- 指标汇总 ---
                metrics_sum['NDCG'] += dcg / idcg if idcg > 0 else 0.0
                metrics_sum['Recall'] += hits / len(true_positives)
                metrics_sum['Precision'] += hits / k
                metrics_sum['HR'] += 1 if hits > 0 else 0
                metrics_sum['MAP'] += ap_sum / min_len if min_len > 0 else 0.0

            # 累加到总结果中
            for key in self.results.keys():
                self.results[key][k] += metrics_sum[key]

    def compute(self):
        """
        返回格式例如：{'NDCG': [0.1, 0.2], 'MAP': [0.05, 0.1], ...}
        """
        final_metrics = {}
        for metric_name, values in self.results.items():
            metric_list = []
            for k in self.topk_list:
                metric_list.append(values[k] / self.count)
            final_metrics[metric_name] = metric_list
        return final_metrics