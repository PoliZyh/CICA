import torch.nn as nn
import torch.nn.functional as F
import torch

class FocalLoss(nn.Module):
    def __init__(
            self,
            alpha: float = 0.25, # 正负样本权重参数，值越小，负样本权重越大
            gamma: float = 2.0, # 难易样本调节参数，值越大，易分样本权重越小
            reduction: str = 'mean'
    ):
        """
        Focal Loss 实现

        Args:
            alpha: 正样本权重系数
            gamma: 聚焦参数，用于降低易分类样本的权重
            reduction: 损失计算方式，可选 'none', 'mean', 'sum'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCELoss(reduction='none')


    def forward(
            self,
            inputs: torch.Tensor,
            targets: torch.Tensor
    ) -> torch.Tensor:
        bce_loss = self.bce(inputs, targets)

        # 计算pt
        pt = torch.where(targets == 1, inputs, 1 - inputs)

        # 计算类别权重
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'none':
            return focal_loss
        elif self.reduction == 'mean':
            return focal_loss.mean()
        else: # sum
            return focal_loss.sum()






class OrthogonalLoss(nn.Module):
    """
    正交解耦损失
    强制功能向量和上下文向量在语义空间上垂直（不相关）
    """
    def __init__(self):
        super().__init__()


    def forward(
            self,
            z_s,
            z_c
    ):
        '''
        :param z_s: 功能/需求向量 [batch, dim]
        :param z_c: 上下文向量 [batch, dim]
        :return:
        '''

        # 归一化
        z_s_norm = F.normalize(z_s, p=2, dim=1)
        z_c_norm = F.normalize(z_c, p=2, dim=1)

        # 计算余弦相似度，并最小化它
        cosine_sim = torch.sum(z_s_norm * z_c_norm, dim=1)
        loss = torch.mean(cosine_sim ** 2)
        return loss










