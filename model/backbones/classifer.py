import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.init as init

# 假设 return_feat 是 [N, D] 的张量
# N: 样本数量, D: 特征维度
# labels 是 [N]，取值为 0 (retain) 或 1 (forget)

class ForgetRetainClassifier(nn.Module):
    def __init__(self, feat_dim, hidden_dim=128):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            # nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)  # 输出两类：forget vs retain
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Xavier初始化是分类头最常用的
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0.)

    def forward(self, feat):
        logits = self.classifier(feat)
        return logits