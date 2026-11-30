import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import math
import copy
from torch.nn.parameter import Parameter, UninitializedParameter
from loralib.layers import LoRALayer
# -------------------------
# Dual LoRA on Linear layer
# -------------------------
def _init_weights_kaiming(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


import math
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List

class MergedDualLoRALinear(nn.Module):
    """
    Dual-LoRA Merged Linear (retain & forget)
    LoRA: A_r/B_r for retain, A_f/B_f for forget
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        enable_lora: List[bool] = [False],
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        bias: bool = True
    ):
        super().__init__()

        # ---- Base linear parameters ----
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

        # ---- LoRA configs ----
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0
        self.lora_dropout = nn.Dropout(p=lora_dropout)
        self.fan_in_fan_out = fan_in_fan_out
        self.merge_weights = merge_weights
        self.merged = False
        self.enable_lora = enable_lora

        if r > 0 and any(enable_lora):
            # retain branch
            self.lora_A_r = nn.Parameter(torch.zeros((r * sum(enable_lora), in_features)))
            self.lora_B_r = nn.Parameter(torch.zeros((out_features // len(enable_lora) * sum(enable_lora), r)))

            # forget branch
            self.lora_A_f = nn.Parameter(torch.zeros((r * sum(enable_lora), in_features)))
            self.lora_B_f = nn.Parameter(torch.zeros((out_features // len(enable_lora) * sum(enable_lora), r)))

            # freeze base weight
            self.weight.requires_grad = False

            # mask
            def build_mask(enable_lora):
                mask = self.weight.new_zeros((out_features,), dtype=torch.bool).view(len(enable_lora), -1)
                mask[torch.tensor(enable_lora, dtype=torch.bool), :] = True
                return mask.view(-1)

            self.lora_ind = build_mask(enable_lora)

        self.reset_parameters()

        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    # ------------------------------------------------------------
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

        if hasattr(self, "lora_A_r"):
            nn.init.kaiming_uniform_(self.lora_A_r, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_r)
            nn.init.kaiming_uniform_(self.lora_A_f, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_f)

    def zero_pad(self, x, mask):
        result = x.new_zeros((len(mask), *x.shape[1:]))
        result[mask] = x
        return result

    def merge_AB(self, A, B, enable_lora, mask):
        delta_w = F.conv1d(A.unsqueeze(0), B.unsqueeze(-1), groups=sum(enable_lora)).squeeze(0)
        return self.zero_pad(delta_w, mask)

    # ------------------------------------------------------------
    def forward(self, x, tgt_ind):
        def T(w): return w.transpose(0, 1) if self.fan_in_fan_out else w

        result = F.linear(x, T(self.weight), bias=self.bias)

        if self.r > 0:
            x_dropped = self.lora_dropout(x)
            lora_r_out = x_dropped @ T(self.merge_AB(self.lora_A_r, self.lora_B_r, self.enable_lora, self.lora_ind).T) * self.scaling
            lora_f_out = x_dropped @ T(self.merge_AB(self.lora_A_f, self.lora_B_f, self.enable_lora, self.lora_ind).T) * self.scaling

            if tgt_ind is None:
                result += lora_r_out + lora_f_out
            else:
                tgt_ind = tgt_ind.view(-1, 1, 1)
                result += (1 - tgt_ind) * lora_r_out + tgt_ind * lora_f_out

        return result

class DualLoRALinear_resnet(nn.Linear, LoRALayer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False,
        merge_weights: bool = False,   # ⚠️ 双 LoRA 强烈建议 False
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(
            self,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            merge_weights=merge_weights
        )
        self.r = r
        self.fan_in_fan_out = fan_in_fan_out

        if r > 0:
            # -------- r branch --------
            self.lora_A_r = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B_r = nn.Parameter(self.weight.new_zeros((out_features, r)))

            # -------- f branch --------
            self.lora_A_f = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B_f = nn.Parameter(self.weight.new_zeros((out_features, r)))

            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False

        self.reset_parameters()

        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)

        # ✅ 关键防护
        if hasattr(self, "r") and self.r > 0:
            nn.init.kaiming_uniform_(self.lora_A_r, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_r)

            nn.init.kaiming_uniform_(self.lora_A_f, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_f)

    def forward(self, x: torch.Tensor, tgt_ind: torch.Tensor):
        """
        x:        [B, in_features]
        tgt_ind:  [B], values in {0, 1}
        """
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w

        # base linear
        result = F.linear(x, T(self.weight), bias=self.bias)

        if self.r <= 0:
            return result

        # ---- LoRA outputs ----
        lora_r_out = (
            self.lora_dropout(x)
            @ self.lora_A_r.transpose(0, 1)
            @ self.lora_B_r.transpose(0, 1)
        ) * self.scaling

        lora_f_out = (
            self.lora_dropout(x)
            @ self.lora_A_f.transpose(0, 1)
            @ self.lora_B_f.transpose(0, 1)
        ) * self.scaling

        # ---- batch routing ----
        tgt_ind = tgt_ind.view(-1, 1).to(x.dtype)   # ✅ 关键修复

        result = result + (1 - tgt_ind) * lora_r_out + tgt_ind * lora_f_out
        return result


class DualLoRALinear(nn.Module):
    """
    Dual LoRA Linear (retain & forget LoRA)
    ✅ 去掉内部 nn.Linear，直接使用 self.weight / self.bias。
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: float = 1.0,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        bias: bool = True
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # === 主线性参数 ===
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        # === LoRA 配置 ===
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling_retain = lora_alpha / r if r > 0 else 1.0
        self.scaling_forget = lora_alpha / r if r > 0 else 1.0
        self.fan_in_fan_out = fan_in_fan_out
        self.merge_weights = merge_weights
        self.merged = False
        self.lora_dropout = nn.Dropout(p=lora_dropout)

        # === LoRA 参数 ===
        if r > 0:
            self.lora_A_r = nn.Parameter(torch.zeros(r, in_features))
            self.lora_B_r = nn.Parameter(torch.zeros(out_features, r))
            self.lora_A_f = nn.Parameter(torch.zeros(r, in_features))
            self.lora_B_f = nn.Parameter(torch.zeros(out_features, r))

            # 冻结主权重
            self.weight.requires_grad = False

        # === 初始化 ===
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        if hasattr(self, 'lora_A_r'):
            nn.init.kaiming_uniform_(self.lora_A_r, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_r)
            nn.init.kaiming_uniform_(self.lora_A_f, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_f)

    # === merge & unmerge ===
    def merge_lora(self):
        if self.merged or self.r <= 0:
            return
        delta_r = self.lora_B_r @ self.lora_A_r
        delta_f = self.lora_B_f @ self.lora_A_f
        self.weight.data += (delta_r * self.scaling_retain + delta_f * self.scaling_forget)
        self.merged = True

    def unmerge_lora(self):
        if not self.merged or self.r <= 0:
            return
        delta_r = self.lora_B_r @ self.lora_A_r
        delta_f = self.lora_B_f @ self.lora_A_f
        self.weight.data -= (delta_r * self.scaling_retain + delta_f * self.scaling_forget)
        self.merged = False

    # === 前向传播 ===
    def forward(self, x, tgt_ind=None):
        # 标准线性层输出
        result = nn.functional.linear(x, self.weight, self.bias)

        if tgt_ind is not None:
            tgt_ind = tgt_ind.view(-1, 1, 1)

        if self.r > 0:
            x_dropped = self.lora_dropout(x)
            lora_r_out = (x_dropped @ self.lora_A_r.T @ self.lora_B_r.T) * self.scaling_retain
            lora_f_out = (x_dropped @ self.lora_A_f.T @ self.lora_B_f.T) * self.scaling_forget
            if tgt_ind is None:
                result += lora_r_out + lora_f_out
            else:
                result += (1 - tgt_ind) * lora_r_out + tgt_ind * lora_f_out

        return result

class DualConvLoRA(nn.Module, LoRALayer):
    def __init__(self, conv_module, in_channels, out_channels, kernel_size, r=0, lora_alpha=1, lora_dropout=0., merge_weights=True, **kwargs):
        super(DualConvLoRA, self).__init__()
        self.conv = conv_module(in_channels, out_channels, kernel_size, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=merge_weights)
        assert isinstance(kernel_size, int)
        # Actual trainable parameters
        if r > 0:
            self.lora_A_f = nn.Parameter(
                self.conv.weight.new_zeros((r * kernel_size, in_channels * kernel_size))
            )
            self.lora_B_f = nn.Parameter(
              self.conv.weight.new_zeros((out_channels//self.conv.groups*kernel_size, r*kernel_size))
            )
            self.lora_A_r = nn.Parameter(
                self.conv.weight.new_zeros((r * kernel_size, in_channels * kernel_size))
            )
            self.lora_B_r = nn.Parameter(
                self.conv.weight.new_zeros((out_channels // self.conv.groups * kernel_size, r * kernel_size))
            )
            self.scaling = self.lora_alpha / self.r
            # Freezing the pre-trained weight matrix
            self.conv.weight.requires_grad = False
        self.reset_parameters()
        self.merged = False

    def reset_parameters(self):
        self.conv.reset_parameters()
        if hasattr(self, 'lora_A_r'):
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.kaiming_uniform_(self.lora_A_r, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_r)
            nn.init.kaiming_uniform_(self.lora_A_f, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_f)

    # def train(self, mode=True):
    #     super(DualConvLoRA, self).train(mode)
    #     if mode:
    #         if self.merge_weights and self.merged:
    #             if self.r > 0:
    #                 # Make sure that the weights are not merged
    #                 self.conv.weight.data -= (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling
    #             self.merged = False
    #     else:
    #         if self.merge_weights and not self.merged:
    #             if self.r > 0:
    #                 # Merge the weights and mark it
    #                 self.conv.weight.data += (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling
    #             self.merged = True

    def _delta_weight(self, A, B):
        return (B @ A).view(self.conv.weight.shape) * self.scaling

    def forward(self, x, tgt_ind=None):
        if self.r > 0 and not self.merged:
            # tgt_ind = tgt_ind.view(-1, 1, 1)
            # return self.conv._conv_forward(
            #     x,
            #     self.conv.weight + (tgt_ind * (self.lora_B_f @ self.lora_A_f) + (1 - tgt_ind) * (self.lora_B_r @ self.lora_A_r)).view(self.conv.weight.shape) * self.scaling,
            #     self.conv.bias
            # )
            # ---- compute both branches ----
            delta_w_r = self._delta_weight(self.lora_A_r, self.lora_B_r)
            delta_w_f = self._delta_weight(self.lora_A_f, self.lora_B_f)

            out_r = self.conv._conv_forward(
                x,
                self.conv.weight + delta_w_r,
                self.conv.bias
            )

            out_f = self.conv._conv_forward(
                x,
                self.conv.weight + delta_w_f,
                self.conv.bias
            )

            # ---- select per sample ----
            # tgt_ind: [B] -> [B, 1, 1, 1]
            mask = tgt_ind.view(-1, 1, 1, 1).to(out_r.dtype)

            # 0 -> r, 1 -> f
            out = out_r * (1 - mask) + out_f * mask
            return out
        # return self.conv(x)

class Conv2d_ResNet(DualConvLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv2d_ResNet, self).__init__(nn.Conv2d, *args, **kwargs)

class Conv1d(DualConvLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv1d, self).__init__(nn.Conv1d, *args, **kwargs)

# Can Extend to other ones like this

class Conv3d(DualConvLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv3d, self).__init__(nn.Conv3d, *args, **kwargs)

# def collect_lora_modules(model: nn.Module) -> List[DualLoRALinear]:
#     mods = []
#     for m in model.modules():
#         if isinstance(m, DualLoRALinear):
#             mods.append(m)
#     return mods

# -------------------------
# Helpers for training control
# -------------------------
# def set_lora_mode(model: nn.Module, mode: str):
#     """
#     mode: "retain" / "forget" / "both"
#     This sets requires_grad appropriately so optimizers see only desired params
#     """
#     assert mode in ("retain", "forget", "both")
#     for m in collect_lora_modules(model):
#         # set all requires_grad False first
#         for p in m.lora_param_list():
#             p.requires_grad = False
#         # enable according to mode
#         if mode == "retain":
#             for p in m.retain_params():
#                 p.requires_grad = True
#         elif mode == "forget":
#             for p in m.forget_params():
#                 p.requires_grad = True
#         elif mode == "both":
#             for p in m.lora_param_list():
#                 p.requires_grad = True

# def lora_param_groups(model: nn.Module):
#     """
#     Return two lists: retain_params, forget_params (flattened)
#     Useful to create two optimizers or one combined optimizer and choose which to step.
#     """
#     rps, fps = [], []
#     for m in collect_lora_modules(model):
#         rps += m.retain_params()
#         fps += m.forget_params()
#     return rps, fps