import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import math
import copy
from torch.nn.parameter import Parameter, UninitializedParameter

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

class MergedDualDoRALinear(nn.Module):
    """
    Merged Dual DoRA Linear (retain & forget)
    DoRA: directional adapters + magnitude scaling g
    enable_lora: per-output-channel mask
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 4,
        dora_alpha: float = 1.0,
        dora_dropout: float = 0.0,
        enable_lora: List[bool] = [False],
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        bias: bool = True
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = dora_alpha
        self.scaling = dora_alpha / r
        self.enable_lora = enable_lora
        self.merged = False
        self.dora_dropout = nn.Dropout(p=dora_dropout)
        self.fan_in_fan_out = fan_in_fan_out
        self.merge_weights = merge_weights

        # ---- base frozen weight ----
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.weight.requires_grad = False
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # ---- DoRA directional adapters ----
        num_enabled = sum(enable_lora)
        if num_enabled > 0:
            self.lora_A_r = nn.Parameter(torch.zeros((r * num_enabled), in_features))
            self.lora_B_r = nn.Parameter(torch.zeros((out_features // len(enable_lora) * num_enabled), r))
            self.lora_A_f = nn.Parameter(torch.zeros((r * num_enabled), in_features))
            self.lora_B_f = nn.Parameter(torch.zeros((out_features // len(enable_lora) * num_enabled), r))
            self.g = nn.Parameter(torch.ones(out_features))  # magnitude

            # ---- build mask for selective output channels ----
            mask = torch.zeros(out_features, dtype=torch.bool)
            start = 0
            for i, flag in enumerate(enable_lora):
                if flag:
                    mask[i * (out_features // len(enable_lora)):(i + 1) * (out_features // len(enable_lora))] = True
            self.register_buffer("lora_mask", mask)

            # mask
            def build_mask(enable_lora):
                mask = self.weight.new_zeros((out_features,), dtype=torch.bool).view(len(enable_lora), -1)
                mask[torch.tensor(enable_lora, dtype=torch.bool), :] = True
                return mask.view(-1)

            self.lora_ind = build_mask(enable_lora)

        self.reset_parameters()

        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if hasattr(self, "g"):
            nn.init.ones_(self.g)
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

    def forward(self, x, tgt_ind=None):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w

        # ---------- base weight ----------
        W0 = T(self.weight)
        result = F.linear(x, T(self.weight), bias=self.bias)
        if self.r == 0 or sum(self.enable_lora) == 0:
            return F.linear(x, W0, bias=self.bias)

        # ---------- ΔW (retain / forget) ----------
        x_dropped = self.dora_dropout(x)
        delta_r = x_dropped @ T(self.merge_AB(self.lora_A_r, self.lora_B_r, self.enable_lora, self.lora_ind).T) * self.scaling
        delta_f = x_dropped @ T(self.merge_AB(self.lora_A_f, self.lora_B_f, self.enable_lora, self.lora_ind).T) * self.scaling

        if tgt_ind is None:
            delta = delta_r + delta_f
        else:
            # batch-level gate
            gate = tgt_ind.view(-1, 1, 1)
            delta = (1 - gate) * delta_r + gate * delta_f

        # ---------- DoRA direction normalization ----------
        norm = torch.norm(delta, dim=1, keepdim=True) + 1e-6  # normalize per sample
        delta_hat = delta / norm

        # ---------- apply magnitude g ----------
        delta_dora = self.g.view(1, -1) * delta_hat

        # ---------- final output ----------
        result = result + delta_dora
        return result

class DualDoRALinear(nn.Module):
    """
    Dual DoRA Linear (retain & forget)
    Base weight W frozen, g learnable magnitude, A/B retain & forget directional adapters.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 4,
        dora_alpha: float = 1.0,
        dora_dropout: float = 0.0,
        bias: bool = True
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = dora_alpha
        self.scaling = dora_alpha / r if r > 0 else 1.0
        self.dora_dropout = nn.Dropout(p=dora_dropout)
        # ---- frozen base weight ----
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.weight.requires_grad = False

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # ---- magnitude parameter ----
        self.g = nn.Parameter(torch.ones(out_features))

        # ---- directional adapters ----
        self.lora_A_r = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B_r = nn.Parameter(torch.zeros(out_features, r))
        self.lora_A_f = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B_f = nn.Parameter(torch.zeros(out_features, r))

        self.dropout = nn.Dropout(dora_dropout)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.ones_(self.g)
        nn.init.kaiming_uniform_(self.lora_A_r, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_r)
        nn.init.kaiming_uniform_(self.lora_A_f, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_f)


    def forward(self, x, tgt_ind=None):
        # ---------- base output ----------
        result = F.linear(x, self.weight, bias=self.bias)

        if self.r == 0:
            return result

        # ---------- retain / forget ----------
        x_dropped = self.dora_dropout(x)
        lora_r_out = (x_dropped @ self.lora_A_r.T @ self.lora_B_r.T) * self.scaling
        lora_f_out = (x_dropped @ self.lora_A_f.T @ self.lora_B_f.T) * self.scaling

        if tgt_ind is None:
            delta = lora_r_out + lora_f_out
        else:
            tgt_ind = tgt_ind.view(-1, 1, 1)  # 注意这里
            delta = (1 - tgt_ind) * lora_r_out + tgt_ind * lora_f_out

        # ---------- DoRA normalization ----------
        delta_hat = delta / (torch.norm(delta, dim=1, keepdim=True) + 1e-6)

        # ---------- apply magnitude ----------
        delta_dora = self.g.view(1, -1) * delta_hat

        # ---------- final ----------
        return result + delta_dora


# def collect_lora_modules(model: nn.Module) -> List[DualLoRALinear]:
#     mods = []
#     for m in model.modules():
#         if isinstance(m, DualLoRALinear):
#             mods.append(m)
#     return mods
#
# # -------------------------
# # Helpers for training control
# # -------------------------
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
#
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
#
# def orthogonal_loss_all(model: nn.Module) -> torch.Tensor:
#     total = None
#     for m in collect_lora_modules(model):
#         loss = m.orthogonality_loss()
#         if total is None:
#             total = loss
#         else:
#             total = total + loss
#     if total is None:
#         return torch.tensor(0., device=next(model.parameters()).device)
#     return total