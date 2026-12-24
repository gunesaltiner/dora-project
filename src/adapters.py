"""LoRA and DoRA layers written from scratch (CLAUDE.md, Section 2.1).

Both classes wrap an existing (pretrained) nn.Linear layer:

    LoRA:  W' = W0 + s * B @ A
    DoRA:  W' = m * (W0 + s * B @ A) / ||W0 + s * B @ A||_c

with W0 frozen, A (rank, in_features), B (out_features, rank), s = alpha / rank,
and m (out_features,) the trainable magnitude of DoRA.

Shapes follow PyTorch's nn.Linear layout: weight is (out_features, in_features),
so "one output feature" is one ROW of the weight matrix -> norm over dim=1.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """nn.Linear + low-rank update: y = x @ W0.T + bias + s * dropout(x) @ A.T @ B.T"""

    def __init__(self, base_layer, rank, alpha, dropout=0.0):
        super().__init__()
        self.base_layer = base_layer                       # pretrained nn.Linear, kept frozen
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank                        # s = alpha / r

        # Create A and B on the same device / dtype as the pretrained weight
        weight = base_layer.weight
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=weight.device, dtype=weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=weight.device, dtype=weight.dtype))
        # A: same init as nn.Linear (and PEFT); B = 0, so at init the update B @ A is zero
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.dropout = nn.Dropout(dropout)                 # applied to the input of the low-rank path only

    def lora_delta(self):
        """The weight update s * B @ A, shape (out_features, in_features)."""
        return self.scaling * (self.lora_B @ self.lora_A)  # (out, r) @ (r, in) -> (out, in)

    def merged_weight(self):
        """W' = W0 + s * B @ A, shape (out_features, in_features). Bias is not part of it."""
        return self.base_layer.weight + self.lora_delta()

    def forward(self, x):
        # x: (..., in_features), e.g. (batch, seq_len, in_features)
        base_out = self.base_layer(x)                                  # (..., out), includes the bias
        x_drop = self.dropout(x)                                       # (..., in)
        lora_out = (x_drop @ self.lora_A.T) @ self.lora_B.T            # (..., in) -> (..., r) -> (..., out)
        return base_out + self.scaling * lora_out                      # (..., out)


class DoRALinear(LoRALinear):
    """DoRA: LoRA on the direction + a trainable magnitude per output feature (paper Eq. 5).

    detach_norm=True treats ||W0 + s * B @ A||_c as a constant in backprop (paper Sec. 4.3, also PEFT's default).
    """

    def __init__(self, base_layer, rank, alpha, dropout=0.0, detach_norm=True):
        super().__init__(base_layer, rank, alpha, dropout)
        self.detach_norm = detach_norm
        # m = ||W0||_c: norm of each row of the FROZEN pretrained weight -> (out_features,)
        weight_norm = torch.linalg.norm(base_layer.weight.detach(), dim=1)
        self.magnitude = nn.Parameter(weight_norm.clone())

    def weight_norm(self):
        """||W0 + s * B @ A||_c, the norm of each row (output feature), shape (out_features,)."""
        weight = self.base_layer.weight + self.lora_delta()           # (out, in)
        norm = torch.linalg.norm(weight, dim=1)                       # (out,)
        if self.detach_norm:
            norm = norm.detach()                                      # no gradient through the norm
        return norm

    def merged_weight(self):
        """W' = m * (W0 + s * B @ A) / ||W0 + s * B @ A||_c, shape (out_features, in_features)."""
        scale = self.magnitude / self.weight_norm()                   # (out,)
        return scale.view(-1, 1) * (self.base_layer.weight + self.lora_delta())  # each row scaled

    def forward(self, x):
        # x: (..., in_features)
        weight = self.base_layer.weight                               # W0: (out, in)
        bias = self.base_layer.bias                                   # (out,) or None

        x_drop = self.dropout(x)                                      # (..., in)
        base_out = F.linear(x, weight)                                # x @ W0.T, without bias: (..., out)
        lora_out = self.scaling * (x_drop @ self.lora_A.T) @ self.lora_B.T  # (..., out)
        scale = self.magnitude / self.weight_norm()                   # m / ||W0 + sBA||_c: (out,)

        # Without dropout: output = scale * (base_out + lora_out) + bias  (CLAUDE.md, Sec. 2.1).
        # With dropout, PEFT applies the extra DoRA part to the dropped-out input, we do the same:
        #   output = base_out + (scale - 1) * (x_drop @ W0.T) + scale * lora_out + bias
        # If x_drop == x, both lines are identical.
        if self.training and self.dropout.p > 0:
            base_out_drop = F.linear(x_drop, weight)                  # (..., out)
        else:
            base_out_drop = base_out
        out = base_out + (scale - 1) * base_out_drop + scale * lora_out  # scale broadcasts over (..., out)

        if bias is not None:
            out = out + bias                                          # bias is NOT scaled by the magnitude
        return out
