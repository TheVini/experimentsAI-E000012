import math
import torch
import torch.nn as nn


class WavKANLayer(nn.Module):
    """y_j = sum_i w_ij * psi((z_i - t_ij) / s_ij), psi = Mexican hat; w, s, t learnable per edge (as in E000003/E000011)."""

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.norm = nn.BatchNorm1d(d_in, affine=False)
        self.w = nn.Parameter(torch.randn(d_out, d_in) * (init_mult / math.sqrt(d_in)))
        self.t = nn.Parameter(torch.empty(d_out, d_in).uniform_(-1.5, 1.5))
        self.log_s = nn.Parameter(torch.zeros(d_out, d_in))

    def forward(self, x):
        z = (self.norm(x).unsqueeze(1) - self.t) / self.log_s.exp()
        psi = (1 - z * z) * torch.exp(-0.5 * z * z)
        return (psi * self.w).sum(-1)


class DenseSiLU(nn.Module):
    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        nn.init.normal_(self.lin.weight, std=init_mult / math.sqrt(d_in)); nn.init.zeros_(self.lin.bias)

    def forward(self, x):
        return nn.functional.silu(self.lin(x))


def mlp_params(d_in, h):
    return (d_in * h + h) + (h * h + h) + (h + 1)


def wav_params(d_in, h):
    return 3 * d_in * h + d_in + 3 * h * h + h + (h + 1)      # + 2 BN(no affine) have no parameters; BN weights counted as 0


def wav_width(d_in, target):
    """Hidden width of the Wav-KAN whose parameter count is closest to `target`."""
    return min(range(2, 400), key=lambda h: abs(wav_params(d_in, h) - target))


SIZES = {"s": 64, "l": 128}      # MLP hidden width per size


class FitNet(nn.Module):
    """d_in -> hidden -> hidden -> 1, no BN in the MLP; Wav-KAN width chosen so that the parameter count matches the MLP's."""

    def __init__(self, arm, d_in, init_mult=1.0):
        super().__init__()
        kind, size = arm.split("_")
        hm = SIZES[size]
        if kind == "mlp":
            self.net = nn.Sequential(DenseSiLU(d_in, hm, init_mult), DenseSiLU(hm, hm, init_mult), nn.Linear(hm, 1))
        else:
            h = wav_width(d_in, mlp_params(d_in, hm))
            self.net = nn.Sequential(WavKANLayer(d_in, h, init_mult), WavKANLayer(h, h, init_mult), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
