"""
TemporalSSM — 1D Mamba plug-and-play modules distilled from VMamba & MotionMamba.

Papers
------
1. VMamba: "VMamba: Visual State Space Model"
   Venue : NeurIPS 2024 Spotlight  (CCF-A)
   GitHub: https://github.com/MzeroMiko/VMamba

2. MotionMamba: "Motion Mamba: Efficient and Long Sequence Motion Generation with
   Hierarchical and Bidirectional Selective SSM"
   Venue : ECCV 2024  (CCF-B)
   GitHub: https://github.com/steve-zeyu-zhang/MotionMamba

Core ideas
----------
VMamba — introduces the VSS (Visual State-Space) Block with cross-scan over 2-D
feature maps.  When applied to 1-D sequences the cross-scan degenerates to a
standard bidirectional scan.  The key contribution is the "S6" selective-scan
operator paired with a lightweight MLP gating scheme.

MotionMamba — proposes the *Hierarchical Temporal Mamba (HTM)* block that splits
a temporal sequence into groups/windows, applies Mamba within each window (local),
then aggregates across windows (global).  On motion sequences [T, C] it achieves
4× faster generation than prior diffusion models with superior FID.

Modules provided
----------------
  VSSBlock_1D      : VMamba VSS block adapted to (B, L, D) sequences
  TemporalVMamba_1D: stacked VSSBlock_1D, interface (B, C, T) → (B, C, T)

  HTMBlock         : MotionMamba Hierarchical Temporal Mamba block
  HTMamba_1D       : stacked HTMBlocks, interface (B, C, T) → (B, C, T)

Usage
-----
    from models.digit.TemporalSSM_1D import TemporalVMamba_1D, HTMamba_1D

    vmamba = TemporalVMamba_1D(cin=512, cout=512, d_model=512)
    htm    = HTMamba_1D(cin=512, cout=512, d_model=512, window_size=8)
    y = vmamba(x)  # x: (B, 512, T)
    y = htm(x)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import repeat, rearrange


# ---------------------------------------------------------------------------
# Pure-PyTorch SSM core (shared between both modules)
# ---------------------------------------------------------------------------

def selective_scan_pytorch(u, dt, A, B, C, D):
    """
    u  : (B, L, d_inner)
    dt : (B, L, d_inner)
    A  : (d_inner, N)
    B  : (B, L, N)
    C  : (B, L, N)
    D  : (d_inner,)
    """
    B_sz, L, d_inner = u.shape
    N = A.shape[1]
    dA = torch.einsum("bld,dn->bldn", dt, A)
    dBu = torch.einsum("bld,bln,bld->bldn", dt, B, u)
    h = torch.zeros(B_sz, d_inner, N, device=u.device, dtype=u.dtype)
    ys = []
    for t in range(L):
        h = h * torch.exp(dA[:, t]) + dBu[:, t]
        ys.append(torch.einsum("bdn,bn->bd", h, C[:, t]))
    y = torch.stack(ys, dim=1)
    return y + u * D.unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# S6 — selective-state-space layer (the "S6" in VMamba / MotionMamba)
# ---------------------------------------------------------------------------

class S6(nn.Module):
    """
    Single-direction S6 selective-scan layer.  (B, L, D) → (B, L, D)
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
    ):
        super().__init__()
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.d_state = d_state

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=conv_bias)
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # dt initialisation
        std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32),
                   "n -> d n", d=self.d_inner).contiguous()
        self.A_log = nn.Parameter(torch.log(A)); self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner)); self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, x: Tensor, flip: bool = False) -> Tensor:
        B, L, _ = x.shape
        if flip:
            x = x.flip(1)
        xz = self.in_proj(x)
        xin, z = xz.chunk(2, dim=-1)
        xc = self.act(self.conv1d(xin.transpose(1, 2))[:, :, :L].transpose(1, 2))
        x_dbl = self.x_proj(xc)
        dt, B_p, C_p = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())
        y = selective_scan_pytorch(xc, dt, A, B_p, C_p, self.D)
        y = y * self.act(z)
        out = self.out_proj(y)
        if flip:
            out = out.flip(1)
        return out


# ===========================================================================
# Part 1  –  VMamba VSS Block (NeurIPS 2024)
# ===========================================================================

class VSSBlock_1D(nn.Module):
    """
    VMamba Visual State-Space Block adapted for 1-D sequences.

    The original VMamba cross-scans 2-D feature maps in 4 directions; for 1-D
    sequences we keep the two meaningful directions: forward + backward, which
    is equivalent to the simplified bidirectional scan used in VMamba-1D ablations.

    Input / Output: (B, L, D)
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path: float = 0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm = norm_layer(d_model)
        self.s6_fwd = S6(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.s6_bwd = S6(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.drop_path = nn.Dropout(p=drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """(B, L, D) → (B, L, D)"""
        shortcut = x
        x = self.norm(x)
        y = self.s6_fwd(x) + self.s6_bwd(x, flip=True)
        return shortcut + self.drop_path(y)


class TemporalVMamba_1D(nn.Module):
    """
    Plug-and-play 1D VMamba temporal module.

    Stacks N VSSBlocks on temporal feature sequences.

    GitHub: https://github.com/MzeroMiko/VMamba

    Args
    ----
    cin      : input channel  (B, cin, T)
    cout     : output channel (B, cout, T)
    d_model  : internal VMamba hidden dimension
    n_layers : number of stacked VSSBlocks
    d_state  : SSM state size N
    d_conv   : depthwise conv kernel
    expand   : expansion factor E
    drop_path: stochastic depth rate
    """

    def __init__(
        self,
        cin: int,
        cout: int,
        d_model: int,
        n_layers: int = 1,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.fc_in = nn.Linear(cin, d_model, bias=False)
        self.blocks = nn.ModuleList([
            VSSBlock_1D(d_model, d_state=d_state, d_conv=d_conv,
                        expand=expand, drop_path=drop_path)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, cout, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:   x  (B, cin, T)
        Returns:   (B, cout, T)
        """
        x = x.transpose(1, 2)       # (B, T, cin)
        x = self.fc_in(x)           # (B, T, d_model)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = self.fc_out(x)          # (B, T, cout)
        return x.transpose(1, 2)    # (B, cout, T)


# ===========================================================================
# Part 2  –  MotionMamba HTM Block (ECCV 2024)
# ===========================================================================

class HTMBlock(nn.Module):
    """
    Hierarchical Temporal Mamba (HTM) block from MotionMamba (ECCV 2024).

    The sequence is split into non-overlapping temporal windows.  Mamba is
    applied *within* each window (local context) and *across* window tokens
    (global context) in a hierarchical two-stage design.

    GitHub: https://github.com/steve-zeyu-zhang/MotionMamba

    Input / Output: (B, L, D)
    """

    def __init__(
        self,
        d_model: int,
        window_size: int = 8,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        # local Mamba (within each window)
        self.mamba_local = S6(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        # global Mamba (one token per window)
        self.mamba_global = S6(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        # mix local + global
        self.mix_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.drop_path = nn.Dropout(p=drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:   x  (B, L, D)   L must be divisible by window_size
        Returns:   (B, L, D)
        """
        B, L, D = x.shape
        W = self.window_size

        # pad if needed
        pad = (W - L % W) % W
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        _, Lp, _ = x.shape
        n_win = Lp // W

        shortcut = x

        # ---- local stage ----
        x_norm = self.norm1(x)
        # reshape to (B * n_win, W, D) and apply SSM within each window
        x_win = x_norm.reshape(B * n_win, W, D)
        y_local = self.mamba_local(x_win)              # (B*n_win, W, D)
        y_local = y_local.reshape(B, Lp, D)

        # ---- global stage ----
        # represent each window by its mean token
        win_tokens = x_norm.reshape(B, n_win, W, D).mean(dim=2)   # (B, n_win, D)
        y_global = self.mamba_global(win_tokens)                   # (B, n_win, D)
        # broadcast back to per-frame resolution
        y_global = y_global.unsqueeze(2).expand(B, n_win, W, D).reshape(B, Lp, D)

        # ---- merge ----
        y = self.mix_proj(torch.cat([y_local, y_global], dim=-1))
        x = shortcut + self.drop_path(y)

        # remove padding
        if pad:
            x = x[:, :L, :]
        return x


class HTMamba_1D(nn.Module):
    """
    Plug-and-play Hierarchical Temporal Mamba for 1D sequences.

    Wraps MotionMamba's HTMBlock in a standard (B, C, T) interface.

    GitHub: https://github.com/steve-zeyu-zhang/MotionMamba

    Args
    ----
    cin         : input channel  (B, cin, T)
    cout        : output channel (B, cout, T)
    d_model     : internal HTM hidden dimension
    n_layers    : number of stacked HTMBlocks
    window_size : local window size W  (L will be padded to a multiple of W)
    d_state     : SSM state size N
    d_conv      : depthwise conv kernel
    expand      : expansion factor E
    drop_path   : stochastic depth rate
    """

    def __init__(
        self,
        cin: int,
        cout: int,
        d_model: int,
        n_layers: int = 1,
        window_size: int = 8,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.fc_in = nn.Linear(cin, d_model, bias=False)
        self.blocks = nn.ModuleList([
            HTMBlock(d_model, window_size=window_size,
                     d_state=d_state, d_conv=d_conv,
                     expand=expand, drop_path=drop_path)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, cout, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:   x  (B, cin, T)
        Returns:   (B, cout, T)
        """
        x = x.transpose(1, 2)       # (B, T, cin)
        x = self.fc_in(x)           # (B, T, d_model)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = self.fc_out(x)          # (B, T, cout)
        return x.transpose(1, 2)    # (B, cout, T)


if __name__ == "__main__":
    x = torch.randn(2, 512, 128)

    vmamba = TemporalVMamba_1D(cin=512, cout=512, d_model=512, n_layers=2)
    y = vmamba(x)
    print("TemporalVMamba_1D  input:", x.shape, "→ output:", y.shape)

    htm = HTMamba_1D(cin=512, cout=512, d_model=512, n_layers=2, window_size=8)
    y2 = htm(x)
    print("HTMamba_1D         input:", x.shape, "→ output:", y2.shape)
