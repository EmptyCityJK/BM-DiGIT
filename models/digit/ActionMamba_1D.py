"""
ActionMamba — Mamba-based temporal backbone for Temporal Action Detection.

Paper : "Video Mamba Suite: State Space Model as a Versatile Alternative for
         Video Understanding" (ActionMamba sub-module)
Venue : ACM MM 2024  (CCF-A)
GitHub: https://github.com/OpenGVLab/video-mamba-suite

Core idea
---------
ActionMamba replaces the self-attention layers of ActionFormer with Mamba SSM
blocks (specifically the "DBM" variant — `mamba_ssm.modules.mamba_new.Mamba`).
It runs on pre-extracted 1-D temporal feature sequences (e.g. InternVideo2
features) and is the state-of-the-art Mamba solution on THUMOS14 / ActivityNet.

The `MaskMambaBlock` from the original codebase is faithfully reproduced below
as a dependency-free, pure-PyTorch module.  The public API mirrors the original
(x, mask) interface AND adds a convenience wrapper `ActionMamba_1D` with the
standard (B, C, T) interface used throughout this project.

Input / Output — MaskMambaBlock
--------------------------------
  x    : (B, C, T)  feature map
  mask : (B, 1, T)  bool validity mask (True = valid)
  returns (x, mask): same shapes, with optional 2× temporal downsampling

Input / Output — ActionMamba_1D
---------------------------------
  x : (B, cin, T)
  y : (B, cout, T)

Usage
-----
    from models.digit.ActionMamba_1D import ActionMamba_1D

    net = ActionMamba_1D(cin=2304, cout=256, d_model=256)
    y = net(x)   # x: (B, 2304, T)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import repeat


# ---------------------------------------------------------------------------
# Pure-PyTorch SSM core (Mamba-1, mirrors mamba_ssm.modules.mamba_new logic)
# ---------------------------------------------------------------------------

def selective_scan_chunked(u, dt, A, B, C, D, chunk_size: int = 64):
    """
    Chunked selective scan. Loops over n_chunks = ceil(L/chunk_size) instead of
    L, making backward ~64× faster at L=4096. See VimBiMamba_1D.py for details.
    Args  u,dt:(B,L,D)  A:(D,N)  B:(B,L,N)  C:(B,L,N)  D:(D,)
    Returns  y:(B,L,D)
    """
    B_sz, L, d_inner = u.shape
    N = A.shape[1]

    pad = (-L) % chunk_size
    if pad > 0:
        u  = F.pad(u,  (0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B  = F.pad(B,  (0, 0, 0, pad))
        C  = F.pad(C,  (0, 0, 0, pad))
    L_pad    = u.shape[1]
    n_chunks = L_pad // chunk_size

    dA  = torch.einsum("bld,dn->bldn", dt, A)          # (B, L_pad, D, N)
    dBu = torch.einsum("bld,bln,bld->bldn", dt, B, u)  # (B, L_pad, D, N)

    dA_c  = dA.view(B_sz, n_chunks, chunk_size, d_inner, N)
    dBu_c = dBu.view(B_sz, n_chunks, chunk_size, d_inner, N)
    C_c   = C.view(B_sz, n_chunks, chunk_size, N)

    h = torch.zeros(B_sz, d_inner, N, device=u.device, dtype=u.dtype)
    ys_chunks = []
    for k in range(n_chunks):
        dA_k  = dA_c[:, k]
        dBu_k = dBu_c[:, k]
        C_k   = C_c[:, k]
        cum_dA   = torch.exp(torch.cumsum(dA_k, dim=1))
        norm_dBu = dBu_k / cum_dA.clamp(min=1e-12)
        h_states = cum_dA * (h.unsqueeze(1) + torch.cumsum(norm_dBu, dim=1))
        ys_chunks.append((h_states * C_k.unsqueeze(2)).sum(-1))
        h = h_states[:, -1]

    y = torch.cat(ys_chunks, dim=1)[:, :L]
    return y + u[:, :L] * D.unsqueeze(0).unsqueeze(0)


selective_scan_pytorch = selective_scan_chunked


# ---------------------------------------------------------------------------
# DBM — dual bidirectional Mamba (used as "DBM" in video-mamba-suite)
# Corresponds to mamba_ssm.modules.mamba_new.Mamba with bidirectional scan
# ---------------------------------------------------------------------------

class _DBM(nn.Module):
    """
    Dual (bidirectional) Mamba block: forward + backward sequential scan,
    combined by addition.  Input/output: (B, L, D).
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 1,          # ActionFormer uses expand=1 to keep params low
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)

        # forward SSM branch
        self.conv1d_f = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                  groups=self.d_inner, padding=d_conv - 1, bias=conv_bias)
        self.x_proj_f = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj_f = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self._init_dt(self.dt_proj_f, dt_min, dt_max, dt_init, dt_scale, dt_init_floor)
        A_f = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner).contiguous()
        self.A_log_f = nn.Parameter(torch.log(A_f)); self.A_log_f._no_weight_decay = True
        self.D_f = nn.Parameter(torch.ones(self.d_inner)); self.D_f._no_weight_decay = True

        # backward SSM branch
        self.conv1d_b = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                  groups=self.d_inner, padding=d_conv - 1, bias=conv_bias)
        self.x_proj_b = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self._init_dt(self.dt_proj_b, dt_min, dt_max, dt_init, dt_scale, dt_init_floor)
        A_b = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner).contiguous()
        self.A_log_b = nn.Parameter(torch.log(A_b)); self.A_log_b._no_weight_decay = True
        self.D_b = nn.Parameter(torch.ones(self.d_inner)); self.D_b._no_weight_decay = True

        self.act = nn.SiLU()
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    @staticmethod
    def _init_dt(dt_proj, dt_min, dt_max, dt_init, dt_scale, dt_init_floor):
        dt_rank = dt_proj.in_features
        d_inner = dt_proj.out_features
        std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, std)
        else:
            nn.init.uniform_(dt_proj.weight, -std, std)
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True

    def _scan(self, x, A_log, D, conv1d, x_proj, dt_proj, flip=False):
        B, L, _ = x.shape
        if flip:
            x = x.flip(1)
        xc = self.act(conv1d(x.transpose(1, 2))[:, :, :L].transpose(1, 2))
        x_dbl = x_proj(xc)
        dt, B_p, C_p = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt_proj(dt))
        A = -torch.exp(A_log.float())
        y = selective_scan_pytorch(xc, dt, A, B_p, C_p, D)
        if flip:
            y = y.flip(1)
        return y

    def forward(self, hidden_states: Tensor) -> Tensor:
        """(B, L, D) → (B, L, D)"""
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        y = self._scan(x, self.A_log_f, self.D_f, self.conv1d_f, self.x_proj_f, self.dt_proj_f)
        y += self._scan(x, self.A_log_b, self.D_b, self.conv1d_b, self.x_proj_b, self.dt_proj_b, flip=True)
        out = y * self.act(z)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# AffineDropPath — from the original video-mamba-suite repo
# ---------------------------------------------------------------------------

def drop_path_fn(x, drop_prob=0.0, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    mask.floor_()
    return x.div(keep_prob) * mask


class AffineDropPath(nn.Module):
    """Per-channel scale + stochastic depth."""
    def __init__(self, num_dim, drop_prob=0.0, init_scale=1e-4):
        super().__init__()
        self.scale = nn.Parameter(init_scale * torch.ones(1, num_dim, 1))
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path_fn(self.scale * x, self.drop_prob, self.training)


# ---------------------------------------------------------------------------
# MaskMambaBlock — faithful reproduction from video-mamba-suite/blocks.py
# ---------------------------------------------------------------------------

class MaskMambaBlock(nn.Module):
    """
    Masked Mamba block for temporal sequences.

    Corresponds exactly to `MaskMambaBlock(use_mamba_type="dbm")` in the
    original video-mamba-suite TAL codebase.

    Args
    ----
    n_embd         : channel dimension
    kernel_size    : depthwise conv kernel size (d_conv)
    n_ds_stride    : temporal downsampling factor (1 = no downsample, 2 = 2×)
    drop_path_rate : stochastic depth rate

    Input / Output
    --------------
    x    : (B, C, T)   — feature map, C must equal n_embd
    mask : (B, 1, T)   — bool validity mask (True = valid token)
    returns: (x, mask) with same or halved T
    """

    def __init__(
        self,
        n_embd: int,
        kernel_size: int = 4,
        n_ds_stride: int = 1,
        drop_path_rate: float = 0.3,
    ):
        super().__init__()
        self.mamba = _DBM(n_embd, d_conv=kernel_size, expand=1)
        self.norm = nn.LayerNorm(n_embd)

        if n_ds_stride > 1:
            self.downsample = nn.MaxPool1d(3, stride=2, padding=1)
            self.ds_stride = n_ds_stride
        else:
            self.downsample = None
            self.ds_stride = 1

        self.drop_path = (
            AffineDropPath(n_embd, drop_prob=drop_path_rate)
            if drop_path_rate > 0.0
            else nn.Identity()
        )

    def forward(self, x: Tensor, mask: Tensor):
        """
        x    : (B, C, T)
        mask : (B, 1, T)  bool
        returns: (x, mask)
        """
        res = x
        # LayerNorm operates on channel dim — transpose to (B, T, C)
        x_ = self.norm(x.transpose(1, 2))
        x_ = self.mamba(x_).transpose(1, 2)   # back to (B, C, T)
        x_ = x_ * mask.to(x.dtype)
        x = res + self.drop_path(x_)

        if self.downsample is not None:
            # downsample feature
            x = self.downsample(x) * mask.to(x.dtype)
            # downsample mask (nearest-neighbour)
            out_mask = F.interpolate(
                mask.to(x.dtype), size=x.size(-1), mode="nearest"
            ).bool()
        else:
            out_mask = mask

        return x, out_mask


# ---------------------------------------------------------------------------
# ActionMamba_1D — (B, C, T) → stacked MaskMambaBlocks → (B, C, T)
# ---------------------------------------------------------------------------

class ActionMamba_1D(nn.Module):
    """
    Plug-and-play 1D Mamba temporal module for action recognition / TAD.

    Based on ActionMamba (Video Mamba Suite, ACM MM 2024).
    Stacks N MaskMambaBlocks on top of optional in/out channel projections.

    GitHub: https://github.com/OpenGVLab/video-mamba-suite

    Args
    ----
    cin            : input channel dimension
    cout           : output channel dimension
    d_model        : internal SSM hidden dimension
    n_layers       : number of stacked MaskMambaBlocks
    kernel_size    : depthwise conv kernel size (d_conv)
    drop_path_rate : stochastic depth rate

    Input / Output
    --------------
    x : (B, cin, T)
    y : (B, cout, T)
    """

    def __init__(
        self,
        cin: int,
        cout: int,
        d_model: int,
        n_layers: int = 1,
        kernel_size: int = 4,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.proj_in = nn.Conv1d(cin, d_model, 1, bias=False) if cin != d_model else nn.Identity()
        self.blocks = nn.ModuleList([
            MaskMambaBlock(d_model, kernel_size=kernel_size,
                           n_ds_stride=1, drop_path_rate=drop_path_rate)
            for _ in range(n_layers)
        ])
        self.proj_out = nn.Conv1d(d_model, cout, 1, bias=False) if d_model != cout else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:   x  (B, cin, T)
        Returns:   (B, cout, T)
        """
        x = self.proj_in(x)                                     # (B, d_model, T)
        mask = torch.ones(x.size(0), 1, x.size(2),
                          dtype=torch.bool, device=x.device)    # no masking
        for blk in self.blocks:
            x, mask = blk(x, mask)
        x = self.proj_out(x)
        return x


if __name__ == "__main__":
    net = ActionMamba_1D(cin=2304, cout=256, d_model=256, n_layers=2)
    x = torch.randn(2, 2304, 128)
    y = net(x)
    print("ActionMamba_1D  input:", x.shape, "→ output:", y.shape)

    # Also test the lower-level MaskMambaBlock directly
    blk = MaskMambaBlock(n_embd=256)
    x2 = torch.randn(2, 256, 128)
    mask2 = torch.ones(2, 1, 128, dtype=torch.bool)
    y2, m2 = blk(x2, mask2)
    print("MaskMambaBlock  input:", x2.shape, "→ output:", y2.shape)
