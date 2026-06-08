"""
Vision Mamba (Vim) — Bidirectional Mamba plug-and-play 1D temporal module.

Paper : "Vision Mamba: Efficient Visual Representation Learning with Bidirectional
         State Space Model"
Venue : ICML 2024  (CCF-A)
GitHub: https://github.com/hustvl/Vim

Core idea
---------
Vim introduces a *bidirectional* SSM block that processes the token sequence both
forward and backward, then merges the two outputs.  This gives the model access to
full-context information at every position without the quadratic cost of attention.

The `VimBiMamba_1D` wrapper below adapts the block for plug-and-play use on 1-D
temporal feature sequences.

Input / Output
--------------
  x : (B, C, T)  — standard temporal feature tensor used in TAD / video pipelines
  returns: (B, C, T)  — same shape, globally-modelled

Usage
-----
    from models.digit.VimBiMamba_1D import VimBiMamba_1D

    net = VimBiMamba_1D(cin=512, cout=512, d_model=512)
    y = net(x)   # x: (B, 512, T)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import repeat


# ---------------------------------------------------------------------------
# Pure-PyTorch selective-scan (no Triton / CUDA kernel dependency)
# ---------------------------------------------------------------------------

def selective_scan_chunked(u, dt, A, B, C, D, chunk_size: int = 64):
    """
    Chunked selective scan for Mamba-1.  Vectorises within each chunk and only
    loops over n_chunks = ceil(L/chunk_size) iterations instead of L, making
    backward ~64× faster at L=4096 vs the sequential per-step loop.

    Recurrence:  h[t] = dA[t]*h[t-1] + dBu[t],  y[t] = C[t]·h[t]
    Closed form within chunk k (initial state h_prev):
        cum_dA[t] = exp(cumsum(dA)[t])
        h[t]      = cum_dA[t] * (h_prev + cumsum(dBu / cum_dA)[t])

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
    L_pad  = u.shape[1]
    n_chunks = L_pad // chunk_size

    dA  = torch.einsum("bld,dn->bldn", dt, A)          # (B, L_pad, D, N)
    dBu = torch.einsum("bld,bln,bld->bldn", dt, B, u)  # (B, L_pad, D, N)

    dA_c  = dA.view(B_sz, n_chunks, chunk_size, d_inner, N)
    dBu_c = dBu.view(B_sz, n_chunks, chunk_size, d_inner, N)
    C_c   = C.view(B_sz, n_chunks, chunk_size, N)

    h = torch.zeros(B_sz, d_inner, N, device=u.device, dtype=u.dtype)
    ys_chunks = []
    for k in range(n_chunks):
        dA_k  = dA_c[:, k]   # (B, cs, D, N)
        dBu_k = dBu_c[:, k]  # (B, cs, D, N)
        C_k   = C_c[:, k]    # (B, cs, N)

        cum_dA   = torch.exp(torch.cumsum(dA_k, dim=1))           # (B, cs, D, N)
        norm_dBu = dBu_k / cum_dA.clamp(min=1e-12)                # (B, cs, D, N)
        h_states = cum_dA * (h.unsqueeze(1) + torch.cumsum(norm_dBu, dim=1))  # (B, cs, D, N)

        y_k = (h_states * C_k.unsqueeze(2)).sum(-1)               # (B, cs, D)
        ys_chunks.append(y_k)
        h = h_states[:, -1]  # carry state: (B, D, N)

    y = torch.cat(ys_chunks, dim=1)[:, :L]  # (B, L, D)
    return y + u[:, :L] * D.unsqueeze(0).unsqueeze(0)


selective_scan_pytorch = selective_scan_chunked  # backward-compat alias


# ---------------------------------------------------------------------------
# BiMamba block (Vim-style, bimamba_type="v2")
# ---------------------------------------------------------------------------

class BiMambaBlock(nn.Module):
    """
    Bidirectional Mamba-1 block (bimamba_type v2 from Vim).

    Accepts (B, L, D) sequences.  Internally runs forward + backward SSMs
    with separate conv / projection parameters, then combines them.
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
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
        if_divide_out: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.if_divide_out = if_divide_out

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)

        # ---------- forward branch ----------
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=conv_bias,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self._init_dt(self.dt_proj, dt_min, dt_max, dt_init, dt_scale, dt_init_floor)

        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        # ---------- backward branch ----------
        self.conv1d_b = nn.Conv1d(
            self.d_inner, self.d_inner, d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=conv_bias,
        )
        self.x_proj_b = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self._init_dt(self.dt_proj_b, dt_min, dt_max, dt_init, dt_scale, dt_init_floor)

        A_b = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner).contiguous()
        self.A_b_log = nn.Parameter(torch.log(A_b))
        self.A_b_log._no_weight_decay = True
        self.D_b = nn.Parameter(torch.ones(self.d_inner))
        self.D_b._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        self.act = nn.SiLU()

    @staticmethod
    def _init_dt(dt_proj, dt_min, dt_max, dt_init, dt_scale, dt_init_floor):
        dt_rank = dt_proj.in_features
        d_inner = dt_proj.out_features
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        else:
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True

    def _ssm_branch(self, x, A_log, D, conv1d, x_proj, dt_proj, flip=False):
        """Run one SSM direction on x: (B, L, D_inner)."""
        B, L, _ = x.shape
        if flip:
            x = x.flip(1)
        # causal conv
        xc = self.act(conv1d(x.transpose(1, 2))[:, :, :L].transpose(1, 2))  # (B, L, d_inner)

        x_dbl = x_proj(xc)  # (B, L, dt_rank + 2*d_state)
        dt, B_param, C_param = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(dt_proj(dt))                             # (B, L, d_inner)
        A = -torch.exp(A_log.float())                            # (d_inner, d_state)

        y = selective_scan_pytorch(xc, dt, A, B_param, C_param, D)
        if flip:
            y = y.flip(1)
        return y

    def forward(self, hidden_states: Tensor) -> Tensor:
        """
        Args
        ----
        hidden_states : (B, L, D)

        Returns
        -------
        out : (B, L, D)
        """
        B, L, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)                 # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)                       # each (B, L, d_inner)

        y_fwd = self._ssm_branch(x, self.A_log, self.D, self.conv1d, self.x_proj, self.dt_proj)
        y_bwd = self._ssm_branch(x, self.A_b_log, self.D_b, self.conv1d_b, self.x_proj_b, self.dt_proj_b, flip=True)

        if self.if_divide_out:
            out = (y_fwd + y_bwd) / 2
        else:
            out = y_fwd + y_bwd

        out = out * F.silu(z)
        out = self.out_proj(out)
        return out


# ---------------------------------------------------------------------------
# Plug-and-play wrapper: (B, C, T) → BiMamba layers → (B, C, T)
# ---------------------------------------------------------------------------

class VimBiMamba_1D(nn.Module):
    """
    Plug-and-play 1D bidirectional Mamba module for temporal feature sequences.

    Wraps `BiMambaBlock` (Vision Mamba / Vim, ICML 2024) in a standard
    (B, C, T) interface with optional input/output channel projection,
    LayerNorm, residual connection, and stacking of multiple layers.

    GitHub: https://github.com/hustvl/Vim

    Args
    ----
    cin       : input channel dimension
    cout      : output channel dimension
    d_model   : internal SSM dimension (hidden size)
    n_layers  : number of stacked BiMamba blocks
    d_state   : SSM state size N
    d_conv    : depthwise conv kernel size
    expand    : expansion factor E  (d_inner = expand * d_model)
    drop_path : stochastic depth rate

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
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.fc_in = nn.Linear(cin, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([
            BiMambaBlock(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers)
        ])
        self.drop_path = nn.Dropout(p=drop_path) if drop_path > 0 else nn.Identity()
        self.fc_out = nn.Linear(d_model, cout, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:   x  (B, cin, T)
        Returns:   (B, cout, T)
        """
        x = x.transpose(1, 2)          # (B, T, cin)
        x = self.fc_in(x)              # (B, T, d_model)
        for blk in self.blocks:
            residual = x
            x = blk(self.norm(x))
            x = residual + self.drop_path(x)
        x = self.fc_out(x)             # (B, T, cout)
        return x.transpose(1, 2)       # (B, cout, T)


if __name__ == "__main__":
    net = VimBiMamba_1D(cin=512, cout=512, d_model=512, n_layers=2)
    x = torch.randn(2, 512, 128)
    y = net(x)
    print("VimBiMamba_1D  input:", x.shape, "→ output:", y.shape)
