"""
BiMamba2_1D_official.py

Bidirectional Mamba-2 for 1-D sequences, built on the official mamba_ssm library.
Drop-in replacement for BiMamba2_1D.py — identical external interface and I/O shape.

Why use this instead of the custom impl?
  1. Triton-fused SSD kernels (mamba_split_conv1d_scan_combined / mamba_chunk_scan_combined):
       ~3-5x faster than the custom pure-PyTorch segsum/einsum SSD.
  2. Correct weight initialisation:
       custom uses torch.empty() for dt_bias and A_log (uninitialized → unstable).
       Official uses log-uniform A in [1,16] and proper inverse-softplus dt_bias.
  3. n_layer actually stacks blocks (was a dead parameter in the custom Mamba2 class).
  4. ngroups support (multi-head B/C projections), matching the full Mamba-2 paper.

Compatibility notes vs BiMamba2_1D.py:
  - Same interface  : BiMamba2_1D(cin, cout, d_model, **mamba2_args)
  - Same I/O format : (B, C, T) -> (B, C, T)
  - Same padding    : seqlen is padded to a multiple of chunk_size before the SSM
  - Weights are NOT compatible with checkpoints from the custom impl
    (dt_bias init differs; A_log init differs; conv1d bias is present in official)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm.modules.mamba2_simple import Mamba2Simple


# ---------------------------------------------------------------------------
# Single Mamba-2 direction (wraps one stack of Mamba2Simple layers)
# ---------------------------------------------------------------------------
class _Mamba2Stack(nn.Module):
    """n_layer stacked Mamba2Simple blocks, all operating in (B, L, D) space."""

    def __init__(self, n_layer: int, **mamba_kwargs):
        super().__init__()
        self.layers = nn.ModuleList([Mamba2Simple(**mamba_kwargs) for _ in range(n_layer)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        for layer in self.layers:
            x = layer(x)
        return x


# ---------------------------------------------------------------------------
# Public API — drop-in for BiMamba2_1D
# ---------------------------------------------------------------------------
class BiMamba2_1D(nn.Module):
    """
    Bidirectional Mamba-2 for 1-D sequences.

    I/O: (B, C, T)  channels-first (same as the custom BiMamba2_1D)

    Args
    ----
    cin        : input channels
    cout       : output channels
    d_model    : inner Mamba-2 model dimension D
    n_layer    : number of Mamba2Simple blocks per direction  [was dead in custom impl]
    d_state    : SSM state dimension N
    d_conv     : depthwise-conv kernel size
    expand     : channel expansion factor E  (d_inner = expand * d_model)
    headdim    : per-head dimension P
    chunk_size : SSD chunk size Q; T is padded to a multiple of this value
    ngroups    : B/C projection groups (1 = standard Mamba-2)
    """

    def __init__(
        self,
        cin: int,
        cout: int,
        d_model: int,
        n_layer: int = 1,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        chunk_size: int = 64,
        ngroups: int = 1,
    ):
        super().__init__()
        self.chunk_size = chunk_size

        # Channel adapter: cin -> d_model  (matches custom fc_in)
        self.fc_in = nn.Linear(cin, d_model, bias=False)

        mamba_kwargs = dict(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            chunk_size=chunk_size,
            ngroups=ngroups,
        )
        # Independent weights for each direction (same as custom impl)
        self.mamba2_for  = _Mamba2Stack(n_layer, **mamba_kwargs)
        self.mamba2_back = _Mamba2Stack(n_layer, **mamba_kwargs)

        # Channel adapter: d_model -> cout  (matches custom fc_out)
        self.fc_out = nn.Linear(d_model, cout, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, C, T)  channels-first
        returns (B, C, T)
        """
        T = x.shape[2]

        # Pad T to a multiple of chunk_size — required by the SSD Triton kernel,
        # same constraint as in the custom segsum-based ssd().
        pad = (self.chunk_size - T % self.chunk_size) % self.chunk_size
        if pad > 0:
            x = F.pad(x, (0, pad))          # (B, C, T')

        # channels-first -> channels-last for Mamba2
        x = x.transpose(1, 2)               # (B, T', C)
        x = self.fc_in(x)                   # (B, T', D)

        # Forward SSM pass (causal: t=0 -> T)
        x_for = self.mamba2_for(x)          # (B, T', D)

        # Backward SSM pass: flip time, run SSM, flip back
        x_back = self.mamba2_back(x.flip(1)).flip(1)   # (B, T', D)

        x = x_for + x_back                  # bidirectional fusion (same as custom)

        x = self.fc_out(x)                  # (B, T', C_out)

        # channels-last -> channels-first, strip padding
        x = x.transpose(1, 2)[:, :, :T]    # (B, C_out, T)
        return x


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    net = BiMamba2_1D(64, 64, 64, n_layer=1, headdim=64, chunk_size=64)
    x = torch.randn(2, 64, 100)
    y = net(x)
    print("output shape:", y.shape)   # (2, 64, 100)
    assert y.shape == x.shape, "shape mismatch"
    print("OK")
