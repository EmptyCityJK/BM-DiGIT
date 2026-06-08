"""
Efficiency comparison: Baseline DiGIT vs PreBiMamba-DiGIT.

Measures:
  1. Parameter count (total / trainable / per-module)
  2. FLOPs (full model + encoder-only) over T sweep
  3. GPU latency (full model + encoder-only) over T sweep
  4. GPU peak memory over T sweep

Usage:
    python benchmark_efficiency.py
"""

import argparse
import json
import os
import time
import warnings
from collections import OrderedDict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from util.slconfig import SLConfig
from util.misc import NestedTensor
from models.registry import MODULE_BUILD_FUNCS

warnings.filterwarnings("ignore")


# ─── Models under test ───────────────────────────────────────────────────────
MODELS = OrderedDict([
    ("DiGIT (baseline)", {
        "ckpt": "logs/thumos14-digit/checkpoint_best_ema.pth",
        "config": "config/digit/internvideo2/thumos14.py",
    }),
    ("PreBiMamba-DiGIT (ours)", {
        "ckpt": "logs/thumos14-bm-digit/checkpoint_best_ema.pth",
        "config": "config/digit/internvideo2/thumos14_prebimamba.py",
    }),
])

T_LIST = [100, 200, 400, 800, 1600]
WARMUP = 20
ITERS = 50
DEVICE = "cuda"
DTYPE = torch.float32
OUTPUT_DIR = "analysis_results/efficiency"


# ─── Build / load ────────────────────────────────────────────────────────────
def build_model(config_path, ckpt_path):
    cfg = SLConfig.fromfile(config_path)
    cfg_dict = cfg._cfg_dict.to_dict()
    cfg_dict.update({"device": DEVICE, "distributed": False, "amp": False, "debug": False})
    args = argparse.Namespace(**cfg_dict)

    build_func = MODULE_BUILD_FUNCS.get(args.modelname)
    model, _, _ = build_func(args)

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("model", ckpt.get("ema_model", ckpt))
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"  [warn] missing={len(missing)} unexpected={len(unexpected)}")
    else:
        print(f"  [warn] ckpt not found, using random init: {ckpt_path}")

    model = model.to(DEVICE).eval()
    return model, args


# ─── Param counting ──────────────────────────────────────────────────────────
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    groups = OrderedDict([
        ("input_proj/backbone", 0),
        ("pos_embed", 0),
        ("pre_mamba", 0),
        ("encoder", 0),
        ("decoder", 0),
        ("heads/other", 0),
    ])
    for name, p in model.named_parameters():
        n = p.numel()
        if "input_proj" in name or "backbone" in name:
            groups["input_proj/backbone"] += n
        elif "position_embedding" in name or "pos_embed" in name:
            groups["pos_embed"] += n
        elif "pre_mamba" in name:
            groups["pre_mamba"] += n
        elif "transformer.encoder" in name or "enc_proj" in name:
            groups["encoder"] += n
        elif "transformer.decoder" in name:
            groups["decoder"] += n
        else:
            groups["heads/other"] += n

    return {"total": total, "trainable": trainable, "groups": groups}


# ─── Fake input ──────────────────────────────────────────────────────────────
def make_input(args, T):
    feat = torch.randn(1, args.feature_dim, T, device=DEVICE, dtype=DTYPE)
    mask = torch.zeros(1, T, dtype=torch.bool, device=DEVICE)
    samples = NestedTensor(feat, mask)
    info = [{
        "fps": torch.tensor(float(args.default_fps), device=DEVICE),
        "stride": torch.tensor(16.0, device=DEVICE),
        "feature_duration": torch.tensor(float(T), device=DEVICE),
    }]
    return samples, info


def make_encoder_input(model, T):
    d = model.transformer.d_model
    x = torch.randn(1, T, d, device=DEVICE, dtype=DTYPE)
    mask = torch.zeros(1, T, dtype=torch.bool, device=DEVICE)
    return x, mask


# ─── FLOPs ───────────────────────────────────────────────────────────────────
def measure_flops_full(model, samples, info):
    from fvcore.nn import FlopCountAnalysis
    try:
        flops = FlopCountAnalysis(model, (samples, info))
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        return float(flops.total())
    except Exception as e:
        print(f"  [warn] full-model FLOPs failed: {e}")
        return float("nan")


def measure_flops_encoder(model, T):
    """Encoder + pre_mamba block (the part that scales with T)."""
    from fvcore.nn import FlopCountAnalysis

    class EncBlock(torch.nn.Module):
        def __init__(self, transformer):
            super().__init__()
            self.pre_mambas = transformer.pre_mambas
            self.encoder = transformer.encoder
            self.pre_mamba_layers = transformer.pre_mamba_layers

        def forward(self, x, mask):
            if self.pre_mamba_layers > 0:
                for layer in self.pre_mambas:
                    x = layer(x, mask)
            return self.encoder(x, mask)

    block = EncBlock(model.transformer).to(DEVICE).eval()
    x, mask = make_encoder_input(model, T)
    try:
        flops = FlopCountAnalysis(block, (x, mask))
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        return float(flops.total())
    except Exception as e:
        print(f"  [warn] encoder FLOPs failed at T={T}: {e}")
        return float("nan")


# ─── Latency ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def measure_latency_full(model, samples, info):
    for _ in range(WARMUP):
        _ = model(samples, info)
    torch.cuda.synchronize()

    times = []
    for _ in range(ITERS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(samples, info)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000), float(np.std(times) * 1000)


@torch.no_grad()
def measure_latency_encoder(model, T):
    class EncBlock(torch.nn.Module):
        def __init__(self, transformer):
            super().__init__()
            self.pre_mambas = transformer.pre_mambas
            self.encoder = transformer.encoder
            self.pre_mamba_layers = transformer.pre_mamba_layers

        def forward(self, x, mask):
            if self.pre_mamba_layers > 0:
                for layer in self.pre_mambas:
                    x = layer(x, mask)
            return self.encoder(x, mask)

    block = EncBlock(model.transformer).to(DEVICE).eval()
    x, mask = make_encoder_input(model, T)

    for _ in range(WARMUP):
        _ = block(x, mask)
    torch.cuda.synchronize()

    times = []
    for _ in range(ITERS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = block(x, mask)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000), float(np.std(times) * 1000)


@torch.no_grad()
def measure_peak_memory(model, samples, info):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _ = model(samples, info)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MiB
    return float(peak)


# ─── Plotting ────────────────────────────────────────────────────────────────
def plot_results(results, out_path):
    names = list(results.keys())
    colors = {"DiGIT (baseline)": "#5B7DB1", "PreBiMamba-DiGIT (ours)": "#D86B53"}
    markers = {"DiGIT (baseline)": "o", "PreBiMamba-DiGIT (ours)": "s"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Param breakdown
    ax = axes[0, 0]
    group_names = list(results[names[0]]["params"]["groups"].keys())
    x = np.arange(len(group_names))
    w = 0.38
    for i, n in enumerate(names):
        vals = [results[n]["params"]["groups"][g] / 1e6 for g in group_names]
        ax.bar(x + (i - 0.5) * w, vals, w, label=n,
               color=colors.get(n, "gray"), alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(group_names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Params (M)")
    ax.set_title("Parameter breakdown by module")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # (b) Encoder FLOPs vs T
    ax = axes[0, 1]
    for n in names:
        ts = sorted(results[n]["per_T"].keys())
        vals = [results[n]["per_T"][t]["flops_enc"] / 1e9 for t in ts]
        ax.plot(ts, vals, marker=markers.get(n, "o"), color=colors.get(n, "gray"),
                linewidth=2, markersize=8, label=n)
    ax.set_xlabel("Temporal length T")
    ax.set_ylabel("Encoder GFLOPs")
    ax.set_title("Encoder FLOPs vs T (lower is better)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(T_LIST)
    ax.set_xticklabels([str(t) for t in T_LIST])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (c) Encoder latency vs T
    ax = axes[1, 0]
    for n in names:
        ts = sorted(results[n]["per_T"].keys())
        means = [results[n]["per_T"][t]["lat_enc_mean"] for t in ts]
        stds = [results[n]["per_T"][t]["lat_enc_std"] for t in ts]
        ax.errorbar(ts, means, yerr=stds, marker=markers.get(n, "o"),
                    color=colors.get(n, "gray"), linewidth=2, markersize=8,
                    capsize=4, label=n)
    ax.set_xlabel("Temporal length T")
    ax.set_ylabel("Encoder latency (ms)")
    ax.set_title("Encoder latency vs T (lower is better)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(T_LIST)
    ax.set_xticklabels([str(t) for t in T_LIST])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (d) Peak memory vs T
    ax = axes[1, 1]
    for n in names:
        ts = sorted(results[n]["per_T"].keys())
        vals = [results[n]["per_T"][t]["peak_mem_mib"] for t in ts]
        ax.plot(ts, vals, marker=markers.get(n, "o"), color=colors.get(n, "gray"),
                linewidth=2, markersize=8, label=n)
    ax.set_xlabel("Temporal length T")
    ax.set_ylabel("Peak GPU memory (MiB)")
    ax.set_title("Peak memory vs T")
    ax.set_xscale("log", base=2)
    ax.set_xticks(T_LIST)
    ax.set_xticklabels([str(t) for t in T_LIST])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.suptitle("Efficiency comparison: DiGIT vs PreBiMamba-DiGIT", fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved plot: {out_path}")
    plt.close()


# ─── Pretty print ────────────────────────────────────────────────────────────
def print_summary(results):
    names = list(results.keys())
    print("\n" + "=" * 78)
    print("PARAMETERS")
    print("=" * 78)
    print(f"{'Module':<22}" + "".join(f"{n:>26}" for n in names))
    group_names = list(results[names[0]]["params"]["groups"].keys())
    for g in group_names:
        line = f"{g:<22}"
        for n in names:
            v = results[n]["params"]["groups"][g] / 1e6
            line += f"{v:>26.3f}"
        print(line + "    (M)")
    print("-" * 78)
    line = f"{'TOTAL':<22}"
    for n in names:
        line += f"{results[n]['params']['total']/1e6:>26.3f}"
    print(line + "    (M)")

    if len(names) == 2:
        a, b = names
        delta = results[b]["params"]["total"] - results[a]["params"]["total"]
        rel = 100 * delta / max(results[a]["params"]["total"], 1)
        print(f"\nΔ params ({b} − {a}): {delta/1e6:+.3f} M ({rel:+.2f} %)")

    print("\n" + "=" * 78)
    print("PER-T METRICS  (encoder FLOPs / encoder latency / full latency / peak mem)")
    print("=" * 78)
    header = f"{'Model':<28}{'T':>6}{'enc GFLOPs':>14}{'enc ms':>14}{'full ms':>14}{'peak MiB':>14}"
    print(header)
    print("-" * len(header))
    for n in names:
        for t in sorted(results[n]["per_T"].keys()):
            r = results[n]["per_T"][t]
            print(f"{n:<28}{t:>6}"
                  f"{r['flops_enc']/1e9:>14.3f}"
                  f"{r['lat_enc_mean']:>14.3f}"
                  f"{r['lat_full_mean']:>14.3f}"
                  f"{r['peak_mem_mib']:>14.1f}")
        print()


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA required"
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"T sweep: {T_LIST}, warmup={WARMUP}, iters={ITERS}\n")

    results = OrderedDict()

    for name, spec in MODELS.items():
        print("=" * 78)
        print(f"Building {name}")
        print(f"  config: {spec['config']}")
        print(f"  ckpt  : {spec['ckpt']}")
        print("=" * 78)

        model, args = build_model(spec["config"], spec["ckpt"])

        params = count_params(model)
        print(f"\nTotal params: {params['total']/1e6:.3f} M")

        per_T = {}
        for T in T_LIST:
            print(f"\n  -- T = {T} --")
            samples, info = make_input(args, T)

            flops_enc = measure_flops_encoder(model, T)
            print(f"    encoder FLOPs : {flops_enc/1e9:.3f} G")

            lat_enc_m, lat_enc_s = measure_latency_encoder(model, T)
            print(f"    encoder latency: {lat_enc_m:.3f} ± {lat_enc_s:.3f} ms")

            lat_full_m, lat_full_s = measure_latency_full(model, samples, info)
            print(f"    full-model latency: {lat_full_m:.3f} ± {lat_full_s:.3f} ms")

            peak_mem = measure_peak_memory(model, samples, info)
            print(f"    peak memory: {peak_mem:.1f} MiB")

            per_T[T] = {
                "flops_enc": flops_enc,
                "lat_enc_mean": lat_enc_m,
                "lat_enc_std": lat_enc_s,
                "lat_full_mean": lat_full_m,
                "lat_full_std": lat_full_s,
                "peak_mem_mib": peak_mem,
            }

        # Full-model FLOPs: fvcore can't trace NestedTensor inputs, so we
        # report encoder-block FLOPs (the part that scales with T) as the
        # primary compute cost. Decoder/head cost is constant across T.

        results[name] = {
            "config": spec["config"],
            "ckpt": spec["ckpt"],
            "params": params,
            "per_T": per_T,
        }

        # cleanup
        del model
        torch.cuda.empty_cache()

    # Save raw JSON
    out_json = os.path.join(OUTPUT_DIR, "efficiency_results.json")
    with open(out_json, "w") as f:
        # JSON cannot serialize int keys directly under all readers
        serializable = {}
        for n, r in results.items():
            r2 = dict(r)
            r2["per_T"] = {str(k): v for k, v in r["per_T"].items()}
            serializable[n] = r2
        json.dump(serializable, f, indent=2)
    print(f"\nSaved JSON: {out_json}")

    print_summary(results)
    plot_results(results, os.path.join(OUTPUT_DIR, "efficiency_comparison.png"))


if __name__ == "__main__":
    main()
