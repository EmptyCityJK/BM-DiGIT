"""
Per-Class AP Analysis for THUMOS14.

Mode 1 - Compare two checkpoints:
    python analysis_per_class_ap.py \
        --ckpt_a logs/thumos14-digit_L2G_bimamba2_gatedconv_enc_layers6/checkpoint_best_ema.pth \
        --ckpt_b <baseline_checkpoint.pth> \
        --name_a "L2G-BiMamba2" \
        --name_b "G2L-BiMamba2"

Mode 2 - Single model eval only (no comparison):
    python analysis_per_class_ap.py \
        --ckpt_a logs/thumos14-digit_L2G_bimamba2_gatedconv_enc_layers6/checkpoint_best_ema.pth \
        --name_a "L2G-BiMamba2"

Output: analysis_results/per_class_ap/
  - per_class_ap_results.json
  - per_class_ap_all_iou.json
  - per_class_ap_bars.png          (comparison only)
  - duration_vs_delta.png          (comparison only)
  - per_class_ap_single.png        (single model)
"""

import argparse
import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from util.slconfig import SLConfig
from datasets import build_dataset, build_evaluator
from torch.utils.data import DataLoader
import util.misc as utils


# THUMOS14 mean action duration (seconds) — computed from annotation file.
# Short (<5s): fast single-event actions where boundary precision dominates.
# Long (>=5s): sustained actions where global context helps.
ACTION_DURATIONS = {
    'CricketShot':       1.4,
    'CricketBowling':    1.7,
    'BasketballDunk':    1.8,
    'TennisSwing':       2.2,
    'VolleyballSpiking': 2.6,
    'Billiards':         2.7,
    'FrisbeeCatch':      3.0,
    'Diving':            3.1,
    'BaseballPitch':     3.1,
    'CliffDiving':       3.1,
    'SoccerPenalty':     3.1,
    'ThrowDiscus':       5.0,
    'HighJump':          5.1,
    'Shotput':           5.5,
    'JavelinThrow':      6.6,
    'PoleVault':         7.2,
    'LongJump':          7.4,
    'HammerThrow':       7.5,
    'GolfSwing':         8.6,
    'CleanAndJerk':     11.9,
}
DURATION_THRESHOLD = 5.0  # seconds — short vs long split


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_a', required=True,
                        help='Checkpoint for model A (proposed)')
    parser.add_argument('--ckpt_b', default=None,
                        help='Checkpoint for model B (baseline). Omit for single-model mode.')
    parser.add_argument('--name_a', default='Model-A')
    parser.add_argument('--name_b', default='Model-B')
    parser.add_argument('--config_a', default=None,
                        help='Config path for model A (auto-detected from log dir if omitted)')
    parser.add_argument('--config_b', default=None,
                        help='Config path for model B (auto-detected from log dir if omitted)')
    parser.add_argument('--output_dir', default='analysis_results/per_class_ap')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--nms_mode', default='nms', choices=['raw', 'nms', 'soft_nms'])
    parser.add_argument('--iou_target', default=0.5, type=float,
                        help='Primary IoU threshold for per-class AP display')
    return parser.parse_args()


def load_config_from_ckpt_dir(ckpt_path, explicit_config):
    if explicit_config:
        return explicit_config
    ckpt_dir = os.path.dirname(ckpt_path)
    # Try config_args_raw.json first
    raw_json = os.path.join(ckpt_dir, 'config_args_raw.json')
    if os.path.exists(raw_json):
        with open(raw_json) as f:
            raw = json.load(f)
        cfg = raw.get('config_file')
        if cfg:
            return cfg
    # Fallback: config_args_all.json
    all_json = os.path.join(ckpt_dir, 'config_args_all.json')
    if os.path.exists(all_json):
        with open(all_json) as f:
            all_cfg = json.load(f)
        cfg = all_cfg.get('config_file')
        if cfg:
            return cfg
    raise ValueError(
        f"Cannot auto-detect config for {ckpt_path}. "
        "Pass --config_a / --config_b explicitly."
    )


@torch.no_grad()
def run_eval(ckpt_path, config_path, device, num_workers, nms_mode):
    print(f"\n{'='*60}")
    print(f"  Evaluating : {ckpt_path}")
    print(f"  Config     : {config_path}")
    print(f"{'='*60}")

    cfg = SLConfig.fromfile(config_path)
    cfg_dict = cfg._cfg_dict.to_dict()
    cfg_dict.update({
        'device': device,
        'num_workers': num_workers,
        'distributed': False,
        'amp': False,
        'debug': False,
        'save_results': False,
    })
    args = argparse.Namespace(**cfg_dict)

    val_dataset = build_dataset('val', 'val', args)
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=utils.collate_fn,
    )

    from models.registry import MODULE_BUILD_FUNCS
    build_func = MODULE_BUILD_FUNCS.get(args.modelname)
    model, criterion, postprocessors = build_func(args)

    ckpt = torch.load(ckpt_path, map_location='cpu')
    state_dict = ckpt.get('model', ckpt.get('ema_model', ckpt))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  [WARN] Missing keys ({len(missing)}): {missing[:3]}{'...' if len(missing)>3 else ''}")

    model = model.to(device).eval()
    criterion.eval()

    evaluator = build_evaluator('val', args)

    for samples, info in val_loader:
        samples = samples.to(device)
        info = [
            {k: v.to(device) if not isinstance(v, str) else v for k, v in t.items()}
            for t in info
        ]
        strides = torch.stack([t['stride'] for t in info])
        video_durations = torch.stack([t['video_duration'] for t in info])
        feature_durations = torch.stack([t['feature_duration'] for t in info])
        offsets = torch.stack([t['offset'] for t in info])

        outputs = model(samples, info)
        results = postprocessors(
            outputs, video_durations, feature_durations, strides, offsets, args.duration_thresh
        )
        preds = {t['video_name']: out for t, out in zip(info, results)}
        evaluator.update(preds)

    evaluator.accumulate()
    evaluator.summarize()
    return evaluator


def extract_per_class_ap(evaluator, nms_mode, iou_target):
    """Return (dict class->AP, actual_iou) for the closest IoU to iou_target."""
    iou_range = evaluator.iou_range
    iou_idx = min(range(len(iou_range)), key=lambda i: abs(iou_range[i] - iou_target))
    actual_iou = iou_range[iou_idx]

    ap_values = np.array(evaluator.stats[nms_mode]['ap_values'])  # (num_valid_cls, num_iou)
    classes = evaluator.classes
    per_cls = {}
    for i, cls_name in enumerate(classes):
        per_cls[cls_name] = float(ap_values[i, iou_idx]) if i < len(ap_values) else 0.0
    return per_cls, actual_iou


# ─── Plotting helpers ────────────────────────────────────────────────────────

def _cls_color(cls):
    dur = ACTION_DURATIONS.get(cls, 0)
    return 'darkgreen' if dur >= DURATION_THRESHOLD else 'black'


def plot_single(classes, ap, name, output_path, iou_val):
    sorted_cls = sorted(classes, key=lambda c: ap.get(c, 0), reverse=True)
    x = np.arange(len(sorted_cls))
    colors = ['steelblue' if ACTION_DURATIONS.get(c, 0) >= DURATION_THRESHOLD else 'skyblue'
              for c in sorted_cls]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x, [100 * ap.get(c, 0) for c in sorted_cls], color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_cls, rotation=45, ha='right', fontsize=9)
    for tick, cls in zip(ax.get_xticklabels(), sorted_cls):
        tick.set_color(_cls_color(cls))

    mAP = np.mean(list(ap.values()))
    ax.axhline(100 * mAP, color='red', linestyle='--', linewidth=1,
               label=f'mAP={100*mAP:.2f}%')
    ax.set_ylabel(f'AP@{iou_val:.1f} (%)', fontsize=11)
    ax.set_title(
        f'Per-Class AP@{iou_val:.1f}: {name}\n'
        f'(dark blue = long ≥{DURATION_THRESHOLD}s; green x-labels = long actions)',
        fontsize=12
    )
    ax.legend(fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def plot_comparison(classes, ap_a, ap_b, name_a, name_b, delta, output_path, iou_val):
    sorted_cls = sorted(classes, key=lambda c: delta.get(c, 0), reverse=True)
    x = np.arange(len(sorted_cls))
    w = 0.35

    fig, axes = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [3, 1]})

    ax = axes[0]
    ax.bar(x - w/2, [100*ap_a.get(c, 0) for c in sorted_cls], w,
           label=name_a, color='steelblue', alpha=0.85)
    ax.bar(x + w/2, [100*ap_b.get(c, 0) for c in sorted_cls], w,
           label=name_b, color='tomato', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_cls, rotation=45, ha='right', fontsize=9)
    for tick, cls in zip(ax.get_xticklabels(), sorted_cls):
        tick.set_color(_cls_color(cls))
    ax.set_ylabel(f'AP@{iou_val:.1f} (%)', fontsize=11)
    ax.set_title(
        f'Per-Class AP@{iou_val:.1f}: {name_a} vs {name_b}\n'
        f'Sorted by Δ={name_a}−{name_b}. Green labels = long actions (≥{DURATION_THRESHOLD}s).',
        fontsize=12
    )
    ax.legend(fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)

    ax2 = axes[1]
    delta_vals = [100*delta.get(c, 0) for c in sorted_cls]
    ax2.bar(x, delta_vals,
            color=['steelblue' if d >= 0 else 'tomato' for d in delta_vals], alpha=0.85)
    ax2.axhline(0, color='black', linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sorted_cls, rotation=45, ha='right', fontsize=9)
    for tick, cls in zip(ax2.get_xticklabels(), sorted_cls):
        tick.set_color(_cls_color(cls))
    ax2.set_ylabel('Δ AP (%)', fontsize=11)
    ax2.set_title(f'Δ = {name_a} − {name_b}  (green labels = long ≥{DURATION_THRESHOLD}s)', fontsize=11)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def plot_duration_scatter(classes, delta, name_a, name_b, output_path, iou_val):
    durs = [ACTION_DURATIONS.get(c, 0) for c in classes]
    deltas = [100*delta.get(c, 0) for c in classes]
    colors = ['darkgreen' if d >= DURATION_THRESHOLD else 'darkorange' for d in durs]

    fig, ax = plt.subplots(figsize=(9, 6))
    for c, d, dt, col in zip(classes, durs, deltas, colors):
        ax.scatter(d, dt, color=col, s=80, zorder=3)
        ax.annotate(c, (d, dt), textcoords='offset points', xytext=(4, 2),
                    fontsize=7.5, color=col)

    ax.axhline(0, color='black', linewidth=1.4, linestyle='-', zorder=2,
               label='Δ = 0 (no difference)')
    ax.axvline(DURATION_THRESHOLD, color='purple', linewidth=1.6, linestyle=':',
               zorder=2, label=f'{DURATION_THRESHOLD}s boundary')

    if len(durs) > 2:
        z = np.polyfit(durs, deltas, 1)
        xline = np.linspace(min(durs), max(durs), 100)
        ax.plot(xline, np.poly1d(z)(xline), color='crimson', linewidth=2.0,
                linestyle='--', dashes=(6, 3), alpha=0.9, zorder=2,
                label=f'trend (slope={z[0]:.2f}%/s)')

    long_patch = mpatches.Patch(color='darkgreen', label=f'Long (≥{DURATION_THRESHOLD}s)')
    short_patch = mpatches.Patch(color='darkorange', label=f'Short (<{DURATION_THRESHOLD}s)')
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [long_patch, short_patch], fontsize=9)

    ax.set_xlabel('Mean Action Duration (s)', fontsize=11)
    ax.set_ylabel(f'Δ AP@{iou_val:.1f} (%) [{name_a} − {name_b}]', fontsize=11)
    ax.set_title(
        f'Global context benefit vs action duration\n'
        f'Positive Δ = {name_a} wins; negative = {name_b} wins',
        fontsize=12
    )
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


# ─── Table helpers ────────────────────────────────────────────────────────────

def print_summary_single(classes, ap, name, iou_val):
    sorted_cls = sorted(classes, key=lambda c: ap.get(c, 0), reverse=True)
    print(f"\n{'Class':<22} {'Dur(s)':>7}  {'AP@'+str(iou_val):>10}  {'Type':>6}")
    print('-' * 55)
    for c in sorted_cls:
        dur = ACTION_DURATIONS.get(c, 0)
        print(f"{c:<22} {dur:>7.1f}  {100*ap.get(c,0):>10.2f}  "
              f"{'Long' if dur>=DURATION_THRESHOLD else 'Short':>6}")
    long_cls = [c for c in classes if ACTION_DURATIONS.get(c, 0) >= DURATION_THRESHOLD]
    short_cls = [c for c in classes if ACTION_DURATIONS.get(c, 0) < DURATION_THRESHOLD]
    print(f"\n  mAP overall : {100*np.mean(list(ap.values())):.3f}%")
    print(f"  mAP Long    : {100*np.mean([ap.get(c,0) for c in long_cls]):.3f}%")
    print(f"  mAP Short   : {100*np.mean([ap.get(c,0) for c in short_cls]):.3f}%")


def print_summary_comparison(classes, ap_a, ap_b, delta, name_a, name_b, iou_val):
    sorted_cls = sorted(classes, key=lambda c: delta.get(c, 0), reverse=True)
    hdr = (f"\n{'Class':<22} {'Dur':>5}  {name_a:>14}  {name_b:>14}  {'Δ':>8}  {'Type':>6}")
    print(hdr)
    print('-' * len(hdr))
    for c in sorted_cls:
        dur = ACTION_DURATIONS.get(c, 0)
        print(f"{c:<22} {dur:>5.1f}  {100*ap_a.get(c,0):>14.2f}  "
              f"{100*ap_b.get(c,0):>14.2f}  {100*delta.get(c,0):>+8.2f}  "
              f"{'Long' if dur>=DURATION_THRESHOLD else 'Short':>6}")

    long_cls = [c for c in classes if ACTION_DURATIONS.get(c, 0) >= DURATION_THRESHOLD]
    short_cls = [c for c in classes if ACTION_DURATIONS.get(c, 0) < DURATION_THRESHOLD]
    avg_long = np.mean([delta.get(c, 0) for c in long_cls]) if long_cls else 0
    avg_short = np.mean([delta.get(c, 0) for c in short_cls]) if short_cls else 0
    print(f"\n  Avg Δ  Long  actions (n={len(long_cls):2d}): {100*avg_long:+.3f}%")
    print(f"  Avg Δ  Short actions (n={len(short_cls):2d}): {100*avg_short:+.3f}%")
    supported = avg_long > avg_short
    print(f"  Hypothesis (long > short benefit): {'SUPPORTED ✓' if supported else 'NOT supported ✗'}")
    return avg_long, avg_short


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    config_a = load_config_from_ckpt_dir(args.ckpt_a, args.config_a)
    eval_a = run_eval(args.ckpt_a, config_a, args.device, args.num_workers, args.nms_mode)
    classes = eval_a.classes

    ap_a, iou_val = extract_per_class_ap(eval_a, args.nms_mode, args.iou_target)

    def safe_name(s):
        return s.replace(' ', '_').replace('/', '-').replace('(', '').replace(')', '')

    # ── Single-model mode ──
    if args.ckpt_b is None:
        prefix = safe_name(args.name_a)

        print(f"\n{'='*60}")
        print(f"  Single-model Per-Class AP@{iou_val:.1f} — {args.name_a}")
        print_summary_single(classes, ap_a, args.name_a, iou_val)

        result_data = {
            'name_a': args.name_a,
            'ckpt_a': args.ckpt_a,
            'nms_mode': args.nms_mode,
            'iou_target': iou_val,
            'mAP_a': eval_a.stats[args.nms_mode]['mAP'],
            'per_class_ap_a': {c: float(v) for c, v in ap_a.items()},
            'action_durations': ACTION_DURATIONS,
        }
        with open(os.path.join(args.output_dir, f'{prefix}_per_class_ap_results.json'), 'w') as f:
            json.dump(result_data, f, indent=2)

        plot_single(
            classes, ap_a, args.name_a,
            os.path.join(args.output_dir, f'{prefix}_per_class_ap.png'),
            iou_val,
        )

        # Full IoU table
        iou_range = eval_a.iou_range
        full_table = {}
        for iou in iou_range:
            ap, _ = extract_per_class_ap(eval_a, args.nms_mode, iou)
            full_table[f'iou_{iou:.1f}'] = {'ap_a': {c: float(v) for c, v in ap.items()}}
        with open(os.path.join(args.output_dir, f'{prefix}_per_class_ap_all_iou.json'), 'w') as f:
            json.dump(full_table, f, indent=2)
        print(f"\nDone. Results in: {args.output_dir}/")
        return

    # ── Comparison mode ──
    prefix = f"{safe_name(args.name_a)}_vs_{safe_name(args.name_b)}"

    config_b = load_config_from_ckpt_dir(args.ckpt_b, args.config_b)
    eval_b = run_eval(args.ckpt_b, config_b, args.device, args.num_workers, args.nms_mode)
    ap_b, _ = extract_per_class_ap(eval_b, args.nms_mode, args.iou_target)
    delta = {c: ap_a.get(c, 0) - ap_b.get(c, 0) for c in classes}

    print(f"\n{'='*60}")
    print(f"  Comparison Per-Class AP@{iou_val:.1f}: {args.name_a} vs {args.name_b}")
    avg_long, avg_short = print_summary_comparison(
        classes, ap_a, ap_b, delta, args.name_a, args.name_b, iou_val
    )

    result_data = {
        'name_a': args.name_a,
        'name_b': args.name_b,
        'ckpt_a': args.ckpt_a,
        'ckpt_b': args.ckpt_b,
        'nms_mode': args.nms_mode,
        'iou_target': iou_val,
        'mAP_a': eval_a.stats[args.nms_mode]['mAP'],
        'mAP_b': eval_b.stats[args.nms_mode]['mAP'],
        'per_class_ap_a': {c: float(v) for c, v in ap_a.items()},
        'per_class_ap_b': {c: float(v) for c, v in ap_b.items()},
        'delta': {c: float(v) for c, v in delta.items()},
        'avg_delta_long_actions': float(avg_long),
        'avg_delta_short_actions': float(avg_short),
        'action_durations': ACTION_DURATIONS,
    }
    with open(os.path.join(args.output_dir, f'{prefix}_per_class_ap_results.json'), 'w') as f:
        json.dump(result_data, f, indent=2)

    plot_comparison(
        classes, ap_a, ap_b, args.name_a, args.name_b, delta,
        os.path.join(args.output_dir, f'{prefix}_per_class_ap_bars.png'),
        iou_val,
    )
    plot_duration_scatter(
        classes, delta, args.name_a, args.name_b,
        os.path.join(args.output_dir, f'{prefix}_duration_vs_delta.png'),
        iou_val,
    )

    # Full IoU table
    iou_range = eval_a.iou_range
    full_table = {}
    for iou in iou_range:
        a, _ = extract_per_class_ap(eval_a, args.nms_mode, iou)
        b, _ = extract_per_class_ap(eval_b, args.nms_mode, iou)
        full_table[f'iou_{iou:.1f}'] = {
            'ap_a': {c: float(v) for c, v in a.items()},
            'ap_b': {c: float(v) for c, v in b.items()},
            'delta': {c: float(a.get(c,0)-b.get(c,0)) for c in classes},
        }
    with open(os.path.join(args.output_dir, f'{prefix}_per_class_ap_all_iou.json'), 'w') as f:
        json.dump(full_table, f, indent=2)
    print(f"\nDone. Results in: {args.output_dir}/")


if __name__ == '__main__':
    main()
