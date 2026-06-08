"""
Convergence curve comparison across experiments.

Usage:
    python plot_convergence.py \
        --logs logs/thumos14-digit/log.txt \
                logs/thumos14-digit_prebimamba2_1_without_alpha/log.txt \
                logs/thumos14-digit_L2G_bimamba2_gatedconv_enc_layers6/log.txt \
        --names "DiGIT" "PreBiMamba2-DiGIT" "L2G-BiMamba2-DiGIT" \
        --output_dir analysis_results/convergence
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']


def parse_log(log_path):
    """
    Parse a training log file.
    Returns (train_list, val_list).

    Each line is a JSON dict.  Evaluation lines (every eval_interval epochs)
    carry both train/loss AND test/mAP_nms -- so we extract both from the
    same line instead of using an if-elif that drops one side.
    """
    train, val = [], []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Skip summary lines (no epoch key) and out-of-range epochs
            if 'epoch' not in d:
                continue

            ep = d['epoch']

            # Training data (present in every epoch line)
            if 'train/loss' in d:
                train.append({
                    'epoch': ep,
                    'loss':  d['train/loss'],
                    'lr':    d.get('train/lr', None),
                })

            # Validation data (present only on eval-interval epochs)
            # Prefer EMA mAP when available (paper reports EMA results)
            mAP_key = None
            for candidate in ('ema_test/mAP_nms', 'test/mAP_nms'):
                if candidate in d:
                    mAP_key = candidate
                    break
            if mAP_key:
                val.append({
                    'epoch': ep,
                    'mAP':   d[mAP_key],
                    'is_ema': mAP_key.startswith('ema_test'),
                })

    train.sort(key=lambda x: x['epoch'])
    val.sort(key=lambda x: x['epoch'])
    return train, val


def smooth(values, window=3):
    """Simple moving average for smoothing noisy loss curves."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window // 2), mode='edge')
    return np.convolve(padded, kernel, mode='valid')[:len(values)]


def _filter_epochs(data, max_epoch=80):
    """Keep only data points with epoch <= max_epoch (inclusive, 0-indexed)."""
    if isinstance(data[0], dict):
        return [d for d in data if d['epoch'] <= max_epoch]
    # For lists of epoch values
    return data


def plot_loss(all_train, names, output_path, smooth_window=3, max_epoch=80):
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (train, name) in enumerate(zip(all_train, names)):
        train = _filter_epochs(train, max_epoch)
        if not train:
            continue
        epochs = [d['epoch'] for d in train]
        losses = [d['loss'] for d in train]
        color = COLORS[i % len(COLORS)]
        # raw (faint)
        ax.plot(epochs, losses, color=color, alpha=0.25, linewidth=1)
        # smoothed
        ax.plot(epochs, smooth(losses, smooth_window),
                color=color, linewidth=2, marker=MARKERS[i % len(MARKERS)],
                markevery=max(1, len(epochs)//10), markersize=5, label=name)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Training Loss', fontsize=12)
    ax.set_title('Training Loss', fontsize=13)
    ax.set_xlim(0, max_epoch)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')
    plt.close()


def plot_map(all_val, names, output_path, max_epoch=80):
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (val, name) in enumerate(zip(all_val, names)):
        val = _filter_epochs(val, max_epoch)
        if not val:
            continue
        epochs = [d['epoch'] for d in val]
        maps   = [100 * d['mAP'] for d in val]
        color  = COLORS[i % len(COLORS)]
        ax.plot(epochs, maps, color=color, linewidth=2,
                marker=MARKERS[i % len(MARKERS)], markersize=6, label=name)
        # mark best
        best_idx = int(np.argmax(maps))
        ax.annotate(f'{maps[best_idx]:.2f}',
                    (epochs[best_idx], maps[best_idx]),
                    textcoords='offset points', xytext=(4, 4),
                    fontsize=8, color=color, fontweight='bold')

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('mAP (%)', fontsize=12)
    ax.set_title('Validation mAP', fontsize=13)
    ax.set_xlim(0, max_epoch)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')
    plt.close()


def plot_combined(all_train, all_val, names, output_path, smooth_window=3, max_epoch=80):
    """Loss + mAP side by side in one figure."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    ax_loss, ax_map = axes

    for i, (train, val, name) in enumerate(zip(all_train, all_val, names)):
        color = COLORS[i % len(COLORS)]
        marker = MARKERS[i % len(MARKERS)]

        # Loss
        train = _filter_epochs(train, max_epoch)
        if train:
            epochs = [d['epoch'] for d in train]
            losses = [d['loss'] for d in train]
            ax_loss.plot(epochs, losses, color=color, alpha=0.2, linewidth=1)
            ax_loss.plot(epochs, smooth(losses, smooth_window),
                         color=color, linewidth=2,
                         marker=marker, markevery=max(1, len(epochs)//10),
                         markersize=5, label=name)

        # mAP
        val = _filter_epochs(val, max_epoch)
        if val:
            epochs_v = [d['epoch'] for d in val]
            maps = [100 * d['mAP'] for d in val]
            ax_map.plot(epochs_v, maps, color=color, linewidth=2,
                        marker=marker, markersize=6, label=name)
            best_idx = int(np.argmax(maps))
            ax_map.annotate(f'{maps[best_idx]:.2f}',
                            (epochs_v[best_idx], maps[best_idx]),
                            textcoords='offset points', xytext=(4, 4),
                            fontsize=8, color=color, fontweight='bold')

    ax_loss.set_xlabel('Epoch', fontsize=12)
    ax_loss.set_ylabel('Training Loss', fontsize=12)
    ax_loss.set_title('Training Loss', fontsize=13)
    ax_loss.set_xlim(0, max_epoch)
    ax_loss.legend(fontsize=10)
    ax_loss.grid(alpha=0.3)

    ax_map.set_xlabel('Epoch', fontsize=12)
    ax_map.set_ylabel('mAP (%)', fontsize=12)
    ax_map.set_title('Validation mAP', fontsize=13)
    ax_map.set_xlim(0, max_epoch)
    ax_map.legend(fontsize=10)
    ax_map.grid(alpha=0.3)

    plt.suptitle('Training Loss and Validation mAP Curves', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')
    plt.close()


def print_summary(all_train, all_val, names, max_epoch=80):
    print(f"\n{'Experiment':<40} {'Epochs':>6}  {'Final Loss':>10}  {'Best mAP':>9}  {'Best Ep':>7}")
    print('-' * 80)
    for train, val, name in zip(all_train, all_val, names):
        train = _filter_epochs(train, max_epoch)
        val = _filter_epochs(val, max_epoch)
        n_ep = len(train)
        final_loss = train[-1]['loss'] if train else float('nan')
        if val:
            maps = [d['mAP'] for d in val]
            best_map = max(maps)
            best_ep  = val[int(np.argmax(maps))]['epoch']
        else:
            best_map, best_ep = float('nan'), -1
        print(f'{name:<40} {n_ep:>6}  {final_loss:>10.4f}  {100*best_map:>9.2f}%  {best_ep:>7}')


def safe_tag(name):
    return name.replace(' ', '_').replace('/', '-').replace('(', '').replace(')', '')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs', nargs='+', required=True,
                        help='Paths to log.txt files')
    parser.add_argument('--names', nargs='+', required=True,
                        help='Display names (same order as --logs)')
    parser.add_argument('--output_dir', default='analysis_results/convergence')
    parser.add_argument('--smooth', default=3, type=int,
                        help='Moving average window for loss curve')
    parser.add_argument('--max_epoch', default=79, type=int,
                        help='Maximum epoch to plot (inclusive, 0-indexed)')
    args = parser.parse_args()

    assert len(args.logs) == len(args.names), \
        f"--logs ({len(args.logs)}) and --names ({len(args.names)}) must have the same length"

    os.makedirs(args.output_dir, exist_ok=True)

    all_train, all_val = [], []
    for log_path, name in zip(args.logs, args.names):
        train, val = parse_log(log_path)
        all_train.append(train)
        all_val.append(val)
        n_train_in_range = len([d for d in train if d['epoch'] <= args.max_epoch])
        n_val_in_range   = len([d for d in val   if d['epoch'] <= args.max_epoch])
        print(f'{name}: {len(train)} total train epochs, '
              f'{len(val)} total val points')

    print_summary(all_train, all_val, args.names, max_epoch=args.max_epoch)

    tag = '_vs_'.join(safe_tag(n) for n in args.names)

    plot_loss(all_train, args.names,
              os.path.join(args.output_dir, f'{tag}_loss.png'),
              smooth_window=args.smooth, max_epoch=args.max_epoch)

    plot_map(all_val, args.names,
             os.path.join(args.output_dir, f'{tag}_mAP.png'),
             max_epoch=args.max_epoch)

    plot_combined(all_train, all_val, args.names,
                  os.path.join(args.output_dir, f'{tag}_combined.png'),
                  smooth_window=args.smooth, max_epoch=args.max_epoch)

    print(f'\nDone. Results in: {args.output_dir}/')


if __name__ == '__main__':
    main()
