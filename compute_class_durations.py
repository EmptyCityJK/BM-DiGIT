"""
Compute per-class action duration statistics from THUMOS14 annotations.

Usage:
    python compute_class_durations.py \
        --ann data/thumos14/thumos14.json \
        --subset test \
        --out analysis_results/class_durations.json
"""

import argparse
import json
import os
from collections import defaultdict


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ann', default='data/thumos14/thumos14.json',
                   help='THUMOS14 annotation JSON.')
    p.add_argument('--subset', default=None,
                   help='Optional subset filter (e.g. "test", "val"). Default: all.')
    p.add_argument('--out', default='analysis_results/class_durations.json',
                   help='Output JSON path.')
    p.add_argument('--threshold', type=float, default=5.0,
                   help='Short/Long split threshold in seconds.')
    return p.parse_args()


def percentile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main():
    args = get_args()
    with open(args.ann) as f:
        data = json.load(f)

    db = data['database']
    per_class = defaultdict(list)  # class -> [duration, ...]

    for vid, info in db.items():
        if args.subset and info.get('subset') != args.subset:
            continue
        for ann in info.get('annotations', []):
            seg = ann['segment']
            dur = float(seg[1]) - float(seg[0])
            if dur <= 0:
                continue
            per_class[ann['label']].append(dur)

    stats = {}
    for cls, durs in per_class.items():
        durs_sorted = sorted(durs)
        n = len(durs)
        mean = sum(durs) / n
        median = percentile(durs, 50)
        stats[cls] = {
            'count':  n,
            'mean':   round(mean, 3),
            'median': round(median, 3),
            'min':    round(durs_sorted[0], 3),
            'max':    round(durs_sorted[-1], 3),
            'p25':    round(percentile(durs, 25), 3),
            'p75':    round(percentile(durs, 75), 3),
            'total':  round(sum(durs), 2),
        }

    sorted_classes = sorted(stats.items(), key=lambda kv: kv[1]['mean'])

    print(f"\nSubset: {args.subset or 'ALL'}   classes: {len(stats)}\n")
    print(f"{'Class':<22} {'N':>5} {'Mean':>7} {'Med':>7} {'Min':>6} {'Max':>7} "
          f"{'P25':>6} {'P75':>6} {'Type':>6}")
    print('-' * 80)
    for cls, s in sorted_classes:
        kind = 'Long' if s['mean'] >= args.threshold else 'Short'
        print(f"{cls:<22} {s['count']:>5d} {s['mean']:>7.2f} {s['median']:>7.2f} "
              f"{s['min']:>6.2f} {s['max']:>7.2f} {s['p25']:>6.2f} {s['p75']:>6.2f} "
              f"{kind:>6}")

    long_cls = [c for c, s in stats.items() if s['mean'] >= args.threshold]
    short_cls = [c for c, s in stats.items() if s['mean'] < args.threshold]
    print(f"\n  Long  (>= {args.threshold}s, n={len(long_cls):2d}): {sorted(long_cls)}")
    print(f"  Short (<  {args.threshold}s, n={len(short_cls):2d}): {sorted(short_cls)}")

    print("\nACTION_DURATIONS = {")
    for cls, s in sorted_classes:
        print(f"    {repr(cls):<22}: {s['mean']:>5.1f},")
    print("}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({
            'subset': args.subset,
            'threshold': args.threshold,
            'per_class': dict(sorted_classes),
            'long_classes': sorted(long_cls),
            'short_classes': sorted(short_cls),
        }, f, indent=2)
    print(f"\nSaved: {args.out}")


if __name__ == '__main__':
    main()
