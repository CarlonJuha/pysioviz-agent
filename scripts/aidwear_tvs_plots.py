"""
Verification plots for the TVS TCN evaluation on AidWear (scripts/aidwear_tvs_eval.py, run first).

Per trial and TVS-matched activity: 8 s windows of the insole total force (with the contact threshold) and the TVS
class probabilities per foot, reference insole events as vertical lines and TVS events as markers; misses and extra
detections are flagged. Also a window around every miss and extra, and summary figures of the timing error.

Inputs:
    <eval out>/events/<trial>_{reference,tvs}.csv   from aidwear_tvs_eval.py
    --probs DIR (optional)                           <trial>_prob.pkl = (det, t60, prob, valid60) for the
                                                     probability rows; without it those rows are left out

Writes <eval out>/plots/{examples,errors}/*.png, timing_error_hist.png and timing_error_vs_time.png.

Usage:
    python scripts/aidwear_tvs_plots.py <AidWear root> <eval out> [--probs DIR] [--tolerance-ms 250]
"""

import argparse
import json
import pickle
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aidwear_tvs_eval as E  # noqa: E402  (also stubs the pysioviz package)
from aidwear_insole_sync import insole_to_xsens  # noqa: E402
from pysioviz.gait_methods.base import merge_ranges  # noqa: E402
from pysioviz.gait_methods.compare import match_times  # noqa: E402

IC, TC = E.IC, E.TC
COLOR = {IC: '#257de0', TC: '#f47230'}  # validated categorical slots 1-2 (light)
INK, INK2, GRID, SCORED = '#191919', '#666666', '#e6e6e6', '#f2f2f2'
FORCE_INK = '#4d4d4d'
PROB_COL = {(IC, 'left'): 1, (TC, 'left'): 2, (IC, 'right'): 3, (TC, 'right'): 4}
SHORT = {IC: 'IC', TC: 'TC'}
WIN_S = 8.0

plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False,
})


def label_events(ref, det, ranges, tol):
    """Per (type, side): matched pairs, misses (reference in ranges, unmatched) and extras (detection in ranges,
    unmatched), with the same rules as compare_events."""
    inr = lambda x, rr: any(a <= x <= b for a, b in rr)  # noqa: E731
    wide = [(a - tol, b + tol) for a, b in ranges]
    out = {'pairs': [], 'miss': [], 'extra': []}
    for et in (IC, TC):
        for sd in E.SIDES:
            r = sorted(t for e, s, t in ref if e == et and s == sd and inr(t, wide))
            d = sorted(t for e, s, t in det if e == et and s == sd and inr(t, wide))
            m = match_times(r, d, tol)
            mr, md = {i for i, _, _ in m}, {j for _, j, _ in m}
            out['pairs'] += [(et, sd, r[i], d[j]) for i, j, _ in m if inr(r[i], ranges)]
            out['miss'] += [(et, sd, t) for i, t in enumerate(r) if i not in mr and inr(t, ranges)]
            out['extra'] += [(et, sd, t) for j, t in enumerate(d) if j not in md and inr(t, ranges)]
    return out


def plot_window(path, title, t0, t1, ti, force, thr, ref, det, labels, scored, probs):
    """One figure: per foot a force row (+ a probability row when probs are given)."""
    rows = []
    for sd in E.SIDES:
        rows.append(('force', sd))
        if probs is not None:
            rows.append(('prob', sd))
    heights = [3 if k == 'force' else 1.6 for k, _ in rows]
    fig, axes = plt.subplots(len(rows), 1, sharex=True, figsize=(11, 1.25 * sum(heights) + 1.0),
                             gridspec_kw={'height_ratios': heights, 'hspace': 0.12})
    miss = {(e, s, round(t, 4)) for e, s, t in labels['miss']}
    extra = {(e, s, round(t, 4)) for e, s, t in labels['extra']}
    in_win = lambda t: t0 <= t <= t1  # noqa: E731
    for ax, (kind, sd) in zip(axes, rows):
        for a, b, name in scored:
            if b > t0 and a < t1:
                ax.axvspan(max(a, t0), min(b, t1), color=SCORED, lw=0, zorder=0)
        for e, s, t in ref:
            if s == sd and in_win(t):
                ax.axvline(t, color=COLOR[e], lw=1.2, ls='-' if e == IC else (0, (4, 2)), zorder=2)
        if kind == 'force':
            m = (ti >= t0 - 0.2) & (ti <= t1 + 0.2)
            ax.plot(ti[m], force[sd][m], color=FORCE_INK, lw=1.4, zorder=3)
            th = np.broadcast_to(thr[sd], ti.shape)
            ax.plot(ti[m], th[m], color=INK2, lw=0.9, ls=':', zorder=3)
            th_end = float(th[m][-1]) if m.any() else float(np.median(th))
            ax.text(t1, th_end, f' threshold {th_end:.0f} N', color=INK2, va='center', ha='left', fontsize=8,
                    clip_on=False)
            top = max(float(np.nanmax(force[sd][m])) if m.any() else 1.0, th_end * 2)
            ax.set_ylim(-0.04 * top, top * 1.28)
            ymark = top * 1.13
            for e, s, t in det:
                if s == sd and in_win(t):
                    key = (e, s, round(t, 4))
                    ax.plot(t, ymark, marker='v' if e == IC else '^', ms=8, color=COLOR[e], mec='white', mew=1.5,
                            zorder=5)
                    if key in extra:
                        ax.annotate('extra', (t, ymark), xytext=(0, 9), textcoords='offset points', ha='center',
                                    fontsize=8, color=INK, fontweight='bold')
            for e, s, t in labels['miss']:
                if s == sd and in_win(t):
                    ax.plot(t, ymark, marker='x', ms=8, mew=2, color=INK, zorder=5)
                    ax.annotate(f'missed {SHORT[e]}', (t, ymark), xytext=(0, -16), textcoords='offset points',
                                ha='center', fontsize=8, color=INK, fontweight='bold')
            ax.set_ylabel(f'{sd} force (N)')
        else:
            det_, t60, prob, valid60 = probs
            m = (t60 >= t0 - 0.2) & (t60 <= t1 + 0.2)
            for e in (IC, TC):
                ax.plot(t60[m], prob[m, PROB_COL[(e, sd)]], color=COLOR[e], lw=1.4,
                        ls='-' if e == IC else (0, (4, 2)), zorder=3)
            ax.axhline(0.5, color=INK2, lw=0.9, ls=':', zorder=3)
            ax.set_ylim(-0.05, 1.08)
            ax.set_yticks([0, 0.5, 1])
            ax.set_ylabel(f'{sd} TVS prob.')
    for a, b, name in scored:
        if b > t0 and a < t1:
            axes[0].text(max(a, t0) + 0.05, 1.0, name, transform=axes[0].get_xaxis_transform(), va='top',
                         fontsize=8, color=INK2)
    axes[-1].set_xlim(t0, t1)
    axes[-1].set_xlabel('time since trial start (s)')
    handles = [
        Line2D([], [], color=COLOR[IC], lw=1.2, label='insole IC (reference)'),
        Line2D([], [], color=COLOR[TC], lw=1.2, ls=(0, (4, 2)), label='insole TC (reference)'),
        Line2D([], [], color=COLOR[IC], marker='v', ls='', ms=8, label='TVS IC'),
        Line2D([], [], color=COLOR[TC], marker='^', ls='', ms=8, label='TVS TC'),
        Line2D([], [], color=INK, marker='x', ls='', ms=8, mew=2, label='missed reference event'),
        Line2D([], [], color=FORCE_INK, lw=1.4, label='insole total force'),
        Patch(color=SCORED, label='scored activity'),
    ]
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - 0.75 / h)
    fig.legend(handles=handles, loc='upper center', ncol=7, fontsize=8, bbox_to_anchor=(0.5, 1 - 0.3 / h))
    fig.suptitle(title, y=1 - 0.05 / h, fontsize=10, color=INK)
    fig.savefig(path, dpi=110, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', type=Path)
    ap.add_argument('eval_out', type=Path)
    ap.add_argument('--probs', type=Path, default=None)
    ap.add_argument('--tolerance-ms', type=float, default=250.0)
    ap.add_argument('--alternation', choices=('maxprob', 'none'), default='maxprob',
                    help='as in aidwear_tvs_eval.py')
    ap.add_argument('--examples-per-activity', type=int, default=2)
    ap.add_argument('--max-error-windows', type=int, default=40, help='per trial')
    args = ap.parse_args()
    tol = args.tolerance_ms / 1000.0
    out = args.eval_out / 'plots'
    for old in out.glob('*/*.png'):
        old.unlink()
    for sub in ('examples', 'errors'):
        (out / sub).mkdir(parents=True, exist_ok=True)

    amap = json.loads((args.root / 'annotation_trial_map.json').read_text())
    quiet = {}
    for ann, trials in amap.items():
        if len(trials) == 1:
            quiet.setdefault(trials[0].split('/')[1], []).extend(E.quiet_standing_forces(args.root / trials[0]))
    body_weight = {s: float(np.median(v)) for s, v in quiet.items() if len(v) >= 5}

    errors = []  # (activity, event, trial, ref time, error s)
    for ann, trials in sorted(amap.items()):
        if len(trials) != 1:
            continue
        trial = args.root / trials[0]
        name = trials[0].replace('raw/', '').replace('/', '_')
        sync = json.loads((trial / 'insoles_sync.json').read_text())
        if sync.get('status') != 'ok':
            continue
        ref, valid, thr = E.insole_reference(trial, sync, body_weight.get(trials[0].split('/')[1]))
        det = E.read_tvs_events(args.eval_out / 'events' / f'{name}_tvs.csv')
        if args.alternation == 'maxprob':
            det = E.alternate(det)
        det = [(e, s, t) for e, s, t, _ in det]
        toa, force, _ = E.load_insole_force(trial)
        ti = insole_to_xsens(toa, sync)
        probs = None
        if args.probs is not None and (args.probs / f'{name}_prob.pkl').exists():
            probs = pickle.loads((args.probs / f'{name}_prob.pkl').read_bytes())
        acts = E.activities(args.root / ann)
        # plot on time since trial start (first insole sample)
        o = float(ti[0])
        ti = ti - o
        ref = [(e, s, t - o) for e, s, t in ref]
        det = [(e, s, t - o) for e, s, t in det]
        valid = [(a - o, b - o) for a, b in valid]
        acts = [(l, a - o, b - o) for l, a, b in acts]
        if probs is not None:
            probs = (probs[0], probs[1] - o, probs[2], probs[3])

        scored, all_labels = [], {'pairs': [], 'miss': [], 'extra': []}
        for label in sorted({a[0] for a in acts if E.TVS_MATCH.get(a[0]) == 'TVS'}):
            rng = E.intersect(merge_ranges([(a0, a1) for l, a0, a1 in acts if l == label]), valid)
            if not rng:
                continue
            lab = label_events(ref, det, rng, tol)
            for k in all_labels:
                all_labels[k] += lab[k]
            scored += [(a, b, label) for a, b in rng]
            errors += [(label, e, name, r, d - r) for e, s, r, d in lab['pairs']]
            # examples: windows from the longest scored stretches of this activity
            for i, (a, b) in enumerate(sorted(rng, key=lambda r: r[0] - r[1])[:args.examples_per_activity]):
                c = 0.5 * (a + b)
                t0 = max(a - 1.0, c - WIN_S / 2) if b - a < WIN_S else c - WIN_S / 2
                plot_window(out / 'examples' / f'{name}_{label.replace(" ", "")}_{i + 1}.png',
                            f'{name} · {label} · example {i + 1}', t0, t0 + WIN_S, ti, force, thr, ref, det, lab,
                            [(a, b, label)], probs)
            print(f'{name} {label}: {len(lab["pairs"])} matched, {len(lab["miss"])} missed, '
                  f'{len(lab["extra"])} extra', flush=True)

        # error windows: one per miss / extra, merged when close together
        flags = sorted([(t, 'missed') for _, _, t in all_labels['miss']] +
                       [(t, 'extra') for _, _, t in all_labels['extra']])
        centres = []
        for t, kind in flags:
            if centres and t - centres[-1][0] < WIN_S / 2:
                centres[-1][1].add(kind)
            else:
                centres.append((t, {kind}))
        for t, kinds in centres[:args.max_error_windows]:
            plot_window(out / 'errors' / f'{name}_{t:07.1f}s_{"+".join(sorted(kinds))}.png',
                        f'{name} · {" + ".join(sorted(kinds))} near {t:.1f} s', t - WIN_S / 2, t + WIN_S / 2, ti,
                        force, thr, ref, det, all_labels, scored, probs)

    # timing error histograms: activity rows x event columns
    labels = [l for l in E.TVS_MATCH if E.TVS_MATCH[l] == 'TVS' and any(e[0] == l for e in errors)]
    fig, axes = plt.subplots(len(labels), 2, sharex=True, figsize=(9, 1.6 * len(labels) + 0.8),
                             gridspec_kw={'hspace': 0.35, 'wspace': 0.18})
    bins = np.arange(-tol * 1000, tol * 1000 + 1, 10)
    for i, l in enumerate(labels):
        for j, et in enumerate((IC, TC)):
            ax = axes[i, j]
            e = np.array([x[4] for x in errors if x[0] == l and x[1] == et]) * 1000
            ax.hist(e, bins=bins, color=COLOR[et], edgecolor='white', linewidth=0.5)
            ax.axvline(0, color=INK2, lw=0.8)
            if len(e):
                ax.text(0.99, 0.92, f'n {len(e)}\nbias {e.mean():+.0f} ms\nMAE {np.abs(e).mean():.0f} ms',
                        transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(l, fontsize=9)
            if i == 0:
                ax.set_title(f'{SHORT[et]}: TVS − insole', fontsize=10, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel('timing error (ms)')
    fig.savefig(out / 'timing_error_hist.png', dpi=110, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # timing error against time in the trial (drift check), small multiples per trial
    trial_names = sorted({x[2] for x in errors})
    ncol = 3
    nrow = int(np.ceil(len(trial_names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, sharey=True, figsize=(12, 2.2 * nrow + 0.6), squeeze=False,
                             gridspec_kw={'hspace': 0.5, 'wspace': 0.08})
    for ax, tn in zip(axes.flat, trial_names):
        for et, mk in ((IC, 'o'), (TC, 's')):
            pts = np.array([(x[3], x[4] * 1000) for x in errors if x[2] == tn and x[1] == et])
            if len(pts):
                tm = (pts[:, 0] - pts[:, 0].min()) / 60
                ax.plot(tm, pts[:, 1], marker=mk, ls='', ms=3, color=COLOR[et], alpha=0.6, mec='none')
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(tn, fontsize=9, color=INK)
    for ax in axes.flat[len(trial_names):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('error (ms)')
    for ax in axes[-1]:
        ax.set_xlabel('time since first event (min)')
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - 0.5 / h)
    fig.legend(handles=[Line2D([], [], color=COLOR[IC], marker='o', ls='', label='IC: TVS − insole'),
                        Line2D([], [], color=COLOR[TC], marker='s', ls='', label='TC: TVS − insole')],
               loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1 - 0.05 / h))
    fig.savefig(out / 'timing_error_vs_time.png', dpi=110, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('plots in', out)


if __name__ == '__main__':
    sys.exit(main())
