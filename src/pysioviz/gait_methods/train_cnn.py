"""
Train the tiny gait event CNN on a session's manual gait annotations.

Activities (annotations_tasks.hdf5 / annotations.hdf5) are grouped into task executions: per
activity track, activities separated by more than --gap-s seconds start a new execution. Executions
containing manual gait events are the annotated data. For tasks annotated in more than one execution,
--leave-out second (default) holds out every execution after the first one as the test set and trains
on all other annotated executions; --leave-out first does the opposite; --leave-out none trains on
everything (for a model to annotate the rest of the session).

Annotators usually mark the steps of the task itself and skip transition steps before and after it,
so the loss and the scoring only cover each execution's annotated span: from its first to its last
manual event (+- --span-pad-s). Signal around the span is still used as network context.

Only manual and corrected events are used as targets (events accepted unchanged from a method layer
are copies of an algorithm). The model, its input normalisation and the split are exported to an .npz
file that the PysioViz-Gait "Gait CNN (trained model)" method runs with numpy.

Usage (needs PyTorch: uv sync --extra cnn-train), or the "Train new model" button in the Auto Annotation pane:
    uv run python -m pysioviz.gait_methods.train_cnn --session <session dir> [--out model.npz]
    uv run python scripts/train_gait_cnn.py --session <session dir>   (same)
"""

import argparse
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch import nn

from pysioviz.gait_methods.base import SIDES, merge_ranges
from pysioviz.gait_methods.cnn import (
    FEATURE_SETS,
    MODELS_DIR,
    OUTPUT_EVENTS,
    GaitCnnModel,
    cnn_features,
    decode_peaks,
    fractional_toa,
)
from pysioviz.gait_methods.compare import EVENT_SHORT, compare_events
from pysioviz.gait_methods.layers import SOURCE_CORRECTED, SOURCE_MANUAL, source_kind
from pysioviz.gait_methods.xsens_data import XsensGaitData, find_mvn_file

LEGACY_EVENT_NAMES = {'heel_strike': 'initial_contact', 'toe_off': 'terminal_contact'}
EventTuple = Tuple[str, str, float]


# ------------------------------------------------------------------ data


@dataclass
class Execution:
    track: int
    task: str
    ordinal: int  # 1-based execution number of this task
    start_toa_s: float
    end_toa_s: float
    labels: List[str]
    events: List[EventTuple] = field(default_factory=list)
    split: str = ''  # 'train', 'test' or '' (not annotated)

    @property
    def name(self) -> str:
        return f'{self.task} #{self.ordinal}'

    def annotated_span(self, pad_s: float) -> Tuple[float, float]:
        """First to last manual event of the execution, padded."""
        times = [t for _, _, t in self.events]
        return min(times) - pad_s, max(times) + pad_s


def _decode(v) -> str:
    return v.decode('utf-8') if isinstance(v, bytes) else str(v)


def load_manual_events(path: str) -> List[EventTuple]:
    with h5py.File(path, 'r') as f:
        data = f['gait_events'][:]
    has_source = 'source' in (data.dtype.names or ())
    events = []
    for row in data:
        source = _decode(row['source']) if has_source else SOURCE_MANUAL
        if source_kind(source) not in (SOURCE_MANUAL, SOURCE_CORRECTED):
            continue
        event_type = LEGACY_EVENT_NAMES.get(_decode(row['event']), _decode(row['event']))
        events.append((event_type, _decode(row['side']), float(row['toa_s'])))
    return events


def load_executions(path: str, gap_s: float) -> List[Execution]:
    with h5py.File(path, 'r') as f:
        ds = f['annotations']
        data = ds[:]
        names = json.loads(_decode(ds.attrs['track_names'])) if 'track_names' in ds.attrs else []
    track_field = 'track' if 'track' in data.dtype.names else None
    rows = sorted(data, key=lambda r: float(r['task_start']))
    executions: List[Execution] = []
    for track in sorted({int(r[track_field]) if track_field else 0 for r in rows}):
        acts = [r for r in rows if (int(r[track_field]) if track_field else 0) == track]
        task = names[track] if track < len(names) else f'track {track}'
        groups: List[list] = []
        for r in acts:
            if groups and float(r['task_start']) - float(groups[-1][-1]['task_end']) <= gap_s:
                groups[-1].append(r)
            else:
                groups.append([r])
        for n, g in enumerate(groups, 1):
            executions.append(Execution(track, task, n, float(g[0]['task_start']), float(g[-1]['task_end']),
                                        [_decode(r['label']) for r in g]))
    return executions


def assign_split(executions: List[Execution], events: List[EventTuple], margin_s: float, leave_out: str,
                 min_events: int = 4):
    """Give each event to one execution (the one containing it, else the nearest within margin_s);
    executions with at least min_events events are annotated and get a train / test split."""
    for ex in executions:
        ex.events = []
    for ev in events:
        t = ev[2]
        dist = [max(ex.start_toa_s - t, t - ex.end_toa_s, 0.0) for ex in executions]
        best = int(np.argmin(dist)) if dist else -1
        if best >= 0 and dist[best] <= margin_s:
            executions[best].events.append(ev)
    by_task: Dict[int, List[Execution]] = {}
    for ex in executions:
        if len(ex.events) >= min_events:
            by_task.setdefault(ex.track, []).append(ex)
    for annotated in by_task.values():
        annotated.sort(key=lambda e: e.start_toa_s)
        for i, ex in enumerate(annotated):
            if leave_out == 'none' or len(annotated) == 1:
                ex.split = 'train'
            elif leave_out == 'second':
                ex.split = 'test' if i > 0 else 'train'
            else:  # first
                ex.split = 'test' if i == 0 else 'train'


def event_targets(toa: np.ndarray, events: List[EventTuple], side: str, sigma: float) -> np.ndarray:
    """(N, 2) Gaussian bumps (peak 1) around each event of one foot, channels OUTPUT_EVENTS."""
    y = np.zeros((len(toa), 2), dtype=np.float32)
    half = int(np.ceil(4 * sigma))
    for event_type, s, t in events:
        if s != side:
            continue
        c = OUTPUT_EVENTS.index(event_type)
        i = int(np.searchsorted(toa, t))
        if i <= 0 or i >= len(toa):
            continue
        pos = i - 1 + (t - toa[i - 1]) / (toa[i] - toa[i - 1])  # fractional index
        lo, hi = max(0, int(pos) - half), min(len(toa), int(pos) + half + 2)
        n = np.arange(lo, hi)
        y[lo:hi, c] = np.maximum(y[lo:hi, c], np.exp(-0.5 * ((n - pos) / sigma) ** 2))
    return y


# ------------------------------------------------------------------ model


class TinyGaitCNN(nn.Module):
    def __init__(self, c_in: int, width: int, kernel: int, dilations: Sequence[int]):
        super().__init__()
        layers = []
        c = c_in
        for d in dilations:
            layers.append(nn.Conv1d(c, width, kernel, dilation=d, padding=d * (kernel - 1) // 2))
            c = width
        self.convs = nn.ModuleList(layers)
        self.head = nn.Conv1d(width, len(OUTPUT_EVENTS), 1)
        self.dilations = list(dilations) + [1]

    def forward(self, x):
        for conv in self.convs:
            x = torch.relu(conv(x))
        return self.head(x)

    def export(self, prefix: str) -> Dict[str, np.ndarray]:
        out = {}
        for i, conv in enumerate(list(self.convs) + [self.head]):
            out[f'{prefix}_w{i}'] = conv.weight.detach().cpu().numpy()
            out[f'{prefix}_b{i}'] = conv.bias.detach().cpu().numpy()
        return out


def train_member(seed: int, feats: Dict[str, np.ndarray], targets: Dict[str, np.ndarray],
                 masks: Dict[str, np.ndarray], blocks: List[Tuple[str, int, int]], args) -> TinyGaitCNN:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_channels = len(FEATURE_SETS[args.features])
    model = TinyGaitCNN(n_channels, args.width, args.kernel, args.dilations)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    lengths = np.array([e - s for _, s, e in blocks], dtype=float)
    probs = lengths / lengths.sum()
    w = args.window
    for step in range(args.steps):
        xb = np.zeros((args.batch, n_channels, w), dtype=np.float32)
        yb = np.zeros((args.batch, 2, w), dtype=np.float32)
        mb = np.zeros((args.batch, 1, w), dtype=np.float32)
        for k in range(args.batch):
            side, b0, b1 = blocks[rng.choice(len(blocks), p=probs)]
            n = len(feats[side])
            # Window overlapping the block, with real signal around it as context
            lo = min(max(0, b0 - w // 2), n - w)
            hi = max(lo, min(n - w, b1 - w // 2))
            start = int(rng.integers(lo, hi + 1))
            x = feats[side][start:start + w].T.copy()
            x *= (1.0 + 0.1 * rng.standard_normal((x.shape[0], 1))).astype(np.float32)
            x += 0.05 * rng.standard_normal(x.shape).astype(np.float32)
            xb[k] = x
            yb[k] = targets[side][start:start + w].T
            idx = np.arange(start, start + w)
            mb[k, 0] = ((idx >= b0) & (idx < b1) & masks[side][start:start + w]).astype(np.float32)
        x_t, y_t, m_t = torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(mb)
        logits = model(x_t)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y_t, reduction='none')
        weight = (1.0 + args.pos_weight * y_t) * m_t
        loss = (bce * weight).sum() / weight.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, args.steps // 5) == 0:
            print(f'    seed {seed} step {step + 1}/{args.steps} loss {loss.item():.4f}', flush=True)
    return model.eval()


# ------------------------------------------------------------------ inference / evaluation


def predict_ranges(model: GaitCnnModel, data: XsensGaitData, feats_raw: Dict[str, np.ndarray],
                   valid: Dict[str, np.ndarray], ranges: List[Tuple[float, float]], threshold: float,
                   min_dist: int, context_s: float = 2.0) -> List[EventTuple]:
    toa = data.toa_s
    out: List[EventTuple] = []
    for side in SIDES:
        for lo, hi in ranges:
            i0, i1 = data.index_range(lo, hi, margin_s=context_s)
            seg_valid = valid[side][i0:i1]
            if seg_valid.sum() < 10:
                continue
            prob = model.predict(feats_raw[side][i0:i1])
            prob[~seg_valid] = 0.0
            for c, event_type in enumerate(OUTPUT_EVENTS):
                for pos in decode_peaks(prob[:, c], threshold, min_dist):
                    t = fractional_toa(toa, i0 + pos)
                    if lo <= t <= hi:
                        out.append((event_type, side, t))
    return out


def ranges_of(executions: List[Execution], margin_s: float) -> List[Tuple[float, float]]:
    return merge_ranges([(e.start_toa_s - margin_s, e.end_toa_s + margin_s) for e in executions])


def spans_of(executions: List[Execution], pad_s: float) -> List[Tuple[float, float]]:
    """Annotated spans (first to last manual event) of the executions."""
    return merge_ranges([e.annotated_span(pad_s) for e in executions if e.events])


def summary_line(name: str, stats) -> str:
    s = stats[-1]  # overall row
    ic = next(x for x in stats if x.event_type == 'initial_contact' and x.side == 'both')
    tc = next(x for x in stats if x.event_type == 'terminal_contact' and x.side == 'both')

    def ms(v):
        return f'{v * 1000:+6.1f}' if np.isfinite(v) else '     -'

    return (f'{name:28} ref {s.n_reference:4d} det {s.n_detected:4d}  P {s.precision:.3f} R {s.recall:.3f} '
            f'F1 {s.f1:.3f} | IC bias {ms(ic.mean_error_s)} MAE {ic.mae_s * 1000 if np.isfinite(ic.mae_s) else float("nan"):5.1f} '
            f'| TC bias {ms(tc.mean_error_s)} MAE {tc.mae_s * 1000 if np.isfinite(tc.mae_s) else float("nan"):5.1f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True, help='Session folder (mvn-analyze.hdf5, gait_events.hdf5, activities)')
    ap.add_argument('--events', help='Gait events HDF5 (default: <session>/gait_events.hdf5)')
    ap.add_argument('--activities', help='Activity annotations HDF5 (default: annotations_tasks.hdf5 or annotations.hdf5)')
    ap.add_argument('--out', help=f'Model file (default: <session>/{MODELS_DIR}/gait_cnn_<time>.npz)')
    ap.add_argument('--report', help='CSV with the test comparison (default: next to the model)')
    ap.add_argument('--leave-out', choices=('second', 'first', 'none'), default='second',
                    help='Held-out executions of tasks annotated more than once')
    ap.add_argument('--features', choices=tuple(FEATURE_SETS), default='all_imus',
                    help="Input channels: 'basic' (foot IMU, shank gyroscope, hip flexion) or 'all_imus' "
                         '(all seven Xsens trackers + both hip angles)')
    ap.add_argument('--gap-s', type=float, default=20.0, help='Gap that separates task executions')
    ap.add_argument('--margin-s', type=float, default=1.0, help='Margin around executions for assigning events')
    ap.add_argument('--span-pad-s', type=float, default=0.15,
                    help='Padding around the first / last manual event of an execution for the loss and scoring')
    ap.add_argument('--members', type=int, default=5, help='Ensemble size (models with different seeds)')
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--window', type=int, default=192, help='Training window in samples')
    ap.add_argument('--width', type=int, default=24)
    ap.add_argument('--kernel', type=int, default=7)
    ap.add_argument('--dilations', type=int, nargs='+', default=[1, 2, 4, 8])
    ap.add_argument('--sigma', type=float, default=2.0, help='Target bump width in samples')
    ap.add_argument('--pos-weight', type=float, default=10.0)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--tolerance-s', type=float, default=0.1, help='Matching tolerance for threshold tuning / evaluation')
    ap.add_argument('--min-distance-s', type=float, default=0.25)
    ap.add_argument('--threads', type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    session = Path(args.session)
    mvn = find_mvn_file(str(session))
    events_path = args.events or str(session / 'gait_events.hdf5')
    act_path = args.activities or next((str(session / n) for n in ('annotations_tasks.hdf5', 'annotations.hdf5')
                                        if (session / n).exists()), None)
    if not mvn or not act_path or not Path(events_path).exists():
        raise SystemExit('Need mvn-analyze.hdf5, activity annotations and gait_events.hdf5 in the session folder')

    events = load_manual_events(events_path)
    executions = load_executions(act_path, args.gap_s)
    assign_split(executions, events, args.margin_s, args.leave_out)
    train = [e for e in executions if e.split == 'train']
    test = [e for e in executions if e.split == 'test']
    print(f'{len(events)} manual/corrected events, {len(executions)} task executions, '
          f'{len(train)} train / {len(test)} test executions')
    for e in sorted(train + test, key=lambda e: (e.track, e.ordinal)):
        print(f'  {e.split:5} {e.name:24} {len(e.events):3d} events  {", ".join(dict.fromkeys(e.labels))}')
    n_outside = len(events) - sum(len(e.events) for e in executions if e.split)
    if n_outside > 0:
        print(f'  ({n_outside} events lie outside the annotated executions and are not used)')
    if not train:
        raise SystemExit('No annotated executions to train on')

    data = XsensGaitData(mvn)
    fs = data.sampling_rate_hz
    toa = data.toa_s
    feats_raw, valid, targets = {}, {}, {}
    train_events = [ev for e in train for ev in e.events]
    for side in SIDES:
        feats_raw[side], valid[side] = cnn_features(data, side, args.features)
        targets[side] = event_targets(toa, train_events, side, args.sigma)

    blocks = []
    for e in train:
        i0, i1 = data.index_range(*e.annotated_span(args.span_pad_s))
        for side in SIDES:
            blocks.append((side, i0, i1))
    train_mask_all = np.concatenate([valid[s][b0:b1] for s, b0, b1 in blocks])
    stacked = np.concatenate([feats_raw[s][b0:b1] for s, b0, b1 in blocks])[train_mask_all]
    mean = stacked.mean(axis=0).astype(np.float32)
    std = (stacked.std(axis=0) + 1e-6).astype(np.float32)
    feats = {s: ((feats_raw[s] - mean) / std).astype(np.float32) for s in SIDES}

    print(f'\nTraining {args.members} members, {args.steps} steps each, '
          f'{sum(p.numel() for p in TinyGaitCNN(len(FEATURE_SETS[args.features]), args.width, args.kernel, args.dilations).parameters())} '
          f'parameters per member, {len(FEATURE_SETS[args.features])} input channels ({args.features}), {fs:.1f} Hz')
    t0 = time.perf_counter()
    members = [train_member(seed, feats, targets, valid, blocks, args) for seed in range(args.members)]
    print(f'  trained in {time.perf_counter() - t0:.0f} s')

    # Export
    out = Path(args.out) if args.out else session / MODELS_DIR / f'gait_cnn_{time.strftime("%Y%m%d_%H%M%S")}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {'norm_mean': mean, 'norm_std': std}
    for m, model in enumerate(members):
        arrays.update(model.export(f'm{m}'))
    meta = {
        'format': 'pysioviz-gait-cnn-1', 'feature_set': args.features, 'channels': list(FEATURE_SETS[args.features]),
        'outputs': list(OUTPUT_EVENTS),
        'sampling_rate_hz': fs, 'dilations': members[0].dilations, 'kernel': args.kernel, 'width': args.width,
        'n_members': len(members), 'sigma_samples': args.sigma, 'min_distance_s': args.min_distance_s,
        'threshold': 0.5, 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'session': str(session),
        'leave_out': args.leave_out,
        'train_executions': [e.name for e in train], 'test_executions': [e.name for e in test],
        'n_train_events': len(train_events), 'args': {k: v for k, v in vars(args).items()},
    }
    np.savez(out, meta_json=json.dumps(meta), **arrays)

    # Numpy runtime must match PyTorch
    np_model = GaitCnnModel(str(out))
    side, b0, b1 = blocks[0]
    x = feats[side][b0:b1].T[None]
    with torch.no_grad():
        ref = np.mean([torch.sigmoid(m(torch.from_numpy(x))).numpy()[0].T for m in members], axis=0)
    diff = np.abs(np_model.predict(feats_raw[side][b0:b1]) - ref).max()
    print(f'  numpy vs torch max difference: {diff:.2e}')

    # Threshold tuning on the training executions (in-sample)
    min_dist = int(round(args.min_distance_s * fs))
    train_ranges = spans_of(train, args.span_pad_s)
    scores = []
    for thr in np.arange(0.2, 0.81, 0.05):
        det = predict_ranges(np_model, data, feats_raw, valid, train_ranges, float(thr), min_dist)
        f1 = compare_events(train_events, det, args.tolerance_s, train_ranges)[-1].f1
        scores.append((float(thr), f1 if np.isfinite(f1) else 0.0))
    # In-sample F1 often plateaus; take the middle of the near-best thresholds rather than an end of it
    top = max(f1 for _, f1 in scores)
    plateau = [thr for thr, f1 in scores if f1 >= top - 0.005]
    best = (plateau[len(plateau) // 2], top)
    meta['threshold'] = round(best[0], 3)
    np.savez(out, meta_json=json.dumps(meta), **arrays)
    np_model = GaitCnnModel(str(out))
    print(f'  threshold {best[0]:.2f} (training F1 {best[1]:.3f}) -> {out}')

    if not test:
        print('\nNo held-out executions (all annotated data used for training).')
        return

    # Evaluation on the held-out executions, with the hand-crafted methods as baselines. Detections are
    # made over the whole executions; scoring covers the annotated spans (and, for reference, everything).
    test_ranges = ranges_of(test, args.margin_s)
    test_spans = spans_of(test, args.span_pad_s)
    reference = [ev for e in test for ev in e.events]
    results = [('Gait CNN', predict_ranges(np_model, data, feats_raw, valid, test_ranges,
                                           np_model.threshold, min_dist))]
    from pysioviz.gait_methods import METHODS_BY_KEY

    baselines = [('Hip angle +0.15 s', 'xsens_hip_angle', {'ic_offset_s': 0.15, 'tc_offset_s': 0.15}),
                 ('Herzer (gaitmap)', 'gaitmap_herzer', {})]
    for name, key, params in baselines:
        method = METHODS_BY_KEY[key]
        if method.availability() is None:
            res = method.run(data, params, ranges=test_ranges)
            results.append((name, [(e.event_type, e.side, e.toa_s) for e in res.events]))

    print(f'\nHeld-out executions ({", ".join(e.name for e in test)}), tolerance {args.tolerance_s * 1000:.0f} ms, '
          f'scored in the annotated spans:')
    rows = []
    for name, det in results:
        stats = compare_events(reference, det, args.tolerance_s, test_spans)
        print('  ' + summary_line(name, stats))
        rows.append((name, 'annotated spans', stats))
    print(f'\nSame, scored over the whole executions (+-{args.margin_s:g} s; unannotated steps count as false positives):')
    for name, det in results:
        stats = compare_events(reference, det, args.tolerance_s, test_ranges)
        print('  ' + summary_line(name, stats))
        rows.append((name, 'whole executions', stats))
    print('\nPer held-out execution (annotated span):')
    for e in test:
        rng = spans_of([e], args.span_pad_s)
        for name, det in results:
            stats = compare_events(e.events, det, args.tolerance_s, rng)
            print('  ' + summary_line(f'{e.name} · {name}', stats))
            rows.append((name, e.name, stats))

    report = Path(args.report) if args.report else out.with_suffix('.test.csv')
    with open(report, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['method', 'executions', 'event', 'side', 'n_reference', 'n_detected', 'tp', 'fp', 'fn',
                    'precision', 'recall', 'f1', 'mean_error_ms', 'sd_error_ms', 'mae_ms'])
        for name, group, stats in rows:
            for s in stats:
                w.writerow([name, group, EVENT_SHORT.get(s.event_type, s.event_type), s.side, s.n_reference,
                            s.n_detected, s.tp, s.fp, s.fn] + [
                    (round(v, 4) if np.isfinite(v) else '') for v in (s.precision, s.recall, s.f1)] + [
                    (round(v * 1000, 1) if np.isfinite(v) else '') for v in (s.mean_error_s, s.sd_error_s, s.mae_s)])
    print(f'\nReport: {report}')


if __name__ == '__main__':
    main()
