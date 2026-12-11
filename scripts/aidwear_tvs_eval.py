"""
Evaluate the TVS TCN gait event model on AidWear against pressure-insole contacts.

Per annotated trial:
- Reference: initial / terminal contact from the insole total force (threshold crossings), on the Xsens host clock
  through the insole sync (scripts/aidwear_insole_sync.py, run first).
- Detection: the TVS TCN package (pysioviz.gait_methods.tvs_tcn_core) on the whole session of raw Xsens foot
  tracker IMU, timed with the de-jittered Xsens clock (xsens_clean_time), as the package README requires.
- Post-processing: per foot, of each run of same-type detections (no event of the other type in between) only the
  most probable is kept (--alternation maxprob, the package's enforce_alternation; 'none' = peaks as validated).
- Scoring: per activity label, inside the annotated activity intervals, restricted to stretches where the insole
  data has no gaps (so lost insole packets do not count as false detections). One-to-one matching per foot and
  event type within the tolerance (pysioviz.gait_methods.compare).

Writes <out>/events/<trial>_{reference,tvs}.csv (tvs = all peaks with their probability, before alternation), <out>/aidwear_tvs_by_activity.csv (pooled) and
<out>/aidwear_tvs_by_trial.csv.

Usage:
    python scripts/aidwear_tvs_eval.py <AidWear root> <out dir> [--tolerance-ms 250]
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import types
from typing import Dict, List, Optional

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# gait_methods without importing the Qt application package
_pkg = types.ModuleType('pysioviz')
_pkg.__path__ = [str(HERE.parent / 'src' / 'pysioviz')]
sys.modules.setdefault('pysioviz', _pkg)

from aidwear_insole_sync import insole_to_xsens, load_xsens_foot, valid_rows  # noqa: E402
from pysioviz.gait_methods.base import merge_ranges  # noqa: E402
from pysioviz.gait_methods.compare import compare_events  # noqa: E402

IC, TC = 'initial_contact', 'terminal_contact'
SIDES = ('left', 'right')

# AidWear activity labels grouped by how well Mobilise-D TVS covers them
TVS_MATCH = {
    'Stair Ascent': 'TVS', 'Stair Descent': 'TVS', 'Slope Ascent': 'TVS', 'Slope Descent': 'TVS',
    'Cross Country': 'TVS',
    'Wobbly Steps': 'partly',
    'Hurdles': 'not in TVS', 'Step Over': 'not in TVS', 'High-step': 'not in TVS', 'Balance Beam': 'not in TVS',
    'Bench': 'not in TVS', 'Ladder': 'not in TVS',
}

# Insole contact detection. Threshold modes:
#   'bw5'       5% of body weight (body weight from the insoles: both feet's force during quiet standing, per subject)
#   'bw5-floor' as bw5, but at least SWING_MARGIN_N above the foot's own reading in swing (some insoles do not
#               read zero when unloaded, and that reading wanders within a trial: local floor over FLOOR_WIN_S)
#   'bw5-hyst'  as bw5-floor (optionally on the low-passed force, LOWPASS_HZ), with the local floor over HYST_FLOOR_WIN_S and
#               hysteresis: contact ends below the threshold and only starts again above threshold + HYSTERESIS_N
#               (a swing reading that hovers around the threshold cannot flicker); events are timed at the
#               threshold crossing itself
#   'bw5-step'  per-step levels: stance phases from a Schmitt trigger that needs a clear load rise (off at the
#               bw5-hyst threshold, on STEP_ON_FRACTION of body weight above it); each event is then timed where the
#               force crosses max(5% of body weight, that swing's median force + STEP_MARGIN_N), so a swing reading
#               above zero (some insoles read load in swing, at times as a plateau) moves the level with it. TC =
#               first crossing after the stance, IC = last crossing before the next stance: swing noise cannot
#               add events
#   'legacy'    max(FORCE_MIN_N, FORCE_REL * 95th percentile of the trial's force)
THRESHOLD_MODE = 'bw5-step'
BW_FRACTION = 0.05
SWING_MARGIN_N = 20.0
FLOOR_WIN_S = 60.0
FLOOR_STEP_S = 10.0
LOWPASS_HZ = 0.0  # off: smoothing the steep force rise shifts the IC crossing (~8 ms) without fewer flickers
HYST_FLOOR_WIN_S = 10.0
HYSTERESIS_N = 20.0
STEP_ON_FRACTION = 0.15
STEP_BASELINE_PCT = 50.0
STEP_MARGIN_N = 20.0  # level above the swing baseline (at least 5% of body weight); 0 = baseline + 5% of body weight
FORCE_MIN_N = 50.0
FORCE_REL = 0.05
MIN_PHASE_S = 0.1  # contact / swing runs shorter than this are merged into their neighbours
MAX_DT_S = 0.15  # a crossing counts only if its two samples are at most this far apart
VALID_MARGIN_S = 0.3  # scoring stretches stop this far from an insole gap


# ------------------------------------------------------------------ reference

def _clean_runs(state: np.ndarray, t: np.ndarray, min_s: float) -> np.ndarray:
    """Flip runs of state shorter than min_s (in time) to the surrounding state."""
    s = state.copy()
    for _ in range(3):
        edges = np.flatnonzero(np.diff(s.astype(int))) + 1
        starts, ends = np.r_[0, edges], np.r_[edges, len(s)]
        changed = False
        for a, b in zip(starts[1:-1], ends[1:-1]):  # inner runs only
            if t[b - 1] - t[a] < min_s:
                s[a:b] = s[a - 1]
                changed = True
        if not changed:
            break
    return s


def load_insole_force(trial: Path):
    """Insole arrival time (sorted), total force and gyro magnitude (deg/s) per side."""
    with h5py.File(trial / 'insoles.hdf5', 'r') as f:
        q = f['insoles/insoles-data']
        toa = q['toa_s'][:, 0].astype(float)
        force = {s: q[f'total_force_{s}'][:, 0].astype(float) for s in SIDES}
        gyro = {s: np.linalg.norm(q[f'gyro_{s}'][:].astype(float), axis=1) for s in SIDES}
    ok = valid_rows(toa)
    order = np.argsort(toa[ok], kind='stable')
    return toa[ok][order], {s: v[ok][order] for s, v in force.items()}, {s: v[ok][order] for s, v in gyro.items()}


def quiet_standing_forces(trial: Path, win_s: float = 1.0) -> List[float]:
    """Summed force of both insoles in 1 s windows of quiet standing: both feet loaded (> 100 N), both insole
    gyros below 10 deg/s, and the sum steady (SD < 5% of its mean)."""
    t, F, G = load_insole_force(trial)
    tot = F['left'] + F['right']
    still = (G['left'] < 10) & (G['right'] < 10) & (F['left'] > 100) & (F['right'] > 100)
    out, i = [], 0
    while i < len(t):
        j = int(np.searchsorted(t, t[i] + win_s))
        if j - i >= 30 and t[j - 1] - t[i] > 0.9 * win_s and still[i:j].all() \
                and np.std(tot[i:j]) < 0.05 * np.mean(tot[i:j]):
            out.append(float(np.mean(tot[i:j])))
            i = j
        else:
            i += 1
    return out


def swing_floor(F: np.ndarray, G: np.ndarray) -> float:
    """Typical force the insole reads while the foot rotates fast (swing): median force at gyro > 150 deg/s."""
    m = G > 150
    return float(np.median(F[m])) if m.sum() > 50 else 0.0


def local_swing_floor(t: np.ndarray, F: np.ndarray, G: np.ndarray, win_s: float = None,
                      step_s: float = None) -> np.ndarray:
    """Swing floor per sample: swing_floor in win_s windows (default FLOOR_WIN_S, step FLOOR_STEP_S), interpolated;
    the whole trial's value where a window has too little swing."""
    win_s = FLOOR_WIN_S if win_s is None else win_s
    step_s = FLOOR_STEP_S if step_s is None else step_s
    min_n = max(10, int(50 * win_s / FLOOR_WIN_S))
    centres, values = [], []
    for c in np.arange(t[0], t[-1] + step_s, step_s):
        m = (t >= c - win_s / 2) & (t < c + win_s / 2) & (G > 150)
        if m.sum() > min_n:
            centres.append(c)
            values.append(float(np.median(F[m])))
    if not centres:
        return np.full(len(t), swing_floor(F, G))
    return np.interp(t, centres, values)


def lowpass(t: np.ndarray, x: np.ndarray, cutoff_hz: float, fs: float = 100.0) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth low-pass of irregularly sampled x (via a uniform fs grid)."""
    from scipy.signal import butter, filtfilt
    tg = np.arange(t[0], t[-1], 1 / fs)
    b, a = butter(2, cutoff_hz / (fs / 2))
    return np.interp(t, tg, filtfilt(b, a, np.interp(tg, t, x)))


def hysteresis_events(t: np.ndarray, F: np.ndarray, thr_off: np.ndarray, thr_on: np.ndarray):
    """Contact = Schmitt trigger (ends at F < thr_off, starts at F > thr_on); contact / swing runs shorter than
    MIN_PHASE_S are merged into their neighbours. Events [(type, time)] at the thr_off crossings: TC where the
    contact ends, IC at the last up-crossing of thr_off before the contact starts."""
    state = np.zeros(len(F), bool)
    on = F[0] > thr_on[0]
    for i in range(len(F)):
        if on and F[i] < thr_off[i]:
            on = False
        elif not on and F[i] > thr_on[i]:
            on = True
        state[i] = on
    state = _clean_runs(state, t, MIN_PHASE_S)
    above = F > thr_off
    events = []
    for i in np.flatnonzero(np.diff(state.astype(int))) + 1:
        if state[i]:  # contact starts: back to where the force rose through thr_off
            j = i
            while j > 0 and above[j - 1]:
                j -= 1
            if j == 0 or not above[j]:
                continue
        else:  # contact ends: first sample below thr_off
            j = i
        if t[j] - t[j - 1] > MAX_DT_S:
            continue
        f0, f1, th = F[j - 1], F[j], thr_off[j]
        frac = 0.5 if f1 == f0 else np.clip((th - f0) / (f1 - f0), 0, 1)
        events.append((IC if state[i] else TC, float(t[j - 1] + frac * (t[j] - t[j - 1]))))
    return events


def _schmitt(t, F, thr_off, thr_on):
    state = np.zeros(len(F), bool)
    on = F[0] > thr_on[0]
    for i in range(len(F)):
        if on and F[i] < thr_off[i]:
            on = False
        elif not on and F[i] > thr_on[i]:
            on = True
        state[i] = on
    return _clean_runs(state, t, MIN_PHASE_S)


def step_events(t: np.ndarray, F: np.ndarray, thr_off: np.ndarray, thr_on: np.ndarray, bw5: float):
    """bw5-step events [(type, time)] and the per-sample event level (for plots).

    Stance = Schmitt trigger (thr_off / thr_on). Per swing (between two stances), level = the swing's baseline
    (STEP_BASELINE_PCT percentile) + STEP_MARGIN_N (+ bw5 when 0), at least bw5. TC = first down-crossing of the
    level after the stance's last sample above thr_on; IC = last up-crossing of the level before the next stance
    starts."""
    state = _schmitt(t, F, thr_off, thr_on)
    edges = np.flatnonzero(np.diff(state.astype(int))) + 1
    offs = edges[~state[edges]]
    ons = edges[state[edges]]
    level = np.full(len(F), np.nan)
    events = []

    def crossing(j, lv):
        if j <= 0 or j >= len(F) or t[j] - t[j - 1] > MAX_DT_S:
            return None
        f0, f1 = F[j - 1], F[j]
        frac = 0.5 if f1 == f0 else np.clip((lv - f0) / (f1 - f0), 0, 1)
        return float(t[j - 1] + frac * (t[j] - t[j - 1]))

    for a in offs:  # swing from a to the next stance start b
        k = int(np.searchsorted(ons, a))
        b = int(ons[k]) if k < len(ons) else len(F)
        stance_start = int(ons[k - 1]) if k > 0 else 0
        lv = max(bw5, float(np.percentile(F[a:b], STEP_BASELINE_PCT)) + (STEP_MARGIN_N or bw5))
        level[a:b] = lv
        # TC: first sample below lv after the stance's last sample above thr_on
        hi = np.flatnonzero(F[stance_start:a] > thr_on[stance_start:a])
        p = stance_start + (hi[-1] if len(hi) else 0)
        below = np.flatnonzero(F[p:b] < lv)
        tc = crossing(p + below[0], lv) if len(below) else None
        ic = None
        if b < len(F):  # IC: last up-crossing of lv before b
            j = b
            while j > a and F[j - 1] >= lv:
                j -= 1
            ic = crossing(j, lv) if F[j] >= lv else None
        if tc is not None:
            events.append((TC, tc))
        if ic is not None and (tc is None or ic > tc):
            events.append((IC, ic))
    return events, level


def insole_reference(trial: Path, sync: dict, body_weight_n: Optional[float] = None):
    """Reference events [(type, side, time_s)], insole-valid time ranges (Xsens clock) and the threshold per side
    (per sample, an array on the insole samples, for 'bw5-floor')."""
    toa, force, gyro = load_insole_force(trial)
    t = insole_to_xsens(toa, sync)

    dt = np.diff(t)
    gap = dt > MAX_DT_S
    # valid stretches: between gaps, shrunk by the margin
    starts = np.r_[t[0], t[1:][gap]]
    ends = np.r_[t[:-1][gap], t[-1]]
    valid = [(a + VALID_MARGIN_S, b - VALID_MARGIN_S) for a, b in zip(starts, ends) if b - a > 2 * VALID_MARGIN_S + 1]

    events = []
    thresholds = {}
    for side in SIDES:
        F = force[side]
        if THRESHOLD_MODE == 'bw5-step' and body_weight_n is not None:
            bw5 = BW_FRACTION * body_weight_n
            floor = local_swing_floor(t, F, gyro[side], HYST_FLOOR_WIN_S, HYST_FLOOR_WIN_S / 5)
            thr_off = np.maximum(bw5, floor + SWING_MARGIN_N)
            ev, level = step_events(t, F, thr_off, thr_off + STEP_ON_FRACTION * body_weight_n, bw5)
            thresholds[side] = np.where(np.isfinite(level), level, thr_off)
            events += [(et, side, te) for et, te in ev]
            continue
        if THRESHOLD_MODE == 'bw5-hyst' and body_weight_n is not None:
            Ff = lowpass(t, F, LOWPASS_HZ) if LOWPASS_HZ else F
            floor = local_swing_floor(t, Ff, gyro[side], HYST_FLOOR_WIN_S, HYST_FLOOR_WIN_S / 5)
            thr = np.maximum(BW_FRACTION * body_weight_n, floor + SWING_MARGIN_N)
            thresholds[side] = thr
            events += [(et, side, te) for et, te in hysteresis_events(t, Ff, thr, thr + HYSTERESIS_N)]
            continue
        if THRESHOLD_MODE == 'legacy' or body_weight_n is None:
            thr = max(FORCE_MIN_N, FORCE_REL * np.nanpercentile(F, 95))
        else:
            thr = BW_FRACTION * body_weight_n
            if THRESHOLD_MODE == 'bw5-floor':
                thr = np.maximum(thr, local_swing_floor(t, F, gyro[side]) + SWING_MARGIN_N)
        thresholds[side] = thr
        contact = _clean_runs(F > thr, t, MIN_PHASE_S)
        for i in np.flatnonzero(np.diff(contact.astype(int))) + 1:
            if t[i] - t[i - 1] > MAX_DT_S:
                continue
            f0, f1 = F[i - 1], F[i]
            th = float(np.broadcast_to(thr, F.shape)[i])
            frac = 0.5 if f1 == f0 else np.clip((th - f0) / (f1 - f0), 0, 1)
            te = t[i - 1] + frac * (t[i] - t[i - 1])
            events.append((IC if contact[i] else TC, side, float(te)))
    return sorted(events, key=lambda e: e[2]), valid, thresholds


# ------------------------------------------------------------------ TVS detection

def tvs_detect(trial: Path, model_path: str):
    from pysioviz.gait_methods import tvs_tcn_core as T
    t, imu = load_xsens_foot(trial / 'mvn-analyze.hdf5', clean=True)
    cols = []
    for side in SIDES:
        acc, gyr = imu[side]
        x = np.column_stack([acc, np.degrees(gyr)])
        bad = ~(np.any(np.abs(acc) > 1e-9, 1) & np.any(np.abs(gyr) > 1e-9, 1) & np.all(np.isfinite(x), 1))
        x[bad] = np.nan
        cols.append(x)
    x = np.hstack(cols)
    order = np.argsort(t, kind='stable')
    t, x = t[order], x[order]
    keep = np.r_[True, np.diff(t) > 0]
    # Straight onto the model's 60 Hz grid. With the estimated rate (e.g. 59.996 Hz) the package's resampling
    # rounds the ratio to 1/1 and then labels the samples as 60 Hz, so event times drift (up to ~25 ms/min).
    t_grid, x_grid, fs = T.to_uniform_grid(t[keep], x[keep], fs=float(T.FS_MODEL))
    left, right, _ = T.align_both(x_grid[:, :6], x_grid[:, 6:], fs)
    check = T.check_alignment(left, right)
    model, _ = T.load_model(model_path)
    ev, _, _ = T.detect_events(model, left, right, fs, t0=float(t_grid[0]))
    events = [(r.event_type, r.side, float(r.time_s), float(r.prob)) for r in ev.itertuples()]
    return events, check, fs


ALTERNATION_MAX_GAP_S = 2.5


def alternate(events, max_gap_s: float = ALTERNATION_MAX_GAP_S):
    """Per foot, of each run of same-type events (no event of the other type between them, gaps <= max_gap_s) keep
    only the most probable one; as tvs_tcn_core.enforce_alternation. events: [(type, side, time_s, prob)]."""
    keep = []
    for side in SIDES:
        run = []
        for e in sorted((e for e in events if e[1] == side), key=lambda e: e[2]):
            if run and (e[0] != run[-1][0] or e[2] - run[-1][2] > max_gap_s):
                keep.append(max(run, key=lambda x: x[3]))
                run = []
            run.append(e)
        if run:
            keep.append(max(run, key=lambda x: x[3]))
    return sorted(keep, key=lambda e: e[2])


def read_tvs_events(path: Path):
    """[(type, side, time_s, prob)] from a <trial>_tvs.csv."""
    with open(path) as f:
        return [(r['event_type'], r['side'], float(r['time_s']), float(r['prob'])) for r in csv.DictReader(f)]


# ------------------------------------------------------------------ activities

def activities(annotation_file: Path):
    with h5py.File(annotation_file, 'r') as f:
        a = f['annotations'][:]
    out = []
    for r in a:
        label = r['label'].decode() if isinstance(r['label'], bytes) else str(r['label'])
        out.append((label, float(r['task_start_start']), float(r['task_end_end'])))
    return out


def intersect(ranges_a, ranges_b):
    out = []
    for a0, a1 in ranges_a:
        for b0, b1 in ranges_b:
            lo, hi = max(a0, b0), min(a1, b1)
            if hi > lo:
                out.append((lo, hi))
    return merge_ranges(out) if out else []


# ------------------------------------------------------------------ main

def summarise(rows_stats):
    """Pool MatchStats lists: {(event_type, 'both'): dict}"""
    pooled = {}
    for stats in rows_stats:
        for s in stats:
            if s.side != 'both':
                continue
            p = pooled.setdefault(s.event_type, {'ref': 0, 'det': 0, 'tp': 0, 'fp': 0, 'fn': 0, 'err': []})
            p['ref'] += s.n_reference
            p['det'] += s.n_detected
            p['tp'] += s.tp
            p['fp'] += s.fp
            p['fn'] += s.fn
            p['err'].extend(list(s.errors_s))
    return pooled


def metrics(p):
    prec = p['tp'] / (p['tp'] + p['fp']) if p['tp'] + p['fp'] else np.nan
    rec = p['tp'] / (p['tp'] + p['fn']) if p['tp'] + p['fn'] else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    e = np.asarray(p['err']) * 1000
    return {'n_ref': p['ref'], 'n_det': p['det'], 'tp': p['tp'], 'fp': p['fp'], 'fn': p['fn'],
            'precision': round(prec, 3), 'recall': round(rec, 3), 'f1': round(f1, 3),
            'bias_ms': round(float(e.mean()), 1) if len(e) else '', 'sd_ms': round(float(e.std()), 1) if len(e) else '',
            'mae_ms': round(float(np.abs(e).mean()), 1) if len(e) else ''}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--tolerance-ms', type=float, default=250.0)
    ap.add_argument('--model', default=str(HERE.parent / 'models' / 'INDIP TCN' / 'final_model_aligned.pt'))
    ap.add_argument('--threshold', choices=('bw5', 'bw5-floor', 'bw5-hyst', 'bw5-step', 'legacy'), default=THRESHOLD_MODE,
                    help='insole contact threshold (see THRESHOLD_MODE)')
    ap.add_argument('--alternation', choices=('maxprob', 'none'), default='maxprob',
                    help='keep the most probable of repeated same-type detections per foot (default), or all peaks')
    ap.add_argument('--reuse-detections', type=Path, default=None,
                    help='folder with <trial>_tvs.csv from an earlier run: skip running the model')
    args = ap.parse_args()
    globals()['THRESHOLD_MODE'] = args.threshold
    tol = args.tolerance_ms / 1000.0
    (args.out / 'events').mkdir(parents=True, exist_ok=True)

    amap = json.loads((args.root / 'annotation_trial_map.json').read_text())
    # Body weight per subject, pooled over that subject's trials (some trials have no quiet standing)
    quiet: Dict[str, List[float]] = {}
    for ann, trials in amap.items():
        if len(trials) == 1:
            quiet.setdefault(trials[0].split('/')[1], []).extend(quiet_standing_forces(args.root / trials[0]))
    body_weight = {s: float(np.median(v)) for s, v in quiet.items() if len(v) >= 5}
    print('body weight from insoles (N):', {s: f'{w:.0f} ({len(quiet[s])} windows)' for s, w in body_weight.items()})

    by_label = {}  # label -> list of stats lists
    trial_rows = []
    for ann, trials in sorted(amap.items()):
        if len(trials) != 1:
            continue
        trial = args.root / trials[0]
        name = trials[0].replace('raw/', '').replace('/', '_')
        sync = json.loads((trial / 'insoles_sync.json').read_text())
        if sync.get('status') != 'ok':
            print(f'{name}: skipped, insole sync {sync.get("status")}')
            continue
        ref, valid, thr = insole_reference(trial, sync, body_weight.get(trials[0].split('/')[1]))
        if args.reuse_detections is not None:
            det = read_tvs_events(args.reuse_detections / f'{name}_tvs.csv')
            check, fs = None, float('nan')
        else:
            det, check, fs = tvs_detect(trial, args.model)
        with open(args.out / 'events' / f'{name}_reference.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['event_type', 'side', 'time_s'])
            w.writerows((e, s, f'{t:.4f}') for e, s, t in ref)
        with open(args.out / 'events' / f'{name}_tvs.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['event_type', 'side', 'time_s', 'prob'])
            w.writerows((e, s, f'{t:.4f}', f'{p:.4f}') for e, s, t, p in det)
        n_peaks = len(det)
        if args.alternation == 'maxprob':
            det = alternate(det)
        det = [(e, s, t) for e, s, t, _ in det]
        acts = activities(args.root / ann)
        align = 'not rerun'
        if check is not None:
            align = 'ok' if all(check[s]['stance_acc_median'][2] > 8.5 and int(np.argmax(check[s]['gyr_std_xyz'])) == 1
                                for s in SIDES) else 'CHECK ' + str(check)
        print(f'{name}: {len(ref)} insole events, {len(det)} TVS events ({n_peaks} peaks), Xsens {fs:.1f} Hz, '
              f'alignment {align}, force thresholds '
              f'{np.median(thr["left"]):.0f}/{np.median(thr["right"]):.0f} N (median), valid insole time '
              f'{sum(b - a for a, b in valid) / 60:.1f} min', flush=True)
        labels = sorted({a[0] for a in acts})
        for label in labels:
            rng = intersect(merge_ranges([(a0, a1) for l, a0, a1 in acts if l == label]), valid)
            if not rng:
                continue
            stats = compare_events(ref, det, tol, rng)
            by_label.setdefault(label, []).append(stats)
            for et, p in summarise([stats]).items():
                trial_rows.append({'trial': name, 'activity': label, 'tvs_match': TVS_MATCH.get(label, '?'),
                                   'event': et, 'scored_s': round(sum(b - a for a, b in rng), 1), **metrics(p)})

    header = ['group', 'activity', 'tvs_match', 'event', 'n_ref', 'n_det', 'tp', 'fp', 'fn', 'precision', 'recall',
              'f1', 'bias_ms', 'sd_ms', 'mae_ms']
    rows = []
    groups = {'TVS-matched activities': [l for l in by_label if TVS_MATCH.get(l) == 'TVS'],
              'Partly matched': [l for l in by_label if TVS_MATCH.get(l) == 'partly'],
              'Not in TVS': [l for l in by_label if TVS_MATCH.get(l) == 'not in TVS']}
    for gname, labels in groups.items():
        pooled = summarise([s for l in labels for s in by_label[l]])
        for et in ('all', IC, TC):
            if et in pooled:
                rows.append({'group': gname, 'activity': 'pooled', 'tvs_match': '', 'event': et, **metrics(pooled[et])})
        for l in sorted(labels, key=lambda l: list(TVS_MATCH).index(l) if l in TVS_MATCH else 99):
            pooled = summarise(by_label[l])
            for et in (IC, TC):
                if et in pooled:
                    rows.append({'group': gname, 'activity': l, 'tvs_match': TVS_MATCH.get(l, '?'), 'event': et,
                                 **metrics(pooled[et])})
    with open(args.out / 'aidwear_tvs_by_activity.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    with open(args.out / 'aidwear_tvs_by_trial.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        w.writeheader()
        w.writerows(trial_rows)
    print()
    print(f'{"activity":24s} {"event":17s} {"ref":>5s} {"det":>5s} {"P":>6s} {"R":>6s} {"F1":>6s} {"bias":>6s} {"MAE":>6s}')
    for r in rows:
        name = r['group'] if r['activity'] == 'pooled' else '  ' + r['activity']
        print(f'{name[:24]:24s} {r["event"]:17s} {r["n_ref"]:5d} {r["n_det"]:5d} {r["precision"]:6.3f} '
              f'{r["recall"]:6.3f} {r["f1"]:6.3f} {str(r["bias_ms"]):>6s} {str(r["mae_ms"]):>6s}')


if __name__ == '__main__':
    sys.exit(main())
