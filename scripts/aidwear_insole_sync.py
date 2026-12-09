"""
Synchronise the AidWear pressure insoles with the Xsens suit by matching the foot IMUs.

The insole samples are stamped with their arrival time on the host (toa_s), which lags the Xsens clock by an
offset that differs per trial and drifts linearly within a trial (a few ms per minute). This script estimates,
per trial,

    xsens_time = insole_toa_s + offset_s + drift_s_per_s * (insole_toa_s - t_ref)

by cross-correlating the gyroscope magnitude (independent of how each sensor is mounted) of each insole with
the Xsens foot tracker of the same foot in sliding windows (Xsens on its de-jittered host clock, see
xsens_clean_time), then fitting a line through the per-window lags of
both feet with outlier rejection.

Output per trial: <trial>/insoles_sync.json (fit, quality numbers, per-window lags), and a summary CSV over all
trials. Nothing in the input files is changed.

Usage:
    python scripts/aidwear_insole_sync.py <root with raw/subject_*/visit_*/trial_*> [--plot]
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np

FS = 100.0  # common grid for the cross-correlation
WINDOW_S = 30.0
STEP_S = 15.0
MAX_LAG_S = 3.0  # search range around the coarse lag
MIN_CORR = 0.7
MIN_MOTION_DEG_S = 20.0  # windows with less gyro variation (standing still) are skipped
MAX_GAP_FRACTION = 0.3  # windows where more than this share of the insole data is missing are skipped


XSENS_TRACKERS = ['Pelvis', 'T8', 'Head', 'Right Shoulder', 'Right Upper Arm', 'Right Forearm', 'Right Hand',
                  'Left Shoulder', 'Left Upper Arm', 'Left Forearm', 'Left Hand', 'Right Upper Leg', 'Right Lower Leg',
                  'Right Foot', 'Left Upper Leg', 'Left Lower Leg', 'Left Foot']


def xsens_clean_time(arrival: np.ndarray, counter: np.ndarray, min_segment: int = 600):
    """De-jittered Xsens sample times on the host clock.

    Arrival times jitter by 10-20 ms (with late spikes) and MVN's own clock is unreliable in some AidWear files,
    but the sample counter is regular. The counter restarts when MVN is restarted, so per run of increasing
    counter values the arrival time is fitted as a + b * counter (robust; this keeps a linear latency drift).
    Returns (time, keep): keep drops repeated counter values. Short runs keep their arrival times."""
    arrival = np.asarray(arrival, float)
    counter = np.asarray(counter, float)
    keep = np.r_[True, np.diff(counter) != 0]
    t = arrival.copy()
    breaks = np.flatnonzero(np.diff(counter) < 0) + 1
    for lo, hi in zip(np.r_[0, breaks], np.r_[breaks, len(counter)]):
        idx = np.arange(lo, hi)[keep[lo:hi]]
        if len(idx) < min_segment:
            continue
        c, a = counter[idx], arrival[idx]
        p = np.polyfit(c, a, 1)
        for _ in range(5):  # trim late arrivals and other outliers
            r = a - np.polyval(p, c)
            s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-4
            m = np.abs(r - np.median(r)) < 3 * s
            p = np.polyfit(c[m], a[m], 1)
        # median line: the cross-correlation sync also sees the typical (median) latency
        t[lo:hi] = np.polyval(p, counter[lo:hi]) + np.median(a[m] - np.polyval(p, c[m]))
    return t, keep


def xsens_heads(g):
    if 'Data headings' in g['gyroscope'].attrs:
        return [h.strip(" '") for h in g['gyroscope'].attrs['Data headings'].strip('[]').split(',')]
    return XSENS_TRACKERS  # some files have no labels; the 17 trackers are always in this order


def load_xsens_foot(path: Path, clean: bool = True):
    """Foot tracker time (s, host clock) and raw IMU per side: acc m/s^2 with gravity, gyr rad/s.
    clean: de-jittered time from the sample counter (xsens_clean_time) instead of raw arrival times."""
    with h5py.File(path, 'r') as f:
        g = f['mvn-analyze/xsens-motion-trackers']
        heads = xsens_heads(g)
        n = min(len(g['process_time_s']), len(g['gyroscope']), len(g['counter']))  # one file has extra rows
        t = g['process_time_s'][:n, 0].astype(float)
        counter = g['counter'][:n, 0]
        imu = {}
        for side in ('left', 'right'):
            i = heads.index(f'{side.title()} Foot')
            imu[side] = (g['acceleration'][:n, i, :].astype(float), g['gyroscope'][:n, i, :].astype(float))
    ok = valid_rows(t)
    t, counter = t[ok], counter[ok]
    imu = {k: (a[ok], w[ok]) for k, (a, w) in imu.items()}
    if clean:
        t, keep = xsens_clean_time(t, counter)
        t = t[keep]
        imu = {k: (a[keep], w[keep]) for k, (a, w) in imu.items()}
    return t, imu


def load_xsens(path: Path):
    t, imu = load_xsens_foot(path)
    return t, {k: w for k, (_, w) in imu.items()}  # rad/s


def load_insoles(path: Path):
    with h5py.File(path, 'r') as f:
        q = f['insoles/insoles-data']
        t = q['toa_s'][:, 0].astype(float)
        gyro = {side: q[f'gyro_{side}'][:].astype(float) for side in ('left', 'right')}
    ok = valid_rows(t)
    return t[ok], {k: v[ok] for k, v in gyro.items()}  # deg/s


def valid_rows(t):
    """Some files end in unfilled (zero-time) rows of a preallocated buffer."""
    return np.isfinite(t) & (t > 1e9)


def magnitude_on_grid(t, g, grid, max_gap_s=1.0):
    """Gyro magnitude interpolated onto grid; NaN where the source has a gap longer than max_gap_s."""
    order = np.argsort(t, kind='stable')
    t, m = t[order], np.linalg.norm(g[order], axis=1)
    keep = np.r_[True, np.diff(t) > 0]
    t, m = t[keep], m[keep]
    out = np.interp(grid, t, m)
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    gap = (t[i] - t[i - 1]) > max_gap_s
    out[gap | (grid < t[0]) | (grid > t[-1])] = np.nan
    return out


def best_lag(x, y_full, start, lags):
    """Lag (samples) maximising the correlation of x with y_full[start + lag : start + lag + len(x)]."""
    best_c, best_l = -2.0, 0
    xx = x - x.mean()
    nx = np.linalg.norm(xx)
    for lag in lags:
        y = y_full[start + lag:start + lag + len(x)]
        if len(y) < len(x) or np.isnan(y).mean() > MAX_GAP_FRACTION:
            continue
        ok = ~np.isnan(y)
        a, b = xx[ok] - xx[ok].mean(), y[ok] - y[ok].mean()
        c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if c > best_c:
            best_c, best_l = c, lag
    return best_l, best_c, nx


def coarse_lag(a, b, max_lag_s=10.0):
    """Whole-recording lag of b against a (samples), via FFT cross-correlation of NaN-filled signals."""
    a = np.nan_to_num(a - np.nanmean(a))
    b = np.nan_to_num(b - np.nanmean(b))
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    L = int(max_lag_s * FS)
    lags = np.r_[np.arange(0, L + 1), np.arange(-L, 0)]
    vals = np.r_[c[:L + 1], c[-L:]]
    return int(lags[np.argmax(vals)])


def robust_line(t, y, n_iter=5, k=3.0):
    keep = np.ones(len(t), bool)
    p = np.array([0.0, np.median(y)])
    for _ in range(n_iter):
        if keep.sum() < 3:
            break
        p = np.polyfit(t[keep], y[keep], 1)
        r = y - np.polyval(p, t)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-3
        new = np.abs(r) <= k * max(s, 0.005)
        if (new == keep).all():
            break
        keep = new
    return p, keep


def sync_trial(trial: Path) -> dict:
    tx, gx = load_xsens(trial / 'mvn-analyze.hdf5')
    ti, gi = load_insoles(trial / 'insoles.hdf5')
    lo, hi = max(tx[0], ti[0]), min(tx[-1], ti[-1])
    grid = np.arange(lo, hi, 1.0 / FS)
    t_ref = float(lo)
    W, S, L = int(WINDOW_S * FS), int(STEP_S * FS), int(MAX_LAG_S * FS)
    windows = []
    coarse = {}
    for side in ('left', 'right'):
        a = magnitude_on_grid(tx, gx[side], grid) * 180.0 / np.pi
        b = magnitude_on_grid(ti, gi[side], grid)
        c0 = coarse_lag(a, b)
        coarse[side] = c0 / FS
        for s0 in range(0, len(grid) - W, S):
            x = a[s0:s0 + W]
            if np.isnan(x).any() or np.nanstd(x) < MIN_MOTION_DEG_S:
                continue
            lag, c, _ = best_lag(x, b, s0, range(c0 - L, c0 + L + 1))
            if c < -1:
                continue
            windows.append({'side': side, 't_mid_s': round((s0 + W / 2) / FS, 2), 'lag_s': lag / FS, 'corr': round(c, 3)})

    good = [w for w in windows if w['corr'] >= MIN_CORR]
    result = {
        'trial': str(trial),
        'model': 'xsens_time = insole_toa_s + offset_s + drift_s_per_s * (insole_toa_s - t_ref_s)',
        't_ref_s': t_ref,
        'overlap_s': round(hi - lo, 1),
        'coarse_lag_s': coarse,
        'n_windows': len(windows),
        'n_good': len(good),
        'insole_samples': int(len(ti)),
        'insole_missing_s': round(float(np.diff(ti)[np.diff(ti) > 0.5].sum()), 1),
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'windows': windows,
    }
    if len(good) < 3:
        result['status'] = 'failed: too few matching windows'
        return result
    t = np.array([w['t_mid_s'] for w in good])
    y = np.array([w['lag_s'] for w in good])
    p, keep = robust_line(t, y)
    # A lag of -d means the insole signal appears d seconds earlier on its clock: xsens_time = toa - lag
    resid = y[keep] - np.polyval(p, t[keep])
    per_side = {}
    for side in ('left', 'right'):
        m = np.array([w['side'] == side for w in good]) & keep
        per_side[side] = {'n': int(m.sum()),
                          'mean_resid_ms': round(float(np.mean(y[m] - np.polyval(p, t[m]))) * 1000, 1) if m.any() else None}
    result.update({
        'status': 'ok',
        'offset_s': round(float(-p[1]), 4),
        'drift_s_per_s': float(-p[0]),
        'drift_ms_per_min': round(float(-p[0]) * 60000, 2),
        'n_used': int(keep.sum()),
        'resid_sd_ms': round(float(np.std(resid)) * 1000, 1),
        'resid_max_ms': round(float(np.max(np.abs(resid))) * 1000, 1),
        'span_covered_s': round(float(t[keep].max() - t[keep].min()), 1),
        'per_side': per_side,
    })
    if result['resid_sd_ms'] > 20 or result['n_used'] < 10:
        result['status'] = 'check: weak fit'
    return result


def insole_to_xsens(toa_s, sync: dict):
    """Apply a sync result to insole toa_s values."""
    toa_s = np.asarray(toa_s, float)
    return toa_s + sync['offset_s'] + sync['drift_s_per_s'] * (toa_s - sync['t_ref_s'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', type=Path)
    ap.add_argument('--summary', type=Path, default=None, help='summary CSV (default <root>/insoles_sync_summary.csv)')
    args = ap.parse_args()
    trials = sorted(p.parent for p in args.root.glob('raw/subject_*/visit_*/trial_*/insoles.hdf5')
                    if (p.parent / 'mvn-analyze.hdf5').exists())
    rows = []
    for trial in trials:
        rel = trial.relative_to(args.root / 'raw').as_posix()
        try:
            r = sync_trial(trial)
        except Exception as e:
            print(f'{rel:30s} ERROR {type(e).__name__}: {e}', flush=True)
            rows.append({'trial': rel, 'status': f'error: {e}'})
            continue
        (trial / 'insoles_sync.json').write_text(json.dumps(r, indent=1))
        rows.append({'trial': rel, **{k: r.get(k) for k in ('status', 'offset_s', 'drift_ms_per_min', 'resid_sd_ms',
                                                              'resid_max_ms', 'n_used', 'n_windows', 'overlap_s',
                                                              'span_covered_s', 'insole_missing_s')}})
        print(f"{rel:30s} {r['status']:10s} offset {r.get('offset_s', float('nan')):+8.3f} s  drift "
              f"{r.get('drift_ms_per_min', float('nan')):+6.2f} ms/min  resid SD {r.get('resid_sd_ms', float('nan')):5.1f} ms"
              f"  windows {r.get('n_used', 0)}/{r['n_windows']}  insole missing {r['insole_missing_s']} s", flush=True)
    out = args.summary or args.root / 'insoles_sync_summary.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['trial'])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print('summary:', out)


if __name__ == '__main__':
    sys.exit(main())
