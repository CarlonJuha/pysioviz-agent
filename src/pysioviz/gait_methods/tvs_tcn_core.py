# Vendored unchanged from tvs_tcn_inference/tvs_tcn.py (models/INDIP TCN/tvs_tcn_inference.zip), except this header.
# Keep it identical to the package so preprocessing matches training; update by copying the file again.
"""Gait events (initial and terminal contact per foot) from two foot-worn IMUs with the Mobilise-D TVS TCN.

Model (final_model_aligned.pt): the TCN of Romijnders et al. (2023, Front. Neurol. 10.3389/fneur.2023.1247532,
keras-tcn defaults: 6 residual blocks, dilations 1-32, kernel 3, 64 filters, BatchNorm eps 1e-3, 'same' padding,
head on the SUM of all blocks' skip outputs), retrained at 60 Hz on all 106 participants of the Mobilise-D technical
validation study (TVS; INDIP reference events, lab + free-living) after gaitmap sensor alignment, 21 epochs.
Output per sample: probabilities of [null, ICL, FCL, ICR, FCR] (IC = initial contact, FC = final / terminal contact).
The network is non-causal (centred convolutions, receptive field 253 samples = +-2.1 s): offline use only.

Preprocessing, identical to training (gaitdetection_model/preprocess_aligned.py, train_tcn.py):
  1. per foot, raw sensor-frame accelerometer (m/s^2, gravity included) and gyroscope (deg/s); gaps interpolated
  2. gaitmap 2.6 alignment on the whole session, per foot:
       align_dataset_to_gravity(window 0.1 s, static threshold 15 deg/s)
       -> PcaAlignment(target y, plane gyr_x / gyr_y)
       -> ForwardDirectionSignAlignment(x, about z; Madgwick beta 0.1, ZUPT detectors as below)
     the three steps are rotations: the total rotation is recovered (Kabsch) and applied to the raw signals
     result: gaitmap foot sensor frame, x forward, y left (medial-lateral axis), z up
  3. polyphase resampling to 60 Hz
  4. channels [L acc xyz, L gyr xyz, R acc xyz, R gyr xyz], z-scored per channel over the whole recording
  5. whole-recording class probabilities; events = find_peaks(height 0.5, distance 30 samples) per class
Optional post-processing (not used in training / validation): IC-TC alternation per foot, gait phase per foot.

Steps 1-2 need gaitmap (AGPL-3.0); steps 3-5 need torch. They are separate functions and CLI steps, so they can run in
different environments.

    python tvs_tcn.py run   input.(npz|csv) out_prefix [--fs HZ] [--acc-unit ms2|g] [--gyr-unit dps|rads] [--phase]
    python tvs_tcn.py align input.(npz|csv) aligned.npz [...]        # gaitmap environment
    python tvs_tcn.py infer aligned.npz out_prefix [--phase]         # torch environment
"""
from __future__ import annotations

import argparse
import os
from fractions import Fraction

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, 'final_model_aligned.pt')
SIDES = ('left', 'right')
AXES = ('acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z')
INPUT_COLS = [f'{s}_{a}' for s in SIDES for a in AXES]
CLASSES = ('null', 'ICL', 'FCL', 'ICR', 'FCR')
EVENT = {'ICL': ('initial_contact', 'left'), 'FCL': ('terminal_contact', 'left'),
         'ICR': ('initial_contact', 'right'), 'FCR': ('terminal_contact', 'right')}
FS_MODEL, PEAK_HEIGHT, PEAK_DIST = 60, 0.5, 30
G = 9.81  # as in training (INDIP g -> m/s^2)


# ------------------------------------------------------------------------------------------- 1-2. alignment (gaitmap)

def _fill(a: np.ndarray) -> np.ndarray:
    a = np.array(a, float)
    idx = np.arange(len(a))
    for j in range(a.shape[1]):
        bad = ~np.isfinite(a[:, j])
        if bad.all():
            raise ValueError('all-NaN channel')
        if bad.any():
            a[bad, j] = np.interp(idx[bad], idx[~bad], a[~bad, j])
    return a


def estimate_rotation(acc: np.ndarray, gyr: np.ndarray, fs: float):
    """One foot, whole session: acc (N, 3) m/s^2, gyr (N, 3) deg/s, no NaN -> (scipy Rotation, diagnostics).
    Exactly the training pipeline (preprocess_aligned.estimate_rotation)."""
    from gaitmap.preprocessing import align_dataset_to_gravity
    from gaitmap.preprocessing.sensor_alignment import ForwardDirectionSignAlignment, PcaAlignment
    from gaitmap.trajectory_reconstruction.orientation_methods import MadgwickAHRS
    from gaitmap.trajectory_reconstruction.position_methods import PieceWiseLinearDedriftedIntegration
    from gaitmap.utils.consts import GRAV_VEC
    from gaitmap.zupt_detection import NormZuptDetector
    from scipy.spatial.transform import Rotation

    ds = {'foot': pd.DataFrame(np.c_[acc, gyr], columns=list(AXES))}
    grav = align_dataset_to_gravity(ds, sampling_rate_hz=float(fs), window_length_s=0.1, static_signal_th=15)
    pca = PcaAlignment(target_axis='y', pca_plane_axis=('gyr_x', 'gyr_y')).align(grav)
    fdsa = ForwardDirectionSignAlignment(
        forward_direction='x', rotation_axis='z', baseline_velocity_threshold=0.2,
        ori_method=MadgwickAHRS(beta=0.1),
        zupt_detector_orientation_init=NormZuptDetector(sensor='acc', window_length_s=0.15,
                                                        inactive_signal_threshold=0.01, metric='variance'),
        pos_method=PieceWiseLinearDedriftedIntegration(
            NormZuptDetector(sensor='gyr', window_length_s=0.15, inactive_signal_threshold=15.0, metric='mean'),
            level_assumption=False, gravity=GRAV_VEC))
    fd = fdsa.align(pca.aligned_data_, sampling_rate_hz=float(fs))
    al = fd.aligned_data_['foot']
    step = max(1, len(acc) // 100000)
    A = np.r_[acc[::step], gyr[::step]]
    B = np.r_[al[list(AXES[:3])].values[::step], al[list(AXES[3:])].values[::step]]
    R, _ = Rotation.align_vectors(B, A)
    resid = float(np.sqrt(np.mean(np.sum((R.apply(A) - B) ** 2, axis=1))))
    gyr_al = R.apply(gyr)
    static = np.linalg.norm(gyr_al, axis=1) < 15
    diag = {'kabsch_resid': round(resid, 4),
            'static_acc_median': [round(float(v), 2) for v in np.median(R.apply(acc)[static], 0)] if static.any() else None,
            'static_frac': round(float(static.mean()), 3)}
    return R, diag


def align_both(left: np.ndarray, right: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """left / right (N, 6): acc m/s^2 + gyr deg/s in each sensor's own frame; NaN rows = missing.
    Returns the rotated signals (NaN rows kept) and per-foot diagnostics."""
    out, info = [], {}
    for side, x in zip(SIDES, (left, right)):
        valid = np.all(np.isfinite(x), 1)
        if valid.sum() < 10 * fs:
            raise ValueError(f'{side} foot: less than 10 s of valid data')
        xf = _fill(x)
        R, info[side] = estimate_rotation(xf[:, :3], xf[:, 3:], fs)
        y = np.c_[R.apply(xf[:, :3]), R.apply(xf[:, 3:])]
        y[~valid] = np.nan
        out.append(y)
    return out[0], out[1], info


def check_alignment(left: np.ndarray, right: np.ndarray) -> dict:
    """Sanity numbers on aligned data: during stance acc should be ~(0, 0, +9.8); the main gyro axis is y."""
    res = {}
    for side, x in zip(SIDES, (left, right)):
        ok = np.all(np.isfinite(x), 1)
        x = x[ok]
        still = np.linalg.norm(x[:, 3:], axis=1) < 15
        res[side] = {'stance_acc_median': [round(float(v), 2) for v in np.median(x[still, :3], 0)],
                     'gyr_std_xyz': [round(float(v), 1) for v in x[:, 3:].std(0)]}
    return res


# ------------------------------------------------------------------------------------------- 3-5. inference (torch)

def load_model(path: str = DEFAULT_MODEL):
    import torch
    import torch.nn.functional as F
    from torch import nn

    class ResBlock(nn.Module):
        def __init__(self, cin, cout, k, dil):
            super().__init__()
            pad = dil * (k - 1) // 2
            bn = lambda: nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)  # keras defaults, as trained
            self.c1, self.b1 = nn.Conv1d(cin, cout, k, padding=pad, dilation=dil), bn()
            self.c2, self.b2 = nn.Conv1d(cout, cout, k, padding=pad, dilation=dil), bn()
            self.short = nn.Conv1d(cin, cout, 1) if cin != cout else None

        def forward(self, x):
            h = F.relu(self.b1(self.c1(x)))
            h = F.relu(self.b2(self.c2(h)))
            res = self.short(x) if self.short is not None else x
            return F.relu(res + h), h

    class TCN(nn.Module):
        def __init__(self, cin=12, nf=64, k=3, dilations=(1, 2, 4, 8, 16, 32), ncls=5):
            super().__init__()
            self.blocks = nn.ModuleList([ResBlock(cin if i == 0 else nf, nf, k, d) for i, d in enumerate(dilations)])
            self.head = nn.Conv1d(nf, ncls, 1)

        def forward(self, x):  # (B, 12, T) -> logits (B, 5, T)
            skips = 0
            for b in self.blocks:
                x, s = b(x)
                skips = skips + s  # keras-tcn use_skip_connections: the head sees the sum of all skip outputs
            return self.head(skips)

    ck = torch.load(path, map_location='cpu', weights_only=True)  # state_dict + meta only, no pickled code
    m = TCN()
    m.load_state_dict(ck['model'])
    return m.eval(), dict(ck['meta'])


def resample(x: np.ndarray, fs_in: float, fs_out: int = FS_MODEL) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-6:
        return x
    fr = Fraction(fs_out / fs_in).limit_denominator(1000)
    from scipy.signal import resample_poly
    return resample_poly(x, fr.numerator, fr.denominator, axis=0)


def zscore(x: np.ndarray) -> np.ndarray:  # per recording, per channel (as trained)
    return ((x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + np.finfo('float32').eps)).astype(np.float32)


def probabilities(model, x60: np.ndarray, chunk: int = 6000, margin: int = 512) -> np.ndarray:
    """x60 (T, 12) at 60 Hz, z-scored -> (T, 5) probabilities. Chunks overlap by more than the receptive field."""
    import torch
    T = len(x60)
    out = np.zeros((T, 5), np.float32)
    xt = torch.from_numpy(np.ascontiguousarray(x60.T))
    with torch.no_grad():
        s = 0
        while s < T:
            a, b = max(0, s - margin), min(T, s + chunk + margin)
            p = torch.softmax(model(xt[None, :, a:b]), 1)[0].numpy().T
            e = min(T, s + chunk)
            out[s:e] = p[s - a:s - a + (e - s)]
            s += chunk
    return out


def enforce_alternation(ev: pd.DataFrame, max_gap_s: float = 2.5) -> pd.DataFrame:
    """Optional: per foot, of each run of same-type events (no event of the other type between them, gaps <= max_gap_s)
    keep only the most probable one."""
    keep = []
    for side in SIDES:
        e = ev[ev.side == side].sort_values('time_s')
        run = []
        for i, r in e.iterrows():
            if run and (r.event_type != e.loc[run[-1], 'event_type'] or r.time_s - e.loc[run[-1], 'time_s'] > max_gap_s):
                keep.append(e.loc[run, 'prob'].idxmax())
                run = []
            run.append(i)
        if run:
            keep.append(e.loc[run, 'prob'].idxmax())
    return ev.loc[sorted(keep)].sort_values('time_s').reset_index(drop=True)


def detect_events(model, left: np.ndarray, right: np.ndarray, fs: float, t0: float = 0.0,
                  alternation: bool = False) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Aligned left / right (N, 6) at fs -> (events, t60, prob60). Gaps (NaN) are interpolated for the network;
    events inside gaps are dropped."""
    from scipy.signal import find_peaks
    x = np.hstack([left, right])
    valid = np.all(np.isfinite(x), 1)
    x60 = resample(_fill(x), fs)
    t60 = t0 + np.arange(len(x60)) / FS_MODEL
    v60 = np.interp(t60, t0 + np.arange(len(x)) / fs, valid.astype(float)) > 0.999
    prob = probabilities(model, zscore(x60))
    rows = []
    for k, c in enumerate(CLASSES[1:], 1):
        pk, _ = find_peaks(prob[:, k], height=PEAK_HEIGHT, distance=PEAK_DIST)
        et, side = EVENT[c]
        rows += [(et, side, float(t60[i]), float(prob[i, k])) for i in pk if v60[i]]
    ev = pd.DataFrame(rows, columns=['event_type', 'side', 'time_s', 'prob']).sort_values('time_s').reset_index(drop=True)
    if alternation:
        ev = enforce_alternation(ev)
    return ev, t60, prob


def gait_phase(events: pd.DataFrame, t: np.ndarray, min_s=0.5, max_s=3.0, tc_lo=0.35, tc_hi=0.90) -> np.ndarray:
    """Phase (N, 2) [left, right] in [0, 1): 0 at an IC, linear to the next IC of the same foot, only for strides of
    min_s-max_s s with exactly one TC of that foot, lying at tc_lo-tc_hi of the stride; NaN elsewhere."""
    ph = np.full((len(t), 2), np.nan)
    for k, side in enumerate(SIDES):
        e = events[events.side == side]
        ic = np.sort(e[e.event_type == 'initial_contact'].time_s.to_numpy())
        tc = e[e.event_type == 'terminal_contact'].time_s.to_numpy()
        for a, b in zip(ic[:-1], ic[1:]):
            d = b - a
            tcs = tc[(tc > a) & (tc < b)]
            if not (min_s <= d <= max_s and len(tcs) == 1 and tc_lo <= (tcs[0] - a) / d <= tc_hi):
                continue
            sel = (t >= a) & (t < b)
            ph[sel, k] = (t[sel] - a) / d
    return ph


# ------------------------------------------------------------------------------------------- I/O + CLI

def to_uniform_grid(t: np.ndarray, x: np.ndarray, fs: float | None = None, max_gap: float = 1.5):
    """Put samples with (possibly rounded or irregular) timestamps on a uniform grid t0 + i / fs by linear
    interpolation; grid points further than max_gap / fs from any real sample (dropouts) become NaN.
    fs defaults to (N - 1) / time span, which is robust to rounded timestamps."""
    t = np.asarray(t, float)
    fs = fs or (len(t) - 1) / (t[-1] - t[0])
    tu = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fs)) + 1) / fs
    ok = np.all(np.isfinite(x), 1)
    xu = np.column_stack([np.interp(tu, t[ok], x[ok, k]) for k in range(x.shape[1])])
    j = np.clip(np.searchsorted(t[ok], tu), 1, ok.sum() - 1)
    near = np.minimum(np.abs(tu - t[ok][j - 1]), np.abs(t[ok][j] - tu))
    xu[near > max_gap / fs] = np.nan
    return tu, xu, fs


def read_input(path: str, fs: float | None, acc_unit: str = 'ms2', gyr_unit: str = 'dps'):
    """.npz or .csv with left_/right_ acc_x..gyr_z and either time_s or --fs.
    Returns left, right (N, 6) on a uniform grid, fs, grid times, and the original times (for the phase output)."""
    if path.endswith('.npz'):
        z = np.load(path)
        get = lambda c: z[c].astype(float) if c in z.files else None
    else:
        d = pd.read_csv(path)
        get = lambda c: d[c].to_numpy(float) if c in d.columns else None
    missing = [c for c in INPUT_COLS if get(c) is None]
    if missing:
        raise ValueError(f'missing columns: {missing}')
    xs = []
    for s in SIDES:
        x = np.column_stack([get(f'{s}_{a}') for a in AXES])
        if acc_unit == 'g':
            x[:, :3] *= G
        if gyr_unit == 'rads':
            x[:, 3:] = np.degrees(x[:, 3:])
        xs.append(x)
    x = np.hstack(xs)
    t = get('time_s')
    if t is None:
        if fs is None:
            raise ValueError('give --fs or a time_s column')
        t = np.arange(len(x)) / fs
        return x[:, :6], x[:, 6:], float(fs), t, t
    tu, xu, fs = to_uniform_grid(t, x, fs)
    return xu[:, :6], xu[:, 6:], float(fs), tu, t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('step', choices=('run', 'align', 'infer'))
    ap.add_argument('input')
    ap.add_argument('output', help='run / infer: output prefix; align: aligned .npz')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--fs', type=float, help='sampling rate (Hz); default from time_s')
    ap.add_argument('--acc-unit', choices=('ms2', 'g'), default='ms2')
    ap.add_argument('--gyr-unit', choices=('dps', 'rads'), default='dps')
    ap.add_argument('--alternation', action='store_true', help='keep one event per run of same-type events per foot')
    ap.add_argument('--phase', action='store_true', help='also write per-sample gait phase at the input rate')
    ap.add_argument('--save-prob', action='store_true', help='also write the 60 Hz class probabilities')
    a = ap.parse_args()

    if a.step in ('run', 'align'):
        left, right, fs, tu, t_orig = read_input(a.input, a.fs, a.acc_unit, a.gyr_unit)
        print(f'{len(t_orig)} samples, {fs:.3f} Hz, {tu[-1] - tu[0]:.0f} s; '
              f'{int(np.isnan(left).any(1).sum())} / {int(np.isnan(right).any(1).sum())} grid samples missing (L / R)')
        left, right, info = align_both(left, right, fs)
        print('alignment:', info)
        print('check (stance acc should be ~[0, 0, 9.8]; gyr y should have the largest std):',
              check_alignment(left, right))
        if a.step == 'align':
            np.savez(a.output, left=left, right=right, fs=fs, t0=tu[0], t_orig=t_orig)
            return
        t0 = tu[0]
    else:
        z = np.load(a.input)
        left, right, fs, t0, t_orig = z['left'], z['right'], float(z['fs']), float(z['t0']), z['t_orig']
    model, _ = load_model(a.model)
    ev, t60, prob = detect_events(model, left, right, fs, t0, a.alternation)
    ev.to_csv(a.output + '_events.csv', index=False, float_format='%.4f')
    print(f'{a.output}_events.csv: {len(ev)} events', ev.groupby(['event_type', 'side']).size().to_dict())
    if a.save_prob:
        pd.DataFrame(np.c_[t60, prob], columns=['time_s', *CLASSES]).to_csv(a.output + '_prob.csv', index=False,
                                                                           float_format='%.4f')
    if a.phase:  # at the input's own timestamps
        ph = gait_phase(ev, t_orig)
        pd.DataFrame({'time_s': t_orig, 'phase_left': ph[:, 0], 'phase_right': ph[:, 1]}).to_csv(
            a.output + '_phase.csv', index=False, float_format='%.4f')


if __name__ == '__main__':
    main()
