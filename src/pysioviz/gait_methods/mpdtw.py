"""
MP-DTW gait events (after Voisard et al.): a subject-specific reference stride, found with a matrix
profile, is annotated by DTW against an annotated model stride, then used as a template to find and
annotate every stride with DTW.

Own implementation of the method described in
  Voisard C, de l'Escalopier N, Ricard D, Oudre L. Automatic gait events detection with inertial
  measurement units: healthy subjects and moderate to severe impaired patients. J Neuroeng Rehabil
  2024;21:104. https://doi.org/10.1186/s12984-024-01405-x
with these differences:
  * the model stride is our own (built from manually annotated strides, see build_template), not the
    authors' GAITRite-annotated stride, so the events follow the annotator's IC / TC definitions;
  * the jerk uses Xsens' gravity-free acceleration, so no static start is needed;
  * signals are used at their native rate, long ranges are processed in overlapping chunks;
  * DTW and the matrix profile are implemented here in numpy (no tslearn / stumpy).

Per foot the signals are the sagittal angular velocity of the foot tracker (rotation about the foot
segment's Y axis) and the smoothed jerk magnitude.
"""

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pysioviz.gait_methods.base import (
    INITIAL_CONTACT,
    SIDES,
    TERMINAL_CONTACT,
    DetectedEvent,
    GaitMethod,
    MethodResult,
    ParamSpec,
    TimeRange,
    in_ranges,
    merge_ranges,
)
from pysioviz.gait_methods.xsens_data import FOOT_SEGMENT, XsensGaitData, valid_runs

# Parameters of the published method
W_GYR = 0.5  # weight of the angular velocity in the combined autocorrelation
ALPHA_ACF = 0.7  # relative height of the first autocorrelation peak
MIN_LAG_S = 0.8  # minimum stride duration
ACF_SEARCH_FRAC = 0.25
ACF_MIN_SEARCH_S = 2.0
TWO_FOOT_RATIO = 1.5
AV_START_FRAC, AV_END_FRAC = 1.0 / 3.0, 2.0 / 3.0  # annotation vector: centre third of the window
ITAKURA_MAX_SLOPE = 2.0
MU_MIN = 0.1  # minimum amplitude ratio of a candidate to the reference
FILTER_ORDER, FILTER_FC_HZ = 8, 14.0
JERK_WIN_S = 0.09

TIER_MIN_STRIDES = 3  # annotated strides needed to build a model stride for an activity tier
TIER_STRIDE_RANGE_S = (0.7, 2.2)  # stride durations accepted for tier model strides (stairs are slow)

CHUNK_S = 40.0  # longer ranges are processed in chunks of this length...
CHUNK_OVERLAP_S = 6.0  # ...overlapping by this much
RANGE_MARGIN_S = 1.0


# ------------------------------------------------------------------ template


@dataclass
class StrideTemplate:
    """Model stride: one stride of normalised gyration and jerk with the TC / IC positions in samples."""

    gyr: np.ndarray
    jerk: np.ndarray
    tc: float
    ic: float
    info: str = ''
    n_strides: int = 0

    def resampled(self, n: int) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Template stretched to n samples, event indices scaled accordingly."""
        m = len(self.gyr)
        x = np.linspace(0, m - 1, n)
        k = (n - 1) / (m - 1)
        return (np.interp(x, np.arange(m), self.gyr), np.interp(x, np.arange(m), self.jerk),
                int(round(self.tc * k)), int(round(self.ic * k)))

    def save(self, path: str) -> None:
        np.savez(path, gyr=self.gyr, jerk=self.jerk, tc=self.tc, ic=self.ic, info=self.info)

    @classmethod
    def load(cls, path: str) -> 'StrideTemplate':
        z = np.load(path)
        return cls(z['gyr'].astype(float), z['jerk'].astype(float), float(z['tc']), float(z['ic']),
                   str(z['info']) if 'info' in z else '')


def default_template() -> StrideTemplate:
    from pysioviz.gait_methods import mpdtw_template as t

    return StrideTemplate(np.asarray(t.GYR, dtype=float), np.asarray(t.JERK, dtype=float), t.TC, t.IC, t.INFO)


# ------------------------------------------------------------------ signals


def _lowpass(x: np.ndarray, fs: float) -> np.ndarray:
    from scipy.signal import butter, filtfilt

    fc = min(FILTER_FC_HZ, 0.45 * fs)
    b, a = butter(FILTER_ORDER // 2, fc / (fs / 2))  # 4th order forward-backward = 8th order zero lag
    return filtfilt(b, a, x, axis=0)


def foot_signals(data: XsensGaitData, side: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(sagittal gyration deg/s (N,), free acceleration (N, 3), valid (N,), toa_s (N,)) on the tracker time base."""
    imu, valid = data.segment_imu(FOOT_SEGMENT[side])
    free = data.segment_free_acc(FOOT_SEGMENT[side])
    valid = valid & np.all(np.isfinite(free), axis=1)
    return imu[:, 4], free, valid, data.toa_s


def jerk_magnitude(free: np.ndarray, fs: float) -> np.ndarray:
    """Smoothed magnitude of the acceleration difference (boxcar sum over JERK_WIN_S), as in the method."""
    j = np.append(np.linalg.norm(np.diff(free, axis=0), axis=1), 0.0)
    win = max(3, 2 * int(round(JERK_WIN_S * fs / 2)) + 1)
    out = np.convolve(j, np.ones(win), mode='same')
    h = win // 2
    out[:h] = 0.0
    out[len(out) - h:] = 0.0
    return out


# ------------------------------------------------------------------ stride duration


def _autocorr(f: np.ndarray) -> np.ndarray:
    n = len(f)
    f = f - f.mean()
    fv = np.fft.fft(f, n=2 * n)
    acf = np.real(np.fft.ifft(fv * np.conj(fv))[:n]) / (n - np.arange(n))
    return acf / acf[0] if acf[0] > 0 else acf


def _stride_one_side(gyr: np.ndarray, free: np.ndarray, fs: float) -> int:
    from scipy.signal import find_peaks

    acf = W_GYR * _autocorr(gyr) + (1 - W_GYR) * sum(_autocorr(free[:, k]) for k in range(3)) / 3
    # A quarter of the trial in the published method; short trials (single activity bouts) search up
    # to half of the trial so that a stride of up to ACF_MIN_SEARCH_S still fits
    n_search = max(int(len(acf) * ACF_SEARCH_FRAC), min(len(acf) // 2, int(ACF_MIN_SEARCH_S * fs)))
    y = acf[:n_search]
    i0 = int(round(MIN_LAG_S * fs))
    if len(y) <= i0 + 1:
        return 0
    i_max = i0 + int(np.argmax(y[i0:]))
    seg = y[i0:i_max]
    lam = float(seg.min()) if seg.size else float(y[i0])
    peaks, _ = find_peaks(y, height=lam + ALPHA_ACF * (y[i_max] - lam))
    peaks = peaks[peaks > i0]
    return int(peaks[0]) if len(peaks) else 0


def stride_samples(sig_a, sig_b, fs: float) -> int:
    """Stride duration in samples from the autocorrelation of both feet (0 if none found)."""
    la, lb = _stride_one_side(*sig_a, fs), _stride_one_side(*sig_b, fs)
    if la == 0 or lb == 0:
        return la or lb
    return lb if la / lb >= TWO_FOOT_RATIO else la


# ------------------------------------------------------------------ matrix profile and DTW


def _windows(x: np.ndarray, m: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, m)


def matrix_profile(x: np.ndarray, m: int) -> np.ndarray:
    """z-normalised Euclidean distance of each length-m window to its nearest non-trivial neighbour."""
    w = _windows(x.astype(float), m)
    sd = w.std(axis=1)
    z = (w - w.mean(axis=1, keepdims=True)) / np.where(sd > 1e-9, sd, 1.0)[:, None]
    corr = np.clip(z @ z.T / m, -1.0, 1.0)
    dist = np.sqrt(np.maximum(2.0 * m * (1.0 - corr), 0.0))
    excl = int(np.ceil(m / 4))
    idx = np.arange(len(w))
    dist[np.abs(idx[:, None] - idx[None, :]) <= excl] = np.inf
    dist[sd <= 1e-9, :] = np.inf
    return dist.min(axis=1)


def itakura_mask(n: int, m: int, max_slope: float = ITAKURA_MAX_SLOPE) -> np.ndarray:
    """Boolean (n, m) mask of the Itakura parallelogram (same construction as tslearn)."""
    min_slope = 1.0 / max_slope
    smax, smin = max_slope * n / m, min_slope * n / m
    j = np.arange(m)
    lower = np.ceil(np.maximum(np.round(smin * j, 2), np.round((n - 1) - smax * (m - 1) + smax * j, 2)))
    upper = np.floor(np.minimum(np.round(smax * j, 2), np.round((n - 1) - smin * (m - 1) + smin * j, 2)) + 1)
    rows = np.arange(n)[:, None]
    return (rows >= lower[None, :]) & (rows < upper[None, :])


def dtw_path(a: np.ndarray, b: np.ndarray) -> Tuple[List[Tuple[int, int]], float]:
    """Dependent multidimensional DTW of a (n, d) and b (m, d) with squared Euclidean local cost and an
    Itakura constraint. Returns the warping path and sqrt of the accumulated cost."""
    n, m = len(a), len(b)
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    cost[~itakura_mask(n, m)] = np.inf
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        prev, cur = acc[i - 1], acc[i]
        c = cost[i - 1]
        for j in range(1, m + 1):
            best = prev[j - 1]
            if prev[j] < best:
                best = prev[j]
            if cur[j - 1] < best:
                best = cur[j - 1]
            cur[j] = c[j - 1] + best
    path = [(n - 1, m - 1)]
    i, j = n, m
    while (i, j) != (1, 1):
        steps = ((i - 1, j - 1), (i - 1, j), (i, j - 1))
        i, j = min(steps, key=lambda s: acc[s])
        path.append((i - 1, j - 1))
    return path[::-1], float(np.sqrt(acc[n, m]))


def _pair(gyr: np.ndarray, jerk: np.ndarray) -> np.ndarray:
    return np.column_stack([jerk / max(np.max(jerk), 1e-9), gyr / max(np.max(np.abs(gyr)), 1e-9)])


def map_events(path, tc: int, ic: int) -> Tuple[Optional[int], Optional[int]]:
    """Events of the second sequence carried to the first: TC = first sample matched to the model TC,
    IC = last sample matched to the model IC (as in the method)."""
    tcs = [p[0] for p in path if p[1] == tc]
    ics = [p[0] for p in path if p[1] == ic]
    return (tcs[0] if tcs else None), (ics[-1] if ics else None)


# ------------------------------------------------------------------ detection


@dataclass
class TrialResult:
    strides: List[Tuple[int, int, float]]  # (tc index, ic index, DTW cost)
    stride_s: float
    ref_start: int
    model_corr: float


def reference_stride(gyr, jerk, L: int, template: StrideTemplate):
    """Reference stride of the trial (matrix profile corrected by the swing-centring annotation vector),
    annotated by DTW against the model stride."""
    from scipy import stats

    mp = matrix_profile(gyr, L)
    s = np.abs(gyr) / max(np.max(np.abs(gyr)), 1e-9)
    cs = np.concatenate([[0.0], np.cumsum(s)])
    pos = np.arange(len(gyr) - L + 1)
    av = cs[pos + int(L * AV_END_FRAC)] - cs[pos + int(L * AV_START_FRAC)]
    av = av / max(av.max(), 1e-9)
    fin = np.isfinite(mp)
    if not fin.any():
        return None
    mmax = mp[fin].max()
    k = int(np.argmin(np.where(fin, mp, mmax) + (1 - av) * mmax))
    g_ref, j_ref = gyr[k:k + L], jerk[k:k + L]
    g_m, j_m, tc_m, ic_m = template.resampled(L)
    # circular shift of the model maximizing the joint correlation with the reference
    best, best_c = 0, -np.inf
    for sft in range(L):
        c = stats.pearsonr(g_ref, np.roll(g_m, -sft))[0] + stats.pearsonr(j_ref, np.roll(j_m, -sft))[0]
        if c > best_c:
            best, best_c = sft, c
    g_m, j_m = np.roll(g_m, -best), np.roll(j_m, -best)
    path, _ = dtw_path(_pair(g_ref, j_ref), _pair(g_m, j_m))
    tc, ic = map_events(path, (tc_m - best) % L, (ic_m - best) % L)
    return g_ref, j_ref, tc, ic, k, float(best_c)


def _sliding_pearson(x: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w = _windows(x, len(ref))
    wc = w - w.mean(axis=1, keepdims=True)
    rc = ref - ref.mean()
    sd_w = np.sqrt((wc ** 2).sum(axis=1))
    r = wc @ rc / np.where(sd_w > 1e-12, sd_w, np.inf) / max(np.sqrt((rc ** 2).sum()), 1e-12)
    return r, w.std(axis=1)


def detect_trial(gyr, jerk, other, fs: float, template: StrideTemplate, c_min: float, nms_frac: float,
                 sig_self=None) -> Optional[TrialResult]:
    """All strides of one foot in one trial. `other` = (gyr, free) of the other foot for the stride duration."""
    from scipy.signal import find_peaks

    L = stride_samples(sig_self, other, fs)
    if L < 3 or L >= len(gyr) // 2:
        return None
    ref = reference_stride(gyr, jerk, L, template)
    if ref is None or ref[2] is None or ref[3] is None:
        return None
    g_ref, j_ref, tc_ref, ic_ref, k_ref, model_c = ref
    r_g, sd_g = _sliding_pearson(gyr, g_ref)
    r_j, sd_j = _sliding_pearson(jerk, j_ref)
    w = r_g / 2 + r_j / 2
    ok = (sd_g > MU_MIN * g_ref.std()) & (sd_j > MU_MIN * j_ref.std())
    cost = np.where(ok, w, -np.abs(w) / 10)
    peaks, _ = find_peaks(np.nan_to_num(cost), height=c_min, distance=max(1, int(L * nms_frac)))
    peaks = peaks[np.argsort(-cost[peaks])]
    taken = np.zeros(len(gyr), dtype=bool)
    ref_pair = _pair(g_ref, j_ref)
    strides = []
    for st in peaks:
        path, sim = dtw_path(_pair(gyr[st:st + L], jerk[st:st + L]), ref_pair)
        tc, ic = map_events(path, tc_ref, ic_ref)
        if tc is None or ic is None:
            continue
        lo, hi = st + min(tc, ic), st + max(tc, ic)
        if not taken[lo:hi + 1].any():
            taken[lo:hi + 1] = True
            strides.append((st + tc, st + ic, sim))
    return TrialResult(sorted(strides), L / fs, k_ref, model_c)


# ------------------------------------------------------------------ method


class MpDtwMethod(GaitMethod):
    key = 'mpdtw'
    label = 'MP-DTW (Voisard)'
    description = (
        'Voisard et al. (2024): the most repeated stride of each trial (matrix profile) is annotated by DTW against '
        'a model stride and used as a template to find and annotate every stride (foot sagittal gyration + jerk). '
        'Own implementation with a model stride built from manual annotations.'
    )
    requires = ('scipy',)
    install_hint = 'uv sync'
    params = [
        ParamSpec('template_path', 'Model stride (.npz)', '', kind='file',
                  help='Model stride file (see pysioviz.gait_methods.mpdtw.build_template); empty = built-in.'),
        ParamSpec('c_min', 'Min. stride correlation', 0.35, minimum=0.0, maximum=1.0, step=0.05, decimals=2,
                  help='Minimum correlation with the reference stride for a stride candidate.'),
        ParamSpec('nms_frac', 'Min. candidate spacing', 0.5, minimum=0.1, maximum=1.0, step=0.05, decimals=2,
                  help='Minimum distance between stride candidates, as a fraction of the stride duration.'),
        ParamSpec('tier_templates', 'Model stride per activity tier', False, kind='bool',
                  help='With the "Activity bouts" scope: build a model stride for each activity label from the '
                       f'manual events on its bouts (at least {TIER_MIN_STRIDES} strides), else use the model above.'),
    ]

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        """Each range is one trial with its own reference stride (e.g. one activity bout). A range too
        short for a trial falls back to the merged neighbouring ranges. Without ranges the recording is
        processed in overlapping chunks."""
        p = self.resolve_params(params)
        template = StrideTemplate.load(p['template_path']) if p['template_path'] else default_template()
        return self._detect(data, p, sides, ranges, template)

    def run_tiers(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str],
                  bouts: Sequence[Tuple[float, float, str]], events: Sequence[Tuple[str, str, float]]) -> MethodResult:
        """Run per activity label: bouts of a label whose manual events give at least TIER_MIN_STRIDES
        strides get a model stride built from them, the others the configured model stride."""
        p = self.resolve_params(params)
        fallback = StrideTemplate.load(p['template_path']) if p['template_path'] else default_template()
        result = MethodResult()
        used: List[str] = []
        skipped: List[str] = []
        for label in dict.fromkeys(lab for _, _, lab in bouts):
            ranges = [(s, e) for s, e, lab in bouts if lab == label]
            try:
                template = build_template(data, events, ranges=ranges, info=f'{label} (session annotations)',
                                          stride_range_s=TIER_STRIDE_RANGE_S, min_strides=TIER_MIN_STRIDES)
                used.append(f'{label} ({template.n_strides} strides)')
            except ValueError:
                template = fallback
                skipped.append(label)
            result.events += self._detect(data, p, sides, ranges, template).events
        result.events.sort(key=lambda e: e.toa_s)
        result.notes.append(f'{len(bouts)} activity bouts, each a trial')
        if used:
            result.notes.append("model stride from this session's annotations for: " + ', '.join(used)
                                + ' (annotated bouts of these labels are partly scored on their own model strides)')
        if skipped:
            result.notes.append(f'model stride "{fallback.info or "custom"}" for: {", ".join(skipped)}')
        return result

    def _detect(self, data: XsensGaitData, p: Dict[str, Any], sides: Sequence[str],
                ranges: Optional[Sequence[TimeRange]], template: StrideTemplate) -> MethodResult:
        result = MethodResult()
        sig = {s: foot_signals(data, s) for s in SIDES}
        toa = data.toa_s
        fs = data.sampling_rate_hz
        valid = sig['left'][2] & sig['right'][2]

        def chunked(windows):
            out = []
            for s, e in windows:
                t = s
                while True:
                    out.append((t, min(t + CHUNK_S, e)))
                    if t + CHUNK_S >= e:
                        break
                    t += CHUNK_S - CHUNK_OVERLAP_S
            return out

        def process(c0: float, c1: float, trial_sides):
            """Per side the (event type, toa) of one trial, or None where no trial could be formed."""
            i0, i1 = data.index_range(c0, c1)
            out = {s: None for s in trial_sides}
            if i1 - i0 < 4 or not valid[i0:i1].all():
                parts = valid_runs(valid[i0:i1], 4)
                if not parts:
                    return out
                a, b = max(parts, key=lambda r: r[1] - r[0])  # longest stretch without dropouts
                i0, i1 = i0 + a, i0 + b
            if i1 - i0 <= 3 * (FILTER_ORDER + 1):
                return out
            prepared = {}
            for s in SIDES:
                g, free, _, _ = sig[s]
                gf, ff = _lowpass(g[i0:i1], fs), _lowpass(free[i0:i1], fs)
                prepared[s] = (gf, ff, jerk_magnitude(ff, fs))
            for side in trial_sides:
                other = 'left' if side == 'right' else 'right'
                gf, ff, jk = prepared[side]
                try:
                    res = detect_trial(gf, jk, prepared[other][:2], fs, template, p['c_min'], p['nms_frac'],
                                       sig_self=(gf, ff))
                except (ValueError, np.linalg.LinAlgError):
                    res = None
                if res is not None:
                    out[side] = [(et, float(toa[i0 + k])) for tc, ic, _ in res.strides
                                 for et, k in ((TERMINAL_CONTACT, tc), (INITIAL_CONTACT, ic))]
            return out

        found: Dict[str, List[Tuple[str, float]]] = {s: [] for s in sides}
        failed: List[Tuple[str, float, float]] = []  # (side, start, end) of ranges without a trial
        if ranges:
            trials = [((s - RANGE_MARGIN_S, e + RANGE_MARGIN_S), (s, e)) for s, e in ranges if e > s]
        else:
            windows = [(toa[a], toa[b - 1]) for a, b in valid_runs(valid, 1)]
            trials = [(c, c) for c in chunked(windows)]
            result.notes.append(f'whole recording processed in {CHUNK_S:.0f} s chunks; '
                                'strides are also found outside walking activities')
        for (c0, c1), (k0, k1) in trials:
            for side, evs in process(c0, c1, sides).items():
                if evs is None:
                    failed.append((side, k0, k1))
                else:
                    found[side] += [(et, t) for et, t in evs if k0 <= t <= k1]
        n_fallback = 0
        if ranges and failed:
            # Short ranges: detect over the merged neighbouring ranges and keep what falls inside them
            context = merge_ranges([(s - RANGE_MARGIN_S, e + RANGE_MARGIN_S) for s, e in ranges])
            for c0, c1 in chunked(context):
                todo = [(side, k0, k1) for side, k0, k1 in failed if k1 >= c0 and k0 <= c1]
                if not todo:
                    continue
                res = process(c0, c1, sorted({side for side, _, _ in todo}))
                for side, k0, k1 in todo:
                    if res[side] is not None:
                        found[side] += [(et, t) for et, t in res[side] if k0 <= t <= k1]
            n_fallback = len(failed)
        min_gap = 0.25
        for side in sides:
            for event_type in (TERMINAL_CONTACT, INITIAL_CONTACT):
                times = sorted(t for et, t in found[side] if et == event_type)
                kept: List[float] = []
                for t in times:  # overlapping trials detect the same events twice
                    if not kept or t - kept[-1] > min_gap:
                        kept.append(t)
                result.events += [DetectedEvent(event_type, side, t) for t in kept if in_ranges(t, ranges)]
        if ranges:
            result.notes.append(f'{len(trials)} range(s), each a trial with its own reference stride')
        if n_fallback:
            result.notes.append(f'{n_fallback} foot-range(s) too short for a trial: detected over the merged '
                                'neighbouring ranges instead')
        elif failed:
            result.notes.append(f'{len(failed)} foot-chunk(s) without a detectable stride duration or reference stride')
        result.notes.append(f'model stride: {template.info or "custom"}')
        result.events.sort(key=lambda e: e.toa_s)
        return result


# ------------------------------------------------------------------ template building


def build_template(data: XsensGaitData, events: Sequence[Tuple[str, str, float]], n: int = 100,
                   ranges: Optional[Sequence[TimeRange]] = None, info: str = '',
                   stride_range_s: Tuple[float, float] = (0.7, 1.6), min_strides: int = 5) -> StrideTemplate:
    """Model stride from manually annotated strides: windows [TC - 0.3 T, TC + 0.7 T] (T = time to the
    next TC of the same foot, with one IC in between), resampled to n samples, each channel normalised
    by its maximum, averaged over strides and both feet."""
    fs = data.sampling_rate_hz
    toa = data.toa_s
    gyrs, jerks, ic_pos = [], [], []
    for side in SIDES:
        g, free, valid, _ = foot_signals(data, side)
        tcs = sorted(t for e, s, t in events if s == side and e == TERMINAL_CONTACT)
        ics = sorted(t for e, s, t in events if s == side and e == INITIAL_CONTACT)
        for t0, t1 in zip(tcs[:-1], tcs[1:]):
            T = t1 - t0
            if not stride_range_s[0] <= T <= stride_range_s[1] or (ranges and not in_ranges(t0, ranges)):
                continue
            mid = [t for t in ics if t0 < t < t1]
            if len(mid) != 1:
                continue
            a, b = data.index_range(t0 - 0.3 * T - 1.0, t1 + 1.0)
            if not valid[a:b].all():
                continue
            gf = _lowpass(g[a:b], fs)
            jk = jerk_magnitude(_lowpass(free[a:b], fs), fs)
            x = np.linspace(t0 - 0.3 * T, t0 + 0.7 * T, n)
            gs, js = np.interp(x, toa[a:b], gf), np.interp(x, toa[a:b], jk)
            gyrs.append(gs / np.max(np.abs(gs)))
            jerks.append(js / np.max(js))
            ic_pos.append((mid[0] - t0) / T)
    if len(gyrs) < min_strides:
        raise ValueError(f'only {len(gyrs)} usable annotated strides (need at least {min_strides})')
    tc = 0.3 * (n - 1)
    ic = (0.3 + float(np.median(ic_pos))) * (n - 1)
    info = info or f'{len(gyrs)} annotated strides'
    return StrideTemplate(np.mean(gyrs, axis=0), np.mean(jerks, axis=0), tc, ic, info, len(gyrs))


def write_template_module(template: StrideTemplate, path: str) -> None:
    """Write a template as the importable module used for the built-in default."""
    fmt = lambda a: '[' + ', '.join(f'{v:.5f}' for v in a) + ']'  # noqa: E731
    with open(path, 'w', encoding='utf-8') as f:
        f.write('"""Built-in MP-DTW model stride (generated by pysioviz.gait_methods.mpdtw.write_template_module)."""\n\n')
        f.write(f'INFO = {json.dumps(template.info)}\n')
        f.write(f'TC = {template.tc:.3f}\n')
        f.write(f'IC = {template.ic:.3f}\n')
        f.write(f'GYR = {fmt(template.gyr)}\n')
        f.write(f'JERK = {fmt(template.jerk)}\n')
