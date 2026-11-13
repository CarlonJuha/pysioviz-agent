"""
Gait events with Desailly's high-pass algorithm (HPA) on Xsens segment positions.

Desailly et al. (2009) high-pass filter the forward coordinate of the heel and metatarsal markers so the
walking progression is removed and the contact discontinuities stand out: initial contact is at the
maxima of the filtered heel signal, toe-off at the minima of the filtered toe signal. The high-pass
cut-offs are multiples of the gait (stride) frequency, which is estimated from the signal's spectrum
in each analysed stretch. Here the Xsens ankle ('Foot' origin) stands in for the heel and the toe for
the metatarsal marker; the forward coordinate is taken relative to the pelvis along its heading by
default (progression already removed), or as the global position along the heading as in the original.

Desailly E, Daniel Y, Sardain P, Lacouture P. Foot contact event detection using kinematic data in
cerebral palsy children and normal adults gait. Gait Posture 2009;29(1):76-80.
"""

from typing import Any, Dict, Optional, Sequence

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
from pysioviz.gait_methods.foot_pelvis import SEGMENTS, foot_pelvis_distance_m
from pysioviz.gait_methods.xsens_data import XsensGaitData, valid_runs

RANGE_MARGIN_S = 2.0
COORDINATES = (
    ('pelvis', 'Relative to the pelvis'),
    ('global', 'Global, along the pelvis heading'),
)
# Stride frequency search band for the automatic estimate
GAIT_FREQ_BAND_HZ = (0.4, 1.6)


def forward_position_m(data: XsensGaitData, side: str, segment: str, coordinate: str):
    """(toa_s, forward coordinate in metres, valid) of a foot point on the pose time base."""
    if coordinate == 'pelvis':
        return foot_pelvis_distance_m(data, side, segment)
    toa, pos, valid = data.segment_position_m(f'{side.capitalize()} {segment}')
    fwd = np.sum(pos[:, :2] * data.pelvis_heading(), axis=1)
    return toa, fwd, valid & np.isfinite(fwd)


def stride_frequency_hz(x: np.ndarray, fs: float) -> Optional[float]:
    """Dominant frequency of x in the stride band (None if the stretch is too short)."""
    n = len(x)
    if n < 4 * fs / GAIT_FREQ_BAND_HZ[0]:
        return None
    x = x - np.polyval(np.polyfit(np.arange(n), x, 1), np.arange(n))  # remove progression / drift
    spec = np.abs(np.fft.rfft(x * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    band = (freqs >= GAIT_FREQ_BAND_HZ[0]) & (freqs <= GAIT_FREQ_BAND_HZ[1])
    return float(freqs[band][np.argmax(spec[band])]) if band.any() else None


class DesaillyHpaMethod(GaitMethod):
    key = 'xsens_desailly_hpa'
    label = 'Xsens Desailly high-pass (HPA)'
    description = (
        "Desailly et al. (2009): the forward coordinate of the heel (ankle) and toe is high-pass filtered at a "
        "multiple of the gait frequency; IC at the maxima of the filtered heel signal, TC at the minima of the "
        "filtered toe signal. Forward is along the pelvis heading, relative to the pelvis or global."
    )
    requires = ('scipy',)
    install_hint = 'uv sync'
    params = [
        ParamSpec('coordinate', 'Forward coordinate', 'pelvis', kind='choice', choices=COORDINATES),
        ParamSpec('ic_segment', 'IC (heel) point', 'Foot', kind='choice', choices=SEGMENTS),
        ParamSpec('tc_segment', 'TC (toe) point', 'Toe', kind='choice', choices=SEGMENTS),
        ParamSpec('gait_freq_hz', 'Gait frequency', 0.0, minimum=0.0, maximum=3.0, step=0.05, unit='Hz',
                  help='Stride frequency the cut-offs are relative to; 0 = estimate it per analysed stretch.'),
        ParamSpec('ic_cutoff_factor', 'IC high-pass × gait freq.', 0.5, minimum=0.1, maximum=3.0, step=0.1, decimals=2),
        ParamSpec('tc_cutoff_factor', 'TC high-pass × gait freq.', 1.1, minimum=0.1, maximum=3.0, step=0.1, decimals=2),
        ParamSpec('lowpass_hz', 'Low-pass cutoff', 7.0, minimum=0.0, maximum=20.0, step=0.5, decimals=1, unit='Hz',
                  help='Zero-lag low-pass applied before the high-pass (0 = none).'),
        ParamSpec('min_prominence_m', 'Min. extremum prominence', 0.03, minimum=0.005, maximum=1.0, step=0.005,
                  decimals=3, unit='m'),
        ParamSpec('min_stride_s', 'Min. stride time', 0.6, minimum=0.1, maximum=3.0, step=0.05, unit='s',
                  help='Minimum time between two extrema of the same kind on one leg.'),
    ]

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        from scipy.signal import butter, filtfilt, find_peaks

        p = self.resolve_params(params)
        result = MethodResult()
        windows = merge_ranges([(s - RANGE_MARGIN_S, e + RANGE_MARGIN_S) for s, e in ranges]) if ranges else None
        freqs_used = []

        for side in sides:
            for sign, event_type, segment, factor in (
                    (1.0, INITIAL_CONTACT, p['ic_segment'], p['ic_cutoff_factor']),
                    (-1.0, TERMINAL_CONTACT, p['tc_segment'], p['tc_cutoff_factor'])):
                toa, x, valid = forward_position_m(data, side, segment, p['coordinate'])
                fs = (len(toa) - 1) / (toa[-1] - toa[0]) if len(toa) > 1 else data.sampling_rate_hz
                mask = valid.copy()
                if windows is not None:
                    in_window = np.zeros(len(toa), dtype=bool)
                    for s, e in windows:
                        in_window |= (toa >= s) & (toa <= e)
                    mask &= in_window
                distance = max(1, int(round(p['min_stride_s'] * fs)))
                for start, end in valid_runs(mask, min_len=max(3 * distance, 24)):
                    seg = x[start:end]
                    if p['lowpass_hz'] and 0 < p['lowpass_hz'] < fs / 2:
                        b, a = butter(2, p['lowpass_hz'] / (fs / 2))  # 2nd order run twice = 4th order zero lag
                        seg = filtfilt(b, a, seg)
                    f_gait = p['gait_freq_hz'] or stride_frequency_hz(seg, fs)
                    if not f_gait:
                        continue
                    freqs_used.append(f_gait)
                    b, a = butter(2, min(factor * f_gait, 0.45 * fs) / (fs / 2), btype='high')
                    if len(seg) <= 3 * max(len(a), len(b)):
                        continue
                    seg = filtfilt(b, a, seg)
                    seg_toa = toa[start:end]
                    peaks, _ = find_peaks(sign * seg, prominence=p['min_prominence_m'], distance=distance)
                    for i in peaks:
                        t = float(seg_toa[i])
                        if in_ranges(t, ranges):
                            result.events.append(DetectedEvent(event_type, side, t))
            if not any(e.side == side for e in result.events):
                result.notes.append(f'{side}: no HPA extrema found')
        if freqs_used and not p['gait_freq_hz']:
            result.notes.append(f'gait frequency estimated per stretch: median {np.median(freqs_used):.2f} Hz '
                                f'({min(freqs_used):.2f}-{max(freqs_used):.2f})')
        result.events.sort(key=lambda e: e.toa_s)
        return result
