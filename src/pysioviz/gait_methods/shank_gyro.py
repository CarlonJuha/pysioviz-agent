"""
Gait events from the sagittal angular velocity of the shank (Xsens lower leg trackers).

Threshold-based peak method in the style of Maqbool et al. (2016): the shank's sagittal angular
velocity is mean-subtracted and low-pass filtered (first-order Butterworth, 6 Hz); its largest peaks
are mid-swing. Toe-off is the trough before each mid-swing, heel contact the trough after it.

Maqbool HF, Husman MAB, Awad MI, Abouhossein A, Iqbal N, Dehghani-Sanij AA. A real-time gait event
detection for lower limb prosthesis control and evaluation. IEEE Trans Neural Syst Rehabil Eng
2017;25(9):1500-1509 (conference version 2016).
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
from pysioviz.gait_methods.xsens_data import XsensGaitData, valid_runs

RANGE_MARGIN_S = 2.0
SHANK_SEGMENT = {'left': 'Left Lower Leg', 'right': 'Right Lower Leg'}
HC_CHOICES = (
    ('first', 'First trough after mid-swing'),
    ('deepest', 'Deepest trough in the search window'),
)


def shank_sagittal_gyro_dps(data: XsensGaitData, side: str):
    """(toa_s, sagittal shank angular velocity in deg/s with forward swing positive, valid), tracker time base.

    The segment frame has Y pointing left, so a forward swing of the lower leg is a rotation about -Y."""
    imu, valid = data.segment_imu(SHANK_SEGMENT[side])
    return data.toa_s, -imu[:, 4], valid


def _troughs(x: np.ndarray, lo: int, hi: int):
    """Indices of local minima of x in [lo, hi)."""
    lo, hi = max(lo, 1), min(hi, len(x) - 1)
    if hi <= lo:
        return np.array([], dtype=int)
    i = np.arange(lo, hi)
    return i[(x[i] < x[i - 1]) & (x[i] <= x[i + 1])]


class ShankGyroMethod(GaitMethod):
    key = 'xsens_shank_gyro'
    label = 'Xsens shank gyroscope peaks'
    description = (
        'Sagittal angular velocity of the shank tracker, mean-subtracted and low-pass filtered (Maqbool et al.): '
        'its largest peaks are mid-swing; TC is the trough before each mid-swing, IC the trough after it.'
    )
    requires = ('scipy',)
    install_hint = 'uv sync'
    params = [
        ParamSpec('lowpass_hz', 'Low-pass cutoff', 6.0, minimum=0.5, maximum=25.0, step=0.5, decimals=1, unit='Hz',
                  help='First-order Butterworth, applied forwards and backwards (zero lag).'),
        ParamSpec('min_swing_dps', 'Min. mid-swing peak', 100.0, minimum=10.0, maximum=600.0, step=10.0, decimals=0,
                  unit='°/s', help='Mid-swing peaks must exceed this (after mean subtraction).'),
        ParamSpec('min_stride_s', 'Min. stride time', 0.6, minimum=0.1, maximum=3.0, step=0.05, unit='s',
                  help='Minimum time between two mid-swing peaks.'),
        ParamSpec('tc_window_s', 'TC search before mid-swing', 0.4, minimum=0.05, maximum=1.0, step=0.05, unit='s'),
        ParamSpec('ic_window_s', 'IC search after mid-swing', 0.4, minimum=0.05, maximum=1.0, step=0.05, unit='s'),
        ParamSpec('ic_trough', 'IC trough', 'first', kind='choice', choices=HC_CHOICES),
    ]

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        from scipy.signal import butter, filtfilt, find_peaks

        p = self.resolve_params(params)
        result = MethodResult()
        windows = merge_ranges([(s - RANGE_MARGIN_S, e + RANGE_MARGIN_S) for s, e in ranges]) if ranges else None

        for side in sides:
            toa, gyr, valid = shank_sagittal_gyro_dps(data, side)
            fs = (len(toa) - 1) / (toa[-1] - toa[0]) if len(toa) > 1 else data.sampling_rate_hz
            mask = valid.copy()
            if windows is not None:
                in_window = np.zeros(len(toa), dtype=bool)
                for s, e in windows:
                    in_window |= (toa >= s) & (toa <= e)
                mask &= in_window
            distance = max(1, int(round(p['min_stride_s'] * fs)))
            n_tc, n_ic = int(round(p['tc_window_s'] * fs)), int(round(p['ic_window_s'] * fs))
            b, a = butter(1, min(p['lowpass_hz'], 0.45 * fs) / (fs / 2))
            for start, end in valid_runs(mask, min_len=max(3 * distance, 12)):
                x = gyr[start:end] - np.mean(gyr[start:end])
                if len(x) > 3 * max(len(a), len(b)):
                    x = filtfilt(b, a, x)
                seg_toa = toa[start:end]
                mid_swing, _ = find_peaks(x, height=p['min_swing_dps'], distance=distance)
                for k, ms in enumerate(mid_swing):
                    # TC: deepest trough before mid-swing, not before the previous mid-swing
                    lo = max(ms - n_tc, mid_swing[k - 1] + 1 if k else 0)
                    tr = _troughs(x, lo, ms)
                    if len(tr):
                        t = float(seg_toa[tr[np.argmin(x[tr])]])
                        if in_ranges(t, ranges):
                            result.events.append(DetectedEvent(TERMINAL_CONTACT, side, t))
                    # IC: trough after mid-swing, not after the next mid-swing
                    hi = min(ms + n_ic, mid_swing[k + 1] if k + 1 < len(mid_swing) else len(x))
                    tr = _troughs(x, ms + 1, hi)
                    if len(tr):
                        i = tr[0] if p['ic_trough'] == 'first' else tr[np.argmin(x[tr])]
                        t = float(seg_toa[i])
                        if in_ranges(t, ranges):
                            result.events.append(DetectedEvent(INITIAL_CONTACT, side, t))
            if not any(e.side == side for e in result.events):
                result.notes.append(f'{side}: no shank mid-swing peaks found')
        result.events.sort(key=lambda e: e.toa_s)
        return result
