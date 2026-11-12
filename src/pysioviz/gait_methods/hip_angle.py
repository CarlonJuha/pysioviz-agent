"""
Gait events from hip flexion extrema (Xsens segment orientations).

During walking the hip reaches maximum flexion in terminal swing, just before initial contact,
and maximum extension around the end of stance, close to terminal contact. This method places IC
at hip flexion maxima and TC at hip extension maxima (flexion minima), each shifted by a
configurable offset. Use the comparison against manual annotations to estimate those offsets.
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

# Extra data loaded around each range so filters and peak prominence are not cut off at the edges
RANGE_MARGIN_S = 2.0


class HipAngleExtremaMethod(GaitMethod):
    key = 'xsens_hip_angle'
    label = 'Xsens hip angle extrema'
    description = (
        'IC at maximum hip flexion and TC at maximum hip extension, per leg. Hip flexion is computed '
        'from the Xsens pelvis and upper leg orientations. Offsets shift the events relative to the extrema.'
    )
    requires = ('scipy',)
    install_hint = 'uv sync'
    params = [
        ParamSpec('lowpass_hz', 'Low-pass cutoff', 6.0, minimum=0.5, maximum=20.0, step=0.5, decimals=1, unit='Hz',
                  help='Zero-phase Butterworth low-pass applied to the hip angle before peak search (0 = none).'),
        ParamSpec('min_prominence_deg', 'Min. peak prominence', 8.0, minimum=0.5, maximum=60.0, step=0.5, decimals=1,
                  unit='°', help='Extrema must stand out at least this much from the surrounding signal.'),
        ParamSpec('min_stride_s', 'Min. stride time', 0.6, minimum=0.1, maximum=3.0, step=0.05, unit='s',
                  help='Minimum time between two extrema of the same kind on one leg.'),
        ParamSpec('ic_offset_s', 'IC offset', 0.0, minimum=-0.5, maximum=0.5, step=0.01, decimals=3, unit='s',
                  help='IC = time of maximum flexion + offset.'),
        ParamSpec('tc_offset_s', 'TC offset', 0.0, minimum=-0.5, maximum=0.5, step=0.01, decimals=3, unit='s',
                  help='TC = time of maximum extension + offset.'),
    ]

    def run(
        self,
        data: XsensGaitData,
        params: Dict[str, Any],
        sides: Sequence[str] = SIDES,
        ranges: Optional[Sequence[TimeRange]] = None,
    ) -> MethodResult:
        from scipy.signal import butter, filtfilt, find_peaks

        p = self.resolve_params(params)
        result = MethodResult()
        windows = merge_ranges([(s - RANGE_MARGIN_S, e + RANGE_MARGIN_S) for s, e in ranges]) if ranges else None

        for side in sides:
            toa, angle, valid = data.hip_flexion_deg(side)
            fs = (len(toa) - 1) / (toa[-1] - toa[0]) if len(toa) > 1 else data.sampling_rate_hz
            mask = valid.copy()
            if windows is not None:
                in_window = np.zeros(len(toa), dtype=bool)
                for s, e in windows:
                    in_window |= (toa >= s) & (toa <= e)
                mask &= in_window

            distance = max(1, int(round(p['min_stride_s'] * fs)))
            b = a = None
            if p['lowpass_hz'] and 0 < p['lowpass_hz'] < fs / 2:
                b, a = butter(2, p['lowpass_hz'] / (fs / 2))

            for start, end in valid_runs(mask, min_len=max(3 * distance, 12)):
                seg = angle[start:end]
                if b is not None and len(seg) > 3 * max(len(a), len(b)):
                    seg = filtfilt(b, a, seg)
                seg_toa = toa[start:end]
                for sign, event_type, offset in ((1.0, INITIAL_CONTACT, p['ic_offset_s']),
                                                 (-1.0, TERMINAL_CONTACT, p['tc_offset_s'])):
                    peaks, _ = find_peaks(sign * seg, prominence=p['min_prominence_deg'], distance=distance)
                    for i in peaks:
                        t = float(seg_toa[i]) + float(offset)
                        if in_ranges(t, ranges):
                            result.events.append(DetectedEvent(event_type, side, t))
            n_side = sum(1 for e in result.events if e.side == side)
            if n_side == 0:
                result.notes.append(f'{side}: no hip angle extrema found')
        result.events.sort(key=lambda e: e.toa_s)
        return result
