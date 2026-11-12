"""
Gait events from the fore-aft separation of the legs (Xsens segment positions).

The signed distance between the right and left leg along the pelvis' forward direction peaks during
double support: the leading leg has just made initial contact and the trailing foot is about to
leave the ground; once the separation starts to shrink, the trailing foot is swinging forward.
At a maximum (right leg ahead) the leading leg gets IC and the trailing leg TC; at a minimum the
other way round - each shifted by a configurable offset (calibrate them with the comparison).

Which point of the leg is used matters (P20 data): the ankle (Xsens 'Foot' origin) separation peaks
~40 ms after IC, the toe separation ~35 ms before the trailing foot's TC, the shank (knee) separation
is a weak cue. The default therefore takes IC from the ankles and TC from the toes.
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
SEGMENTS = (
    ('Foot', 'Ankle (foot segment origin)'),
    ('Toe', 'Toe'),
    ('Lower Leg', 'Shank (knee)'),
)


def leg_separation_m(data: XsensGaitData, segment: str = 'Foot'):
    """(toa_s, signed fore-aft separation right minus left in metres, valid) on the pose time base."""
    toa, right, valid_r = data.segment_position_m(f'Right {segment}')
    _, left, valid_l = data.segment_position_m(f'Left {segment}')
    heading = data.pelvis_heading()
    sep = np.sum((right[:, :2] - left[:, :2]) * heading, axis=1)
    return toa, sep, valid_r & valid_l & np.isfinite(sep)


class LegSeparationMethod(GaitMethod):
    key = 'xsens_leg_separation'
    label = 'Xsens leg separation'
    description = (
        'Signed fore-aft distance between the right and left leg along the pelvis heading. At its extrema the '
        'leading leg gets IC and the trailing leg TC (once the separation shrinks, the rear foot has left the '
        'ground). By default IC comes from the ankles and TC from the toes; offsets shift the events.'
    )
    requires = ('scipy',)
    install_hint = 'uv sync'
    params = [
        ParamSpec('ic_segment', 'IC from separation of', 'Foot', kind='choice', choices=SEGMENTS),
        ParamSpec('tc_segment', 'TC from separation of', 'Toe', kind='choice', choices=SEGMENTS),
        ParamSpec('lowpass_hz', 'Low-pass cutoff', 6.0, minimum=0.5, maximum=20.0, step=0.5, decimals=1, unit='Hz'),
        ParamSpec('min_prominence_m', 'Min. extremum prominence', 0.05, minimum=0.01, maximum=1.0, step=0.01,
                  decimals=2, unit='m', help='How far the separation must swing to count as a step.'),
        ParamSpec('min_stride_s', 'Min. stride time', 0.6, minimum=0.1, maximum=3.0, step=0.05, unit='s',
                  help='Minimum time between two maxima (or two minima).'),
        ParamSpec('ic_offset_s', 'IC offset (leading leg)', -0.04, minimum=-0.5, maximum=0.5, step=0.01,
                  decimals=3, unit='s'),
        ParamSpec('tc_offset_s', 'TC offset (trailing leg)', 0.035, minimum=-0.5, maximum=0.5, step=0.01,
                  decimals=3, unit='s'),
    ]

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        from scipy.signal import butter, filtfilt, find_peaks

        p = self.resolve_params(params)
        result = MethodResult()
        windows = merge_ranges([(s - RANGE_MARGIN_S, e + RANGE_MARGIN_S) for s, e in ranges]) if ranges else None

        # (segment, event type, which leg gets it at a 'right ahead' maximum, offset)
        sources = (
            (p['ic_segment'], INITIAL_CONTACT, 'leading', float(p['ic_offset_s'])),
            (p['tc_segment'], TERMINAL_CONTACT, 'trailing', float(p['tc_offset_s'])),
        )
        for segment, event_type, role, offset in sources:
            toa, sep, valid = leg_separation_m(data, segment)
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
                seg = sep[start:end]
                if b is not None and len(seg) > 3 * max(len(a), len(b)):
                    seg = filtfilt(b, a, seg)
                seg_toa = toa[start:end]
                # +1: right leg ahead; -1: left leg ahead
                for sign, ahead, behind in ((1.0, 'right', 'left'), (-1.0, 'left', 'right')):
                    side = ahead if role == 'leading' else behind
                    if side not in sides:
                        continue
                    peaks, _ = find_peaks(sign * seg, prominence=p['min_prominence_m'], distance=distance)
                    for i in peaks:
                        t = float(seg_toa[i]) + offset
                        if in_ranges(t, ranges):
                            result.events.append(DetectedEvent(event_type, side, t))
        if not result.events:
            result.notes.append('no leg separation extrema found')
        result.events.sort(key=lambda e: e.toa_s)
        return result
