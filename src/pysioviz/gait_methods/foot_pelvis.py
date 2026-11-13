"""
Gait events from the fore-aft distance between each foot and the pelvis (Xsens segment positions).

The coordinate-based method of Zeni et al. (2008): along the walking direction the foot is furthest
in front of the pelvis around initial contact and furthest behind it around terminal contact. Per leg,
IC is placed at the maxima and TC at the minima of the signed foot - pelvis distance along the pelvis
heading, each shifted by a configurable offset (calibrate them with the comparison).

Zeni JA, Richards JG, Higginson JS. Two simple methods for determining gait events during treadmill
and overground walking using kinematic data. Gait Posture 2008;27(4):710-714.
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
from pysioviz.gait_methods.xsens_data import PELVIS_SEGMENT, XsensGaitData, valid_runs

# Extra data loaded around each range so filters and peak prominence are not cut off at the edges
RANGE_MARGIN_S = 2.0
SEGMENTS = (
    ('Foot', 'Ankle (foot segment origin)'),
    ('Toe', 'Toe'),
)


def foot_pelvis_distance_m(data: XsensGaitData, side: str, segment: str = 'Foot'):
    """(toa_s, signed fore-aft distance of the foot point ahead of the pelvis in metres, valid), pose time base."""
    toa, foot, valid_f = data.segment_position_m(f'{side.capitalize()} {segment}')
    _, pelvis, valid_p = data.segment_position_m(PELVIS_SEGMENT)
    dist = np.sum((foot[:, :2] - pelvis[:, :2]) * data.pelvis_heading(), axis=1)
    return toa, dist, valid_f & valid_p & np.isfinite(dist)


class FootPelvisDistanceMethod(GaitMethod):
    key = 'xsens_foot_pelvis'
    label = 'Xsens foot-pelvis distance'
    description = (
        'Per leg, the fore-aft distance of the foot from the pelvis along the pelvis heading (Zeni et al. 2008): '
        'IC at its maxima (foot furthest ahead), TC at its minima (foot furthest behind). Offsets shift the events.'
    )
    requires = ('scipy',)
    install_hint = 'uv sync'
    params = [
        ParamSpec('ic_segment', 'IC from distance of', 'Foot', kind='choice', choices=SEGMENTS),
        ParamSpec('tc_segment', 'TC from distance of', 'Toe', kind='choice', choices=SEGMENTS),
        ParamSpec('lowpass_hz', 'Low-pass cutoff', 6.0, minimum=0.5, maximum=20.0, step=0.5, decimals=1, unit='Hz',
                  help='Zero-phase Butterworth low-pass applied to the distance before peak search (0 = none).'),
        ParamSpec('min_prominence_m', 'Min. extremum prominence', 0.05, minimum=0.01, maximum=1.0, step=0.01,
                  decimals=2, unit='m', help='How far the foot must swing past the pelvis to count as a step.'),
        ParamSpec('min_stride_s', 'Min. stride time', 0.6, minimum=0.1, maximum=3.0, step=0.05, unit='s',
                  help='Minimum time between two extrema of the same kind on one leg.'),
        # Raw extrema by default. On P20 the ankle is furthest ahead ~45 ms before IC and the toe
        # furthest behind ~10 ms before TC; set offsets only to correct such a known bias.
        ParamSpec('ic_offset_s', 'IC offset', 0.0, minimum=-0.5, maximum=0.5, step=0.005, decimals=3, unit='s',
                  help='IC = time the foot is furthest ahead + offset.'),
        ParamSpec('tc_offset_s', 'TC offset', 0.0, minimum=-0.5, maximum=0.5, step=0.005, decimals=3, unit='s',
                  help='TC = time the foot is furthest behind + offset.'),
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
            for sign, event_type, segment, offset in ((1.0, INITIAL_CONTACT, p['ic_segment'], p['ic_offset_s']),
                                                      (-1.0, TERMINAL_CONTACT, p['tc_segment'], p['tc_offset_s'])):
                toa, dist, valid = foot_pelvis_distance_m(data, side, segment)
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
                    seg = dist[start:end]
                    if b is not None and len(seg) > 3 * max(len(a), len(b)):
                        seg = filtfilt(b, a, seg)
                    seg_toa = toa[start:end]
                    peaks, _ = find_peaks(sign * seg, prominence=p['min_prominence_m'], distance=distance)
                    for i in peaks:
                        t = float(seg_toa[i]) + float(offset)
                        if in_ranges(t, ranges):
                            result.events.append(DetectedEvent(event_type, side, t))
            if not any(e.side == side for e in result.events):
                result.notes.append(f'{side}: no foot-pelvis distance extrema found')
        result.events.sort(key=lambda e: e.toa_s)
        return result
