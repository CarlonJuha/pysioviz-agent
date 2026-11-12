"""
Gait event detection with gaitmap (https://gaitmap.readthedocs.io) on the Xsens foot IMUs.

- ZUPT stance: gaitmap zero-velocity detectors find the foot's still phases; IC = stance start,
  TC = stance end. ZUPT windows sit inside foot-flat, so IC tends to be late and TC early.
- Herzer events: gaitmap HerzerEventDetection (MIT). It needs segmented strides, which are taken
  from consecutive ZUPT stance ends (foot leaving the ground) or, if `gaitmap_mad` is installed,
  from Barth DTW stride segmentation.
- Rampp events: Barth DTW + RamppEventDetection, both from `gaitmap_mad` (AGPL-3.0); only offered
  when `gaitmap_mad` is installed.

gaitmap is an optional dependency (`uv sync --extra gaitmap`).
"""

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
    StancePhase,
    TimeRange,
    in_ranges,
    merge_ranges,
    module_available,
)
from pysioviz.gait_methods.xsens_data import FBF_COLUMNS, XsensGaitData, valid_runs

RANGE_MARGIN_S = 2.0
GAITMAP_HINT = 'uv sync --extra gaitmap'
GAITMAP_MAD_HINT = 'uv sync --extra gaitmap-mad (AGPL-3.0)'

ZUPT_DETECTORS = (
    ('norm_gyr', 'Gyroscope norm'),
    ('ared', 'Angular rate energy (ARED)'),
    ('shoe', 'SHOE (acc + gyr)'),
)
ZUPT_DEFAULT_THRESHOLDS = {'norm_gyr': 15.0, 'ared': 180.0, 'shoe': 2310129700.0}


def gaitmap_versions() -> Dict[str, str]:
    versions = {}
    for name in ('gaitmap', 'gaitmap_mad'):
        if module_available(name):
            try:
                versions[name] = __import__(name).__version__
            except Exception:
                versions[name] = 'unknown'
    return versions


def _zupt_params(prefix_label: str = '') -> List[ParamSpec]:
    return [
        ParamSpec('zupt_detector', f'{prefix_label}ZUPT detector', 'norm_gyr', kind='choice', choices=ZUPT_DETECTORS,
                  help='gaitmap zero-velocity detector used to find the still (stance) phases of the foot.'),
        ParamSpec('zupt_threshold', f'{prefix_label}ZUPT threshold', 0.0, minimum=0.0, maximum=1e10, step=1.0,
                  decimals=1, help='Inactive signal threshold; 0 = the detector default '
                  '(gyr norm 15 deg/s, ARED 180, SHOE 2.31e9).'),
        ParamSpec('zupt_window_s', f'{prefix_label}ZUPT window', 0.15, minimum=0.03, maximum=1.0, step=0.01, unit='s',
                  help='Moving window length of the detector.'),
        ParamSpec('merge_gap_s', f'{prefix_label}Merge gaps below', 0.1, minimum=0.0, maximum=1.0, step=0.01, unit='s',
                  help='Still phases separated by a shorter movement are merged into one stance.'),
        ParamSpec('min_stance_s', f'{prefix_label}Min. stance', 0.15, minimum=0.0, maximum=2.0, step=0.01, unit='s',
                  help='Still phases shorter than this are ignored.'),
    ]


def _make_zupt_detector(p: Dict[str, Any]):
    from gaitmap.zupt_detection import AredZuptDetector, NormZuptDetector, ShoeZuptDetector

    kind = p['zupt_detector']
    threshold = float(p['zupt_threshold']) or ZUPT_DEFAULT_THRESHOLDS[kind]
    window = float(p['zupt_window_s'])
    if kind == 'norm_gyr':
        return NormZuptDetector(sensor='gyr', window_length_s=window, inactive_signal_threshold=threshold)
    if kind == 'ared':
        return AredZuptDetector(sensor='gyr', window_length_s=window, inactive_signal_threshold=threshold)
    if kind == 'shoe':
        return ShoeZuptDetector(window_length_s=window, inactive_signal_threshold=threshold)
    raise ValueError(f'Unknown ZUPT detector {kind!r}')


def _chunks(data: XsensGaitData, side: str, ranges: Optional[Sequence[TimeRange]], min_len: int):
    """Yield (start index, FBF DataFrame) for each continuous valid stretch of foot IMU data
    inside the requested ranges (plus a margin)."""
    import pandas as pd

    fbf, valid = data.foot_imu_fbf(side)
    toa = data.toa_s
    if ranges:
        mask = np.zeros(len(toa), dtype=bool)
        for s, e in merge_ranges([(s - RANGE_MARGIN_S, e + RANGE_MARGIN_S) for s, e in ranges]):
            i0, i1 = data.index_range(s, e)
            mask[i0:i1] = True
        mask &= valid
    else:
        mask = valid
    for start, end in valid_runs(mask, min_len=min_len):
        yield start, pd.DataFrame(fbf[start:end], columns=list(FBF_COLUMNS))


def _stance_intervals(detector, df, fs: float, p: Dict[str, Any]) -> List[Tuple[int, int]]:
    """Still phases [start, end) in chunk samples, merged and filtered by duration.
    Phases touching the chunk edges are dropped (their real start or end is unknown)."""
    detector = detector.clone().detect(df, sampling_rate_hz=fs)
    intervals = [(int(s), int(e)) for s, e in detector.zupts_[['start', 'end']].to_numpy()]
    merged: List[List[int]] = []
    gap = int(round(float(p['merge_gap_s']) * fs))
    for s, e in intervals:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    min_len = int(round(float(p['min_stance_s']) * fs))
    n = len(df)
    return [(s, e) for s, e in merged if e - s >= max(1, min_len) and s > 0 and e < n]


class ZuptStanceMethod(GaitMethod):
    key = 'gaitmap_zupt'
    label = 'gaitmap ZUPT stance'
    description = (
        'Foot still phases from a gaitmap ZUPT detector on the foot IMU. IC = stance start, TC = stance end; '
        'stance phases are shown as bars. ZUPTs cover foot-flat, so IC tends to be late and TC early.'
    )
    requires = ('gaitmap',)
    install_hint = GAITMAP_HINT
    params = _zupt_params()

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        p = self.resolve_params(params)
        detector = _make_zupt_detector(p)
        fs = data.sampling_rate_hz
        toa = data.toa_s
        result = MethodResult()
        for side in sides:
            for start, df in _chunks(data, side, ranges, min_len=int(fs)):
                for s, e in _stance_intervals(detector, df, fs, p):
                    t_start, t_end = float(toa[start + s]), float(toa[start + e - 1])
                    if not (in_ranges(t_start, ranges) or in_ranges(t_end, ranges)):
                        continue
                    result.stances.append(StancePhase(side, t_start, t_end))
                    if in_ranges(t_start, ranges):
                        result.events.append(DetectedEvent(INITIAL_CONTACT, side, t_start))
                    if in_ranges(t_end, ranges):
                        result.events.append(DetectedEvent(TERMINAL_CONTACT, side, t_end))
        result.events.sort(key=lambda ev: ev.toa_s)
        return result


def _zupt_stride_list(detector, df, fs: float, p: Dict[str, Any]):
    """Segmented strides between consecutive stance ends (the foot leaving the ground)."""
    import pandas as pd

    ends = [e for _, e in _stance_intervals(detector, df, fs, p)]
    lo = float(p['min_stride_s']) * fs
    hi = float(p['max_stride_s']) * fs
    rows = [(a, b) for a, b in zip(ends[:-1], ends[1:]) if lo <= b - a <= hi]
    sl = pd.DataFrame(rows, columns=['start', 'end'])
    sl.index.name = 's_id'
    return sl


def _barth_stride_list(df, fs: float, p: Dict[str, Any]):
    from gaitmap.stride_segmentation import BarthDtw

    dtw = BarthDtw(max_cost=float(p['dtw_max_cost']),
                   min_match_length_s=float(p['min_stride_s']),
                   max_match_length_s=float(p['max_stride_s']))
    dtw.segment(df, sampling_rate_hz=fs)
    return dtw.stride_list_[['start', 'end']]


def _events_from_detector(detector, df, stride_list, fs: float, start: int, side: str, toa: np.ndarray,
                          ranges: Optional[Sequence[TimeRange]], result: MethodResult):
    if stride_list is None or len(stride_list) == 0:
        return
    detector = detector.clone().detect(data=df, stride_list=stride_list, sampling_rate_hz=fs)
    events = detector.annotated_original_event_list_
    for column, event_type in (('ic', INITIAL_CONTACT), ('tc', TERMINAL_CONTACT)):
        if column not in events:
            continue
        for value in events[column].dropna().to_numpy():
            i = int(round(float(value)))
            if 0 <= i < len(df):
                t = float(toa[start + i])
                if in_ranges(t, ranges):
                    result.events.append(DetectedEvent(event_type, side, t))


_STRIDE_PARAMS = [
    ParamSpec('min_stride_s', 'Min. stride time', 0.5, minimum=0.2, maximum=3.0, step=0.05, unit='s'),
    ParamSpec('max_stride_s', 'Max. stride time', 2.5, minimum=0.5, maximum=6.0, step=0.1, unit='s',
              help='Longer gaps between stance ends (standing, turning) do not form a stride.'),
]


def _dedupe(events: List[DetectedEvent], min_gap_s: float = 0.05) -> List[DetectedEvent]:
    """Drop events of the same side and type closer than min_gap_s (overlapping chunks / strides)."""
    out: List[DetectedEvent] = []
    for ev in sorted(events, key=lambda e: (e.side, e.event_type, e.toa_s)):
        if out and out[-1].side == ev.side and out[-1].event_type == ev.event_type \
                and ev.toa_s - out[-1].toa_s < min_gap_s:
            continue
        out.append(ev)
    return sorted(out, key=lambda e: e.toa_s)


class HerzerEventsMethod(GaitMethod):
    key = 'gaitmap_herzer'
    label = 'gaitmap Herzer events'
    description = (
        'gaitmap HerzerEventDetection on the foot IMU: TC at the gyr_ml minimum around the stride start, '
        'IC at the steepest rise of the filtered anterior acceleration after mid-swing. Strides come from '
        'ZUPT stance ends, or from Barth DTW when gaitmap_mad is installed.'
    )
    requires = ('gaitmap',)
    install_hint = GAITMAP_HINT

    @property
    def params(self) -> List[ParamSpec]:  # type: ignore[override]
        sources = [('zupt', 'ZUPT stance ends')]
        if module_available('gaitmap_mad'):
            sources.append(('barth_dtw', 'Barth DTW (gaitmap_mad)'))
        return [
            ParamSpec('stride_source', 'Strides from', 'zupt', kind='choice', choices=sources),
            *_STRIDE_PARAMS,
            ParamSpec('mid_swing_peak_prominence', 'Mid-swing peak prominence', 20.0, minimum=1.0, maximum=500.0,
                      step=1.0, decimals=1, unit='deg/s', help='Prominence of the mid-swing gyr_ml peak.'),
            ParamSpec('mid_swing_n_considered_peaks', 'Mid-swing peaks considered', 3, kind='int', minimum=1,
                      maximum=10, step=1),
            ParamSpec('min_vel_search_win_size_ms', 'Min. velocity window', 100.0, minimum=20.0, maximum=500.0,
                      step=10.0, decimals=0, unit='ms'),
            ParamSpec('dtw_max_cost', 'DTW max cost', 4.0, minimum=0.5, maximum=20.0, step=0.5, decimals=1,
                      help='Only used with Barth DTW strides.'),
            *_zupt_params('Strides: '),
        ]

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        from gaitmap.event_detection import HerzerEventDetection

        p = self.resolve_params(params)
        detector = HerzerEventDetection(
            min_vel_search_win_size_ms=float(p['min_vel_search_win_size_ms']),
            mid_swing_peak_prominence=float(p['mid_swing_peak_prominence']),
            mid_swing_n_considered_peaks=int(p['mid_swing_n_considered_peaks']),
        )
        zupt = _make_zupt_detector(p)
        fs = data.sampling_rate_hz
        toa = data.toa_s
        result = MethodResult()
        for side in sides:
            n_strides = 0
            for start, df in _chunks(data, side, ranges, min_len=int(2 * fs)):
                if p['stride_source'] == 'barth_dtw':
                    stride_list = _barth_stride_list(df, fs, p)
                else:
                    stride_list = _zupt_stride_list(zupt, df, fs, p)
                n_strides += len(stride_list)
                _events_from_detector(detector, df, stride_list, fs, start, side, toa, ranges, result)
            if n_strides == 0:
                result.notes.append(f'{side}: no strides found')
        result.events = _dedupe(result.events)
        return result


class RamppEventsMethod(GaitMethod):
    key = 'gaitmap_rampp'
    label = 'gaitmap Rampp events (gaitmap_mad)'
    description = (
        'Barth DTW stride segmentation + RamppEventDetection on the foot IMU (both from gaitmap_mad, '
        'AGPL-3.0): TC at the gyr_ml minimum before swing, IC at the acc_pa minimum after swing.'
    )
    requires = ('gaitmap', 'gaitmap_mad')
    install_hint = GAITMAP_MAD_HINT
    params = [
        *_STRIDE_PARAMS,
        ParamSpec('dtw_max_cost', 'DTW max cost', 4.0, minimum=0.5, maximum=20.0, step=0.5, decimals=1),
        ParamSpec('ic_search_before_ms', 'IC search before', 80.0, minimum=0.0, maximum=300.0, step=5.0, decimals=0,
                  unit='ms'),
        ParamSpec('ic_search_after_ms', 'IC search after', 50.0, minimum=0.0, maximum=300.0, step=5.0, decimals=0,
                  unit='ms'),
        ParamSpec('min_vel_search_win_size_ms', 'Min. velocity window', 100.0, minimum=20.0, maximum=500.0, step=10.0,
                  decimals=0, unit='ms'),
    ]

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        from gaitmap.event_detection import RamppEventDetection

        p = self.resolve_params(params)
        detector = RamppEventDetection(
            ic_search_region_ms=(float(p['ic_search_before_ms']), float(p['ic_search_after_ms'])),
            min_vel_search_win_size_ms=float(p['min_vel_search_win_size_ms']),
        )
        fs = data.sampling_rate_hz
        toa = data.toa_s
        result = MethodResult()
        for side in sides:
            for start, df in _chunks(data, side, ranges, min_len=int(2 * fs)):
                stride_list = _barth_stride_list(df, fs, p)
                _events_from_detector(detector, df, stride_list, fs, start, side, toa, ranges, result)
        result.events = _dedupe(result.events)
        return result
