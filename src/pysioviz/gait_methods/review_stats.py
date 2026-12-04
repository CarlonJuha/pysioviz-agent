"""
Review bookkeeping for method-layer suggestions: what happened to each detection (accepted as is, corrected,
rejected, ...), how far corrections moved it, and a timestamped log of review actions.

Pure functions and HDF5 I/O, no Qt, so they can be tested and reused in analysis scripts.

Outcome of a detection:
- accepted        taken into the manual annotations and left unchanged
- corrected       taken over, then edited (moved in time, other foot or other event type)
- rejected        rejected in review, or taken over and later deleted
- matched_manual  not reviewed, but a hand-made event of the same foot and type lies within the tolerance
- pending         not reviewed yet

Correction rate = (corrected + rejected) / (accepted + corrected + rejected): the share of reviewed suggestions
the annotator had to change. Missed = hand-made events with no detection of the same foot and type within the
tolerance, inside the time span of the layer's detections (events the method did not suggest).
"""

import csv
from dataclasses import asdict, dataclass, field
import math
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np

from pysioviz.gait_methods.layers import (
    REJECT_KEY_DECIMALS,
    SOURCE_ACCEPTED,
    SOURCE_CORRECTED,
    SOURCE_MANUAL,
    MethodLayer,
    source_kind,
)

REVIEW_LOG_DATASET = 'review_log'

# Hand-made event this close to a detection (same foot and type) counts as matching it
MATCH_TOLERANCE_S = 0.03
# A corrected event counts as moved when its time changed by more than this
MOVE_EPS_S = 1e-3

OUTCOMES = ('accepted', 'corrected', 'rejected', 'matched_manual', 'pending')


@dataclass
class AnnotatedEvent:
    """A manual-track event as the statistics need it."""
    event_type: str
    side: str
    toa_s: float
    source: str = SOURCE_MANUAL
    # The detection it was accepted from: (event_type, side, toa_s); None for hand-made events or unknown
    origin: Optional[Tuple[str, str, float]] = None


def layer_id_of(source: str) -> Optional[str]:
    """Layer id in an 'accepted:<id>:<name>' / 'corrected:<id>:<name>' source."""
    if source_kind(source) == SOURCE_MANUAL:
        return None
    parts = source.split(':', 2)
    return parts[1] if len(parts) > 1 else None


def origin_key(layer_id: str, origin: Tuple[str, str, float]) -> Tuple[str, str, str, float]:
    return layer_id, origin[0], origin[1], round(float(origin[2]), REJECT_KEY_DECIMALS)


# ------------------------------------------------------------------ outcomes

@dataclass
class SuggestionOutcome:
    layer_id: str
    layer_name: str
    event_type: str
    side: str
    detected_toa_s: float
    outcome: str
    final_event_type: str = ''
    final_side: str = ''
    final_toa_s: float = math.nan

    @property
    def shift_s(self) -> float:
        """final - detected time (NaN unless taken over)."""
        return self.final_toa_s - self.detected_toa_s

    @property
    def moved(self) -> bool:
        return self.outcome == 'corrected' and not math.isnan(self.final_toa_s) and abs(self.shift_s) > MOVE_EPS_S

    @property
    def side_changed(self) -> bool:
        return self.outcome == 'corrected' and bool(self.final_side) and self.final_side != self.side

    @property
    def type_changed(self) -> bool:
        return self.outcome == 'corrected' and bool(self.final_event_type) and self.final_event_type != self.event_type


def _nearby(times: Dict[Tuple[str, str], np.ndarray], event_type: str, side: str, t: float, tol: float) -> bool:
    arr = times.get((side, event_type))
    if arr is None or not len(arr):
        return False
    i = int(np.searchsorted(arr, t))
    return any(0 <= k < len(arr) and abs(arr[k] - t) <= tol for k in (i - 1, i))


def suggestion_outcomes(layers: Sequence[MethodLayer], events: Sequence[AnnotatedEvent],
                        tolerance_s: float = MATCH_TOLERANCE_S) -> List[SuggestionOutcome]:
    """Outcome of every detection of every layer, in layer order and time order."""
    taken: Dict[Tuple[str, str, str, float], AnnotatedEvent] = {}
    for ev in events:
        lid = layer_id_of(ev.source)
        if lid is not None and ev.origin is not None:
            taken[origin_key(lid, ev.origin)] = ev
    manual: Dict[Tuple[str, str], List[float]] = {}
    for ev in events:
        if source_kind(ev.source) == SOURCE_MANUAL:
            manual.setdefault((ev.side, ev.event_type), []).append(ev.toa_s)
    manual_t = {k: np.sort(v) for k, v in manual.items()}

    out = []
    for layer in layers:
        for det in sorted(layer.events, key=lambda d: d.toa_s):
            row = SuggestionOutcome(layer.layer_id, layer.name, det.event_type, det.side, float(det.toa_s), 'pending')
            ev = taken.get(origin_key(layer.layer_id, (det.event_type, det.side, det.toa_s)))
            if ev is not None:
                row.outcome = 'corrected' if source_kind(ev.source) == SOURCE_CORRECTED else 'accepted'
                row.final_event_type, row.final_side, row.final_toa_s = ev.event_type, ev.side, float(ev.toa_s)
            elif layer.is_rejected(det):
                row.outcome = 'rejected'
            elif _nearby(manual_t, det.event_type, det.side, det.toa_s, tolerance_s):
                row.outcome = 'matched_manual'
            out.append(row)
    return out


# ------------------------------------------------------------------ summary

SUMMARY_COLUMNS = ['Layer', 'Event', 'Detections', 'Reviewed', 'Accepted', 'Corrected', 'Moved', 'Foot changed',
                   'Type changed', 'Rejected', 'Matched manual', 'Pending', 'Correction rate %', 'Rejection rate %',
                   'Shift bias ms', '|Shift| median ms', '|Shift| mean ms', '|Shift| max ms', 'Missed']


@dataclass
class ReviewSummary:
    layer_name: str
    event_type: str  # 'all' or an event type
    detections: int = 0
    accepted: int = 0
    corrected: int = 0
    moved: int = 0
    side_changed: int = 0
    type_changed: int = 0
    rejected: int = 0
    matched_manual: int = 0
    pending: int = 0
    missed: int = 0
    shifts_ms: List[float] = field(default_factory=list)

    @property
    def reviewed(self) -> int:
        return self.accepted + self.corrected + self.rejected

    @property
    def correction_rate(self) -> float:
        return (self.corrected + self.rejected) / self.reviewed if self.reviewed else math.nan

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.reviewed if self.reviewed else math.nan

    def row(self) -> list:
        s = np.asarray(self.shifts_ms, dtype=float)
        a = np.abs(s)

        def fmt(v, digits=1):
            return '' if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), digits)

        return [self.layer_name, self.event_type, self.detections, self.reviewed, self.accepted, self.corrected,
                self.moved, self.side_changed, self.type_changed, self.rejected, self.matched_manual, self.pending,
                fmt(100 * self.correction_rate), fmt(100 * self.rejection_rate),
                fmt(s.mean() if len(s) else None), fmt(np.median(a) if len(a) else None),
                fmt(a.mean() if len(a) else None), fmt(a.max() if len(a) else None), self.missed]


def missed_events(layer: MethodLayer, events: Sequence[AnnotatedEvent],
                  tolerance_s: float = MATCH_TOLERANCE_S) -> List[AnnotatedEvent]:
    """Hand-made events inside the span of the layer's detections with no detection of the same foot and type
    within the tolerance."""
    if not layer.events:
        return []
    lo = min(d.toa_s for d in layer.events) - tolerance_s
    hi = max(d.toa_s for d in layer.events) + tolerance_s
    det: Dict[Tuple[str, str], List[float]] = {}
    for d in layer.events:
        det.setdefault((d.side, d.event_type), []).append(d.toa_s)
    det_t = {k: np.sort(v) for k, v in det.items()}
    return [ev for ev in events if source_kind(ev.source) == SOURCE_MANUAL and lo <= ev.toa_s <= hi
            and not _nearby(det_t, ev.event_type, ev.side, ev.toa_s, tolerance_s)]


def summarize(layers: Sequence[MethodLayer], events: Sequence[AnnotatedEvent], event_types: Iterable[str],
              tolerance_s: float = MATCH_TOLERANCE_S) -> List[ReviewSummary]:
    """Per layer: one row over all event types, then one per event type."""
    outcomes = suggestion_outcomes(layers, events, tolerance_s)
    event_types = list(event_types)
    rows = []
    for layer in layers:
        mine = [o for o in outcomes if o.layer_id == layer.layer_id]
        missed = missed_events(layer, events, tolerance_s)
        for et in ['all'] + event_types:
            s = ReviewSummary(layer.name, et)
            for o in mine:
                if et != 'all' and o.event_type != et:
                    continue
                s.detections += 1
                setattr(s, o.outcome, getattr(s, o.outcome) + 1)
                if o.outcome == 'corrected':
                    s.moved += o.moved
                    s.side_changed += o.side_changed
                    s.type_changed += o.type_changed
                    if o.moved:  # only events moved in time, so foot / type fixes do not add zeros
                        s.shifts_ms.append(1000.0 * o.shift_s)
            s.missed = sum(1 for ev in missed if et == 'all' or ev.event_type == et)
            rows.append(s)
    return rows


# ------------------------------------------------------------------ review log

LOG_FIELDS = ('wall_time', 'action', 'layer_id', 'layer_name', 'event', 'side', 'toa_s',
              'new_event', 'new_side', 'new_toa_s')


@dataclass
class ReviewAction:
    """One review action. Actions: accept, accept_bulk, reject, restore, move, change_side, change_type, delete,
    add (hand-made event). toa_s / event / side describe the event before the action, new_* after it."""
    action: str
    event: str
    side: str
    toa_s: float
    layer_id: str = ''
    layer_name: str = ''
    new_event: str = ''
    new_side: str = ''
    new_toa_s: float = math.nan
    wall_time: str = field(default_factory=lambda: time.strftime('%Y-%m-%dT%H:%M:%S'))


def write_review_log(hdf5: h5py.File, log: Sequence[ReviewAction]):
    if REVIEW_LOG_DATASET in hdf5:
        del hdf5[REVIEW_LOG_DATASET]
    s = h5py.string_dtype('utf-8')
    dtype = np.dtype([(f, np.float64 if f in ('toa_s', 'new_toa_s') else s) for f in LOG_FIELDS])
    arr = np.zeros(len(log), dtype=dtype)
    for i, a in enumerate(log):
        for f in LOG_FIELDS:
            arr[i][f] = getattr(a, f)
    ds = hdf5.create_dataset(REVIEW_LOG_DATASET, data=arr)
    ds.attrs['description'] = ('Review actions on gait events, in the order they were made. event/side/toa_s: '
                               'before the action; new_*: after it. Actions: ' + ReviewAction.__doc__.split(': ', 1)[1])


def read_review_log(hdf5: h5py.File) -> List[ReviewAction]:
    if REVIEW_LOG_DATASET not in hdf5:
        return []

    def dec(v):
        return v.decode('utf-8') if isinstance(v, bytes) else str(v)

    out = []
    for row in hdf5[REVIEW_LOG_DATASET][:]:
        out.append(ReviewAction(**{f: (float(row[f]) if f in ('toa_s', 'new_toa_s') else dec(row[f]))
                                   for f in LOG_FIELDS}))
    return out


# ------------------------------------------------------------------ CSV export

def write_review_csvs(base_path: str, summary: Sequence[ReviewSummary], outcomes: Sequence[SuggestionOutcome],
                      log: Sequence[ReviewAction], header_note: str = '') -> List[str]:
    """<base>.csv (summary), <base>_suggestions.csv (one row per detection), <base>_log.csv (review actions)."""
    stem = base_path[:-4] if base_path.lower().endswith('.csv') else base_path
    paths = [f'{stem}.csv', f'{stem}_suggestions.csv', f'{stem}_log.csv']
    with open(paths[0], 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if header_note:
            w.writerow([f'# {header_note}'])
        w.writerow(SUMMARY_COLUMNS)
        for s in summary:
            w.writerow(s.row())
    with open(paths[1], 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['layer_id', 'layer_name', 'event', 'side', 'detected_toa_s', 'outcome', 'final_event',
                    'final_side', 'final_toa_s', 'shift_ms'])
        for o in outcomes:
            shift = '' if math.isnan(o.final_toa_s) else round(1000.0 * o.shift_s, 2)
            w.writerow([o.layer_id, o.layer_name, o.event_type, o.side, f'{o.detected_toa_s:.4f}', o.outcome,
                        o.final_event_type, o.final_side,
                        '' if math.isnan(o.final_toa_s) else f'{o.final_toa_s:.4f}', shift])
    with open(paths[2], 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(LOG_FIELDS)
        for a in log:
            d = asdict(a)
            w.writerow(['' if isinstance(d[k], float) and math.isnan(d[k]) else d[k] for k in LOG_FIELDS])
    return paths
