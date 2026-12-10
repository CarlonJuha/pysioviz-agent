"""
Accuracy of detected gait events against reference (manual) annotations.

Events are matched one-to-one per side and event type: candidate pairs within the tolerance are
taken in order of increasing time difference. Matched pairs are true positives; unmatched detected
events are false positives and unmatched reference events false negatives. Timing errors are
detected minus reference, so a positive bias means the method fires late.
"""

import csv
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from pysioviz.gait_methods.base import INITIAL_CONTACT, SIDES, TERMINAL_CONTACT, TimeRange, in_ranges

EventTuple = Tuple[str, str, float]  # (event_type, side, toa_s)

EVENT_SHORT = {TERMINAL_CONTACT: 'TC', INITIAL_CONTACT: 'IC'}


@dataclass
class MatchStats:
    event_type: str  # event type key, or 'all'
    side: str  # 'left', 'right' or 'both'
    n_reference: int
    n_detected: int
    tp: int
    fp: int
    fn: int
    errors_s: np.ndarray  # detected - reference of each true positive

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float('nan')

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float('nan')

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r and np.isfinite(p) and np.isfinite(r) else float('nan')

    @property
    def mean_error_s(self) -> float:
        return float(np.mean(self.errors_s)) if len(self.errors_s) else float('nan')

    @property
    def sd_error_s(self) -> float:
        return float(np.std(self.errors_s, ddof=1)) if len(self.errors_s) > 1 else float('nan')

    @property
    def mae_s(self) -> float:
        return float(np.mean(np.abs(self.errors_s))) if len(self.errors_s) else float('nan')

    @property
    def median_error_s(self) -> float:
        return float(np.median(self.errors_s)) if len(self.errors_s) else float('nan')


def match_times(reference: Sequence[float], detected: Sequence[float], tolerance_s: float
                ) -> List[Tuple[int, int, float]]:
    """One-to-one matches (i_reference, i_detected, detected - reference) within the tolerance,
    chosen greedily by smallest absolute difference."""
    ref = np.asarray(reference, dtype=float)
    det = np.asarray(detected, dtype=float)
    if len(ref) == 0 or len(det) == 0:
        return []
    order = np.argsort(det)
    det_sorted = det[order]
    candidates = []
    for i, t in enumerate(ref):
        lo = np.searchsorted(det_sorted, t - tolerance_s, side='left')
        hi = np.searchsorted(det_sorted, t + tolerance_s, side='right')
        for k in range(lo, hi):
            candidates.append((abs(det_sorted[k] - t), i, int(order[k])))
    candidates.sort()
    used_ref, used_det, matches = set(), set(), []
    for _, i, j in candidates:
        if i in used_ref or j in used_det:
            continue
        used_ref.add(i)
        used_det.add(j)
        matches.append((i, j, float(det[j] - ref[i])))
    return matches


def compare_events(
    reference: Iterable[EventTuple],
    detected: Iterable[EventTuple],
    tolerance_s: float = 0.1,
    ranges: Optional[Sequence[TimeRange]] = None,
) -> List[MatchStats]:
    """Stats per (event type, side), per event type for both sides, and overall.

    With ranges, matching runs on all events up to the tolerance beyond the range edges, so an event near an edge
    pairs with its counterpart on the other side of the edge. Scored: reference events inside the ranges (matched =
    true positive, unmatched = false negative) and unmatched detections inside the ranges (false positives). A
    detection inside a range matched to a reference event just outside it counts as neither."""
    widened = None if ranges is None else [(lo - tolerance_s, hi + tolerance_s) for lo, hi in ranges]
    ref = [e for e in reference if in_ranges(e[2], widened)]
    det = [e for e in detected if in_ranges(e[2], widened)]

    per_group = {}
    for event_type in (TERMINAL_CONTACT, INITIAL_CONTACT):
        for side in SIDES:
            r = [t for et, sd, t in ref if et == event_type and sd == side]
            d = [t for et, sd, t in det if et == event_type and sd == side]
            m = match_times(r, d, tolerance_s)
            matched = {j for _, j, _ in m}
            tp = [x for x in m if in_ranges(r[x[0]], ranges)]
            n_ref = sum(1 for t in r if in_ranges(t, ranges))
            fp = sum(1 for j, t in enumerate(d) if j not in matched and in_ranges(t, ranges))
            per_group[(event_type, side)] = MatchStats(
                event_type, side, n_ref, len(tp) + fp, len(tp), fp, n_ref - len(tp),
                np.array([err for _, _, err in tp]),
            )

    def combine(groups: List[MatchStats], event_type: str, side: str) -> MatchStats:
        return MatchStats(
            event_type, side,
            sum(g.n_reference for g in groups), sum(g.n_detected for g in groups),
            sum(g.tp for g in groups), sum(g.fp for g in groups), sum(g.fn for g in groups),
            np.concatenate([g.errors_s for g in groups]) if groups else np.array([]),
        )

    rows: List[MatchStats] = []
    for event_type in (TERMINAL_CONTACT, INITIAL_CONTACT):
        sides = [per_group[(event_type, side)] for side in SIDES]
        rows.extend(sides)
        rows.append(combine(sides, event_type, 'both'))
    rows.append(combine(list(per_group.values()), 'all', 'both'))
    return rows


STATS_HEADER = ['layer', 'activity', 'event', 'side', 'n_reference', 'n_detected', 'tp', 'fp', 'fn', 'precision', 'recall',
                'f1', 'mean_error_ms', 'sd_error_ms', 'mae_ms', 'median_error_ms']


def stats_row(layer_name: str, s: MatchStats, group: str = 'all') -> list:
    """One table / CSV row; `group` is the activity class the stats are restricted to ('all' = none)."""
    def ms(v: float):
        return round(v * 1000.0, 1) if np.isfinite(v) else ''

    def ratio(v: float):
        return round(v, 4) if np.isfinite(v) else ''

    return [layer_name, group, EVENT_SHORT.get(s.event_type, s.event_type), s.side, s.n_reference, s.n_detected,
            s.tp, s.fp, s.fn, ratio(s.precision), ratio(s.recall), ratio(s.f1),
            ms(s.mean_error_s), ms(s.sd_error_s), ms(s.mae_s), ms(s.median_error_s)]


def write_stats_csv(path: str, results: Sequence[Tuple[str, str, List[MatchStats]]], header_note: str = ''):
    """`results`: (layer name, activity class or 'all', stats) per comparison."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if header_note:
            writer.writerow([f'# {header_note}'])
        writer.writerow(STATS_HEADER)
        for layer_name, group, stats in results:
            for s in stats:
                writer.writerow(stats_row(layer_name, s, group))
