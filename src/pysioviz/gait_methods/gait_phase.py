"""Continuous gait phase labels from detected gait events, and phase-estimation error metrics.

Phase of one side rises linearly from 0 at an initial contact (IC) to 1 at the next IC of the same
side (the usual reference for adaptive oscillators and other phase estimators). Only strides that
pass the checks of `stride_ok` are labelled; every other sample is NaN, so a benchmark scores an
estimator on clean strides only and its convergence after pauses still counts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import INITIAL_CONTACT, TERMINAL_CONTACT

SIDES = ('left', 'right')
# Activity labels without locomotion: no phase labels inside these
NON_LOCOMOTION = frozenset({'Sit to stand', 'Stand to sit', 'Equipment Correction', 'Interventions',
                            'Stopped During Task'})


@dataclass
class PhaseRules:
    min_stride_s: float = 0.5
    max_stride_s: float = 3.0
    # Exactly one TC of the same side inside the stride, at this fraction of it (= stance fraction)
    min_stance_frac: float = 0.35
    max_stance_frac: float = 0.90
    # Both ICs of a stride inside one locomotion span (locomotion bouts joined across gaps up to this)
    span_gap_s: float = 0.5
    # Same-type same-side events closer than this are one event (e.g. found in two overlapping bouts)
    merge_gap_s: float = 0.25


def merge_close_events(events: Sequence[Tuple[str, str, float]], gap_s: float = 0.25
                       ) -> List[Tuple[str, str, float]]:
    """Events of the same type and side less than gap_s apart replaced by their mean time."""
    out: List[Tuple[str, str, float]] = []
    for et in (INITIAL_CONTACT, TERMINAL_CONTACT):
        for side in SIDES:
            group: List[float] = []
            for t in sorted(t for e, s, t in events if e == et and s == side):
                if group and t - group[-1] >= gap_s:
                    out.append((et, side, float(np.mean(group))))
                    group = []
                group.append(t)
            if group:
                out.append((et, side, float(np.mean(group))))
    return sorted(out, key=lambda e: e[2])


@dataclass
class SidePhase:
    phase: np.ndarray  # float32 in [0, 1), NaN where not labelled
    stance: np.ndarray  # int8: 1 stance (IC..TC), 0 swing (TC..IC), -1 not labelled
    stride: np.ndarray  # int32 stride number, -1 not labelled
    strides: List[Tuple[float, float, float]] = field(default_factory=list)  # (ic, tc, next ic) labelled
    rejected: Dict[str, int] = field(default_factory=dict)  # reason -> count


def locomotion_spans(bouts: Sequence[Tuple[float, float, str]], gap_s: float = 0.5) -> List[Tuple[float, float]]:
    """Merged time spans of the locomotion bouts (start, end, label)."""
    spans: List[List[float]] = []
    for s, e, label in sorted(b for b in bouts if b[2] not in NON_LOCOMOTION):
        if spans and s - spans[-1][1] <= gap_s:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    return [(s, e) for s, e in spans]


def side_phase(toa: np.ndarray, events: Sequence[Tuple[str, str, float]], side: str,
               spans: Sequence[Tuple[float, float]], rules: PhaseRules = PhaseRules()) -> SidePhase:
    """Phase labels of one side on the time base toa from (event type, side, toa_s) events."""
    n = len(toa)
    out = SidePhase(np.full(n, np.nan, np.float32), np.full(n, -1, np.int8), np.full(n, -1, np.int32))
    events = merge_close_events([e for e in events if e[1] == side], rules.merge_gap_s)
    ics = np.sort([t for et, s, t in events if s == side and et == INITIAL_CONTACT])
    tcs = np.sort([t for et, s, t in events if s == side and et == TERMINAL_CONTACT])

    def span_of(t):
        for k, (a, b) in enumerate(spans):
            if a <= t <= b:
                return k
        return -1

    def reject(reason):
        out.rejected[reason] = out.rejected.get(reason, 0) + 1

    for a, b in zip(ics[:-1], ics[1:]):
        k = span_of(a)
        if k < 0 or span_of(b) != k:
            reject('outside or across locomotion spans')
            continue
        if not rules.min_stride_s <= b - a <= rules.max_stride_s:
            reject('stride duration')
            continue
        inside = tcs[(tcs > a) & (tcs < b)]
        if len(inside) != 1:
            reject(f'{len(inside)} TC in stride' if len(inside) < 2 else '2+ TC in stride')
            continue
        frac = (inside[0] - a) / (b - a)
        if not rules.min_stance_frac <= frac <= rules.max_stance_frac:
            reject('stance fraction')
            continue
        i0, i1 = np.searchsorted(toa, a), np.searchsorted(toa, b)
        sl = slice(i0, i1)
        out.phase[sl] = (toa[sl] - a) / (b - a)
        out.stance[sl] = (toa[sl] < inside[0]).astype(np.int8)
        out.stride[sl] = len(out.strides)
        out.strides.append((float(a), float(inside[0]), float(b)))
    return out


def activity_per_sample(toa: np.ndarray, bouts: Sequence[Tuple[float, float, str]]
                        ) -> Tuple[np.ndarray, List[str]]:
    """Index into the returned label list per sample (-1: no bout); where bouts overlap the shortest wins."""
    labels = list(dict.fromkeys(lab for _, _, lab in bouts))
    act = np.full(len(toa), -1, np.int16)
    for s, e, lab in sorted(bouts, key=lambda b: b[0] - b[1]):  # longest first, shorter ones overwrite
        act[np.searchsorted(toa, s):np.searchsorted(toa, e, side='right')] = labels.index(lab)
    return act, labels


def save_phase_labels(path: str, toa: np.ndarray, phases: Dict[str, SidePhase], activity: np.ndarray,
                      labels: Sequence[str], events: Sequence[Tuple[str, str, float]],
                      attrs: Optional[Dict] = None) -> None:
    import h5py
    with h5py.File(path, 'w') as f:
        f.create_dataset('toa_s', data=toa)
        f.create_dataset('activity', data=activity, compression='gzip')
        f['activity'].attrs['labels'] = json.dumps(list(labels))
        for side, ph in phases.items():
            g = f.create_group(side)
            for name in ('phase', 'stance', 'stride'):
                g.create_dataset(name, data=getattr(ph, name), compression='gzip')
            g.create_dataset('strides_ic_tc_ic', data=np.array(ph.strides, float).reshape(-1, 3))
            g.attrs['rejected'] = json.dumps(ph.rejected)
        ev = np.array([(et.encode(), s.encode(), t) for et, s, t in events],
                      dtype=[('event_type', 'S20'), ('side', 'S5'), ('toa_s', 'f8')])
        f.create_dataset('events', data=ev)
        for k, v in (attrs or {}).items():
            f.attrs[k] = v if isinstance(v, (str, int, float)) else json.dumps(v)


# ------------------------------------------------------------------ metrics

def phase_error(est: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Signed circular error est - ref in cycles, wrapped to [-0.5, 0.5)."""
    return (np.asarray(est) - np.asarray(ref) + 0.5) % 1.0 - 0.5


def circular_mean_offset(err: np.ndarray) -> float:
    """Mean of circular errors (cycles), in [-0.5, 0.5)."""
    a = 2 * np.pi * err[np.isfinite(err)]
    return float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi)) if len(a) else 0.0


def phase_scores(est: np.ndarray, ref: np.ndarray, offset: Optional[float] = None) -> Dict[str, float]:
    """RMSE / MAE / bias in % of the gait cycle over samples where both are finite. offset (cycles) is
    subtracted from est first; None leaves est as is."""
    m = np.isfinite(est) & np.isfinite(ref)
    if not m.any():
        return {'n': 0}
    e = phase_error(np.asarray(est)[m] - (offset or 0.0), np.asarray(ref)[m])
    return {'n': int(m.sum()), 'rmse_pct': float(np.sqrt(np.mean(e ** 2)) * 100),
            'mae_pct': float(np.mean(np.abs(e)) * 100), 'bias_pct': circular_mean_offset(e) * 100}
