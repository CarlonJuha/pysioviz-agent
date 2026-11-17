"""
Common types for automatic gait event detection methods.

A method takes an Xsens recording, a parameter dict and the time ranges to analyse, and returns
detected initial contact (IC) / terminal contact (TC) events and, optionally, stance phases.
Methods are Qt-free so they can run in a worker thread and be tested on their own.
"""

from dataclasses import dataclass, field
import importlib.util
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Event type keys, identical to the gait annotation tool's event types
INITIAL_CONTACT = 'initial_contact'
TERMINAL_CONTACT = 'terminal_contact'
SIDES = ('left', 'right')

TimeRange = Tuple[float, float]  # (start_toa_s, end_toa_s)


@dataclass
class ParamSpec:
    """One user-adjustable method parameter (rendered as a form field)."""

    key: str
    label: str
    default: Any
    kind: str = 'float'  # 'float' | 'int' | 'bool' | 'choice' | 'file'
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    step: Optional[float] = None
    decimals: int = 2
    choices: Sequence[Tuple[str, str]] = ()  # (value, label) pairs for kind == 'choice'
    unit: str = ''
    help: str = ''


@dataclass
class DetectedEvent:
    event_type: str  # INITIAL_CONTACT or TERMINAL_CONTACT
    side: str  # 'left' or 'right'
    toa_s: float


@dataclass
class StancePhase:
    side: str
    start_toa_s: float
    end_toa_s: float


@dataclass
class MethodResult:
    events: List[DetectedEvent] = field(default_factory=list)
    stances: List[StancePhase] = field(default_factory=list)
    # Human-readable remarks about the run (skipped ranges, data gaps, ...)
    notes: List[str] = field(default_factory=list)


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class GaitMethod:
    """Base class for gait event detection methods."""

    key: str = ''
    label: str = ''
    description: str = ''
    # Python modules that must be importable for the method to run
    requires: Tuple[str, ...] = ()
    # Shown when a required module is missing
    install_hint: str = ''
    params: List[ParamSpec] = []

    def availability(self) -> Optional[str]:
        """None if the method can run, otherwise the reason it cannot."""
        missing = [m for m in self.requires if not module_available(m)]
        if missing:
            hint = f' ({self.install_hint})' if self.install_hint else ''
            return f'requires {", ".join(missing)}{hint}'
        return None

    def defaults(self) -> Dict[str, Any]:
        return {p.key: p.default for p in self.params}

    def resolve_params(self, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Defaults overridden by the given values (unknown keys are ignored)."""
        resolved = self.defaults()
        for key, value in (params or {}).items():
            if key in resolved:
                resolved[key] = value
        return resolved

    def run(
        self,
        data: 'XsensGaitData',  # noqa: F821  (forward reference, avoids an import cycle)
        params: Dict[str, Any],
        sides: Sequence[str] = SIDES,
        ranges: Optional[Sequence[TimeRange]] = None,
    ) -> MethodResult:
        """Detect events. `ranges` limits the analysis (None = the whole recording);
        only events inside a range are returned."""
        raise NotImplementedError


def in_ranges(toa_s: float, ranges: Optional[Sequence[TimeRange]]) -> bool:
    if not ranges:
        return True
    return any(start <= toa_s <= end for start, end in ranges)


def merge_ranges(ranges: Sequence[TimeRange]) -> List[TimeRange]:
    """Sort and merge overlapping ranges."""
    merged: List[List[float]] = []
    for start, end in sorted((float(s), float(e)) for s, e in ranges if e > s):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def activity_bouts(segments: Sequence[Tuple[str, int, float, float]], max_gap_s: float = 0.2
                   ) -> List[Tuple[float, float, str]]:
    """Bouts of one activity tier: consecutive segments (label, track, start, end) with the same label on
    the same track, at most max_gap_s apart, joined (e.g. the transition-in, steady and transition-out
    parts of one stair passage). Returns (start, end, label), sorted by start."""
    by_tier: Dict[Tuple[str, int], List[List[float]]] = {}
    for label, track, start, end in sorted(segments, key=lambda s: s[2]):
        runs = by_tier.setdefault((label, int(track)), [])
        if runs and start - runs[-1][1] <= max_gap_s:
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([float(start), float(end)])
    bouts = [(s, e, label) for (label, _), runs in by_tier.items() for s, e in runs if e > s]
    return sorted(bouts)
