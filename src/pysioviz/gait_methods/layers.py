"""
Method layers: the stored, read-only output of one detection method run.

Layers are saved next to the manual events in the gait events HDF5 file:

    gait_events                  manual events (event, side, toa_s, rel_s, source)
    method_layers/<layer_id>/    one group per layer, attrs: name, method_key, method_label,
        events                   params_json, scope, created, versions_json, color, visible,
        stances                  rejected_json; datasets (event, side, toa_s, rel_s) and
                                 (side, start_toa_s, end_toa_s)

Detections the annotator rejected during review stay in the layer (it remains the method's unchanged output) and are
listed in `rejected_json` as [event, side, toa_s].

Manual events keep their provenance in `source`: 'manual', 'accepted:<layer_id>:<layer name>'
(taken over unchanged from a layer) or 'corrected:<layer_id>:<layer name>' (taken over, then edited).
"""

from dataclasses import dataclass, field
import json
import time
from typing import Dict, List, Optional, Tuple
import uuid

import h5py
import numpy as np

from pysioviz.gait_methods.base import DetectedEvent, StancePhase

LAYERS_GROUP = 'method_layers'

SOURCE_MANUAL = 'manual'
SOURCE_ACCEPTED = 'accepted'
SOURCE_CORRECTED = 'corrected'

# Sky blue (#38bdf8) is the playhead / current-time colour, so suggestion layers never use it.
CURSOR_COLOR = '#38bdf8'
LAYER_COLORS = ('#a78bfa', '#fbbf24', '#f472b6', '#2dd4bf', '#fb923c', '#a3e635', '#94a3b8')


def source_kind(source: str) -> str:
    """'manual', 'accepted' or 'corrected'."""
    return (source or SOURCE_MANUAL).split(':', 1)[0]


def accepted_source(layer: 'MethodLayer') -> str:
    return f'{SOURCE_ACCEPTED}:{layer.layer_id}:{layer.name}'


def corrected_source(source: str) -> str:
    """Provenance after a manual edit of an event taken over from a layer."""
    if source_kind(source) == SOURCE_ACCEPTED:
        return SOURCE_CORRECTED + source[len(SOURCE_ACCEPTED):]
    return source


@dataclass
class MethodLayer:
    name: str
    method_key: str
    method_label: str
    params: Dict
    scope: str = ''
    events: List[DetectedEvent] = field(default_factory=list)
    stances: List[StancePhase] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    layer_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    created: str = field(default_factory=lambda: time.strftime('%Y-%m-%d %H:%M:%S'))
    versions: Dict[str, str] = field(default_factory=dict)
    color: str = LAYER_COLORS[0]
    visible: bool = True
    # Detections rejected in review: keys (event_type, side, toa_s rounded to REJECT_KEY_DECIMALS)
    rejected: set = field(default_factory=set)

    def is_rejected(self, ev: DetectedEvent) -> bool:
        return event_key(ev) in self.rejected

    def set_rejected(self, ev: DetectedEvent, rejected: bool = True):
        (self.rejected.add if rejected else self.rejected.discard)(event_key(ev))

    def count(self, event_type: Optional[str] = None, side: Optional[str] = None) -> int:
        return sum(1 for e in self.events
                   if (event_type is None or e.event_type == event_type) and (side is None or e.side == side))


REJECT_KEY_DECIMALS = 4


def event_key(ev: DetectedEvent) -> Tuple[str, str, float]:
    """Identity of a detected event within its layer (rejection bookkeeping)."""
    return ev.event_type, ev.side, round(float(ev.toa_s), REJECT_KEY_DECIMALS)


def _decode(value) -> str:
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def write_layers(hdf5: h5py.File, layers: List[MethodLayer], session_start_toa_s: float):
    """Write all layers into an open (writable) HDF5 file, replacing any stored layers."""
    if LAYERS_GROUP in hdf5:
        del hdf5[LAYERS_GROUP]
    root = hdf5.create_group(LAYERS_GROUP)
    event_dtype = np.dtype([('event', 'S16'), ('side', 'S8'), ('toa_s', np.float64), ('rel_s', np.float64)])
    stance_dtype = np.dtype([('side', 'S8'), ('start_toa_s', np.float64), ('end_toa_s', np.float64)])
    for order, layer in enumerate(layers):
        grp = root.create_group(layer.layer_id)
        grp.attrs['name'] = layer.name
        grp.attrs['method_key'] = layer.method_key
        grp.attrs['method_label'] = layer.method_label
        grp.attrs['params_json'] = json.dumps(layer.params, sort_keys=True)
        grp.attrs['scope'] = layer.scope
        grp.attrs['created'] = layer.created
        grp.attrs['versions_json'] = json.dumps(layer.versions, sort_keys=True)
        grp.attrs['notes_json'] = json.dumps(layer.notes)
        grp.attrs['color'] = layer.color
        grp.attrs['visible'] = bool(layer.visible)
        grp.attrs['rejected_json'] = json.dumps(sorted([list(k) for k in layer.rejected]))
        grp.attrs['order'] = order

        events = sorted(layer.events, key=lambda e: e.toa_s)
        arr = np.zeros(len(events), dtype=event_dtype)
        for i, ev in enumerate(events):
            arr[i] = (ev.event_type.encode('utf-8'), ev.side.encode('utf-8'), ev.toa_s, ev.toa_s - session_start_toa_s)
        grp.create_dataset('events', data=arr)

        st = np.zeros(len(layer.stances), dtype=stance_dtype)
        for i, s in enumerate(sorted(layer.stances, key=lambda s: s.start_toa_s)):
            st[i] = (s.side.encode('utf-8'), s.start_toa_s, s.end_toa_s)
        grp.create_dataset('stances', data=st)


def read_layers(hdf5: h5py.File) -> List[MethodLayer]:
    """Layers stored in an open HDF5 file (empty if there are none)."""
    if LAYERS_GROUP not in hdf5:
        return []
    layers = []
    for layer_id, grp in hdf5[LAYERS_GROUP].items():
        a = grp.attrs
        layer = MethodLayer(
            name=_decode(a.get('name', layer_id)),
            method_key=_decode(a.get('method_key', '')),
            method_label=_decode(a.get('method_label', '')),
            params=json.loads(_decode(a.get('params_json', '{}'))),
            scope=_decode(a.get('scope', '')),
            layer_id=layer_id,
            created=_decode(a.get('created', '')),
            versions=json.loads(_decode(a.get('versions_json', '{}'))),
            notes=json.loads(_decode(a.get('notes_json', '[]'))),
            color=_decode(a.get('color', LAYER_COLORS[0])),
            visible=bool(a.get('visible', True)),
        )
        if layer.color.lower() == CURSOR_COLOR:  # saved before the cursor colour was reserved
            used = {lay.color for lay in layers}
            layer.color = next((c for c in LAYER_COLORS if c not in used), LAYER_COLORS[len(layers) % len(LAYER_COLORS)])
        layer.rejected = {(str(e), str(s), round(float(t), REJECT_KEY_DECIMALS))
                          for e, s, t in json.loads(_decode(a.get('rejected_json', '[]')))}
        if 'events' in grp:
            for row in grp['events'][:]:
                layer.events.append(DetectedEvent(_decode(row['event']), _decode(row['side']), float(row['toa_s'])))
        if 'stances' in grp:
            for row in grp['stances'][:]:
                layer.stances.append(StancePhase(_decode(row['side']), float(row['start_toa_s']),
                                                 float(row['end_toa_s'])))
        layers.append((int(a.get('order', len(layers))), layer))
    return [layer for _, layer in sorted(layers, key=lambda x: x[0])]
