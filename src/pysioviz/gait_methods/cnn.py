"""
Tiny 1D CNN for gait event detection (numpy inference).

Per foot, the network sees one of two feature sets at the Xsens rate (60 Hz):
  'basic' (10 channels): foot IMU in the gaitmap foot body frame (acc_pa, acc_ml, acc_si, gyr_pa,
      gyr_ml, gyr_si), lower leg gyroscope in its segment frame, and hip flexion.
  'all_imus' (44 channels): accelerometer + gyroscope of all seven Xsens trackers, each in its
      segment frame - the analysed leg (foot, shank, thigh), the other leg (foot, shank, thigh) and
      the pelvis - plus hip flexion of both legs.
Every leg uses its own left/right sign convention (lateral, dorsiflexion, ... positive on both legs)
and the pelvis is mirrored to the analysed side, so the left-foot input is the mirror image of the
right-foot input and one model serves both feet.

The network outputs per-sample IC and TC probabilities; events are the peaks of these curves.
Models are trained with pysioviz.gait_methods.train_cnn (PyTorch; the Auto Annotation pane's
Train button or scripts/train_gait_cnn.py) and exported to an .npz file holding
the layer weights, the input normalisation and metadata, so inference here needs only numpy.
"""

import json
from pathlib import Path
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
    TimeRange,
    in_ranges,
    merge_ranges,
)
from pysioviz.gait_methods.xsens_data import (
    FOOT_SEGMENT,
    LOWER_LEG_SEGMENT,
    PELVIS_SEGMENT,
    UPPER_LEG_SEGMENT,
    XsensGaitData,
    fsf_to_fbf,
    valid_runs,
)

_AXES = ('acc_pa', 'acc_ml', 'acc_si', 'gyr_pa', 'gyr_ml', 'gyr_si')
FEATURE_CHANNELS = _AXES + ('shank_gyr_pa', 'shank_gyr_ml', 'shank_gyr_si', 'hip_flexion')  # 'basic'
# (prefix, segment table or None for the pelvis, which leg: 'ipsi' = analysed foot, 'contra' = other)
_ALL_IMU_SEGMENTS = (
    ('foot', FOOT_SEGMENT, 'ipsi'), ('shank', LOWER_LEG_SEGMENT, 'ipsi'), ('thigh', UPPER_LEG_SEGMENT, 'ipsi'),
    ('contra_foot', FOOT_SEGMENT, 'contra'), ('contra_shank', LOWER_LEG_SEGMENT, 'contra'),
    ('contra_thigh', UPPER_LEG_SEGMENT, 'contra'), ('pelvis', None, 'ipsi'),
)
FEATURE_SETS = {
    'basic': FEATURE_CHANNELS,
    'all_imus': tuple(f'{prefix}_{axis}' for prefix, _, _ in _ALL_IMU_SEGMENTS for axis in _AXES)
    + ('hip_flexion', 'contra_hip_flexion'),
}
OTHER_SIDE = {'left': 'right', 'right': 'left'}
OUTPUT_EVENTS = (INITIAL_CONTACT, TERMINAL_CONTACT)  # output channel order
MODELS_DIR = 'gait_models'  # default model folder inside a session folder
CONTEXT_S = 2.0  # extra data run through the network around each analysed range


def cnn_features(data: XsensGaitData, side: str, feature_set: str = 'basic') -> Tuple[np.ndarray, np.ndarray]:
    """(N, C) features of one foot on the motion tracker time base (data.toa_s) and the valid mask."""
    if feature_set == 'basic':
        foot, valid_foot = data.foot_imu_fbf(side)
        shank_fsf, valid_shank = data.segment_imu(LOWER_LEG_SEGMENT[side])
        shank = fsf_to_fbf(shank_fsf, side)[:, 3:6]
        hip, valid_hip = data.hip_flexion_on_trackers(side)
        x = np.column_stack([foot, shank, hip]).astype(np.float32)
        valid = valid_foot & valid_shank & valid_hip & np.all(np.isfinite(x), axis=1)
        return x, valid
    if feature_set == 'all_imus':
        columns, valid = [], None
        for _, table, leg in _ALL_IMU_SEGMENTS:
            limb = side if leg == 'ipsi' else OTHER_SIDE[side]
            segment = PELVIS_SEGMENT if table is None else table[limb]
            fsf, ok = data.segment_imu(segment)
            # Legs in their own convention; the pelvis mirrored to the analysed side
            columns.append(fsf_to_fbf(fsf, limb))
            valid = ok if valid is None else valid & ok
        for limb in (side, OTHER_SIDE[side]):
            hip, ok = data.hip_flexion_on_trackers(limb)
            columns.append(hip[:, None])
            valid &= ok
        x = np.column_stack(columns).astype(np.float32)
        return x, valid & np.all(np.isfinite(x), axis=1)
    raise ValueError(f'Unknown feature set {feature_set!r}')


class GaitCnnModel:
    """Exported model: an ensemble of conv stacks applied to normalised features."""

    def __init__(self, path: str):
        self.path = path
        with np.load(path, allow_pickle=False) as f:
            self.meta: Dict[str, Any] = json.loads(str(f['meta_json']))
            self.mean = f['norm_mean'].astype(np.float32)
            self.std = f['norm_std'].astype(np.float32)
            self.members: List[List[Tuple[np.ndarray, np.ndarray, int]]] = []
            for m in range(int(self.meta['n_members'])):
                layers = []
                for i, dilation in enumerate(self.meta['dilations']):
                    layers.append((f[f'm{m}_w{i}'].astype(np.float32), f[f'm{m}_b{i}'].astype(np.float32), int(dilation)))
                self.members.append(layers)
        self.feature_set = str(self.meta.get('feature_set', 'basic'))
        if tuple(self.meta['channels']) != FEATURE_SETS.get(self.feature_set):
            raise ValueError(f'{path}: unknown input channels {self.meta["channels"]}')

    @property
    def threshold(self) -> float:
        return float(self.meta.get('threshold', 0.5))

    @property
    def min_distance_s(self) -> float:
        return float(self.meta.get('min_distance_s', 0.25))

    @staticmethod
    def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int) -> np.ndarray:
        """'Same' 1D convolution. x (C_in, T), w (C_out, C_in, K) with odd K."""
        k = w.shape[2]
        pad = dilation * (k - 1) // 2
        xp = np.pad(x, ((0, 0), (pad, pad)))
        t = x.shape[1]
        y = np.empty((w.shape[0], t), dtype=np.float32)
        y[:] = b[:, None]
        for j in range(k):
            y += w[:, :, j] @ xp[:, j * dilation: j * dilation + t]
        return y

    def predict(self, features: np.ndarray) -> np.ndarray:
        """(N, 10) features -> (N, 2) IC / TC probabilities (ensemble mean)."""
        x = ((features - self.mean) / self.std).T.astype(np.float32)
        probs = np.zeros((2, x.shape[1]), dtype=np.float32)
        for layers in self.members:
            h = x
            for i, (w, b, d) in enumerate(layers):
                h = self._conv(h, w, b, d)
                if i < len(layers) - 1:
                    np.maximum(h, 0, out=h)
            probs += 1.0 / (1.0 + np.exp(-h))
        return (probs / len(self.members)).T


def decode_peaks(prob: np.ndarray, threshold: float, min_distance: int) -> np.ndarray:
    """Fractional sample positions of the peaks of a probability curve (parabolic refinement)."""
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(prob, height=threshold, distance=max(1, min_distance))
    out = peaks.astype(np.float64)
    for n, i in enumerate(peaks):
        if 0 < i < len(prob) - 1:
            a, b, c = prob[i - 1], prob[i], prob[i + 1]
            denom = a - 2 * b + c
            if denom < 0:
                out[n] = i + 0.5 * (a - c) / denom
    return out


def fractional_toa(toa: np.ndarray, index: float) -> float:
    """ToA at a fractional sample index (linear interpolation between samples)."""
    i = int(np.clip(np.floor(index), 0, len(toa) - 2))
    frac = float(np.clip(index - i, 0.0, 1.0))
    return float(toa[i] + frac * (toa[i + 1] - toa[i]))


def model_summary(path: str) -> str:
    """One line describing an exported model (training time, data, settings)."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f['meta_json']))
    return (f'{Path(path).name} · trained {meta.get("created", "?")} on {meta.get("n_train_events", "?")} events '
            f'({len(meta.get("train_executions", []))} executions) · {meta.get("feature_set", "basic")} inputs · '
            f'threshold {meta.get("threshold", 0.5)}')


def find_models(session_dir: Optional[str]) -> List[str]:
    """Model files in <session>/gait_models, newest first."""
    if not session_dir:
        return []
    folder = Path(session_dir) / MODELS_DIR
    if not folder.is_dir():
        return []
    return [str(p) for p in sorted(folder.glob('*.npz'), key=lambda p: p.stat().st_mtime, reverse=True)]


class CnnEventsMethod(GaitMethod):
    key = 'gait_cnn'
    label = 'Gait CNN (trained model)'
    description = (
        'Small 1D CNN trained on your manual annotations (Train new model below). Inputs: foot IMU, lower '
        'leg gyroscope and hip flexion, or all Xsens IMUs (stored in the model); outputs IC / TC probabilities whose '
        'peaks become events. Leave the model '
        'empty to use the newest model in the session\'s gait_models folder.'
    )
    requires = ('scipy',)
    install_hint = 'uv sync'
    params = [
        ParamSpec('model_path', 'Model file (.npz)', '', kind='file',
                  help='Exported model; empty = newest file in <session>/gait_models.'),
        ParamSpec('threshold', 'Peak threshold', 0.0, minimum=0.0, maximum=1.0, step=0.05,
                  help='Minimum probability of an event peak; 0 = the threshold tuned during training.'),
        ParamSpec('min_distance_s', 'Min. distance between events', 0.0, minimum=0.0, maximum=2.0, step=0.05,
                  unit='s', help='Per foot and event type; 0 = the value stored in the model.'),
    ]

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        p = self.resolve_params(params)
        path = p['model_path'] or next(iter(find_models(str(Path(data.path).parent))), '')
        if not path:
            session = Path(data.path).parent
            raise FileNotFoundError(
                f'no trained model in {session / MODELS_DIR}. Select a .npz model file, or train one on this '
                f'session\'s annotations with "Train new model"'
            )
        model = GaitCnnModel(path)
        threshold = float(p['threshold']) or model.threshold
        fs = data.sampling_rate_hz
        min_dist = int(round((float(p['min_distance_s']) or model.min_distance_s) * fs))
        toa = data.toa_s
        result = MethodResult(notes=[f'model {Path(path).name}, threshold {threshold:.2f}'])

        for side in sides:
            x, valid = cnn_features(data, side, model.feature_set)
            mask = valid
            if ranges:
                window = np.zeros(len(toa), dtype=bool)
                for s, e in merge_ranges([(s - CONTEXT_S, e + CONTEXT_S) for s, e in ranges]):
                    i0, i1 = data.index_range(s, e)
                    window[i0:i1] = True
                mask = valid & window
            for start, end in valid_runs(mask, min_len=int(fs)):
                prob = model.predict(x[start:end])
                for channel, event_type in enumerate(OUTPUT_EVENTS):
                    for pos in decode_peaks(prob[:, channel], threshold, min_dist):
                        t = fractional_toa(toa, start + pos)
                        if in_ranges(t, ranges):
                            result.events.append(DetectedEvent(event_type, side, t))
        result.events.sort(key=lambda e: e.toa_s)
        return result
