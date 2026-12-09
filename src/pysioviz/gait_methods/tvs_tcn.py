"""
Mobilise-D TVS TCN (INDIP-trained deep learning gait event detector) as a pysioviz-gait method.

Runs the vendored inference package (tvs_tcn_core, identical to tvs_tcn_inference/tvs_tcn.py) on the raw
accelerometer / gyroscope of the two Xsens foot trackers, so the MVN sensor-to-segment calibration plays no part:
gaitmap alignment of each foot over the whole session (training parameters), resampling to 60 Hz, per-recording
z-scoring, whole-recording class probabilities, events = probability peaks. The network is non-centred in time
(+-2.1 s receptive field) and both alignment and normalisation use the whole session, so it always runs on the full
recording; the analysis ranges only filter the returned events. Results are cached per session and model, so changing
the post-processing parameters or ranges does not rerun the network.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from pysioviz.gait_methods.base import (
    SIDES,
    DetectedEvent,
    GaitMethod,
    MethodResult,
    ParamSpec,
    TimeRange,
    in_ranges,
)
from pysioviz.gait_methods.xsens_data import FOOT_SEGMENT, XsensGaitData

MODEL_FILE = 'final_model_aligned.pt'
MODEL_ENV = 'PYSIOVIZ_TVS_TCN_MODEL'
_REPO_ROOT = Path(__file__).resolve().parents[3]

# (mvn path, mtime, model path, model mtime) -> (events DataFrame with prob, notes)
_CACHE: Dict[Tuple, Tuple[Any, list]] = {}


def default_model_path(session_dir: Optional[str]) -> Optional[str]:
    """Model search order: $PYSIOVIZ_TVS_TCN_MODEL, <session>/gait_models/, <repo>/models/INDIP TCN/."""
    candidates = [os.environ.get(MODEL_ENV, '')]
    if session_dir:
        candidates.append(str(Path(session_dir) / 'gait_models' / MODEL_FILE))
    candidates.append(str(_REPO_ROOT / 'models' / 'INDIP TCN' / MODEL_FILE))
    return next((c for c in candidates if c and os.path.isfile(c)), None)


def foot_imu_raw(data: XsensGaitData, side: str) -> np.ndarray:
    """Raw sensor-frame foot tracker IMU (N, 6): acc m/s^2 with gravity, gyr deg/s; dropouts (all-zero) = NaN."""
    mt = data._root['xsens-motion-trackers']
    i = data._segment_index('xsens-motion-trackers', 'acceleration', FOOT_SEGMENT[side])
    acc = mt['acceleration'][:, i, :].astype(np.float64)
    gyr = np.degrees(mt['gyroscope'][:, i, :].astype(np.float64))
    x = np.column_stack([acc, gyr])
    bad = ~(np.any(np.abs(acc) > 1e-9, 1) & np.any(np.abs(gyr) > 1e-9, 1) & np.all(np.isfinite(x), 1))
    x[bad] = np.nan
    return x


def detect_session(data: XsensGaitData, model_path: str):
    """Whole-session events (event_type, side, time_s on the tracker ToA base, prob) and diagnostic notes."""
    from pysioviz.gait_methods import tvs_tcn_core as T

    key = (os.path.abspath(data.path), os.path.getmtime(data.path), os.path.abspath(model_path),
           os.path.getmtime(model_path))
    if key in _CACHE:
        return _CACHE[key]
    toa = np.asarray(data.toa_s, dtype=np.float64)
    x = np.hstack([foot_imu_raw(data, 'left'), foot_imu_raw(data, 'right')])
    ok = np.isfinite(toa)
    # Straight onto the model's 60 Hz grid. With the estimated rate (e.g. 59.996 Hz) the package's resampling
    # rounds the ratio to 1/1 and then labels the samples as 60 Hz, so event times drift over the session.
    t_grid, x_grid, fs = T.to_uniform_grid(toa[ok], x[ok], fs=float(T.FS_MODEL))
    left, right, info = T.align_both(x_grid[:, :6], x_grid[:, 6:], fs)
    check = T.check_alignment(left, right)
    model, _ = T.load_model(model_path)
    events, _, _ = T.detect_events(model, left, right, fs, t0=float(t_grid[0]))
    notes = [f'model {Path(model_path).name}; whole session {t_grid[-1] - t_grid[0]:.0f} s at {fs:.1f} Hz']
    for side in SIDES:
        c = check[side]
        warn = ''
        acc = c['stance_acc_median']
        if not (acc[2] > 8.5 and abs(acc[0]) < 2 and abs(acc[1]) < 2) or int(np.argmax(c['gyr_std_xyz'])) != 1:
            warn = '  <- CHECK: expected stance acc ~[0, 0, 9.8] and the largest gyro spread on y'
        notes.append(f'{side} foot alignment: stance acc {acc}, gyro std xyz {c["gyr_std_xyz"]}{warn}')
    _CACHE[key] = (events, notes)
    return events, notes


class TvsTcnMethod(GaitMethod):
    key = 'tvs_tcn'
    label = 'TVS TCN (deep learning, INDIP-trained)'
    description = (
        'Temporal convolutional network (Romijnders et al. 2023) retrained on all 106 Mobilise-D TVS participants '
        'with INDIP reference events. Uses the raw foot tracker IMUs, gaitmap-aligned over the whole session as in '
        'training, so it always analyses the full recording (about a minute; cached afterwards). Offline only. Weak '
        'spots: stair descent and non-walking activities.'
    )
    requires = ('torch', 'gaitmap', 'gaitmap_mad', 'scipy', 'pandas')
    install_hint = 'uv sync --extra tvs-tcn'
    params = [
        ParamSpec('model_path', f'Model file ({MODEL_FILE})', '', kind='file',
                  help=f'Empty = ${MODEL_ENV}, <session>/gait_models/{MODEL_FILE}, or models/INDIP TCN/{MODEL_FILE}.'),
        ParamSpec('min_prob', 'Min. event probability', 0.5, minimum=0.5, maximum=1.0, step=0.05,
                  help='Probability peaks below this are dropped (0.5 = as validated).'),
        ParamSpec('alternation', 'IC / TC alternation', True, kind='bool',
                  help='Per foot, keep only the most probable of consecutive same-type events (not used in '
                       'validation).'),
    ]

    def run(self, data: XsensGaitData, params: Dict[str, Any], sides: Sequence[str] = SIDES,
            ranges: Optional[Sequence[TimeRange]] = None) -> MethodResult:
        from pysioviz.gait_methods import tvs_tcn_core as T

        p = self.resolve_params(params)
        path = p['model_path'] or default_model_path(str(Path(data.path).parent))
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f'{MODEL_FILE} not found; select it as the model file or set ${MODEL_ENV}')
        events, notes = detect_session(data, path)
        ev = events[events.prob >= float(p['min_prob'])]
        if p['alternation'] and len(ev):
            ev = T.enforce_alternation(ev.reset_index(drop=True))
        result = MethodResult(notes=list(notes))
        for r in ev.itertuples(index=False):
            if r.side in sides and in_ranges(r.time_s, ranges):
                result.events.append(DetectedEvent(r.event_type, r.side, float(r.time_s)))
        result.events.sort(key=lambda e: e.toa_s)
        return result
