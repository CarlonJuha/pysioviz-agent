"""
Xsens MVN Analyze recording (HERMES `mvn-analyze.hdf5`) prepared for gait event detection.

- Foot IMU: the raw accelerometer / gyroscope of the foot motion trackers, rotated into the
  anatomically aligned foot segment frame using Xsens' own sensor and segment orientations.
  The Xsens segment frame (X towards the toes, Y left, Z up) is the gaitmap foot sensor frame
  (FSF), so the data can be converted to gaitmap's foot body frame (FBF) by renaming and sign flips.
- Hip flexion: computed from the pelvis and upper leg segment orientations, so it does not depend
  on MVN streaming joint angles (often all zero in recordings).
- Time: every sample gets a de-jittered time of arrival (ToA) on the same clock as the rest of the
  session, by fitting the arrival times (`process_time_s`) against the MVN timecode.
"""

import ast
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

GRAVITY = 9.81

FOOT_SEGMENT = {'left': 'Left Foot', 'right': 'Right Foot'}
UPPER_LEG_SEGMENT = {'left': 'Left Upper Leg', 'right': 'Right Upper Leg'}
LOWER_LEG_SEGMENT = {'left': 'Left Lower Leg', 'right': 'Right Lower Leg'}
PELVIS_SEGMENT = 'Pelvis'

FSF_COLUMNS = ('acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z')
FBF_COLUMNS = ('acc_pa', 'acc_ml', 'acc_si', 'gyr_pa', 'gyr_ml', 'gyr_si')


def _headings(ds: h5py.Dataset) -> List[str]:
    raw = ds.attrs.get('Data headings')
    if raw is None:
        return []
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8')
    if isinstance(raw, str):
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
    else:
        value = list(raw)
    if isinstance(value, dict):
        value = list(value.keys())
    return [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in value]


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """(N, 4) unit quaternions (w, x, y, z) -> (N, 3, 3) rotation matrices (local -> global)."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(norm > 0, norm, 1.0)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z)
    m[:, 0, 1] = 2 * (x * y - w * z)
    m[:, 0, 2] = 2 * (x * z + w * y)
    m[:, 1, 0] = 2 * (x * y + w * z)
    m[:, 1, 1] = 1 - 2 * (x * x + z * z)
    m[:, 1, 2] = 2 * (y * z - w * x)
    m[:, 2, 0] = 2 * (x * z - w * y)
    m[:, 2, 1] = 2 * (y * z + w * x)
    m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def fsf_to_fbf(fsf: np.ndarray, side: str) -> np.ndarray:
    """gaitmap foot sensor frame (acc_x..gyr_z) -> foot body frame (acc_pa, acc_ml, acc_si, gyr_pa, gyr_ml, gyr_si).

    Same renaming and sign flips as gaitmap.utils.coordinate_conversion.convert_{left,right}_foot_to_fbf.
    """
    ax, ay, az, gx, gy, gz = (fsf[:, i] for i in range(6))
    if side == 'left':
        cols = (ax, ay, -az, -gx, -gy, -gz)
    elif side == 'right':
        cols = (ax, -ay, -az, gx, -gy, gz)
    else:
        raise ValueError(f'Unknown side {side!r}')
    return np.column_stack(cols)


def align_rows(src_counter: np.ndarray, dst_counter: np.ndarray, lookahead: int = 32) -> np.ndarray:
    """Row of the source stream for each destination sample, matched by MVN sample counter.

    MVN counters are not unique (they can reset and repeat), so rows are matched in order: the
    source position only moves forward, looking a few rows ahead for the destination's counter.
    Unmatched samples get -1.
    """
    src = np.asarray(src_counter, dtype=np.int64)
    dst = np.asarray(dst_counter, dtype=np.int64)
    if len(src) == len(dst) and np.array_equal(src, dst):
        return np.arange(len(dst))
    for offset in range(0, max(0, len(src) - len(dst)) + 1):
        if offset > lookahead:
            break
        if np.array_equal(src[offset:offset + len(dst)], dst):
            return np.arange(offset, offset + len(dst))
    rows = np.full(len(dst), -1, dtype=np.int64)
    j = 0
    for i, c in enumerate(dst):
        stop = min(len(src), j + lookahead)
        hit = np.flatnonzero(src[j:stop] == c)
        if len(hit):
            rows[i] = j + hit[0]
            j = rows[i] + 1
    return rows


def valid_runs(valid: np.ndarray, min_len: int = 1) -> List[Tuple[int, int]]:
    """[start, end) index runs where `valid` is True, at least `min_len` long."""
    d = np.diff(np.r_[0, valid.astype(np.int8), 0])
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


class XsensGaitData:
    """Lazy reader for the Xsens streams used by the gait detection methods."""

    def __init__(self, path: str, time_base: str = 'sampling'):
        """time_base: 'sampling' (MVN sampling clock + constant offset, default) or 'arrival'
        (de-jittered arrival times); see _group_toa."""
        if time_base not in ('sampling', 'arrival'):
            raise ValueError(f'Unknown time base {time_base!r}')
        self.path = path
        self.time_base = time_base
        self._file = h5py.File(path, 'r')
        self._root = self._file['mvn-analyze'] if 'mvn-analyze' in self._file else self._file
        self._cache: Dict[str, object] = {}
        for name in ('xsens-motion-trackers', 'xsens-pose'):
            if name not in self._root:
                raise KeyError(f'{path} has no {name} stream')

    def close(self):
        try:
            self._file.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ------------------------------------------------------------------ time

    def _sampling_timestamps(self, group_name: str) -> Optional[np.ndarray]:
        """MVN sampling time (s) of each sample of a stream, via its sample counter and the
        `xsens-time/timestamp_s` clock; NaN where the counter is unknown. None if unavailable.

        (`time_since_start_s` is not used: it is a float32 microsecond count, quantised to ~2.6 ms.)
        """
        if 'xsens-time' not in self._root:
            return None
        clock = self._root['xsens-time']
        grp = self._root[group_name]
        if 'timestamp_s' not in clock or 'counter' not in clock or 'counter' not in grp:
            return None
        clock_time = clock['timestamp_s'][:, 0].astype(np.float64)
        rows = align_rows(clock['counter'][:, 0], grp['counter'][:, 0])
        return np.where(rows >= 0, clock_time[np.maximum(rows, 0)], np.nan)

    def _group_toa(self, group_name: str) -> np.ndarray:
        """ToA per sample on the session clock.

        time_base 'sampling' (default): the MVN sampling clock shifted by a constant offset, the
        arrival latency at the start of the recording. Xsens data can reach the PC with a latency
        that keeps growing during a recording (about 50 ms over 11 minutes has been observed), so
        arrival times drift late relative to the cameras, whose latency is stable.
        time_base 'arrival': arrival times, de-jittered by a linear fit against the sampling clock
        (keeps any latency drift).
        """
        key = f'toa:{group_name}'
        if key not in self._cache:
            grp = self._root[group_name]
            arrival = grp['process_time_s'][:, 0].astype(np.float64)
            toa = arrival
            timecode = self._sampling_timestamps(group_name)
            if timecode is not None:
                ok = np.isfinite(timecode) & np.isfinite(arrival)
                if ok.sum() > 10 and np.ptp(timecode[ok]) > 0:
                    if self.time_base == 'sampling':
                        offset = self._clock_offset()
                        toa = np.where(ok, np.nan_to_num(timecode) + offset, arrival)
                    else:
                        slope, _ = np.polyfit(timecode[ok], arrival[ok], 1)
                        # Median offset: robust to samples that arrived late
                        offset = float(np.median(arrival[ok] - slope * timecode[ok]))
                        toa = np.where(ok, offset + slope * np.nan_to_num(timecode), arrival)
            self._cache[key] = toa
        return self._cache[key]  # type: ignore[return-value]

    def _clock_offset(self, window_s: float = 60.0) -> float:
        """Session time minus MVN sampling time: the low (5th percentile) arrival latency over the
        first `window_s` seconds, before any latency build-up."""
        if 'clock_offset' not in self._cache:
            clock = self._root['xsens-time']
            ts = clock['timestamp_s'][:, 0].astype(np.float64)
            arrival = clock['process_time_s'][:, 0].astype(np.float64)
            ok = np.isfinite(ts) & np.isfinite(arrival)
            ts, arrival = ts[ok], arrival[ok]
            first = ts <= ts[0] + window_s
            self._cache['clock_offset'] = float(np.percentile(arrival[first] - ts[first], 5))
        return float(self._cache['clock_offset'])  # type: ignore[arg-type]

    def latency_drift_s(self) -> Optional[float]:
        """Growth of the Xsens arrival latency from the start to the end of the recording (s), or None."""
        if 'xsens-time' not in self._root or 'timestamp_s' not in self._root['xsens-time']:
            return None
        clock = self._root['xsens-time']
        lat = clock['process_time_s'][:, 0] - clock['timestamp_s'][:, 0]
        n = max(1, min(len(lat) // 10, 3600))
        return float(np.median(lat[-n:]) - np.median(lat[:n]))

    @property
    def sampling_rate_hz(self) -> float:
        if 'fs' not in self._cache:
            toa = self._group_toa('xsens-motion-trackers')
            self._cache['fs'] = (len(toa) - 1) / (toa[-1] - toa[0]) if len(toa) > 1 else 60.0
        return float(self._cache['fs'])  # type: ignore[arg-type]

    @property
    def toa_s(self) -> np.ndarray:
        """ToA of each motion tracker sample (the time base of foot_imu)."""
        return self._group_toa('xsens-motion-trackers')

    def time_span(self) -> Tuple[float, float]:
        toa = self.toa_s
        return float(toa[0]), float(toa[-1])

    def index_range(self, start_toa_s: float, end_toa_s: float, margin_s: float = 0.0) -> Tuple[int, int]:
        """[start, end) sample indices of the motion tracker stream covering a ToA range."""
        toa = self.toa_s
        i0 = int(np.searchsorted(toa, start_toa_s - margin_s, side='left'))
        i1 = int(np.searchsorted(toa, end_toa_s + margin_s, side='right'))
        return max(0, i0), min(len(toa), i1)

    # --------------------------------------------------------------- foot IMU

    def _pose_rows_for_trackers(self) -> np.ndarray:
        """Row in the pose stream matching each motion tracker sample (by MVN sample counter)."""
        if 'pose_rows' not in self._cache:
            mt_counter = self._root['xsens-motion-trackers/counter'][:, 0]
            pose_counter = self._root['xsens-pose/counter'][:, 0]
            rows = align_rows(pose_counter, mt_counter)
            # Samples missing in the pose stream fall back to the same index
            fallback = np.minimum(np.arange(len(mt_counter)), len(pose_counter) - 1)
            self._cache['pose_rows'] = np.where(rows >= 0, rows, fallback)
        return self._cache['pose_rows']  # type: ignore[return-value]

    def _segment_index(self, group_name: str, dataset: str, segment: str) -> int:
        names = _headings(self._root[group_name][dataset])
        if segment not in names:
            raise KeyError(f'{group_name}/{dataset} has no segment {segment!r} (has {names})')
        return names.index(segment)

    def foot_imu_fsf(self, side: str) -> Tuple[np.ndarray, np.ndarray]:
        """Foot IMU in the gaitmap foot sensor frame (= Xsens foot segment frame).

        Returns (data (N, 6) acc_x..gyr_z in m/s^2 and deg/s, valid (N,) bool). Samples where the
        tracker reported nothing (all zeros, e.g. a wireless dropout) are marked invalid.
        """
        return self.segment_imu(FOOT_SEGMENT[side])

    def segment_imu(self, seg: str) -> Tuple[np.ndarray, np.ndarray]:
        """IMU of the motion tracker on segment `seg` (e.g. 'Left Lower Leg'), rotated into that
        segment's anatomical frame (X forward, Y left, Z up along the segment). Same layout as foot_imu_fsf."""
        key = f'seg_imu:{seg}'
        if key not in self._cache:
            mt = self._root['xsens-motion-trackers']
            i_mt = self._segment_index('xsens-motion-trackers', 'acceleration', seg)
            i_pose = self._segment_index('xsens-pose', 'quaternion', seg)

            acc = mt['acceleration'][:, i_mt, :].astype(np.float64)
            gyr = mt['gyroscope'][:, i_mt, :].astype(np.float64)  # rad/s
            q_sensor = mt['quaternion'][:, i_mt, :]
            q_segment = self._root['xsens-pose/quaternion'][:, i_pose, :][self._pose_rows_for_trackers()]

            r_sensor = quat_wxyz_to_matrix(q_sensor)
            r_segment = quat_wxyz_to_matrix(q_segment)
            # sensor -> segment rotation: R_seg^T @ R_sensor
            r_rel = np.einsum('nji,njk->nik', r_segment, r_sensor)
            acc_seg = np.einsum('nij,nj->ni', r_rel, acc)
            gyr_seg = np.degrees(np.einsum('nij,nj->ni', r_rel, gyr))

            valid = (
                np.any(np.abs(acc) > 1e-9, axis=1)
                & np.any(np.abs(gyr) > 1e-9, axis=1)
                & np.all(np.isfinite(acc_seg), axis=1)
                & np.all(np.isfinite(gyr_seg), axis=1)
            )
            self._cache[key] = (np.column_stack([acc_seg, gyr_seg]), valid)
        return self._cache[key]  # type: ignore[return-value]

    def segment_free_acc(self, seg: str) -> np.ndarray:
        """Gravity-free acceleration (N, 3) in m/s^2 of the tracker on segment `seg`, in the global frame,
        on the motion tracker time base (Xsens' own orientation-based gravity removal)."""
        key = f'free_acc:{seg}'
        if key not in self._cache:
            mt = self._root['xsens-motion-trackers']
            try:
                i = self._segment_index('xsens-motion-trackers', 'free_acceleration', seg)
            except KeyError:
                i = self._segment_index('xsens-motion-trackers', 'acceleration', seg)
            self._cache[key] = mt['free_acceleration'][:, i, :].astype(np.float64)
        return self._cache[key]  # type: ignore[return-value]

    def foot_imu_fbf(self, side: str) -> Tuple[np.ndarray, np.ndarray]:
        """Foot IMU in the gaitmap foot body frame (columns FBF_COLUMNS) and the valid mask."""
        fsf, valid = self.foot_imu_fsf(side)
        return fsf_to_fbf(fsf, side), valid

    # ------------------------------------------------------------ hip angle

    def hip_flexion_deg(self, side: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Hip flexion (+) / extension (-) in degrees from segment orientations.

        Angle of the thigh's long axis relative to the pelvis in the pelvis sagittal plane.
        Returns (toa_s, angle_deg, valid) on the pose stream's time base.
        """
        key = f'hip:{side}'
        if key not in self._cache:
            quat = self._root['xsens-pose/quaternion']
            i_pelvis = self._segment_index('xsens-pose', 'quaternion', PELVIS_SEGMENT)
            i_thigh = self._segment_index('xsens-pose', 'quaternion', UPPER_LEG_SEGMENT[side])
            q_pelvis = quat[:, i_pelvis, :]
            q_thigh = quat[:, i_thigh, :]
            r_pelvis = quat_wxyz_to_matrix(q_pelvis)
            r_thigh = quat_wxyz_to_matrix(q_thigh)
            # Thigh axis pointing from hip to knee (-Z of the segment), expressed in the pelvis frame
            down_global = -r_thigh[:, :, 2]
            d = np.einsum('nji,nj->ni', r_pelvis, down_global)
            angle = np.degrees(np.arctan2(d[:, 0], -d[:, 2]))
            valid = (np.linalg.norm(q_pelvis, axis=1) > 0.5) & (np.linalg.norm(q_thigh, axis=1) > 0.5)
            self._cache[key] = (self._group_toa('xsens-pose'), angle, valid)
        return self._cache[key]  # type: ignore[return-value]

    def hip_flexion_on_trackers(self, side: str) -> Tuple[np.ndarray, np.ndarray]:
        """Hip flexion (deg) and valid mask resampled onto the motion tracker samples (time base toa_s)."""
        _, angle, valid = self.hip_flexion_deg(side)
        rows = self._pose_rows_for_trackers()
        return angle[rows], valid[rows]

    # ------------------------------------------------------- segment positions

    def segment_position_m(self, segment: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Global position of a segment origin in metres (Z up), on the pose time base.
        Returns (toa_s, position (N, 3), valid)."""
        key = f'pos:{segment}'
        if key not in self._cache:
            pos_ds = self._root['xsens-pose/position']
            i = self._segment_index('xsens-pose', 'position', segment)
            pos = pos_ds[:, i, :].astype(np.float64) * self._position_scale()
            valid = np.all(np.isfinite(pos), axis=1) & np.any(np.abs(pos) > 1e-9, axis=1)
            self._cache[key] = (self._group_toa('xsens-pose'), pos, valid)
        return self._cache[key]  # type: ignore[return-value]

    def _position_scale(self) -> float:
        """Metres per stored position unit. The 'Units' attribute is not reliable (recordings labelled
        'cm' hold metres), so the unit is inferred from the pelvis height (about 1 m above the ground)."""
        if 'pos_scale' not in self._cache:
            pos_ds = self._root['xsens-pose/position']
            i = self._segment_index('xsens-pose', 'position', PELVIS_SEGMENT)
            z = pos_ds[: min(len(pos_ds), 6000), i, 2]
            height = float(np.median(np.abs(z[np.isfinite(z) & (z != 0)]))) if np.any(z != 0) else 1.0
            # ~1 -> metres, ~100 -> centimetres, ~1000 -> millimetres
            self._cache['pos_scale'] = 1.0 if height < 5 else (0.01 if height < 500 else 0.001)
        return float(self._cache['pos_scale'])  # type: ignore[arg-type]

    def pelvis_heading(self) -> np.ndarray:
        """(N, 2) unit horizontal forward direction of the pelvis (its X axis) on the pose time base."""
        if 'heading' not in self._cache:
            i = self._segment_index('xsens-pose', 'quaternion', PELVIS_SEGMENT)
            fwd = quat_wxyz_to_matrix(self._root['xsens-pose/quaternion'][:, i, :])[:, :2, 0]
            norm = np.linalg.norm(fwd, axis=1, keepdims=True)
            self._cache['heading'] = fwd / np.where(norm > 1e-9, norm, 1.0)
        return self._cache['heading']  # type: ignore[return-value]


def find_mvn_file(session_dir: str) -> Optional[str]:
    """Path of the Xsens MVN HDF5 file in a session folder, if present."""
    from pathlib import Path

    for name in ('mvn-analyze.hdf5', 'mvn_analyze.hdf5'):
        candidate = Path(session_dir) / name
        if candidate.exists():
            return str(candidate)
    return None
