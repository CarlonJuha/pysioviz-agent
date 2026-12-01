"""
3D Reconstructed Kinematic Pose Skeleton Dock Widget (Xsens MVN).
Independently dockable and tileable 3D OpenGL viewport.
"""

import ast
from pathlib import Path
from typing import Optional
import numpy as np
import h5py

from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl

from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.utils.time_utils import format_relative_time


# Standard Xsens 23-segment kinematic kinematic connectivity definition
XSENS_BONES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),  # Spine / Pelvis / Torso / Neck / Head
    (4, 7),
    (7, 8),
    (8, 9),
    (9, 10),  # Right Shoulder -> Hand
    (4, 11),
    (11, 12),
    (12, 13),
    (13, 14),  # Left Shoulder -> Hand
    (0, 15),
    (15, 16),
    (16, 17),
    (17, 18),  # Right Hip -> Foot
    (0, 19),
    (19, 20),
    (20, 21),
    (21, 22),  # Left Hip -> Foot
]


# Xsens MVN segment hierarchy (segment -> parent). Used to wire bones for recordings that
# only contain a subset of the 23 segments (e.g. lower-body configurations).
XSENS_SEGMENT_PARENTS = {
    'Pelvis': None,
    'L5': 'Pelvis',
    'L3': 'L5',
    'T12': 'L3',
    'T8': 'T12',
    'Neck': 'T8',
    'Head': 'Neck',
    'Right Shoulder': 'T8',
    'Right Upper Arm': 'Right Shoulder',
    'Right Forearm': 'Right Upper Arm',
    'Right Hand': 'Right Forearm',
    'Left Shoulder': 'T8',
    'Left Upper Arm': 'Left Shoulder',
    'Left Forearm': 'Left Upper Arm',
    'Left Hand': 'Left Forearm',
    'Right Upper Leg': 'Pelvis',
    'Right Lower Leg': 'Right Upper Leg',
    'Right Foot': 'Right Lower Leg',
    'Right Toe': 'Right Foot',
    'Left Upper Leg': 'Pelvis',
    'Left Lower Leg': 'Left Upper Leg',
    'Left Foot': 'Left Lower Leg',
    'Left Toe': 'Left Foot',
}


def bones_from_segment_names(names) -> list:
    """Connect each listed segment to its nearest ancestor that is also present.
    `names` may be a sequence or a string repr of a list (as HERMES writes 'Data headings')."""
    if isinstance(names, bytes):
        names = names.decode()
    if isinstance(names, str):
        try:
            names = ast.literal_eval(names)
        except (ValueError, SyntaxError):
            names = [s.strip(" '\"") for s in names.strip('[]').split(',')]
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
    index = {n: i for i, n in enumerate(names)}
    bones = []
    for i, name in enumerate(names):
        parent = XSENS_SEGMENT_PARENTS.get(name)
        while parent is not None and parent not in index:
            parent = XSENS_SEGMENT_PARENTS.get(parent)
        if parent is not None:
            bones.append((index[parent], i))
    return bones



# ---- Solid body ---------------------------------------------------------------------------------------------------
# Left / right / midline colours of the solid body (left warm, right cool).
SIDE_COLORS = {'Left': (0.98, 0.57, 0.24, 1.0), 'Right': (0.22, 0.74, 0.97, 1.0), None: (0.62, 0.66, 0.74, 1.0)}

# Limb radii (m) at the proximal and distal end, keyed by the CHILD segment of a bone.
BONE_RADII = {
    'L5': (0.085, 0.08), 'L3': (0.08, 0.08), 'T12': (0.08, 0.09), 'T8': (0.09, 0.10), 'Neck': (0.045, 0.045),
    'Head': (0.05, 0.05), 'Right Shoulder': (0.05, 0.05), 'Left Shoulder': (0.05, 0.05),
    'Right Upper Arm': (0.045, 0.038), 'Left Upper Arm': (0.045, 0.038),
    'Right Forearm': (0.036, 0.028), 'Left Forearm': (0.036, 0.028),
    'Right Hand': (0.028, 0.025), 'Left Hand': (0.028, 0.025),
    'Right Upper Leg': (0.065, 0.065), 'Left Upper Leg': (0.065, 0.065),  # pelvis origin -> hip: the pelvis bar
    'Right Lower Leg': (0.068, 0.048), 'Left Lower Leg': (0.068, 0.048),  # thigh (hip -> knee)
    'Right Foot': (0.046, 0.034), 'Left Foot': (0.046, 0.034),  # shank (knee -> ankle)
}
DEFAULT_RADII = (0.04, 0.035)

# Foot and toe shapes in the Xsens segment frame (x forward, y left, z up; origin at the ankle / ball of the foot).
# From the data: the ball of the foot sits ~0.17 m ahead of and ~0.065 m below the ankle.
FOOT_BOX = dict(x=(-0.075, 0.175), half_width_heel=0.035, half_width_ball=0.048, z_sole=-0.085, z_top_heel=0.02,
                z_top_ball=-0.035)
TOE_BOX = dict(x=(0.0, 0.06), half_width_heel=0.048, half_width_ball=0.04, z_sole=-0.02, z_top_heel=0.012,
               z_top_ball=-0.005)


def side_of(name: str):
    return 'Left' if name.startswith('Left') else ('Right' if name.startswith('Right') else None)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a scalar-first (w, x, y, z) quaternion, as stored by Xsens MVN."""
    w, x, y, z = q / (np.linalg.norm(q) or 1.0)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wedge_mesh(x, half_width_heel, half_width_ball, z_sole, z_top_heel, z_top_ball) -> gl.MeshData:
    """A shoe-like hexahedron: wider and lower towards the front."""
    x0, x1 = x
    v = np.array([
        [x0, -half_width_heel, z_sole], [x0, half_width_heel, z_sole], [x1, half_width_ball, z_sole],
        [x1, -half_width_ball, z_sole],
        [x0, -half_width_heel, z_top_heel], [x0, half_width_heel, z_top_heel], [x1, half_width_ball, z_top_ball],
        [x1, -half_width_ball, z_top_ball]], dtype=np.float32)
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], dtype=np.int32)
    return gl.MeshData(vertexes=v, faces=faces)


def transform_from(rotation: np.ndarray, origin: np.ndarray, scale_z: float = 1.0) -> pg.Transform3D:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 2] *= scale_z
    m[:3, 3] = origin
    return pg.Transform3D(*m.astype(float).ravel())


def bone_rotation(direction: np.ndarray) -> np.ndarray:
    """Rotation whose z-axis points along `direction` (unit)."""
    z = direction
    a = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])



# Two-sided headlight shading: a key light from the upper left of the camera plus ambient, independent of the triangle
# winding. (pyqtgraph's built-in 'shaded' program lights surfaces that face away from the camera.)
_BODY_SHADER = None


_LIGHTING = """
    float key = abs(dot(n, normalize(vec3(-0.4, 0.5, 1.0))));
    float rim = pow(1.0 - abs(n.z), 3.0);
    vec3 rgb = c.rgb * (0.32 + 0.68 * key) + vec3(0.10) * rim;
"""

# pyqtgraph >= 0.14: GLSL ES style with its own attributes / uniforms (a_position, a_normal, a_color, u_mvp, u_normal)
_MODERN_VERTEX = """
    uniform mat4 u_mvp;
    uniform mat3 u_normal;
    attribute vec4 a_position;
    attribute vec3 a_normal;
    attribute vec4 a_color;
    varying vec4 v_color;
    varying vec3 v_normal;
    void main() {
        v_normal = normalize(u_normal * a_normal);
        v_color = a_color;
        gl_Position = u_mvp * a_position;
    }
"""
_MODERN_FRAGMENT = """
    #ifdef GL_ES
    precision mediump float;
    #endif
    varying vec4 v_color;
    varying vec3 v_normal;
    void main() {
        vec3 n = normalize(v_normal);
        vec4 c = v_color;
""" + _LIGHTING + """
        gl_FragColor = vec4(rgb, c.a);
    }
"""
# pyqtgraph <= 0.13: fixed-function built-ins
_LEGACY_VERTEX = """
    varying vec3 normal;
    void main() {
        normal = normalize(gl_NormalMatrix * gl_Normal);
        gl_FrontColor = gl_Color;
        gl_BackColor = gl_Color;
        gl_Position = ftransform();
    }
"""
_LEGACY_FRAGMENT = """
    varying vec3 normal;
    void main() {
        vec3 n = normalize(normal);
        vec4 c = gl_Color;
""" + _LIGHTING + """
        gl_FragColor = vec4(rgb, c.a);
    }
"""


def body_shader():
    """Two-sided headlight shader in the GLSL dialect of the installed pyqtgraph (its 'shaded' program shows which)."""
    global _BODY_SHADER
    if _BODY_SHADER is None:
        from pyqtgraph.opengl import shaders
        reference = ''.join(getattr(sh, 'code', '') for sh in shaders.getShaderProgram('shaded').shaders)
        modern = 'a_position' in reference
        _BODY_SHADER = shaders.ShaderProgram('pysioviz_body_headlight', [
            shaders.VertexShader(_MODERN_VERTEX if modern else _LEGACY_VERTEX),
            shaders.FragmentShader(_MODERN_FRAGMENT if modern else _LEGACY_FRAGMENT),
        ])
    return _BODY_SHADER


# ---- Skinned lower-body mesh (MakeHuman base mesh, CC0; built by scripts/build_lower_body_mesh.py) -----------------
BODY_MESH_PATH = Path(__file__).resolve().parents[1] / 'assets' / 'lower_body_mesh.npz'
SKIN_TINT = 0.45  # mix of the side colour into a neutral skin tone (0 = no side colour)
SKIN_BASE = np.array([0.80, 0.72, 0.66, 1.0])


class SkinnedLowerBody:
    """Linear blend skinning of the lower-body mesh with Xsens segment positions and orientations.

    For segment s with recorded origin p_s and orientation R_s, a vertex v with weights w_s moves to
    sum_s w_s (R_s u_s + p_s), where u_s = R0_s^T (v_rest - o_s) is the vertex in the segment's rest frame, scaled per
    segment so the mesh limb lengths match the recording."""

    def __init__(self, names: list, first_positions: np.ndarray):
        z = np.load(BODY_MESH_PATH)
        segs = [str(x) for x in z['segments']]
        self.seg_index = [names.index(sg) for sg in segs]  # pose stream index of each mesh segment
        v, w, origins, r0 = z['vertices'].astype(np.float64), z['weights'], z['origins'], z['rest_rotations']
        rest_thigh, rest_shank, rest_foot, rest_hips = [float(x) for x in z['rest_lengths']]
        p = first_positions[self.seg_index]
        scale = np.ones((len(segs), 3))
        for side in ('Right', 'Left'):
            i = segs.index(f'{side} Upper Leg')
            scale[i, 2] = np.linalg.norm(p[i + 1] - p[i]) / rest_thigh
            scale[i + 1, 2] = np.linalg.norm(p[i + 2] - p[i + 1]) / rest_shank
            scale[i + 2] = scale[i + 3] = np.linalg.norm(p[i + 3] - p[i + 2]) / rest_foot
        hips = np.linalg.norm(p[segs.index('Left Upper Leg')] - p[segs.index('Right Upper Leg')])
        scale[0, 1] = hips / rest_hips
        self.parts = []  # (segment k, vertex indices, local coords (n, 3), weights (n, 1))
        for k in range(len(segs)):
            idx = np.nonzero(w[:, k] > 1e-4)[0]
            local = (v[idx] - origins[k]) @ r0[k] * scale[k]  # R0^T (v - o), row vectors
            self.parts.append((k, idx, local, w[idx, k:k + 1].astype(np.float64)))
        self.faces = z['faces'].astype(np.int32)
        self.n = len(v)
        side_col = np.array([SIDE_COLORS[side_of(sg)] for sg in segs])
        col = (w @ side_col) * SKIN_TINT + SKIN_BASE * (1 - SKIN_TINT)
        col[:, 3] = 1.0
        self.colors = col.astype(np.float32)

    def pose(self, positions: np.ndarray, quats: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n, 3))
        for k, idx, local, wk in self.parts:
            i = self.seg_index[k]
            out[idx] += wk * (local @ quat_to_matrix(quats[i]).T + positions[i])
        return out.astype(np.float32)


class Pose3DDock(QtWidgets.QDockWidget):
    """Dockable 3D OpenGL skeleton viewport displaying reconstructed human movement."""

    def __init__(
        self,
        playback_engine: PlaybackEngine,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__('3D Pose Skeleton', parent)
        self.setObjectName('Pose3DDock')
        self.playback_engine = playback_engine
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
            | QtCore.Qt.DockWidgetArea.TopDockWidgetArea
            | QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self._pose_hdf5_path: Optional[str] = None
        self._pose_toas: np.ndarray = np.empty(0, dtype=np.float64)
        self._pose_positions: Optional[h5py.Dataset] = None
        self._pose_h5_file: Optional[h5py.File] = None
        self._pose_quats: Optional[h5py.Dataset] = None
        self._bones = list(XSENS_BONES)
        self._names: list = []
        self._body_items: list = []  # (kind, i, j, GLMeshItem)
        self._skin: Optional[SkinnedLowerBody] = None
        self._floor_z: Optional[float] = None

        # Camera framing settings: aim at skeleton mid-torso, minimal floor, full height
        self._target_pos = QtGui.QVector3D(0.0, 0.0, 0.85)
        self._target_distance = 1.70
        self._target_elevation = 12.0
        self._target_azimuth = -60.0

        self._build_ui()
        self.playback_engine.time_changed.connect(self._on_time_changed)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(360, 480)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(180, 160)

    def _build_ui(self):
        container = QtWidgets.QWidget()
        container.setStyleSheet('background-color: #0f1016;')
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        card = QtWidgets.QFrame()
        card.setStyleSheet("""
            QFrame {
                background-color: #0b0c10;
                border: 1px solid #282a36;
                border-radius: 6px;
            }
        """)
        card_layout = QtWidgets.QVBoxLayout(card)
        card_layout.setContentsMargins(6, 6, 6, 6)
        card_layout.setSpacing(4)

        # Header Title & Status
        header_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel('3D POSE SKELETON')
        title.setStyleSheet('font-size: 11px; font-weight: 700; color: #38bdf8;')
        header_row.addWidget(title)
        header_row.addStretch()

        self.pose_status_badge = QtWidgets.QLabel('STANDBY')
        self.pose_status_badge.setStyleSheet('color: #64748b; font-size: 9px; font-weight: bold;')
        header_row.addWidget(self.pose_status_badge)
        card_layout.addLayout(header_row)

        # Controls row
        ctrls_row = QtWidgets.QHBoxLayout()
        self.pose_center_checkbox = QtWidgets.QCheckBox('Center Root')
        self.pose_center_checkbox.setChecked(True)
        self.pose_center_checkbox.setStyleSheet('color: #94a3b8; font-size: 10px;')
        ctrls_row.addWidget(self.pose_center_checkbox)
        self.pose_solid_checkbox = QtWidgets.QCheckBox('Solid body')
        self.pose_solid_checkbox.setChecked(True)
        self.pose_solid_checkbox.setToolTip('Limbs and feet as solid shapes (left orange, right blue); off = stick figure')
        self.pose_solid_checkbox.setStyleSheet('color: #94a3b8; font-size: 10px;')
        self.pose_solid_checkbox.toggled.connect(lambda _: self._on_time_changed(self.playback_engine.current_toa_s))
        ctrls_row.addWidget(self.pose_solid_checkbox)
        ctrls_row.addStretch()

        self.pose_reset_btn = QtWidgets.QPushButton('↺ Reset View')
        self.pose_reset_btn.setStyleSheet("""
            QPushButton {
                background-color: #272738;
                color: #cbd5e1;
                border: 1px solid #3b3f54;
                border-radius: 3px;
                padding: 1px 6px;
                font-size: 10px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #35394d; color: #38bdf8; }
        """)
        self.pose_reset_btn.clicked.connect(self._reset_camera)
        ctrls_row.addWidget(self.pose_reset_btn)
        card_layout.addLayout(ctrls_row)

        # 3D GL Viewport
        self.pose_view = gl.GLViewWidget()
        self.pose_view.setBackgroundColor('#10121a')
        self.pose_view.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self._reset_camera()

        # Minimal subtle floor reference directly under the feet
        self.grid = gl.GLGridItem()
        self.grid.setSize(x=1.8, y=1.8, z=0)
        self.grid.setSpacing(x=0.3, y=0.3, z=0.3)
        self.grid.setColor((45, 50, 70, 192))
        self.pose_view.addItem(self.grid)

        # Skeleton joint mesh & bone lines
        self.skeleton_lines = gl.GLLinePlotItem(
            pos=np.zeros((len(XSENS_BONES) * 2, 3), dtype=np.float32),
            color=QtGui.QColor('#38bdf8'),
            width=2.5,
            mode='lines',
        )
        self.pose_view.addItem(self.skeleton_lines)

        self.joints_scatter = gl.GLScatterPlotItem(
            pos=np.zeros((23, 3), dtype=np.float32),
            color=QtGui.QColor('#a855f7'),
            size=6.0,
        )
        self.pose_view.addItem(self.joints_scatter)

        card_layout.addWidget(self.pose_view, stretch=1)

        # Timestamp footer
        self.footer_label = QtWidgets.QLabel('ToA: -- | Sample: --')
        self.footer_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.footer_label.setStyleSheet('font-size: 10px; color: #94a3b8; font-family: Consolas, monospace;')
        card_layout.addWidget(self.footer_label)

        layout.addWidget(card)
        self.setWidget(container)

    def _reset_camera(self):
        """Set default camera distance and viewpoint angles framing the skeleton in full height."""
        self.pose_view.setCameraPosition(
            pos=self._target_pos,
            distance=self._target_distance,
            elevation=self._target_elevation,
            azimuth=self._target_azimuth,
        )

    def set_pose_dataset(
        self,
        hdf5_path: str,
        pos_ds_path: str = 'mvn-analyze/xsens_pose/position',
        toa_ds_path: str = 'mvn-analyze/xsens_pose/toa_s',
    ):
        """Link 3D pose HDF5 dataset and auto-frame the skeleton in full height."""
        self._pose_hdf5_path = hdf5_path
        try:
            self._pose_h5_file = h5py.File(hdf5_path, 'r')
            pos_ds_path, toa_ds_path = self._resolve_pose_paths(self._pose_h5_file, pos_ds_path, toa_ds_path)
            if pos_ds_path is None:
                print(f'3D pose: no pose position/time datasets found in {hdf5_path}', flush=True)
            else:
                print(f'3D pose: using {pos_ds_path} with timestamps {toa_ds_path}', flush=True)
                self._pose_positions = self._pose_h5_file[pos_ds_path]
                self._pose_toas = np.asarray(self._pose_h5_file[toa_ds_path]).ravel().astype(np.float64)

                headings = self._pose_positions.attrs.get('Data headings')
                self._bones = bones_from_segment_names(headings) if headings is not None else list(XSENS_BONES)
                self._names = self._segment_names(headings)
                quat_path = pos_ds_path.rsplit('/', 1)[0] + '/quaternion'
                self._pose_quats = self._pose_h5_file[quat_path] if quat_path in self._pose_h5_file else None
                self._build_body()
                self._floor_z = self._estimate_floor()
                if self._floor_z is not None:
                    self.grid.resetTransform()
                    self.grid.translate(0, 0, self._floor_z)

                # Compute skeleton height and center to frame the skeleton in full height with minimal ground
                if len(self._pose_positions) > 0:
                    first_sample = np.asarray(self._pose_positions[0], dtype=np.float32)
                    if first_sample.ndim == 1:
                        first_sample = first_sample.reshape(-1, 3)
                    z_min = float(np.nanmin(first_sample[:, 2]))
                    z_max = float(np.nanmax(first_sample[:, 2]))
                    if self._floor_z is not None:
                        z_min = min(z_min, self._floor_z)
                    skeleton_height = max(0.8, z_max - z_min)
                    center_z = float((z_min + z_max) / 2.0)
                    self._target_pos = QtGui.QVector3D(0.0, 0.0, center_z)
                    # Leaves room for a striding leg and the feet on the floor
                    self._target_distance = float(skeleton_height * (1.45 if self._body_items else 1.15))
                    self._reset_camera()

                self.pose_status_badge.setText('TRACKING')
                self.pose_status_badge.setStyleSheet('color: #22c55e; font-size: 9px; font-weight: bold;')
                self._on_time_changed(self.playback_engine.current_toa_s)
        except Exception as e:
            print(f'Error initializing 3D pose viewer: {e}', flush=True)

    @staticmethod
    def _resolve_pose_paths(h5: h5py.File, pos_ds_path: str, toa_ds_path: str):
        """Prefer the requested (preprocessed) datasets; otherwise fall back to the raw
        'xsens-pose' group, using 'toa_s' or 'process_time_s' as timestamps."""
        if pos_ds_path in h5 and toa_ds_path in h5:
            return pos_ds_path, toa_ds_path
        for group in ('mvn-analyze/xsens_pose', 'mvn-analyze/xsens-pose'):
            if f'{group}/position' not in h5:
                continue
            for toa_name in ('toa_s', 'process_time_s'):
                if f'{group}/{toa_name}' in h5:
                    return f'{group}/position', f'{group}/{toa_name}'
        return None, None

    def _on_time_changed(self, current_toa_s: float):
        """Render 3D skeleton for nearest timestamp from Xsens pose dataset."""
        if self._pose_positions is not None and self._pose_toas.size > 0:
            # Outside the pose recording: hide the skeleton instead of freezing on the first/last sample
            margin_s = 0.5
            in_range = self._pose_toas[0] - margin_s <= current_toa_s <= self._pose_toas[-1] + margin_s
            self.skeleton_lines.setVisible(in_range)
            self.joints_scatter.setVisible(in_range)
            for *_, item in self._body_items:
                item.setVisible(in_range)
            if not in_range:
                start_rel = self._pose_toas[0] - self.playback_engine.min_toa_s
                end_rel = self._pose_toas[-1] - self.playback_engine.min_toa_s
                self.pose_status_badge.setText('NO DATA')
                self.pose_status_badge.setStyleSheet('color: #f59e0b; font-size: 9px; font-weight: bold;')
                self.footer_label.setText(
                    f'Pose recorded {format_relative_time(max(0.0, start_rel))} – {format_relative_time(max(0.0, end_rel))}'
                )
                return
            self.pose_status_badge.setText('TRACKING')
            self.pose_status_badge.setStyleSheet('color: #22c55e; font-size: 9px; font-weight: bold;')

            idx = int(np.searchsorted(self._pose_toas, current_toa_s))
            if idx >= len(self._pose_toas):
                idx = len(self._pose_toas) - 1
            if idx > 0 and abs(self._pose_toas[idx - 1] - current_toa_s) < abs(self._pose_toas[idx] - current_toa_s):
                idx = idx - 1

            pos = np.asarray(self._pose_positions[idx]).astype(np.float32)
            quats = np.asarray(self._pose_quats[idx], dtype=np.float64) if self._pose_quats is not None else None
            actual_toa_s = float(self._pose_toas[idx])
            self._render_pose(pos, quats)

            rel_time_s = actual_toa_s - self.playback_engine.min_toa_s if self.playback_engine.min_toa_s > 0 else 0.0
            time_str = format_relative_time(rel_time_s)
            self.footer_label.setText(f'{time_str} | Sample #{idx} | ToA: {actual_toa_s:.4f}s')

    @staticmethod
    def _segment_names(headings) -> list:
        if headings is None:
            return []
        if isinstance(headings, bytes):
            headings = headings.decode()
        if isinstance(headings, str):
            try:
                headings = ast.literal_eval(headings)
            except (ValueError, SyntaxError):
                headings = [h.strip(" '\"") for h in headings.strip('[]').split(',')]
        return [h.decode() if isinstance(h, bytes) else str(h) for h in headings]

    def _build_body(self):
        """Solid limbs (tapered cylinders), joint spheres and, with segment orientations, shoe-shaped feet."""
        for *_, item in self._body_items:
            self.pose_view.removeItem(item)
        self._body_items = []
        self._skin = None
        if not self._names:
            return
        solid_feet = self._pose_quats is not None
        if solid_feet and BODY_MESH_PATH.exists():
            try:
                first = np.asarray(self._pose_positions[len(self._pose_positions) // 2], dtype=np.float64)
                self._skin = SkinnedLowerBody(self._names, first.reshape(len(self._names), 3))
            except (ValueError, KeyError, OSError) as e:  # e.g. a segment set without the lower body
                print(f'3D pose: no skinned body ({e}); using simple shapes', flush=True)
        if self._skin is not None:
            md = gl.MeshData(vertexes=np.zeros((self._skin.n, 3), np.float32), faces=self._skin.faces,
                             vertexColors=self._skin.colors)
            item = gl.GLMeshItem(meshdata=md, shader=body_shader(), smooth=True, drawEdges=False, glOptions='opaque')
            self.pose_view.addItem(item)
            self._body_items.append(('skin', 0, 0, item))
            return

        def add(kind, i, j, mesh, color):
            item = gl.GLMeshItem(meshdata=mesh, color=color, shader=body_shader(), smooth=True, drawEdges=False,
                                 glOptions='opaque')
            self.pose_view.addItem(item)
            self._body_items.append((kind, i, j, item))

        for i_parent, i_child in self._bones:
            child = self._names[i_child]
            if solid_feet and child.endswith(' Toe'):
                continue  # the toe is drawn as part of the foot
            r0, r1 = BONE_RADII.get(child, DEFAULT_RADII)
            add('bone', i_parent, i_child, gl.MeshData.cylinder(rows=1, cols=20, radius=[r0, r1], length=1.0),
                SIDE_COLORS[side_of(child)])
        for i, name in enumerate(self._names):
            side = side_of(name)
            if solid_feet and name.endswith(' Foot'):
                add('foot', i, i, wedge_mesh(**FOOT_BOX), SIDE_COLORS[side])
                continue
            if solid_feet and name.endswith(' Toe'):
                add('toe', i, i, wedge_mesh(**TOE_BOX), SIDE_COLORS[side])
                continue
            if name == 'Head':
                add('joint', i, i, gl.MeshData.sphere(rows=12, cols=16, radius=0.10), SIDE_COLORS[None])
                continue
            radii = [BONE_RADII.get(self._names[c], DEFAULT_RADII)[0] for p, c in self._bones if p == i]
            radii.append(BONE_RADII.get(name, DEFAULT_RADII)[1])
            add('joint', i, i, gl.MeshData.sphere(rows=10, cols=14, radius=max(radii)), SIDE_COLORS[side])

    def _estimate_floor(self) -> Optional[float]:
        """Height of the lowest sole points over the recording, so the floor grid sits under the feet."""
        try:
            n_seg = len(self._names) or 23
            step = max(1, len(self._pose_positions) // 400)
            pos = np.asarray(self._pose_positions[::step], dtype=np.float64).reshape(-1, n_seg, 3)
            feet = [i for i, nm in enumerate(self._names) if nm.endswith(' Foot') or nm.endswith(' Toe')]
            if not feet:
                return float(np.nanpercentile(pos[..., 2], 1))
            if self._pose_quats is None:
                return float(np.nanpercentile(pos[:, feet, 2], 1)) - 0.02
            quats = np.asarray(self._pose_quats[::step], dtype=np.float64).reshape(-1, n_seg, 4)
            if self._skin is not None:
                return float(np.nanpercentile([self._skin.pose(pos[k], quats[k])[:, 2].min()
                                               for k in range(len(pos))], 1))
            soles = []
            for i in feet:
                box = FOOT_BOX if self._names[i].endswith(' Foot') else TOE_BOX
                corners = np.array([[x, 0.0, box['z_sole']] for x in box['x']])
                for k in range(len(pos)):
                    soles.append((quat_to_matrix(quats[k, i]) @ corners.T)[2].min() + pos[k, i, 2])
            return float(np.nanpercentile(soles, 1))
        except Exception as e:
            print(f'3D pose: could not estimate the floor height ({e})', flush=True)
            return None

    def _render_body(self, pts: np.ndarray, quats: Optional[np.ndarray]):
        for kind, i, j, item in self._body_items:
            if kind == 'skin':
                item.setMeshData(vertexes=self._skin.pose(pts.astype(np.float64), quats), faces=self._skin.faces,
                                 vertexColors=self._skin.colors, smooth=True)
                continue
            if kind == 'bone':
                d = pts[j] - pts[i]
                length = float(np.linalg.norm(d))
                if length < 1e-6:
                    item.setVisible(False)
                    continue
                item.setTransform(transform_from(bone_rotation(d / length), pts[i], length))
            elif kind in ('foot', 'toe'):
                item.setTransform(transform_from(quat_to_matrix(quats[i]), pts[i]))
            else:
                item.setTransform(transform_from(np.eye(3), pts[i]))

    def _render_pose(self, positions_3d: np.ndarray, quats: Optional[np.ndarray] = None):
        """Update 3D OpenGL joints and bone segments."""
        if positions_3d.ndim == 1:
            positions_3d = positions_3d.reshape(-1, 3)
        if quats is not None and quats.ndim == 1:
            quats = quats.reshape(-1, 4)

        num_joints = positions_3d.shape[0]
        if num_joints == 0:
            return

        pts = positions_3d.copy()
        if self.pose_center_checkbox.isChecked():
            root_xy = pts[0, :2].copy()
            pts[:, 0] -= root_xy[0]
            pts[:, 1] -= root_xy[1]

        solid = bool(self._body_items) and self.pose_solid_checkbox.isChecked() and (
            quats is not None or not any(k in ('foot', 'toe') for k, *_ in self._body_items))
        for *_, item in self._body_items:
            item.setVisible(solid)
        self.skeleton_lines.setVisible(not solid)
        self.joints_scatter.setVisible(not solid)
        if solid:
            self._render_body(pts, quats)
            return

        self.joints_scatter.setData(pos=pts)

        line_pts = []
        for i_start, i_end in self._bones:
            if i_start < num_joints and i_end < num_joints:
                line_pts.append(pts[i_start])
                line_pts.append(pts[i_end])

        if line_pts:
            self.skeleton_lines.setData(pos=np.asarray(line_pts, dtype=np.float32))

    def stop_all(self):
        if self._pose_h5_file is not None:
            try:
                self._pose_h5_file.close()
            except Exception:
                pass
            self._pose_h5_file = None

    def closeEvent(self, event: QtGui.QCloseEvent):
        self.stop_all()
        super().closeEvent(event)
