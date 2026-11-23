"""
Gait IMU Dock Widget.
Left / Right IMU traces (Xsens motion trackers) in a window of a selectable number of
seconds before and after the current playback time (default IMU_HALF_WINDOW_S, remembered between runs).
"""

import ast
from typing import Dict, List, Optional

import h5py
from PyQt6 import QtCore, QtWidgets
import pyqtgraph as pg

from pysioviz.qt.paged_sensor_reader import PagedSensorReader
from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.time_axis_item import RelativeTimeAxisItem
from pysioviz.qt.widgets.gait_event_timeline_dock import EVENT_TYPES, GaitEventTimelineDock


# Seconds of IMU samples shown before and after the current time: default and selectable values.
IMU_HALF_WINDOW_S: float = 2.0
IMU_HALF_WINDOW_CHOICES_S = (1.0, 1.5, 2.0, 3.0, 5.0)
_SETTINGS = ('KU Leuven eMedia Lab', 'PysioViz-Gait')
_SETTINGS_KEY = 'imu/half_window_s'

TRACKERS_GROUP = 'mvn-analyze/xsens-motion-trackers'
TIME_DATASET_CANDIDATES = ('toa_s', 'process_time_s')

# Display name -> (dataset name, unit)
SIGNALS: Dict[str, tuple] = {
    'Gyroscope': ('gyroscope', 'rad/s'),
    'Acceleration': ('acceleration', 'm/s²'),
    'Free Acceleration': ('free_acceleration', 'm/s²'),
}

# Body segments offered as Left / Right pairs (Xsens tracker names without the side prefix).
SEGMENTS = ['Foot', 'Lower Leg', 'Upper Leg']

AXIS_COLORS = ['#ff595e', '#8ac926', '#1982c4']
AXIS_NAMES = ['X', 'Y', 'Z']


def _parse_headings(raw) -> List[str]:
    """'Data headings' is stored either as a list or as the string repr of one."""
    if raw is None:
        return []
    if isinstance(raw, bytes):
        raw = raw.decode()
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return [s.strip(" '\"") for s in raw.strip('[]').split(',')]
    return [r.decode() if isinstance(r, bytes) else str(r) for r in raw]


class _SidePlot:
    """One plot (Left or Right) with X/Y/Z curves and a cursor at the current time."""

    def __init__(self, side: str, side_name: str):
        self.side = side
        self.side_name = side_name
        self.reader: Optional[PagedSensorReader] = None
        self._event_lines: List[pg.InfiniteLine] = []  # reusable pool of gait event markers

        self.widget = pg.PlotWidget(axisItems={'bottom': RelativeTimeAxisItem(orientation='bottom')})
        self.widget.setBackground('#12131c')
        self.widget.showGrid(x=True, y=True, alpha=0.2)
        self.widget.setMouseEnabled(x=False, y=False)
        self.widget.setMenuEnabled(False)
        self.widget.hideButtons()
        self.widget.enableAutoRange(axis='y', enable=True)

        legend = self.widget.addLegend(offset=(4, 4), colCount=3)
        legend.setBrush(pg.mkBrush('#181922c0'))
        legend.setPen(pg.mkPen('#334155'))
        self.curves = [
            self.widget.plot(name=name, pen=pg.mkPen(color=color, width=1.5))
            for name, color in zip(AXIS_NAMES, AXIS_COLORS)
        ]

        self.cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#38bdf8', width=1.8))
        self.widget.addItem(self.cursor)

        self.message = pg.TextItem('', color='#64748b', anchor=(0.5, 0.5))
        self.widget.addItem(self.message, ignoreBounds=True)

    def set_title(self, text: str, unit: str):
        self.widget.setTitle(f"<span style='font-size: 9pt; font-weight: 700; color: #f8fafc;'>{text}</span>")
        self.widget.setLabel('left', unit)

    def draw_events(self, events: list, t0: float):
        """Show this side's gait events (same colors/styles as the gait timeline)."""
        events = [ev for ev in events if ev.side == self.side]
        while len(self._event_lines) < len(events):
            line = pg.InfiniteLine(angle=90, movable=False)
            line.setZValue(-5)  # behind the IMU curves
            self.widget.addItem(line, ignoreBounds=True)
            self._event_lines.append(line)
        for i, line in enumerate(self._event_lines):
            if i < len(events):
                _, _, color, style = EVENT_TYPES[events[i].event_type]
                line.setPen(pg.mkPen(color=color, width=1.6, style=style))
                line.setValue(events[i].toa_s - t0)
                line.show()
            else:
                line.hide()

    def update(self, current_toa_s: float, t0: float, half_window_s: float = IMU_HALF_WINDOW_S):
        center_rel = current_toa_s - t0
        self.widget.setXRange(center_rel - half_window_s, center_rel + half_window_s, padding=0.0)
        self.cursor.setValue(center_rel)

        toas, vals = (None, None)
        # Skip the read entirely outside the recording: the paged reader would otherwise reload a page each frame
        if (
            self.reader is not None
            and self.reader.min_toa_s - half_window_s <= current_toa_s <= self.reader.max_toa_s + half_window_s
        ):
            toas, vals = self.reader.get_data_window(current_toa_s, 2.0 * half_window_s)

        if toas is None or toas.size == 0:
            for c in self.curves:
                c.setData([], [])
            self.message.setText('No IMU data at this time' if self.reader is not None else 'No IMU stream')
            self.message.setPos(center_rel, 0.0)
            self.widget.setYRange(-1, 1, padding=0.0)  # pyrefly: ignore [bad-keyword-argument]
            return

        self.message.setText('')
        rel = toas - t0
        for ch, curve in enumerate(self.curves):
            if ch < vals.shape[1]:
                curve.setData(rel, vals[:, ch])
        self.widget.enableAutoRange(axis='y', enable=True)


class GaitImuDock(QtWidgets.QDockWidget):
    """Dock with Left / Right IMU plots following the playhead (± a selectable window)."""

    def __init__(self, playback_engine: PlaybackEngine, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__('IMU', parent)
        self.setObjectName('GaitImuDock')
        self.playback_engine = playback_engine
        self.setAllowedAreas(QtCore.Qt.DockWidgetArea.AllDockWidgetAreas)

        self._hdf5_path: Optional[str] = None
        self._time_ds: Optional[str] = None
        self._tracker_names: List[str] = []
        self._event_source: Optional[GaitEventTimelineDock] = None
        self.half_window_s = IMU_HALF_WINDOW_S
        try:
            saved = float(QtCore.QSettings(*_SETTINGS).value(_SETTINGS_KEY, IMU_HALF_WINDOW_S))
            if saved in IMU_HALF_WINDOW_CHOICES_S:
                self.half_window_s = saved
        except (TypeError, ValueError):
            pass

        self._build_ui()
        self.playback_engine.time_changed.connect(self._on_time_changed)
        self.playback_engine.range_changed.connect(lambda *_: self._on_time_changed(self.playback_engine.current_toa_s))

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(420, 420)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(200, 200)

    def _build_ui(self):
        container = QtWidgets.QWidget()
        container.setStyleSheet("""
            QWidget { background-color: #0f1016; color: #f1f5f9; }
            QComboBox {
                background-color: #1e2230;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 2px 6px;
                font-size: 11px;
            }
            QLabel { color: #94a3b8; font-size: 11px; }
        """)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel('Segment:'))
        self.segment_combo = QtWidgets.QComboBox()
        self.segment_combo.addItems(SEGMENTS)
        controls.addWidget(self.segment_combo)
        controls.addWidget(QtWidgets.QLabel('Signal:'))
        self.signal_combo = QtWidgets.QComboBox()
        self.signal_combo.addItems(list(SIGNALS))
        controls.addWidget(self.signal_combo)
        controls.addWidget(QtWidgets.QLabel('Window:'))
        self.window_combo = QtWidgets.QComboBox()
        self.window_combo.setToolTip('Seconds shown before and after the current time')
        for w in IMU_HALF_WINDOW_CHOICES_S:
            self.window_combo.addItem(f'±{w:g} s', w)
        self.window_combo.setCurrentIndex(IMU_HALF_WINDOW_CHOICES_S.index(self.half_window_s))
        controls.addWidget(self.window_combo)
        controls.addStretch()
        layout.addLayout(controls)

        self.plots = {'left': _SidePlot('left', 'Left'), 'right': _SidePlot('right', 'Right')}
        self.plots['right'].widget.setXLink(self.plots['left'].widget)
        for p in self.plots.values():
            layout.addWidget(p.widget, stretch=1)

        self.segment_combo.currentTextChanged.connect(self._rebuild_readers)
        self.signal_combo.currentTextChanged.connect(self._rebuild_readers)
        self.window_combo.currentIndexChanged.connect(self._on_window_changed)
        self._update_title()
        self._rebuild_readers()
        self.setWidget(container)

    def _update_title(self):
        self.setWindowTitle(f'IMU (±{self.half_window_s:g} s)')

    def _on_window_changed(self, index: int):
        self.half_window_s = float(self.window_combo.itemData(index))
        QtCore.QSettings(*_SETTINGS).setValue(_SETTINGS_KEY, self.half_window_s)
        self._update_title()
        self._on_time_changed(self.playback_engine.current_toa_s)

    def set_event_source(self, timeline: GaitEventTimelineDock):
        """Overlay gait events from the timeline on the IMU plots, updating as they change."""
        self._event_source = timeline
        timeline.events_changed.connect(lambda: self._on_time_changed(self.playback_engine.current_toa_s))

    def set_source(self, hdf5_path: str) -> bool:
        """Attach an mvn-analyze HDF5 file; returns False if it has no motion tracker data."""
        try:
            with h5py.File(hdf5_path, 'r') as f:
                if TRACKERS_GROUP not in f:
                    print(f'IMU: no {TRACKERS_GROUP} in {hdf5_path}', flush=True)
                    return False
                group = f[TRACKERS_GROUP]
                time_name = next((n for n in TIME_DATASET_CANDIDATES if n in group), None)
                if time_name is None:
                    print(f'IMU: no timestamps in {TRACKERS_GROUP}', flush=True)
                    return False
                first_signal = next((ds for ds, _ in SIGNALS.values() if ds in group), None)
                names = _parse_headings(group[first_signal].attrs.get('Data headings')) if first_signal else []
        except Exception as e:
            print(f'IMU: failed to open {hdf5_path}: {e}', flush=True)
            return False

        self._hdf5_path = hdf5_path
        self._time_ds = f'{TRACKERS_GROUP}/{time_name}'
        self._tracker_names = names
        print(f'IMU: trackers {names} with timestamps {self._time_ds}', flush=True)
        self._rebuild_readers()
        return True

    def _rebuild_readers(self, *_):
        segment = self.segment_combo.currentText()
        signal = self.signal_combo.currentText()
        ds_name, unit = SIGNALS[signal]

        for side, plot in self.plots.items():
            tracker = f'{plot.side_name} {segment}'
            plot.set_title(f'{tracker} – {signal}', unit)
            plot.reader = None
            if self._hdf5_path is None or tracker not in self._tracker_names:
                continue
            plot.reader = PagedSensorReader(
                hdf5_path=self._hdf5_path,
                channel_name=tracker,
                value_dataset_path=f'{TRACKERS_GROUP}/{ds_name}',
                toa_dataset_path=self._time_ds,
                segment_index=self._tracker_names.index(tracker),
            )
        self._on_time_changed(self.playback_engine.current_toa_s)

    def _on_time_changed(self, current_toa_s: float):
        if not self.isVisible():
            return
        t0 = self.playback_engine.min_toa_s
        events = []
        if self._event_source is not None:
            events = self._event_source.events_in_range(
                current_toa_s - self.half_window_s, current_toa_s + self.half_window_s
            )
        for plot in self.plots.values():
            plot.update(current_toa_s, t0, self.half_window_s)
            plot.draw_events(events, t0)

    def showEvent(self, event):
        super().showEvent(event)
        self._on_time_changed(self.playback_engine.current_toa_s)
