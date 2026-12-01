"""
Gait IMU Dock Widget.
Left / Right IMU traces (Xsens motion trackers) in a window of a selectable number of
seconds before and after the current playback time (default IMU_HALF_WINDOW_S, remembered between runs).

Interaction:
- Mouse wheel over the traces widens / narrows the time window (as zooming the gait event timeline), between
  IMU_HALF_WINDOW_MIN_S and IMU_HALF_WINDOW_MAX_S; the Window selector shows the current value.
- Left-drag over the traces scrubs the playhead (grab the traces and slide them), for scrolling quickly.
- Manual gait events are drawn in their timeline colours. Pending suggestions of the visible method layers (not
  accepted, not rejected) are drawn as thin dashed lines in the layer colour; the suggestion under review (Gait menu:
  next / previous suggestion, accept, reject) is drawn thicker with a label.
"""

import ast
from typing import Dict, List, Optional

import h5py
from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from pysioviz.qt.paged_sensor_reader import PagedSensorReader
from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.time_axis_item import RelativeTimeAxisItem
from pysioviz.qt.widgets.gait_event_timeline_dock import EVENT_TYPES, GaitEventTimelineDock


# Seconds of IMU samples shown before and after the current time: default and selectable values.
IMU_HALF_WINDOW_S: float = 2.0
IMU_HALF_WINDOW_CHOICES_S = (1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
IMU_HALF_WINDOW_MIN_S, IMU_HALF_WINDOW_MAX_S = 0.5, 30.0
# Window change per wheel notch (120 units): factor 1.15 wider / narrower
WHEEL_ZOOM_FACTOR = 1.15
_SETTINGS = ('KU Leuven eMedia Lab', 'PysioViz-Gait')
_SETTINGS_KEY = 'imu/half_window_s'
_SETTINGS_FOLLOW_KEY = 'imu/follow_timeline'
# Window combo entry that makes the IMU plots show the annotation timeline's visible range
FOLLOW_TIMELINE_DATA = 0.0
LEFT_AXIS_WIDTH_PX = 64  # shared with the annotation timeline so both time axes line up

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


class _ImuViewBox(pg.ViewBox):
    """View box that turns the wheel into time-window zoom and a left-drag into scrubbing (callbacks of the dock)."""

    def __init__(self, on_wheel, on_drag, **kwargs):
        super().__init__(**kwargs)
        self._on_wheel = on_wheel
        self._on_drag = on_drag

    def wheelEvent(self, ev, axis=None):
        ev.accept()
        self._on_wheel(ev.delta())

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        x_now = self.mapToView(ev.pos()).x()
        x_start = self.mapToView(ev.buttonDownPos()).x()
        self._on_drag('start' if ev.isStart() else ('finish' if ev.isFinish() else 'move'), x_start - x_now)


class _SidePlot:
    """One plot (Left or Right) with X/Y/Z curves and a cursor at the current time."""

    def __init__(self, side: str, side_name: str, on_wheel=None, on_drag=None):
        self.side = side
        self.side_name = side_name
        self.reader: Optional[PagedSensorReader] = None
        self._event_lines: List[pg.InfiniteLine] = []  # reusable pool of gait event markers
        self._sugg_lines: List[pg.InfiniteLine] = []  # reusable pool of suggestion markers
        self._sugg_label = pg.TextItem('', color='#f8fafc', anchor=(0, 0), fill=pg.mkBrush('#1e2230d0'))

        vb = _ImuViewBox(on_wheel or (lambda d: None), on_drag or (lambda *a: None))
        self.widget = pg.PlotWidget(viewBox=vb, axisItems={'bottom': RelativeTimeAxisItem(orientation='bottom')})
        self.widget.setBackground('#12131c')
        self.widget.showGrid(x=True, y=True, alpha=0.2)
        self.widget.setMouseEnabled(x=False, y=False)  # wheel / drag handled by _ImuViewBox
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
        for c in self.curves:  # long ranges (timeline zoomed out): draw min/max per pixel
            c.setDownsampling(auto=True, method='peak')
            c.setClipToView(True)
            # Moving the cursor repaints the plot: reuse the drawn curve instead of re-rendering every sample
            c.setCacheMode(QtWidgets.QGraphicsItem.CacheMode.DeviceCoordinateCache)
        self._shown_key = None  # (lo, hi, reader) of the data currently plotted

        self.cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#38bdf8', width=1.8))
        self.widget.addItem(self.cursor)

        self.message = pg.TextItem('', color='#64748b', anchor=(0.5, 0.5))
        self.widget.addItem(self.message, ignoreBounds=True)
        self._sugg_label.setZValue(10)
        self.widget.addItem(self._sugg_label, ignoreBounds=True)
        self._sugg_label.hide()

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

    def draw_suggestions(self, suggestions: list, current, t0: float):
        """Pending layer detections of this side as thin dashed lines in the layer colour; the suggestion under
        review (current: (layer, DetectedEvent) or None) thicker, with a label."""
        mine = [(lay, det) for lay, det in suggestions if det.side == self.side]
        while len(self._sugg_lines) < len(mine):
            line = pg.InfiniteLine(angle=90, movable=False)
            line.setZValue(-4)
            self.widget.addItem(line, ignoreBounds=True)
            self._sugg_lines.append(line)
        cur_det = current[1] if current is not None else None
        for i, line in enumerate(self._sugg_lines):
            if i < len(mine):
                lay, det = mine[i]
                is_cur = cur_det is not None and det is cur_det
                line.setPen(pg.mkPen(color=lay.color, width=3.0 if is_cur else 1.2,
                                     style=QtCore.Qt.PenStyle.SolidLine if is_cur else QtCore.Qt.PenStyle.DashLine))
                line.setValue(det.toa_s - t0)
                line.show()
            else:
                line.hide()
        if cur_det is not None and cur_det.side == self.side:
            short = EVENT_TYPES[cur_det.event_type][0]
            self._sugg_label.setText(f' {short} · {current[0].name}  (A accept · X reject) ')
            y_hi = self.widget.getViewBox().viewRange()[1][1]
            self._sugg_label.setPos(cur_det.toa_s - t0, y_hi)
            self._sugg_label.show()
        else:
            self._sugg_label.hide()

    def update(self, current_toa_s: float, t0: float, lo: float, hi: float) -> bool:
        """Show [lo, hi] (absolute ToA) with the cursor at current_toa_s. The samples are only re-read when the range
        or the stream changed. Returns True if the plotted range changed."""
        self.cursor.setValue(current_toa_s - t0)
        key = (round(lo, 4), round(hi, 4), id(self.reader))
        if key == self._shown_key:
            return False
        self._shown_key = key
        self.widget.setXRange(lo - t0, hi - t0, padding=0.0)

        toas, vals = (None, None)
        # Skip the read entirely outside the recording
        if self.reader is not None and self.reader.min_toa_s <= hi and lo <= self.reader.max_toa_s:
            toas, vals = self.reader.get_data_window((lo + hi) / 2.0, hi - lo)

        if toas is None or toas.size == 0:
            for c in self.curves:
                c.setData([], [])
            self.message.setText('No IMU data at this time' if self.reader is not None else 'No IMU stream')
            self.message.setPos((lo + hi) / 2.0 - t0, 0.0)
            self.widget.setYRange(-1, 1, padding=0.0)  # pyrefly: ignore [bad-keyword-argument]
            return True

        self.message.setText('')
        rel = toas - t0
        for ch, curve in enumerate(self.curves):
            if ch < vals.shape[1]:
                curve.setData(rel, vals[:, ch])
        self.widget.enableAutoRange(axis='y', enable=True)
        return True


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
            if IMU_HALF_WINDOW_MIN_S <= saved <= IMU_HALF_WINDOW_MAX_S:
                self.half_window_s = saved
        except (TypeError, ValueError):
            pass
        self.follow_timeline = QtCore.QSettings(*_SETTINGS).value(_SETTINGS_FOLLOW_KEY, True, type=bool)
        self._overlay_key = None  # (lo, hi) the event / suggestion overlay was drawn for

        self._drag_start_toa: Optional[float] = None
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
        self.window_combo.setToolTip('Timeline range: the same time range as the annotation timeline (wheel over the '
                                     'traces zooms both). ±N s: seconds before and after the current time (wheel '
                                     'changes it). Drag the traces to scrub.')
        self.window_combo.addItem('Timeline range', FOLLOW_TIMELINE_DATA)
        for w in IMU_HALF_WINDOW_CHOICES_S:
            self.window_combo.addItem(f'±{w:g} s', w)
        self._select_window_item()
        controls.addWidget(self.window_combo)
        controls.addStretch()
        layout.addLayout(controls)

        self.plots = {s: _SidePlot(s, n, self._on_wheel, self._on_drag) for s, n in (('left', 'Left'), ('right', 'Right'))}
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
        self.setWindowTitle('IMU (timeline range)' if self.follow_timeline else f'IMU (±{self.half_window_s:.3g} s)')

    def _select_window_item(self):
        """Select the Window entry of the current value, adding a 'custom' entry for wheel-zoomed values."""
        self.window_combo.blockSignals(True)
        if self.follow_timeline:
            self.window_combo.setCurrentIndex(0)
            self.window_combo.blockSignals(False)
            return
        idx = next((i for i in range(1, self.window_combo.count())
                    if abs(float(self.window_combo.itemData(i)) - self.half_window_s) < 1e-6), -1)
        if idx < 0:
            for i in reversed(range(1, self.window_combo.count())):  # drop a previous custom entry
                if float(self.window_combo.itemData(i)) not in IMU_HALF_WINDOW_CHOICES_S:
                    self.window_combo.removeItem(i)
            pos = 1 + sum(1 for w in IMU_HALF_WINDOW_CHOICES_S if w < self.half_window_s)
            self.window_combo.insertItem(pos, f'±{self.half_window_s:.3g} s', self.half_window_s)
            idx = pos
        self.window_combo.setCurrentIndex(idx)
        self.window_combo.blockSignals(False)

    def set_half_window(self, half_window_s: float):
        self.half_window_s = float(min(IMU_HALF_WINDOW_MAX_S, max(IMU_HALF_WINDOW_MIN_S, half_window_s)))
        self.follow_timeline = False
        settings = QtCore.QSettings(*_SETTINGS)
        settings.setValue(_SETTINGS_KEY, self.half_window_s)
        settings.setValue(_SETTINGS_FOLLOW_KEY, False)
        self._select_window_item()
        self._update_title()
        self._on_time_changed(self.playback_engine.current_toa_s)

    def set_follow_timeline(self, follow: bool = True):
        """Show the annotation timeline's visible range instead of a window around the current time."""
        self.follow_timeline = bool(follow)
        QtCore.QSettings(*_SETTINGS).setValue(_SETTINGS_FOLLOW_KEY, self.follow_timeline)
        self._select_window_item()
        self._update_title()
        self._on_time_changed(self.playback_engine.current_toa_s)

    def _on_window_changed(self, index: int):
        value = float(self.window_combo.itemData(index))
        if value == FOLLOW_TIMELINE_DATA:
            self.set_follow_timeline(True)
        else:
            self.set_half_window(value)

    def _following(self) -> bool:
        return self.follow_timeline and self._event_source is not None

    def _visible_range(self, current_toa_s: float):
        if self._following():
            return self._event_source.visible_range()
        return current_toa_s - self.half_window_s, current_toa_s + self.half_window_s

    def _on_wheel(self, delta: float):
        """Wheel up zooms in, wheel down out: the timeline (and with it these traces) when following the timeline,
        otherwise the window around the current time."""
        if not delta:
            return
        factor = WHEEL_ZOOM_FACTOR ** (-delta / 120.0)
        if self._following():
            plot = self._event_source.plot_widget
            lo, hi = plot.getViewBox().viewRange()[0]
            c = self.playback_engine.current_toa_s - self.playback_engine.min_toa_s
            if not lo <= c <= hi:
                c = (lo + hi) / 2.0
            plot.setXRange(c + (lo - c) * factor, c + (hi - c) * factor, padding=0.0)
        else:
            self.set_half_window(self.half_window_s * factor)

    def _on_drag(self, phase: str, dx_rel_s: float):
        """Left-drag over the traces: scrub the playhead by the dragged time (traces follow the mouse)."""
        engine = self.playback_engine
        if phase == 'start' or self._drag_start_toa is None:
            self._drag_start_toa = engine.current_toa_s
            engine.start_scrubbing()
        target = min(engine.max_toa_s, max(engine.min_toa_s, self._drag_start_toa + dx_rel_s))
        if phase == 'finish':
            engine.finish_scrubbing(target)
            self._drag_start_toa = None
        else:
            engine.scrub_to(target)

    def set_event_source(self, timeline: GaitEventTimelineDock):
        """Overlay gait events from the timeline on the IMU plots, updating as they change."""
        self._event_source = timeline

        def refresh(*_):
            self._overlay_key = None  # events changed: redraw the overlay
            self._on_time_changed(self.playback_engine.current_toa_s)

        timeline.events_changed.connect(refresh)
        timeline.layers_changed.connect(refresh)
        timeline.suggestion_changed.connect(refresh)
        timeline.plot_widget.getViewBox().sigXRangeChanged.connect(
            lambda *_: self._following() and self._on_time_changed(self.playback_engine.current_toa_s))
        # Equal left axis widths: the same time sits at the same horizontal position in both docks
        for axis in [timeline.plot_widget.getAxis('left')] + [p.widget.getAxis('left') for p in self.plots.values()]:
            axis.setWidth(LEFT_AXIS_WIDTH_PX)
        self._select_window_item()
        self._update_title()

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
                page_duration_s=1e7,  # whole stream (small): the timeline range can span the session
            )
        self._overlay_key = None
        self._on_time_changed(self.playback_engine.current_toa_s)

    def _on_time_changed(self, current_toa_s: float):
        if not self.isVisible():
            return
        t0 = self.playback_engine.min_toa_s
        lo, hi = self._visible_range(current_toa_s)
        for plot in self.plots.values():
            plot.update(current_toa_s, t0, lo, hi)
        # The overlay only changes with the range or the events (not with the cursor while following the timeline)
        key = (round(lo, 4), round(hi, 4))
        if key == self._overlay_key:
            return
        self._overlay_key = key
        events, suggestions, current = [], [], None
        if self._event_source is not None:
            events = self._event_source.events_in_range(lo, hi)
            suggestions = self._event_source.pending_suggestions(lo, hi)
            current = self._event_source.current_suggestion
        for plot in self.plots.values():
            plot.draw_events(events, t0)
            plot.draw_suggestions(suggestions, current, t0)

    def showEvent(self, event):
        super().showEvent(event)
        self._overlay_key = None
        for plot in self.plots.values():
            plot._shown_key = None
        self._on_time_changed(self.playback_engine.current_toa_s)
