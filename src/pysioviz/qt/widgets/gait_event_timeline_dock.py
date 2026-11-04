"""
Gait Event Timeline Dock Widget.
Point-event timeline for gait annotation: heel strike and toe off events on
separate Left / Right foot tracks. No activity segmentation masks.

Interaction:
- Add an event at the scrubber position with the toolbar buttons or hotkeys.
- Single-click an event to select it, double-click to unlock dragging.
- Dragged events snap magnetically to the scrubber line.
- Delete / Backspace (or the Delete button) removes the selected event.
"""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import h5py

from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.time_axis_item import RelativeTimeAxisItem
from pysioviz.utils.time_utils import format_relative_time


# Distance (in seconds) within which a dragged event snaps to the scrubber line.
SCRUBBER_SNAP_THRESHOLD_S: float = 0.05

# Foot tracks: side -> (y row, display name). Left is drawn above Right.
SIDES: Dict[str, Tuple[int, str]] = {
    'left': (1, 'Left'),
    'right': (0, 'Right'),
}

# Gait event types: key -> (short label, long name, color, pen style)
EVENT_TYPES: Dict[str, Tuple[str, str, str, QtCore.Qt.PenStyle]] = {
    'heel_strike': ('HS', 'Heel Strike', '#4ade80', QtCore.Qt.PenStyle.SolidLine),
    'toe_off': ('TO', 'Toe Off', '#f87171', QtCore.Qt.PenStyle.DashLine),
}

# Default hotkeys used by the gait main window: (side, event type) -> key sequence
EVENT_HOTKEYS: Dict[Tuple[str, str], str] = {
    ('left', 'heel_strike'): 'Q',
    ('left', 'toe_off'): 'W',
    ('right', 'heel_strike'): 'O',
    ('right', 'toe_off'): 'P',
}

_IDLE_BANNER = 'Add events at the scrubber (Q/W = Left HS/TO, O/P = Right HS/TO). Double-click an event to drag it.'


class GaitEventMarkerItem(pg.InfiniteLine):
    """Vertical marker for a single gait event, confined to its foot track.

    Single-click selects; double-click unlocks horizontal dragging.
    """

    sigSelected = QtCore.pyqtSignal(object)

    def __init__(self, event_type: str, side: str, rel_s: float):
        short, _, color, style = EVENT_TYPES[event_type]
        self.event_type = event_type
        self.side = side
        self.is_selected = False
        self.is_active = False
        self._color = color
        self._style = style
        super().__init__(
            pos=float(rel_s),
            angle=90,
            movable=False,
            pen=self._make_pen(),
            label=short,
            labelOpts={
                'position': 0.88,
                'color': color,
                'fill': pg.mkBrush('#12131ccc'),
                'movable': False,
            },
        )
        row = SIDES[side][0]
        # Y range is fixed to [-0.5, 1.5]; span is a fraction of the visible height from the bottom.
        # Each of the 2 tracks takes half the height: row 0 -> [0, 0.5], row 1 -> [0.5, 1].
        lo = row / 2.0
        self.setSpan(lo + 0.03, lo + 0.47)
        self.setZValue(5)

    @property
    def rel_s(self) -> float:
        return float(self.value())

    def _make_pen(self) -> QtGui.QPen:
        if self.is_active:
            return pg.mkPen(color='#ffffff', width=3, style=QtCore.Qt.PenStyle.DashDotLine)
        if self.is_selected:
            return pg.mkPen(color='#ffffff', width=3, style=self._style)
        return pg.mkPen(color=self._color, width=2, style=self._style)

    def _refresh(self):
        self.setPen(self._make_pen())
        self.setHoverPen(pg.mkPen(color='#ffffff', width=3, style=self._style))

    def set_selected(self, selected: bool):
        self.is_selected = selected
        if not selected:
            self.set_active(False)
        self._refresh()

    def set_active(self, active: bool):
        self.is_active = active
        if active:
            self.is_selected = True
        self.setMovable(active)
        self._refresh()

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            ev.accept()
            if ev.double():
                self.set_active(True)
            else:
                self.set_selected(True)
            self.sigSelected.emit(self)
        else:
            super().mouseClickEvent(ev)


@dataclass
class GaitEvent:
    event_type: str
    side: str
    toa_s: float
    marker: Optional[GaitEventMarkerItem] = None


class GaitEventTimelineDock(QtWidgets.QDockWidget):
    """Bottom timeline dock for annotating gait events with playback controls."""

    def __init__(
        self,
        playback_engine: PlaybackEngine,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__('Gait Event Timeline Playback', parent)
        self.setObjectName('GaitEventTimelineDock')
        self.playback_engine = playback_engine
        self.setAllowedAreas(QtCore.Qt.DockWidgetArea.AllDockWidgetAreas)

        self._events: List[GaitEvent] = []
        self._selected: Optional[GaitEventMarkerItem] = None
        self._is_dragging_scrubber = False

        self._build_ui()

        self.playback_engine.time_changed.connect(self._on_time_changed)
        self.playback_engine.range_changed.connect(self._on_range_changed)
        self.playback_engine.playback_state_changed.connect(self._on_playback_state_changed)
        self.playback_engine.speed_changed.connect(self._on_speed_changed)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(1200, 205)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(350, 180)

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        container = QtWidgets.QWidget()
        container.setStyleSheet("""
            QWidget {
                background-color: #0f1016;
                color: #f1f5f9;
            }
            QPushButton {
                background-color: #1e2230;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #334155;
                border-color: #38bdf8;
            }
            QPushButton:disabled { background-color: #1e2230; color: #475569; border-color: #334155; }
            QComboBox {
                background-color: #1e2230;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 2px 6px;
                font-size: 11px;
            }
        """)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)

        # 1. Timeline canvas with Left / Right foot tracks
        self.time_axis = RelativeTimeAxisItem(orientation='bottom')
        self.plot_widget = pg.PlotWidget(axisItems={'bottom': self.time_axis})
        self.plot_widget.setBackground('#12131c')
        self.plot_widget.setMinimumHeight(125)
        self.plot_widget.showGrid(x=True, y=False, alpha=0.18)
        self.plot_widget.setMouseEnabled(x=True, y=False)
        self.plot_widget.getViewBox().setMouseEnabled(x=True, y=False)
        self.plot_widget.getAxis('left').setTicks([[(row, name) for row, name in SIDES.values()]])
        self.plot_widget.setYRange(-0.5, 1.5, padding=0.0)  # pyrefly: ignore [bad-keyword-argument]
        self.plot_widget.setLimits(yMin=-0.5, yMax=1.5)

        track_divider = pg.InfiniteLine(
            pos=0.5, angle=0, pen=pg.mkPen(color='#334155', width=1, style=QtCore.Qt.PenStyle.DashLine)
        )
        self.plot_widget.addItem(track_divider)

        self.scrubber_line = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=True,
            pen=pg.mkPen(color='#38bdf8', width=2.5),
            hoverPen=pg.mkPen(color='#7dd3fc', width=3.5),
        )
        self.scrubber_line.setZValue(10)
        self.scrubber_line.sigDragged.connect(self._on_scrubber_dragged)
        self.scrubber_line.sigPositionChangeFinished.connect(self._on_scrubber_released)
        self.plot_widget.addItem(self.scrubber_line)

        self.plot_widget.scene().sigMouseClicked.connect(self._on_scene_clicked)
        layout.addWidget(self.plot_widget, stretch=1)

        # 2. Status banner
        self.selection_banner = QtWidgets.QLabel(_IDLE_BANNER)
        self.selection_banner.setStyleSheet('color: #94a3b8; font-size: 10px; padding-left: 4px;')
        layout.addWidget(self.selection_banner)

        # 3. Controls
        controls = QtWidgets.QHBoxLayout()
        controls.setContentsMargins(4, 2, 4, 2)
        controls.setSpacing(6)

        self.btn_play = QtWidgets.QPushButton('▶ Play')
        self._style_play_button(False)
        self.btn_play.clicked.connect(self.playback_engine.toggle_play)
        controls.addWidget(self.btn_play)

        for text, frames in (('⏮ -10f', -10), ('◀ -1f', -1), ('+1f ▶', 1), ('+10f ⏭', 10)):
            btn = QtWidgets.QPushButton(text)
            if frames < 0:
                btn.clicked.connect(lambda _=False, n=-frames: self.playback_engine.step_backward(n))
            else:
                btn.clicked.connect(lambda _=False, n=frames: self.playback_engine.step_forward(n))
            controls.addWidget(btn)

        speed_label = QtWidgets.QLabel('Speed:')
        speed_label.setStyleSheet('color: #94a3b8; font-size: 11px;')
        controls.addWidget(speed_label)
        self.speed_combo = QtWidgets.QComboBox()
        self.speed_combo.addItems(['0.1x', '0.25x', '0.5x', '1x', '1.5x', '2x', '4x'])
        self.speed_combo.setCurrentText('1x')
        self.speed_combo.currentTextChanged.connect(self._on_speed_combo_changed)
        controls.addWidget(self.speed_combo)

        self.time_display = QtWidgets.QLabel('00:00:00.000')
        self.time_display.setStyleSheet("""
            QLabel {
                font-family: Consolas, monospace;
                font-weight: 700;
                font-size: 11px;
                color: #38bdf8;
                background-color: #161822;
                border: 1px solid #282a36;
                border-radius: 4px;
                padding: 3px 8px;
            }
        """)
        controls.addWidget(self.time_display)

        controls.addStretch()

        # Gait event buttons: one per (side, event type)
        for side, (_, side_name) in SIDES.items():
            for event_type, (short, long_name, color, _) in EVENT_TYPES.items():
                key = EVENT_HOTKEYS.get((side, event_type), '')
                btn = QtWidgets.QPushButton(f'{side_name[0]} {short}' + (f' [{key}]' if key else ''))
                btn.setToolTip(f'Add {side_name} {long_name} at scrubber')
                btn.setStyleSheet(f'QPushButton {{ color: {color}; }}')
                btn.clicked.connect(lambda _=False, s=side, e=event_type: self.add_event_at_scrubber(s, e))
                controls.addWidget(btn)

        self.btn_delete = QtWidgets.QPushButton('🗑️ Delete')
        self.btn_delete.setEnabled(False)
        self.btn_delete.clicked.connect(self._on_delete_selected)
        controls.addWidget(self.btn_delete)

        self.btn_save = QtWidgets.QPushButton('💾 Save')
        self.btn_save.clicked.connect(self._on_save_hdf5)
        controls.addWidget(self.btn_save)

        self.btn_load = QtWidgets.QPushButton('📂 Load')
        self.btn_load.clicked.connect(self._on_load_hdf5)
        controls.addWidget(self.btn_load)

        layout.addLayout(controls)
        self.setWidget(container)

    def _style_play_button(self, is_playing: bool):
        bg, hover = ('#f59e0b', '#d97706') if is_playing else ('#0284c7', '#0369a1')
        self.btn_play.setStyleSheet(f"""
            QPushButton {{ background-color: {bg}; color: white; font-weight: 700; padding: 4px 14px; }}
            QPushButton:hover {{ background-color: {hover}; }}
        """)

    # ------------------------------------------------------------ events API

    def _to_rel(self, toa_s: float) -> float:
        return max(0.0, toa_s - self.playback_engine.min_toa_s)

    def add_event_at_scrubber(self, side: str, event_type: str):
        """Add a gait event at the current playback position and select it."""
        ev = self.add_event(event_type, side, self.playback_engine.current_toa_s)
        if ev.marker is not None:
            self._on_marker_selected(ev.marker)

    def add_event(self, event_type: str, side: str, toa_s: float) -> GaitEvent:
        marker = GaitEventMarkerItem(event_type, side, self._to_rel(toa_s))
        marker.setBounds([0.0, max(0.0, self.playback_engine.duration_s)])
        marker.sigSelected.connect(self._on_marker_selected)
        marker.sigDragged.connect(self._on_marker_dragged)
        marker.sigPositionChangeFinished.connect(self._on_marker_moved)
        self.plot_widget.addItem(marker)
        ev = GaitEvent(event_type=event_type, side=side, toa_s=float(toa_s), marker=marker)
        self._events.append(ev)
        return ev

    def clear_events(self):
        for ev in self._events:
            if ev.marker is not None:
                self.plot_widget.removeItem(ev.marker)
        self._events.clear()
        self._deselect()

    def jump_to_adjacent_event(self, direction: int):
        """Move the scrubber to the previous (direction < 0) or next (> 0) gait event."""
        cur = self.playback_engine.current_toa_s
        eps = 1e-6
        times = sorted(ev.toa_s for ev in self._events)
        if direction > 0:
            target = next((t for t in times if t > cur + eps), None)
        else:
            target = next((t for t in reversed(times) if t < cur - eps), None)
        if target is not None:
            self.playback_engine.pause()
            self.playback_engine.set_time(target)

    def _event_for(self, marker: GaitEventMarkerItem) -> Optional[GaitEvent]:
        return next((ev for ev in self._events if ev.marker is marker), None)

    # ------------------------------------------------------------- selection

    def _deselect(self):
        if self._selected is not None:
            self._selected.set_selected(False)
        self._selected = None
        self.btn_delete.setEnabled(False)
        self._update_banner()

    def _on_marker_selected(self, marker: GaitEventMarkerItem):
        if self._selected is not None and self._selected is not marker:
            self._selected.set_selected(False)
        self._selected = marker
        if not marker.is_selected:
            marker.set_selected(True)
        self.btn_delete.setEnabled(True)
        self._update_banner()

    def _on_marker_dragged(self, marker: GaitEventMarkerItem):
        scrub = float(self.scrubber_line.value())
        if abs(marker.rel_s - scrub) <= SCRUBBER_SNAP_THRESHOLD_S:
            marker.setValue(scrub)
        self._on_marker_moved(marker)

    def _on_marker_moved(self, marker: GaitEventMarkerItem):
        ev = self._event_for(marker)
        if ev is not None:
            ev.toa_s = self.playback_engine.min_toa_s + marker.rel_s
        self._update_banner()

    def _on_delete_selected(self):
        if self._selected is None:
            return
        marker = self._selected
        self.plot_widget.removeItem(marker)
        self._events = [ev for ev in self._events if ev.marker is not marker]
        self._selected = None
        self.btn_delete.setEnabled(False)
        self._update_banner('Gait event deleted. ')

    def _update_banner(self, prefix: str = ''):
        counts = ' | '.join(
            f'{side_name}: '
            + ', '.join(
                f'{sum(1 for e in self._events if e.side == side and e.event_type == et)} {short}'
                for et, (short, *_) in EVENT_TYPES.items()
            )
            for side, (_, side_name) in SIDES.items()
        )
        if self._selected is not None:
            m = self._selected
            drag = ' [DRAG ENABLED]' if m.is_active else ''
            self.selection_banner.setText(
                f'{prefix}Selected: {SIDES[m.side][1]} {EVENT_TYPES[m.event_type][1]}{drag} '
                f'@ {format_relative_time(m.rel_s)}  ||  {counts}'
            )
        elif self._events:
            self.selection_banner.setText(f'{prefix}{counts}')
        else:
            self.selection_banner.setText(prefix + _IDLE_BANNER)

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        if event.key() in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace) and self._selected is not None:
            self._on_delete_selected()
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_scene_clicked(self, event):
        """Deselect on empty-space click; double-click empty space jumps the scrubber."""
        pos = event.scenePos()
        vb = self.plot_widget.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return

        # A marker under (or near) the cursor accepts the click before this scene-level signal fires.
        if event.isAccepted() and isinstance(getattr(event, 'currentItem', None), GaitEventMarkerItem):
            return

        self._deselect()
        if event.double() and event.button() == QtCore.Qt.MouseButton.LeftButton:
            rel = max(0.0, min(self.playback_engine.duration_s, float(vb.mapSceneToView(pos).x())))
            self.scrubber_line.setValue(rel)
            self.playback_engine.set_time(self.playback_engine.min_toa_s + rel)
            event.accept()

    # -------------------------------------------------------------- playback

    def _on_scrubber_dragged(self):
        if not self._is_dragging_scrubber:
            self._is_dragging_scrubber = True
            self.playback_engine.start_scrubbing()
        self.playback_engine.scrub_to(self.playback_engine.min_toa_s + self.scrubber_line.value())

    def _on_scrubber_released(self):
        self._is_dragging_scrubber = False
        self.playback_engine.finish_scrubbing(self.playback_engine.min_toa_s + self.scrubber_line.value())

    def _on_time_changed(self, current_toa_s: float):
        rel_s = self._to_rel(current_toa_s)
        if not self._is_dragging_scrubber:
            self.scrubber_line.setValue(rel_s)
        self.time_display.setText(f'{format_relative_time(rel_s)} (ToA: {current_toa_s:.3f}s)')

    def _on_range_changed(self, min_toa_s: float, max_toa_s: float):
        duration_s = max(1.0, max_toa_s - min_toa_s)
        self.plot_widget.setXRange(0.0, duration_s, padding=0.01)  # pyrefly: ignore [bad-keyword-argument]
        self.plot_widget.setLimits(xMin=0.0, xMax=duration_s)
        # Re-anchor existing markers to the new session start
        for ev in self._events:
            if ev.marker is not None:
                ev.marker.setBounds([0.0, max(0.0, max_toa_s - min_toa_s)])
                ev.marker.setValue(max(0.0, ev.toa_s - min_toa_s))

    def _on_playback_state_changed(self, is_playing: bool):
        self.btn_play.setText('⏸ Pause' if is_playing else '▶ Play')
        self._style_play_button(is_playing)

    def _on_speed_changed(self, speed: float):
        self.speed_combo.blockSignals(True)
        self.speed_combo.setCurrentText(f'{speed:g}x')
        self.speed_combo.blockSignals(False)

    def _on_speed_combo_changed(self, text: str):
        try:
            self.playback_engine.set_speed(float(text.replace('x', '').strip()))
        except ValueError:
            pass

    # ----------------------------------------------------------------- I/O

    def _on_save_hdf5(self):
        """Save gait events as an HDF5 compound dataset 'gait_events', sorted by time."""
        if not self._events:
            QtWidgets.QMessageBox.warning(self, 'No Gait Events', 'There are no gait events to save.')
            return

        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Save Gait Events HDF5', 'gait_events.hdf5', 'HDF5 Files (*.hdf5)'
        )
        if not file_path:
            return

        try:
            events = sorted(self._events, key=lambda e: e.toa_s)
            dtype = np.dtype(
                [
                    ('event', 'S16'),
                    ('side', 'S8'),
                    ('toa_s', np.float64),
                    ('rel_s', np.float64),
                ]
            )
            arr = np.zeros(len(events), dtype=dtype)
            t0 = self.playback_engine.min_toa_s
            for i, ev in enumerate(events):
                arr[i]['event'] = ev.event_type.encode('utf-8')
                arr[i]['side'] = ev.side.encode('utf-8')
                arr[i]['toa_s'] = ev.toa_s
                arr[i]['rel_s'] = ev.toa_s - t0

            with h5py.File(file_path, 'w') as hdf5:
                ds = hdf5.create_dataset('gait_events', data=arr)
                ds.attrs['total_events'] = len(events)
                ds.attrs['session_start_toa_s'] = t0
                ds.attrs['saved_timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S')

            QtWidgets.QMessageBox.information(self, 'Saved', f'Saved {len(events)} gait events to {file_path}.')
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Save Error', f'Failed to save gait events: {e}')

    def _on_load_hdf5(self):
        """Load gait events from an HDF5 file written by _on_save_hdf5 (replaces current events)."""
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load Gait Events HDF5', '', 'HDF5 Files (*.hdf5)')
        if not file_path:
            return

        try:
            with h5py.File(file_path, 'r') as hdf5:
                if 'gait_events' not in hdf5:
                    QtWidgets.QMessageBox.warning(self, 'Invalid File', "No 'gait_events' dataset found.")
                    return
                data = hdf5['gait_events'][:]

            self.clear_events()
            skipped = 0
            for row in data:
                event_type = row['event'].decode('utf-8') if isinstance(row['event'], bytes) else str(row['event'])
                side = row['side'].decode('utf-8') if isinstance(row['side'], bytes) else str(row['side'])
                if event_type not in EVENT_TYPES or side not in SIDES:
                    skipped += 1
                    continue
                self.add_event(event_type, side, float(row['toa_s']))
            self._update_banner()

            msg = f'Loaded {len(data) - skipped} gait events.'
            if skipped:
                msg += f' Skipped {skipped} with unknown event type or side.'
            QtWidgets.QMessageBox.information(self, 'Loaded', msg)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Load Error', f'Failed to load gait events: {e}')
