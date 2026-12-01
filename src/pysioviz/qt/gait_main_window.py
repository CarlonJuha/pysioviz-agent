"""
PysioViz-Gait Main Window: the PysioViz workspace with activity segmentation replaced
by gait event annotation (terminal contact / initial contact per foot).
"""

from pathlib import Path
import time
from typing import Optional, Tuple

from PyQt6 import QtCore, QtGui, QtWidgets

from pysioviz.gait_methods.xsens_data import find_mvn_file
from pysioviz.qt.main_window import PysiovizMainWindow
from pysioviz.qt.widgets.gait_methods_dock import GaitMethodsDock
from pysioviz.qt.widgets.gait_imu_dock import GaitImuDock
from pysioviz.qt.widgets.gait_event_timeline_dock import (
    EVENT_HOTKEYS,
    EVENT_TYPES,
    SIDES,
    GaitEventTimelineDock,
)


class GaitMainWindow(PysiovizMainWindow):
    """PysioViz window dedicated to gait event annotation."""

    timeline_dock: GaitEventTimelineDock

    # Seconds of data kept before the first and after the last activity when cropping
    CROP_MARGIN_S: float = 10.0
    _SETTING_CROP = 'timeline/crop_to_activities'

    # Annotation files loaded automatically from the session folder (first match for activities)
    ACTIVITY_FILES = ('annotations_tasks.hdf5', 'annotations.hdf5', 'annotations.csv')
    GAIT_EVENTS_FILE = 'gait_events.hdf5'

    # Autosave of gait events to the session's gait events file
    _SETTING_AUTOSAVE = 'autosave/enabled'
    _SETTING_AUTOSAVE_MIN = 'autosave/interval_min'
    AUTOSAVE_DEFAULT_MIN: int = 5
    AUTOSAVE_INTERVALS_MIN: Tuple[int, ...] = (1, 2, 5, 10, 15, 30)

    # Full playback range of the loaded session, before any cropping
    _session_range: Optional[Tuple[float, float]] = None

    def __init__(self, *args, **kwargs):
        # Created before super().__init__, which builds the menus and may already load a session
        self._settings = QtCore.QSettings('KU Leuven eMedia Lab', 'PysioViz-Gait')
        super().__init__(*args, **kwargs)
        self.imu_dock.set_event_source(self.timeline_dock)
        self.timeline_dock.activities_changed.connect(self._apply_timeline_crop)
        self.setWindowTitle('PysioViz-Gait - Gait Event Annotation')

    def _create_right_top_dock(self) -> QtWidgets.QDockWidget:
        # IMU traces replace the first-person feed in the gait tool
        self.imu_dock = GaitImuDock(self.playback_engine, self)
        return self.imu_dock

    def _create_timeline_dock(self) -> QtWidgets.QDockWidget:
        return GaitEventTimelineDock(self.playback_engine, self)

    def _create_docks(self):
        super()._create_docks()
        area, orient = QtCore.Qt.DockWidgetArea, QtCore.Qt.Orientation
        # Gait layout: top row Notes | video grid | 3D pose side by side; the IMU traces span the
        # full width directly above the gait event timeline, so traces and events line up in time
        self.addDockWidget(area.BottomDockWidgetArea, self.imu_dock)
        self.splitDockWidget(self.imu_dock, self.timeline_dock, orient.Vertical)
        self.splitDockWidget(self.video_grid_dock, self.pose_3d_dock, orient.Horizontal)
        # Automatic detection pane, tabbed with the notes in the left column
        self.methods_dock = GaitMethodsDock(self.playback_engine, self.timeline_dock, self)
        self.addDockWidget(area.TopDockWidgetArea, self.methods_dock)
        self.tabifyDockWidget(self.notes_dock, self.methods_dock)
        self.methods_dock.raise_()

    def apply_proportional_layout(self):
        """Top row (Notes 19% | video grid 51% | 3D pose 30%) over the full-width IMU traces and the
        gait event timeline."""
        total_w, total_h = self.width(), self.height()
        if total_w <= 100 or total_h <= 100:
            return
        h_timeline = max(180, int(total_h * 0.22))
        h_imu = max(160, int(total_h * 0.24))
        h_top = max(200, total_h - h_timeline - h_imu)
        self.resizeDocks([self.video_grid_dock, self.imu_dock, self.timeline_dock],
                         [h_top, h_imu, h_timeline], QtCore.Qt.Orientation.Vertical)
        w_notes = int(total_w * 0.19)
        w_grid = int(total_w * 0.51)
        self.resizeDocks([self.notes_dock, self.video_grid_dock, self.pose_3d_dock],
                         [w_notes, w_grid, total_w - w_notes - w_grid], QtCore.Qt.Orientation.Horizontal)

    def load_session(self, session_path: str):
        super().load_session(session_path)
        engine = self.playback_engine
        self._session_range = (engine.min_toa_s, engine.max_toa_s)
        self.timeline_dock.session_start_toa_s = engine.min_toa_s
        mvn_h5 = find_mvn_file(session_path)
        if mvn_h5 is not None:
            self.imu_dock.set_source(mvn_h5)
        self.methods_dock.set_source(mvn_h5)

        # Annotation files next to the recording are loaded automatically
        session_dir = Path(session_path)
        loaded = []
        for name in self.ACTIVITY_FILES:
            activities_h5 = session_dir / name
            if activities_h5.exists():
                try:
                    n = self.timeline_dock.load_activities(str(activities_h5))
                    loaded.append(f'{n} activities ({name})')
                    break
                except Exception as e:
                    print(f'Could not load activity annotations {activities_h5}: {e}', flush=True)

        # New sessions save gait events next to the recording by default
        events_h5 = session_dir / self.GAIT_EVENTS_FILE
        self.timeline_dock.events_file_path = str(events_h5)
        # Drop events and method layers of a previously opened session
        self.timeline_dock.clear_events()
        self.timeline_dock.clear_layers()
        if events_h5.exists():
            try:
                n, _ = self.timeline_dock.load_events(str(events_h5))
                n_layers = len(self.timeline_dock.layers)
                loaded.append(f'{n} gait events' + (f' + {n_layers} method layers' if n_layers else '')
                              + f' ({events_h5.name})')
            except Exception as e:
                print(f'Could not load gait events {events_h5}: {e}', flush=True)
        if loaded:
            self.statusBar().showMessage('Loaded ' + ', '.join(loaded), 8000)
        # Loading is not an edit; only changes made from here on are autosaved
        self.timeline_dock.unsaved_changes = False
        self._apply_timeline_crop()

    def _apply_timeline_crop(self):
        """Limit the playback range to the activity annotations (± CROP_MARGIN_S) when enabled,
        otherwise restore the full session range. All views only load data inside this range."""
        if self._session_range is None:
            return
        full_min, full_max = self._session_range
        span = self.timeline_dock.activities_span()
        engine = self.playback_engine

        if self.crop_action.isChecked() and span is not None:
            lo = max(full_min, span[0] - self.CROP_MARGIN_S)
            hi = min(full_max, span[1] + self.CROP_MARGIN_S)
            if hi <= lo:
                return
            engine.set_range(lo, hi, min(max(engine.current_toa_s, lo), hi))
            self.timeline_dock.zoom_full()
            self.status_range_label.setText(
                f'Cropped to activities ±{self.CROP_MARGIN_S:g}s: {hi - lo:.1f}s of {full_max - full_min:.1f}s'
            )
        elif (engine.min_toa_s, engine.max_toa_s) != (full_min, full_max):
            engine.set_range(full_min, full_max, engine.current_toa_s)
            self.timeline_dock.zoom_full()
            self.status_range_label.setText(f'Full session: {full_max - full_min:.1f}s')

    def _on_crop_toggled(self, checked: bool):
        self._settings.setValue(self._SETTING_CROP, checked)
        if checked and self.timeline_dock.activities_span() is None:
            self.statusBar().showMessage('Load activity annotations to crop the timeline to them', 5000)
        self._apply_timeline_crop()

    def _autosave_interval_min(self) -> int:
        checked = self._autosave_interval_group.checkedAction()
        return int(checked.data()) if checked is not None else self.AUTOSAVE_DEFAULT_MIN

    def _on_autosave_settings_changed(self, *_):
        minutes = self._autosave_interval_min()
        self._settings.setValue(self._SETTING_AUTOSAVE, self.autosave_action.isChecked())
        self._settings.setValue(self._SETTING_AUTOSAVE_MIN, minutes)
        if self.autosave_action.isChecked():
            self._autosave_timer.start(minutes * 60 * 1000)
        else:
            self._autosave_timer.stop()

    def autosave(self) -> bool:
        """Save gait events to the session gait events file if they changed. Returns True if saved."""
        dock = self.timeline_dock
        path = dock.events_file_path
        if not self.autosave_action.isChecked() or not dock.unsaved_changes or not path:
            return False
        try:
            n = dock.save_events(path)
        except Exception as e:
            self.statusBar().showMessage(f'Autosave failed: {e}', 10000)
            print(f'Autosave of gait events to {path} failed: {e}', flush=True)
            return False
        stamp = time.strftime('%H:%M:%S')
        self.statusBar().showMessage(f'Autosaved {n} gait events to {Path(path).name} at {stamp}', 8000)
        return True

    def closeEvent(self, event: QtGui.QCloseEvent):
        # Save edits made since the last autosave before shutting down
        self.autosave()
        super().closeEvent(event)

    def _create_menus_and_toolbars(self):
        super()._create_menus_and_toolbars()

        settings_menu = self.menuBar().addMenu('&Settings')
        self.crop_action = QtGui.QAction(f'Crop Timeline to Activity Annotations (±{self.CROP_MARGIN_S:g} s)', self)
        self.crop_action.setCheckable(True)
        self.crop_action.setToolTip('Only play and load data from the first to the last activity annotation')
        self.crop_action.setChecked(self._settings.value(self._SETTING_CROP, False, type=bool))
        self.crop_action.toggled.connect(self._on_crop_toggled)
        settings_menu.addAction(self.crop_action)
        settings_menu.addSeparator()

        # Autosave: periodically write changed gait events to the session's gait events file
        self._autosave_timer = QtCore.QTimer(self)
        self._autosave_timer.timeout.connect(self.autosave)
        self.autosave_action = QtGui.QAction('Autosave Gait Events (also on close)', self)
        self.autosave_action.setCheckable(True)
        self.autosave_action.setToolTip('Periodically save changed gait events to the session gait_events.hdf5')
        self.autosave_action.setChecked(self._settings.value(self._SETTING_AUTOSAVE, True, type=bool))
        self.autosave_action.toggled.connect(self._on_autosave_settings_changed)
        settings_menu.addAction(self.autosave_action)

        interval_menu = settings_menu.addMenu('Autosave Interval')
        self._autosave_interval_group = QtGui.QActionGroup(self)
        self._autosave_interval_group.setExclusive(True)
        current_min = self._settings.value(self._SETTING_AUTOSAVE_MIN, self.AUTOSAVE_DEFAULT_MIN, type=int)
        if current_min not in self.AUTOSAVE_INTERVALS_MIN:
            current_min = self.AUTOSAVE_DEFAULT_MIN
        for minutes in self.AUTOSAVE_INTERVALS_MIN:
            action = QtGui.QAction(f'{minutes} min', self)
            action.setCheckable(True)
            action.setData(minutes)
            action.setChecked(minutes == current_min)
            self._autosave_interval_group.addAction(action)
            interval_menu.addAction(action)
        self._autosave_interval_group.triggered.connect(self._on_autosave_settings_changed)
        self._on_autosave_settings_changed()

        gait_menu = self.menuBar().addMenu('&Gait')

        for side, (_, side_name) in SIDES.items():
            for event_type, (_, long_name, _, _) in EVENT_TYPES.items():
                action = QtGui.QAction(f'Add {side_name} {long_name}', self)
                key = EVENT_HOTKEYS.get((side, event_type))
                if key:
                    action.setShortcut(key)
                action.triggered.connect(
                    lambda _=False, s=side, e=event_type: self.timeline_dock.add_event_at_scrubber(s, e)
                )
                gait_menu.addAction(action)

        gait_menu.addSeparator()

        prev_action = QtGui.QAction('Jump to Previous Event', self)
        prev_action.setShortcut('[')
        prev_action.triggered.connect(lambda: self.timeline_dock.jump_to_adjacent_event(-1))
        gait_menu.addAction(prev_action)

        next_action = QtGui.QAction('Jump to Next Event', self)
        next_action.setShortcut(']')
        next_action.triggered.connect(lambda: self.timeline_dock.jump_to_adjacent_event(1))
        gait_menu.addAction(next_action)

        delete_action = QtGui.QAction('Delete Selected Event', self)
        delete_action.triggered.connect(self.timeline_dock._on_delete_selected)
        gait_menu.addAction(delete_action)

        gait_menu.addSeparator()

        load_act_action = QtGui.QAction('Load Activity Annotations...', self)
        load_act_action.setShortcut('Ctrl+Shift+L')
        load_act_action.triggered.connect(self.timeline_dock._on_load_activities_dialog)
        gait_menu.addAction(load_act_action)

        prev_act_action = QtGui.QAction('Previous Activity', self)
        prev_act_action.setShortcut('Ctrl+Left')
        prev_act_action.triggered.connect(lambda: self.timeline_dock.jump_to_adjacent_activity(-1))
        gait_menu.addAction(prev_act_action)

        next_act_action = QtGui.QAction('Next Activity', self)
        next_act_action.setShortcut('Ctrl+Right')
        next_act_action.triggered.connect(lambda: self.timeline_dock.jump_to_adjacent_activity(1))
        gait_menu.addAction(next_act_action)

        gait_menu.addSeparator()
        review_menu = gait_menu.addMenu('Review Suggestions')
        for text, key, slot in (
            ('Next Suggestion', '.', lambda: self.timeline_dock.review_step(1)),
            ('Previous Suggestion', ',', lambda: self.timeline_dock.review_step(-1)),
            ('Accept Suggestion', 'A', self.timeline_dock.accept_current_suggestion),
            ('Reject Suggestion', 'X', self.timeline_dock.reject_current_suggestion),
        ):
            action = QtGui.QAction(text, self)
            action.setShortcut(key)
            action.triggered.connect(slot)
            review_menu.addAction(action)

        gait_menu.addSeparator()
        pane_action = self.methods_dock.toggleViewAction()
        pane_action.setText('Auto Annotation Pane')
        gait_menu.addAction(pane_action)
        compare_action = QtGui.QAction('Compare Method Layers with Manual...', self)
        compare_action.triggered.connect(self.methods_dock.open_compare_dialog)
        gait_menu.addAction(compare_action)

        full_action = QtGui.QAction('Zoom to Full Timeline', self)
        full_action.triggered.connect(self.timeline_dock.zoom_full)
        gait_menu.addAction(full_action)

    def _show_about(self):
        QtWidgets.QMessageBox.information(
            self,
            'About PysioViz-Gait',
            'PysioViz-Gait: gait event annotation tool\n\n'
            'Annotate terminal contact (TC) and initial contact (IC) events for the left and right foot\n'
            'on synchronized multimodal recordings.\n\n'
            'Hotkeys: W / E = Left TC / IC, S / D = Right TC / IC,\n'
            '[ / ] = previous / next event, Delete = remove selected event,\n'
            'Ctrl+Left / Ctrl+Right = previous / next activity, Ctrl+Shift+L = load activities.',
        )
