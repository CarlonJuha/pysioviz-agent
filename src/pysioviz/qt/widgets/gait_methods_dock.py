"""
Auto Annotation dock for PysioViz-Gait: run automatic gait event detection methods on the Xsens
recording, keep each run as a read-only method layer, accept detections into the manual
annotations, and compare method layers against the manual annotations.
"""

import json
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from pysioviz.gait_methods import METHODS, GaitMethod, MethodResult, ParamSpec, XsensGaitData
from pysioviz.gait_methods.base import (INITIAL_CONTACT, TERMINAL_CONTACT, TimeRange, activity_bouts, merge_ranges,
                                       module_available)
from pysioviz.gait_methods.cnn import find_models, model_summary
from pysioviz.gait_methods.compare import STATS_HEADER, compare_events, stats_row, write_stats_csv
from pysioviz.gait_methods.gaitmap_methods import gaitmap_versions
from pysioviz.gait_methods.layers import (
    SOURCE_ACCEPTED,
    SOURCE_CORRECTED,
    SOURCE_MANUAL,
    MethodLayer,
    source_kind,
)
from pysioviz.gait_methods.review_stats import (
    MATCH_TOLERANCE_S,
    SUMMARY_COLUMNS,
    suggestion_outcomes,
    summarize,
    write_review_csvs,
)
from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.widgets.gait_event_timeline_dock import GaitEventTimelineDock
from pysioviz.utils.time_utils import format_relative_time

_STYLE = """
    QWidget { background-color: #0f1016; color: #f1f5f9; font-size: 11px; }
    QGroupBox { border: 1px solid #282a36; border-radius: 6px; margin-top: 10px; padding: 6px; }
    QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #38bdf8; font-weight: 700; }
    QPushButton, QToolButton {
        background-color: #1e2230; color: #f1f5f9; border: 1px solid #334155; border-radius: 4px;
        padding: 3px 8px; font-weight: 600;
    }
    QPushButton:hover, QToolButton:hover { background-color: #334155; border-color: #38bdf8; }
    QPushButton:disabled, QToolButton:disabled { color: #475569; }
    QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox {
        background-color: #1e2230; color: #f1f5f9; border: 1px solid #334155; border-radius: 4px; padding: 2px 4px;
    }
    QTreeWidget, QTableWidget { background-color: #12131c; alternate-background-color: #161822; border: 1px solid #282a36; }
    QHeaderView::section { background-color: #1e2230; color: #94a3b8; border: none; padding: 3px; }
"""

# Scope keys -> labels for which part of the recording a method analyses
SCOPES = (
    ('session', 'Whole recording'),
    ('timeline', 'Timeline range (cropped)'),
    ('activities', 'All activities'),
    ('bouts', 'Activity bouts, each separately (per tier)'),
    ('filtered', 'Activities matching the timeline filter'),
    ('current', 'Current activity'),
    ('view', 'Visible timeline range'),
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


class MethodRunner(QtCore.QThread):
    """Runs one detection method in the background (opens the HDF5 file in this thread)."""

    succeeded = QtCore.pyqtSignal(object, float)  # MethodResult, seconds
    failed = QtCore.pyqtSignal(str)

    def __init__(self, method: GaitMethod, mvn_path: str, params: Dict[str, Any], sides: Sequence[str],
                 ranges: Optional[List[TimeRange]], parent: Optional[QtCore.QObject] = None,
                 tiers: Optional[Tuple[list, list]] = None):
        super().__init__(parent)
        self.method, self.mvn_path, self.params, self.sides, self.ranges = method, mvn_path, params, sides, ranges
        self.tiers = tiers  # (labelled bouts, manual events) for methods with run_tiers

    def run(self):
        t0 = time.perf_counter()
        try:
            with XsensGaitData(self.mvn_path) as data:
                if self.tiers is not None:
                    result = self.method.run_tiers(data, self.params, self.sides, *self.tiers)
                else:
                    result = self.method.run(data, self.params, sides=self.sides, ranges=self.ranges)
            self.succeeded.emit(result, time.perf_counter() - t0)
        except Exception as e:
            print(traceback.format_exc(), flush=True)
            self.failed.emit(f'{type(e).__name__}: {e}')


def _compact_form(form: QtWidgets.QFormLayout, label_above: bool = False):
    """Fields fill the width; they move below their label when the dock is narrow (always if label_above)."""
    form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows if label_above
                          else QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)


class FileField(QtWidgets.QWidget):
    """Line edit with a browse button, for file parameters."""

    def __init__(self, value: str, file_filter: str = 'Model files (*.npz)', parent=None):
        super().__init__(parent)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.edit = QtWidgets.QLineEdit(value)
        self.edit.setPlaceholderText('automatic')
        row.addWidget(self.edit, stretch=1)
        btn = QtWidgets.QPushButton('…')
        btn.setFixedWidth(28)
        btn.clicked.connect(lambda: self._browse(file_filter))
        row.addWidget(btn)

    def _browse(self, file_filter: str):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Select File', self.edit.text(), file_filter)
        if path:
            self.edit.setText(path)

    def value(self) -> str:
        return self.edit.text().strip()


class ParamForm(QtWidgets.QWidget):
    """Form fields generated from a method's ParamSpecs."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self._layout = QtWidgets.QFormLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setVerticalSpacing(2)
        _compact_form(self._layout, label_above=True)
        self._fields: Dict[str, Tuple[ParamSpec, QtWidgets.QWidget]] = {}

    def set_specs(self, specs: List[ParamSpec], values: Optional[Dict[str, Any]] = None):
        while self._layout.rowCount():
            self._layout.removeRow(0)
        self._fields.clear()
        values = values or {}
        for spec in specs:
            value = values.get(spec.key, spec.default)
            if spec.kind == 'file':
                w = FileField(str(value or ''))
            elif spec.kind == 'choice':
                w = QtWidgets.QComboBox()
                for v, label in spec.choices:
                    w.addItem(label, v)
                idx = w.findData(value)
                w.setCurrentIndex(max(0, idx))
            elif spec.kind == 'bool':
                w = QtWidgets.QCheckBox()
                w.setChecked(bool(value))
            elif spec.kind == 'int':
                w = QtWidgets.QSpinBox()
                w.setRange(int(spec.minimum if spec.minimum is not None else -10**9),
                           int(spec.maximum if spec.maximum is not None else 10**9))
                w.setSingleStep(int(spec.step or 1))
                w.setValue(int(value))
            else:
                w = QtWidgets.QDoubleSpinBox()
                w.setDecimals(spec.decimals)
                w.setRange(spec.minimum if spec.minimum is not None else -1e12,
                           spec.maximum if spec.maximum is not None else 1e12)
                w.setSingleStep(spec.step or 0.1)
                w.setValue(float(value))
                if spec.unit:
                    w.setSuffix(f' {spec.unit}')
            if spec.help:
                w.setToolTip(spec.help)
            # Wide numeric ranges would otherwise force a wide dock
            w.setMinimumWidth(80)
            label = QtWidgets.QLabel(spec.label)
            label.setToolTip(spec.help)
            label.setStyleSheet('color: #94a3b8;')
            self._layout.addRow(label, w)
            self._fields[spec.key] = (spec, w)

    def values(self) -> Dict[str, Any]:
        out = {}
        for key, (spec, w) in self._fields.items():
            if isinstance(w, QtWidgets.QComboBox):
                out[key] = w.currentData()
            elif isinstance(w, QtWidgets.QCheckBox):
                out[key] = w.isChecked()
            else:
                out[key] = _jsonable(w.value())
        return out


class GaitMethodsDock(QtWidgets.QDockWidget):
    """Run detection methods, manage method layers, accept detections, compare with manual events."""

    def __init__(self, playback_engine: PlaybackEngine, timeline: GaitEventTimelineDock,
                 parent: Optional[QtWidgets.QWidget] = None):
        super().__init__('Auto Annotation', parent)
        self.setObjectName('GaitMethodsDock')
        self.playback_engine = playback_engine
        self.timeline = timeline
        self.mvn_path: Optional[str] = None
        self._runner: Optional[MethodRunner] = None
        self._param_cache: Dict[str, Dict[str, Any]] = {}  # last used parameters per method
        self._run_context: Dict[str, Any] = {}
        self._train_proc: Optional[QtCore.QProcess] = None
        self._train_buffer = ''
        self._build_ui()
        # Deferred: layer edits are made from inside the tree's own itemChanged handler
        self.timeline.layers_changed.connect(lambda: QtCore.QTimer.singleShot(0, self._refresh_layers))
        self.timeline.activities_changed.connect(self._refresh_scope_options)
        self._on_method_changed()
        self._refresh_layers()

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QtWidgets.QWidget()
        body.setStyleSheet(_STYLE)
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(6, 4, 6, 6)

        # --- detection
        detect = QtWidgets.QGroupBox('Detect gait events')
        dl = QtWidgets.QVBoxLayout(detect)

        self.source_label = QtWidgets.QLabel('No Xsens recording (mvn-analyze.hdf5) loaded')
        self.source_label.setWordWrap(True)
        self.source_label.setStyleSheet('color: #94a3b8;')
        dl.addWidget(self.source_label)

        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.setMinimumWidth(80)
        model = QtGui.QStandardItemModel(self.method_combo)
        for method in METHODS:
            reason = method.availability()
            item = QtGui.QStandardItem(method.label if reason is None else f'{method.label} — unavailable')
            item.setData(method.key, QtCore.Qt.ItemDataRole.UserRole)
            item.setToolTip(method.description if reason is None else f'{method.description}\n\nUnavailable: {reason}')
            if reason is not None:
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEnabled)
            model.appendRow(item)
        self.method_combo.setModel(model)
        first_available = next((i for i, m in enumerate(METHODS) if m.availability() is None), 0)
        self.method_combo.setCurrentIndex(first_available)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        dl.addWidget(self.method_combo)

        self.description_label = QtWidgets.QLabel()
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet('color: #94a3b8; font-size: 10px;')
        dl.addWidget(self.description_label)

        self.param_form = ParamForm()
        dl.addWidget(self.param_form)

        # Gait CNN only: which model will be used, and training a new one from this session's annotations
        self.cnn_panel = QtWidgets.QWidget()
        cp = QtWidgets.QVBoxLayout(self.cnn_panel)
        cp.setContentsMargins(0, 4, 0, 4)
        self.model_info = QtWidgets.QLabel()
        self.model_info.setWordWrap(True)
        self.model_info.setStyleSheet('color: #a3e635; font-size: 10px;')
        cp.addWidget(self.model_info)
        train_row = QtWidgets.QHBoxLayout()
        self.btn_train = QtWidgets.QPushButton('🧠 Train new model')
        self.btn_train.setToolTip('Train a model on all manual and corrected events of this session '
                                  '(saves the annotations first). The newest model is used automatically.')
        self.btn_train.clicked.connect(self._on_train)
        train_row.addWidget(self.btn_train, stretch=1)
        self.btn_cancel_train = QtWidgets.QPushButton('Cancel')
        self.btn_cancel_train.setVisible(False)
        self.btn_cancel_train.clicked.connect(self._on_cancel_train)
        train_row.addWidget(self.btn_cancel_train)
        cp.addLayout(train_row)
        self.train_log = QtWidgets.QPlainTextEdit()
        self.train_log.setReadOnly(True)
        self.train_log.setMaximumHeight(130)
        self.train_log.setStyleSheet('font-family: Consolas, monospace; font-size: 10px;')
        self.train_log.setVisible(False)
        cp.addWidget(self.train_log)
        dl.addWidget(self.cnn_panel)

        btn_defaults = QtWidgets.QPushButton('Reset parameters')
        btn_defaults.clicked.connect(lambda: self._on_method_changed(reset=True))
        dl.addWidget(btn_defaults, alignment=QtCore.Qt.AlignmentFlag.AlignRight)

        options = QtWidgets.QFormLayout()
        _compact_form(options)
        sides = QtWidgets.QHBoxLayout()
        self.chk_left = QtWidgets.QCheckBox('Left')
        self.chk_right = QtWidgets.QCheckBox('Right')
        self.chk_left.setChecked(True)
        self.chk_right.setChecked(True)
        sides.addWidget(self.chk_left)
        sides.addWidget(self.chk_right)
        sides.addStretch()
        options.addRow('Feet', sides)
        self.scope_combo = QtWidgets.QComboBox()
        self.scope_combo.setMinimumWidth(80)
        options.addRow('Analyse', self.scope_combo)
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setPlaceholderText('Layer name (automatic if empty)')
        options.addRow('Layer', self.name_edit)
        dl.addLayout(options)
        self._refresh_scope_options()

        self.btn_run = QtWidgets.QPushButton('▶ Run detection')
        self.btn_run.setStyleSheet('QPushButton { background-color: #0284c7; color: white; padding: 5px; }'
                                   'QPushButton:disabled { background-color: #1e2230; color: #475569; }')
        self.btn_run.clicked.connect(self._on_run)
        dl.addWidget(self.btn_run)
        self.status_label = QtWidgets.QLabel('')
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet('color: #94a3b8;')
        dl.addWidget(self.status_label)
        layout.addWidget(detect)

        # --- layers
        layers = QtWidgets.QGroupBox('Method layers')
        ll = QtWidgets.QVBoxLayout(layers)
        hint = QtWidgets.QLabel('Detections are read-only lanes in the foot tracks. Accept them into the manual '
                                'annotations here or by right-clicking a lane; accepted events are marked ·A '
                                '(·C once edited).')
        hint.setWordWrap(True)
        hint.setStyleSheet('color: #94a3b8; font-size: 10px;')
        ll.addWidget(hint)

        self.layer_tree = QtWidgets.QTreeWidget()
        self.layer_tree.setColumnCount(4)
        self.layer_tree.setHeaderLabels(['Layer', 'Left TC/IC', 'Right TC/IC', 'Scope'])
        self.layer_tree.setRootIsDecorated(False)
        self.layer_tree.setAlternatingRowColors(True)
        self.layer_tree.setMinimumHeight(110)
        self.layer_tree.itemChanged.connect(self._on_layer_item_changed)
        self.layer_tree.itemSelectionChanged.connect(self._update_layer_buttons)
        self.layer_tree.itemDoubleClicked.connect(self._on_layer_double_clicked)
        ll.addWidget(self.layer_tree)

        self.btn_accept = QtWidgets.QToolButton()
        self.btn_accept.setText('Accept into manual ▾')
        self.btn_accept.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        accept_menu = QtWidgets.QMenu(self.btn_accept)
        accept_menu.addAction('Events in current activity').triggered.connect(lambda: self._accept('current'))
        accept_menu.addAction('Events in visible range').triggered.connect(lambda: self._accept('view'))
        accept_menu.addAction('Events in activities matching the filter').triggered.connect(
            lambda: self._accept('filtered'))
        accept_menu.addAction('All events of the layer').triggered.connect(lambda: self._accept('all'))
        self.btn_accept.setMenu(accept_menu)
        self.btn_accept.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        ll.addWidget(self.btn_accept)
        row = QtWidgets.QHBoxLayout()
        self.btn_compare = QtWidgets.QPushButton('Compare…')
        self.btn_compare.setToolTip('Accuracy of the method layers against the manual annotations')
        self.btn_compare.clicked.connect(self.open_compare_dialog)
        row.addWidget(self.btn_compare)
        self.btn_review_stats = QtWidgets.QPushButton('Review stats…')
        self.btn_review_stats.setToolTip('How many suggestions were accepted, corrected or rejected (correction rate) '
                                         'and how far corrections moved them')
        self.btn_review_stats.clicked.connect(self.open_review_stats_dialog)
        row.addWidget(self.btn_review_stats)
        self.btn_delete_layer = QtWidgets.QPushButton('Delete')
        self.btn_delete_layer.clicked.connect(self._on_delete_layer)
        row.addWidget(self.btn_delete_layer)
        ll.addLayout(row)

        self.layer_info = QtWidgets.QLabel('')
        self.layer_info.setWordWrap(True)
        self.layer_info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.layer_info.setStyleSheet('color: #94a3b8; font-size: 10px;')
        ll.addWidget(self.layer_info)
        layout.addWidget(layers)
        layout.addStretch()

        scroll.setWidget(body)
        self.setWidget(scroll)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(340, 600)

    # ----------------------------------------------------------- source

    # ----------------------------------------------------------- CNN training

    def _session_dir(self) -> Optional[str]:
        return str(Path(self.mvn_path).parent) if self.mvn_path else None

    def _update_cnn_panel(self):
        is_cnn = self._current_method().key == 'gait_cnn'
        self.cnn_panel.setVisible(is_cnn)
        if not is_cnn:
            return
        chosen = self.param_form.values().get('model_path') or next(iter(find_models(self._session_dir())), '')
        if chosen and Path(chosen).exists():
            try:
                self.model_info.setText(f'Model: {model_summary(chosen)}')
            except Exception as e:
                self.model_info.setText(f'Model {Path(chosen).name} is unreadable: {e}')
        else:
            self.model_info.setText('No trained model for this session yet: train one below.')
        has_torch = module_available('torch')
        training = self._train_proc is not None
        self.btn_train.setEnabled(has_torch and self._session_dir() is not None and not training)
        self.btn_train.setToolTip(
            'Train a model on all manual and corrected events of this session (saves the annotations first). '
            'The newest model is used automatically.' if has_torch else
            'Training needs PyTorch: run  uv sync --extra cnn-train  and restart the tool.')
        self.btn_cancel_train.setVisible(training)

    def _on_train(self):
        session = self._session_dir()
        if session is None or self._train_proc is not None:
            return
        if not module_available('torch'):
            QtWidgets.QMessageBox.information(self, 'PyTorch Needed',
                                              'Training needs PyTorch:\n\n    uv sync --extra cnn-train\n\n'
                                              'then restart PysioViz-Gait.')
            return
        # Training reads the annotations from disk
        timeline = self.timeline
        events_path = timeline.events_file_path or str(Path(session) / 'gait_events.hdf5')
        try:
            if timeline.unsaved_changes or not Path(events_path).exists():
                timeline.save_events(events_path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Save Error', f'Could not save the annotations before training: {e}')
            return
        n_events = sum(1 for ev in timeline.events if source_kind(ev.source) in (SOURCE_MANUAL, SOURCE_CORRECTED))

        proc = QtCore.QProcess(self)
        proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_train_output)
        proc.finished.connect(self._on_train_finished)
        self._train_proc = proc
        self._train_buffer = ''
        self.train_log.clear()
        self.train_log.setVisible(True)
        self.train_log.appendPlainText(f'Training on {n_events} manual / corrected events from {events_path}')
        self.status_label.setText('Training a new model… (a few minutes; you can keep annotating)')
        args = ['-u', '-m', 'pysioviz.gait_methods.train_cnn', '--session', session, '--events', events_path,
                '--leave-out', 'none']
        proc.start(sys.executable, args)
        self._update_cnn_panel()

    def _on_train_output(self):
        if self._train_proc is None:
            return
        self._train_buffer += bytes(self._train_proc.readAllStandardOutput()).decode('utf-8', errors='replace')
        *lines, self._train_buffer = self._train_buffer.split('\n')
        for line in lines:
            line = line.rstrip()
            if not line or 'Warning' in line or 'warn(' in line:
                continue
            self.train_log.appendPlainText(line)
            m = re.search(r'seed (\d+) step (\d+)/(\d+)', line)
            if m:
                seed, step, total = (int(x) for x in m.groups())
                done = (seed * total + step) / (5 * total)
                self.status_label.setText(f'Training a new model… {min(done, 1.0) * 100:.0f}%')

    def _on_train_finished(self, exit_code: int, _status=None):
        self._on_train_output()
        cancelled = self._train_proc is not None and self._train_proc.property('cancelled')
        self._train_proc = None
        if cancelled:
            self.status_label.setText('Training cancelled.')
        elif exit_code == 0:
            newest = next(iter(find_models(self._session_dir())), '')
            self.status_label.setText(f'New model trained: {Path(newest).name}. Run detection to use it.'
                                      if newest else 'Training finished.')
        else:
            self.status_label.setText(f'Training failed (exit code {exit_code}); see the log.')
        self._update_cnn_panel()

    def _on_cancel_train(self):
        if self._train_proc is not None:
            self._train_proc.setProperty('cancelled', True)
            self._train_proc.kill()

    def set_source(self, mvn_path: Optional[str]):
        self.mvn_path = mvn_path
        if not mvn_path:
            self.source_label.setText('No Xsens recording (mvn-analyze.hdf5) in this session')
        else:
            try:
                with XsensGaitData(mvn_path) as data:
                    lo, hi = data.time_span()
                    fs = data.sampling_rate_hz
                self.source_label.setText(f'Xsens: {mvn_path.replace(chr(92), "/").split("/")[-1]} · '
                                          f'{fs:.1f} Hz · {hi - lo:.0f} s')
            except Exception as e:
                self.mvn_path = None
                self.source_label.setText(f'Xsens recording unusable: {e}')
        self._update_run_button()
        self._update_cnn_panel()

    # ----------------------------------------------------------- method / params

    def _current_method(self) -> GaitMethod:
        key = self.method_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
        return next(m for m in METHODS if m.key == key)

    def _on_method_changed(self, *_, reset: bool = False):
        method = self._current_method()
        self.description_label.setText(method.description)
        values = None if reset else self._param_cache.get(method.key)
        self.param_form.set_specs(method.params, values)
        field = self.param_form._fields.get('model_path')
        if field is not None and isinstance(field[1], FileField):
            field[1].edit.textChanged.connect(lambda _=None: self._update_cnn_panel())
        self._update_run_button()
        self._update_cnn_panel()

    def _update_run_button(self):
        method = self._current_method()
        reason = method.availability()
        running = self._runner is not None
        self.btn_run.setEnabled(reason is None and self.mvn_path is not None and not running)
        if reason is not None:
            self.status_label.setText(f'{method.label} is unavailable: {reason}')
        elif self.mvn_path is None:
            self.status_label.setText('Open a session with an Xsens recording to run detections.')

    def _refresh_scope_options(self):
        current = self.scope_combo.currentData() or 'session'
        self.scope_combo.blockSignals(True)
        self.scope_combo.clear()
        has_activities = bool(self.timeline.activities)
        for key, label in SCOPES:
            if key in ('activities', 'bouts', 'filtered', 'current') and not has_activities:
                continue
            self.scope_combo.addItem(label, key)
        idx = self.scope_combo.findData(current)
        self.scope_combo.setCurrentIndex(max(0, idx))
        self.scope_combo.blockSignals(False)

    def _scope_ranges(self, scope: str) -> Tuple[Optional[List[TimeRange]], str]:
        """(ranges, description) for a scope key; ranges None = whole recording, [] = nothing to analyse."""
        engine = self.playback_engine
        t0 = engine.min_toa_s
        acts = self.timeline.activities
        if scope == 'session':
            return None, 'whole recording'
        if scope == 'timeline':
            return [(engine.min_toa_s, engine.max_toa_s)], 'timeline range'
        if scope == 'activities':
            return merge_ranges([(a.start_toa_s, a.end_toa_s) for a in acts]), f'all activities ({len(acts)})'
        if scope == 'bouts':
            # Not merged: methods that analyse each range on its own (MP-DTW) treat every bout as a trial
            bouts = activity_bouts([(a.label, a.track, a.start_toa_s, a.end_toa_s) for a in acts])
            return [(s, e) for s, e, _ in bouts], f'activity bouts per tier ({len(bouts)})'
        if scope == 'filtered':
            label = self.timeline.activity_filter_label
            chosen = [a for a in acts if label is None or a.label == label]
            return merge_ranges([(a.start_toa_s, a.end_toa_s) for a in chosen]), \
                f'activities: {label or "all"} ({len(chosen)})'
        if scope == 'current':
            a = self.timeline.current_activity()
            if a is None:
                return [], 'current activity'
            return [(a.start_toa_s, a.end_toa_s)], \
                f'{a.label} @ {format_relative_time(a.start_toa_s - t0)}'
        if scope == 'view':
            lo, hi = self.timeline.visible_range()
            return [(lo, hi)], f'{format_relative_time(lo - t0)} – {format_relative_time(hi - t0)}'
        raise ValueError(scope)

    # ----------------------------------------------------------- run

    def _on_run(self):
        if self._runner is not None or not self.mvn_path:
            return
        method = self._current_method()
        params = method.resolve_params(self.param_form.values())
        self._param_cache[method.key] = params
        sides = [s for s, chk in (('left', self.chk_left), ('right', self.chk_right)) if chk.isChecked()]
        if not sides:
            self.status_label.setText('Select at least one foot.')
            return
        scope = self.scope_combo.currentData()
        ranges, scope_text = self._scope_ranges(scope)
        if ranges is not None and not ranges:
            self.status_label.setText('Nothing to analyse: the playhead is not inside an activity.'
                                      if scope == 'current' else 'Nothing to analyse in this scope.')
            return

        tiers = None
        if params.get('tier_templates') and hasattr(method, 'run_tiers'):
            if scope == 'bouts':
                acts = self.timeline.activities
                bouts = activity_bouts([(a.label, a.track, a.start_toa_s, a.end_toa_s) for a in acts])
                events = [(ev.event_type, ev.side, ev.toa_s) for ev in self.timeline.events]
                tiers = (bouts, events)
            else:
                scope_text += ' (model stride per tier needs the "Activity bouts" scope: not used)'

        n_same = sum(1 for lay in self.timeline.layers if lay.method_key == method.key)
        name = self.name_edit.text().strip() or f'{method.label} #{n_same + 1}'
        self._run_context = dict(method=method, params=params, sides=sides, scope=scope_text, name=name)
        self._runner = MethodRunner(method, self.mvn_path, params, sides, ranges, self, tiers=tiers)
        self._runner.succeeded.connect(self._on_run_succeeded)
        self._runner.failed.connect(self._on_run_failed)
        self._runner.finished.connect(self._on_runner_finished)
        self.status_label.setText(f'Running {method.label} on {scope_text}…')
        self._update_run_button()
        self._runner.start()

    def _on_run_succeeded(self, result: MethodResult, seconds: float):
        ctx = self._run_context
        method: GaitMethod = ctx['method']
        layer = MethodLayer(
            name=ctx['name'],
            method_key=method.key,
            method_label=method.label,
            params={k: _jsonable(v) for k, v in ctx['params'].items()},
            scope=f'{ctx["scope"]} · feet: {"+".join(ctx["sides"])}',
            events=result.events,
            stances=result.stances,
            notes=result.notes,
            versions={'pysioviz.gait_methods': '1', **gaitmap_versions()},
        )
        self.timeline.add_layer(layer)
        self.name_edit.clear()
        notes = f' Notes: {"; ".join(result.notes)}' if result.notes else ''
        self.status_label.setText(f'{layer.name}: {len(result.events)} events'
                                  + (f', {len(result.stances)} stance phases' if result.stances else '')
                                  + f' in {seconds:.1f} s.{notes}')
        self._select_layer(layer.layer_id)

    def _on_run_failed(self, message: str):
        self.status_label.setText(f'Detection failed: {message}')

    def _on_runner_finished(self):
        self._runner = None
        self._update_run_button()

    # ----------------------------------------------------------- layers

    def _refresh_layers(self):
        selected = self._selected_layer_id()
        self.layer_tree.blockSignals(True)
        self.layer_tree.clear()
        for layer in self.timeline.layers:
            item = QtWidgets.QTreeWidgetItem([
                layer.name,
                f'{layer.count(TERMINAL_CONTACT, "left")}/{layer.count(INITIAL_CONTACT, "left")}',
                f'{layer.count(TERMINAL_CONTACT, "right")}/{layer.count(INITIAL_CONTACT, "right")}',
                layer.scope,
            ])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, layer.layer_id)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsEditable)
            item.setCheckState(0, QtCore.Qt.CheckState.Checked if layer.visible else QtCore.Qt.CheckState.Unchecked)
            pix = QtGui.QPixmap(10, 10)
            pix.fill(QtGui.QColor(layer.color))
            item.setIcon(0, QtGui.QIcon(pix))
            item.setToolTip(0, f'{layer.method_label}\nCreated {layer.created}\nDouble-click to rename; '
                               'checkbox shows / hides the lane')
            self.layer_tree.addTopLevelItem(item)
            if layer.layer_id == selected:
                item.setSelected(True)
        for col in range(4):
            self.layer_tree.resizeColumnToContents(col)
        self.layer_tree.blockSignals(False)
        self._update_layer_buttons()

    def _selected_layer_id(self) -> Optional[str]:
        items = self.layer_tree.selectedItems()
        return items[0].data(0, QtCore.Qt.ItemDataRole.UserRole) if items else None

    def _selected_layer(self) -> Optional[MethodLayer]:
        layer_id = self._selected_layer_id()
        return self.timeline.layer_by_id(layer_id) if layer_id else None

    def _select_layer(self, layer_id: str):
        for i in range(self.layer_tree.topLevelItemCount()):
            item = self.layer_tree.topLevelItem(i)
            item.setSelected(item.data(0, QtCore.Qt.ItemDataRole.UserRole) == layer_id)

    def _update_layer_buttons(self):
        layer = self._selected_layer()
        has = layer is not None
        self.btn_accept.setEnabled(has)
        self.btn_delete_layer.setEnabled(has)
        self.btn_compare.setEnabled(bool(self.timeline.layers))
        self.btn_review_stats.setEnabled(bool(self.timeline.layers))
        if layer is None:
            self.layer_info.setText('')
            return
        params = ', '.join(f'{k}={v}' for k, v in layer.params.items())
        versions = ', '.join(f'{k} {v}' for k, v in layer.versions.items())
        notes = f'<br>Notes: {"; ".join(layer.notes)}' if layer.notes else ''
        self.layer_info.setText(f'<b>{layer.method_label}</b> · {layer.created}<br>{params}'
                                f'<br><span style="color:#64748b">{versions}</span>{notes}')

    def _on_layer_item_changed(self, item: QtWidgets.QTreeWidgetItem, column: int):
        layer_id = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if column == 0:
            self.timeline.set_layer_visible(layer_id, item.checkState(0) == QtCore.Qt.CheckState.Checked)
            self.timeline.rename_layer(layer_id, item.text(0).strip())

    def _on_layer_double_clicked(self, item: QtWidgets.QTreeWidgetItem, column: int):
        self.layer_tree.editItem(item, 0)

    def _on_delete_layer(self):
        layer = self._selected_layer()
        if layer is None:
            return
        n_accepted = sum(1 for ev in self.timeline.events if f':{layer.layer_id}:' in ev.source)
        extra = (f'\n\n{n_accepted} manual events were accepted from it; they stay, with their origin tag.'
                 if n_accepted else '')
        reply = QtWidgets.QMessageBox.question(self, 'Delete Method Layer',
                                               f'Delete the method layer "{layer.name}"?{extra}')
        if reply == QtWidgets.QMessageBox.StandardButton.Yes:
            self.timeline.remove_layer(layer.layer_id)

    def _accept(self, scope: str):
        layer = self._selected_layer()
        if layer is None:
            return
        if scope == 'all':
            n = len(layer.events)
            reply = QtWidgets.QMessageBox.question(
                self, 'Accept All Events',
                f'Copy all {n} events of "{layer.name}" into the manual annotations?')
            if reply != QtWidgets.QMessageBox.StandardButton.Yes:
                return
            accepted, skipped = self.timeline.accept_layer_events(layer)
        else:
            ranges, text = self._scope_ranges(scope)
            if not ranges:
                self.status_label.setText('Nothing to accept: the playhead is not inside an activity.'
                                          if scope == 'current' else 'Nothing to accept in this scope.')
                return
            accepted = skipped = 0
            for lo, hi in ranges:
                a, s = self.timeline.accept_layer_events(layer, start_toa_s=lo, end_toa_s=hi)
                accepted += a
                skipped += s
        self.status_label.setText(f'Accepted {accepted} events from {layer.name}'
                                  + (f' ({skipped} already annotated)' if skipped else '') + '.')

    # ----------------------------------------------------------- compare

    def open_compare_dialog(self):
        if not self.timeline.layers:
            QtWidgets.QMessageBox.information(self, 'Compare', 'Run a detection method first.')
            return
        dialog = CompareDialog(self.timeline, self)
        dialog.exec()

    def open_review_stats_dialog(self):
        if not self.timeline.layers:
            QtWidgets.QMessageBox.information(self, 'Review statistics', 'Run a detection method first.')
            return
        ReviewStatsDialog(self.timeline, self).exec()


class ReviewStatsDialog(QtWidgets.QDialog):
    """What happened to each layer's suggestions: accepted, corrected, rejected; correction rate and shifts."""

    _FIRST_NUMERIC_COLUMN = 2

    def __init__(self, timeline: GaitEventTimelineDock, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle('Suggestion Review Statistics')
        self.resize(1100, 480)
        self.setStyleSheet(_STYLE)
        self.timeline = timeline
        layout = QtWidgets.QVBoxLayout(self)

        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet('color: #94a3b8;')
        layout.addWidget(self.summary)

        self.table = QtWidgets.QTableWidget(0, len(SUMMARY_COLUMNS))
        self.table.setHorizontalHeaderLabels(SUMMARY_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, stretch=1)

        note = QtWidgets.QLabel(
            'Reviewed = accepted + corrected + rejected. Correction rate = (corrected + rejected) / reviewed. '
            'Corrected = taken over and then moved, put on the other foot or changed to the other event type; '
            'deleting an accepted event counts as rejecting it. Shift = corrected − suggested time (positive: the '
            'method was early). Matched manual = not reviewed, but a hand-made event of the same foot and type is '
            f'within {MATCH_TOLERANCE_S * 1000:.0f} ms. Missed = hand-made events within the span of the layer\'s '
            'detections with no suggestion nearby.')
        note.setWordWrap(True)
        note.setStyleSheet('color: #64748b; font-size: 10px;')
        layout.addWidget(note)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch()
        btn_refresh = QtWidgets.QPushButton('Refresh')
        btn_refresh.clicked.connect(self._recompute)
        buttons.addWidget(btn_refresh)
        btn_csv = QtWidgets.QPushButton('Export CSV…')
        btn_csv.setToolTip('Writes the summary, one row per suggestion (_suggestions.csv) and the review log (_log.csv)')
        btn_csv.clicked.connect(self._export_csv)
        buttons.addWidget(btn_csv)
        btn_close = QtWidgets.QPushButton('Close')
        btn_close.clicked.connect(self.accept)
        buttons.addWidget(btn_close)
        layout.addLayout(buttons)
        self._recompute()

    def _recompute(self):
        events = self.timeline.annotated_events()
        layers = self.timeline.layers
        self._summary = summarize(layers, events, (TERMINAL_CONTACT, INITIAL_CONTACT))
        self._outcomes = suggestion_outcomes(layers, events)
        log = self.timeline.review_log
        unlinked = sum(1 for e in events if source_kind(e.source) != SOURCE_MANUAL and e.origin is None)
        text = f'{len(layers)} layers · {len(log)} logged review actions'
        if log:
            text += f' ({log[0].wall_time.replace("T", " ")} – {log[-1].wall_time.replace("T", " ")})'
        if unlinked:
            text += (f' · {unlinked} accepted events could not be linked to their suggestion (saved before review '
                     'tracking, or their layer was deleted) and are not counted')
        self.summary.setText(text)

        rows = self._summary
        self.table.setRowCount(len(rows))
        block_colors = (QtGui.QColor('#12131c'), QtGui.QColor('#191c29'))
        block, last = 1, None
        for r, s in enumerate(rows):
            if s.layer_name != last:
                block, last = (block + 1) % 2, s.layer_name
            values = s.row()
            if s.event_type != 'all':
                values[1] = {TERMINAL_CONTACT: 'TC', INITIAL_CONTACT: 'IC'}.get(s.event_type, s.event_type)
            for c, v in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(v))
                if c >= self._FIRST_NUMERIC_COLUMN:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                item.setBackground(block_colors[block])
                if s.event_type == 'all':
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def _export_csv(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export Review Statistics', 'gait_review_stats.csv',
                                                        'CSV Files (*.csv)')
        if not path:
            return
        self._recompute()
        note = f'session events file={self.timeline.events_file_path}; exported {time.strftime("%Y-%m-%d %H:%M:%S")}'
        try:
            paths = write_review_csvs(path, self._summary, self._outcomes, self.timeline.review_log, header_note=note)
            QtWidgets.QMessageBox.information(self, 'Exported', 'Wrote\n' + '\n'.join(paths))
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Export Error', str(e))


class CompareDialog(QtWidgets.QDialog):
    """Accuracy of method layers against the manual annotations."""

    COLUMNS = ['Layer', 'Activity', 'Event', 'Side', 'Ref', 'Det', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1',
               'Bias ms', 'SD ms', 'MAE ms']
    _FIRST_NUMERIC_COLUMN = 4

    def __init__(self, timeline: GaitEventTimelineDock, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle('Compare Method Layers with Manual Annotations')
        self.resize(980, 560)
        self.setStyleSheet(_STYLE)
        self.timeline = timeline
        self._results: List[Tuple[str, str, list]] = []  # (layer name, activity class or 'all', stats)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QHBoxLayout()

        form.addWidget(QtWidgets.QLabel('Tolerance'))
        self.tolerance = QtWidgets.QDoubleSpinBox()
        self.tolerance.setRange(5, 1000)
        self.tolerance.setValue(100)
        self.tolerance.setSingleStep(10)
        self.tolerance.setDecimals(0)
        self.tolerance.setSuffix(' ms')
        self.tolerance.setToolTip('Detected and reference events further apart than this are not matched.')
        form.addWidget(self.tolerance)

        form.addWidget(QtWidgets.QLabel('Reference'))
        self.reference = QtWidgets.QComboBox()
        self.reference.addItem('Manual only', (SOURCE_MANUAL,))
        self.reference.addItem('Manual + corrected', (SOURCE_MANUAL, SOURCE_CORRECTED))
        self.reference.addItem('All manual track events (incl. accepted)', (SOURCE_MANUAL, SOURCE_CORRECTED, SOURCE_ACCEPTED))
        self.reference.setToolTip('Which manual-track events count as ground truth. Accepted events copy a '
                                  'method, so including them inflates that method\'s accuracy.')
        form.addWidget(self.reference)

        form.addWidget(QtWidgets.QLabel('Compare in'))
        self.scope = QtWidgets.QComboBox()
        self.scope.addItem('Annotated part of activities', 'annotated')
        self.scope.addItem('Activities containing reference events', 'activities')
        self.scope.addItem('Span of the reference events', 'span')
        self.scope.addItem('Whole recording', 'all')
        self.scope.setToolTip('Only events in these ranges are compared, so unannotated parts of the recording '
                              'do not count as false positives. "Annotated part of activities" clips each activity '
                              'to its first and last reference event (+ tolerance): steps before or after the '
                              'annotated part of an activity are often left unannotated.')
        form.addWidget(self.scope)

        form.addWidget(QtWidgets.QLabel('Group by'))
        self.group_by = QtWidgets.QComboBox()
        self.group_by.addItem('Overall', 'overall')
        self.group_by.addItem('Activity class', 'activity')
        self.group_by.setToolTip('Activity class: compare separately inside the activities of each label '
                                 '(e.g. Walking straight, Stair up). Needs activity annotations.')
        form.addWidget(self.group_by)

        self.per_foot = QtWidgets.QCheckBox('Per-foot rows')
        self.per_foot.setChecked(True)
        self.per_foot.setToolTip('Show left and right foot rows; otherwise only both-feet totals per event type.')
        form.addWidget(self.per_foot)
        form.addStretch()
        layout.addLayout(form)

        self.layer_list = QtWidgets.QListWidget()
        self.layer_list.setMaximumHeight(90)
        for layer in timeline.layers:
            item = QtWidgets.QListWidgetItem(f'{layer.name}  ({layer.method_label})')
            item.setData(QtCore.Qt.ItemDataRole.UserRole, layer.layer_id)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.CheckState.Checked)
            self.layer_list.addItem(item)
        layout.addWidget(self.layer_list)

        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet('color: #94a3b8;')
        layout.addWidget(self.summary)

        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, stretch=1)

        note = QtWidgets.QLabel('Events are matched one-to-one per foot and event type within the tolerance. '
                                'Bias = mean(detected − reference): positive means the method is late. '
                                'Use the bias to set offsets (e.g. the hip angle method\'s IC / TC offset). '
                                'Per activity class, events inside overlapping activities of different classes '
                                'count for each of them.')
        note.setWordWrap(True)
        note.setStyleSheet('color: #64748b; font-size: 10px;')
        layout.addWidget(note)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch()
        btn_csv = QtWidgets.QPushButton('Export CSV…')
        btn_csv.clicked.connect(self._export_csv)
        buttons.addWidget(btn_csv)
        btn_close = QtWidgets.QPushButton('Close')
        btn_close.clicked.connect(self.accept)
        buttons.addWidget(btn_close)
        layout.addLayout(buttons)

        self.tolerance.valueChanged.connect(self._recompute)
        self.reference.currentIndexChanged.connect(self._recompute)
        self.scope.currentIndexChanged.connect(self._recompute)
        self.group_by.currentIndexChanged.connect(self._on_group_by_changed)
        self.per_foot.toggled.connect(self._recompute)
        self.layer_list.itemChanged.connect(self._recompute)
        self._recompute()

    def _reference_events(self) -> List[Tuple[str, str, float]]:
        kinds = self.reference.currentData()
        return [(ev.event_type, ev.side, ev.toa_s) for ev in self.timeline.events if source_kind(ev.source) in kinds]

    @staticmethod
    def _annotated_part(activity, times: np.ndarray, tol: float) -> Optional[TimeRange]:
        """First to last reference event inside the activity (+ tolerance), or None if it has none."""
        inside = times[(times >= activity.start_toa_s) & (times <= activity.end_toa_s)]
        if not len(inside):
            return None
        return float(inside.min()) - tol, float(inside.max()) + tol

    def _ranges(self, reference) -> Tuple[Optional[List[TimeRange]], str]:
        scope = self.scope.currentData()
        if scope == 'all' or not reference:
            return None, 'whole recording'
        times = np.array([t for _, _, t in reference])
        tol = self.tolerance.value() / 1000.0
        if scope == 'annotated' and self.timeline.activities:
            parts = [p for p in (self._annotated_part(a, times, tol) for a in self.timeline.activities) if p]
            if parts:
                return merge_ranges(parts), f'annotated part of {len(parts)} activities'
        if scope in ('activities', 'annotated') and self.timeline.activities:
            acts = [a for a in self.timeline.activities if np.any((times >= a.start_toa_s) & (times <= a.end_toa_s))]
            if acts:
                return merge_ranges([(a.start_toa_s, a.end_toa_s) for a in acts]), \
                    f'{len(acts)} activities containing reference events'
        return [(float(times.min()) - tol, float(times.max()) + tol)], 'span of the reference events'

    def _on_group_by_changed(self, *_):
        # Per-class tables get long; start them with both-feet totals only
        self.per_foot.blockSignals(True)
        self.per_foot.setChecked(self.group_by.currentData() == 'overall')
        self.per_foot.blockSignals(False)
        self._recompute()

    def _class_ranges(self, reference) -> List[Tuple[str, List[TimeRange], int]]:
        """(activity label, merged ranges, n reference events) per class, most annotated class first.
        Uses the same scope as the overall comparison (activities containing reference events, activities
        overlapping the reference span, or all activities)."""
        acts = self.timeline.activities
        scope = self.scope.currentData()
        times = np.array([t for _, _, t in reference]) if reference else np.array([])
        tol = self.tolerance.value() / 1000.0
        if scope == 'annotated' and len(times):
            out = []
            for label in dict.fromkeys(a.label for a in acts):
                parts = [p for p in (self._annotated_part(a, times, tol) for a in acts if a.label == label) if p]
                if not parts:
                    continue
                ranges = merge_ranges(parts)
                inside = np.zeros(len(times), dtype=bool)
                for lo, hi in ranges:
                    inside |= (times >= lo) & (times <= hi)
                out.append((label, ranges, int(inside.sum())))
            return sorted(out, key=lambda x: (-x[2], x[0]))
        if scope == 'activities' and len(times):
            acts = [a for a in acts if np.any((times >= a.start_toa_s) & (times <= a.end_toa_s))]
        elif scope == 'span' and len(times):
            lo, hi = float(times.min()), float(times.max())
            acts = [a for a in acts if a.end_toa_s >= lo and a.start_toa_s <= hi]
        out = []
        for label in dict.fromkeys(a.label for a in acts):
            ranges = merge_ranges([(a.start_toa_s, a.end_toa_s) for a in acts if a.label == label])
            inside = np.zeros(len(times), dtype=bool)
            for lo, hi in ranges:
                inside |= (times >= lo) & (times <= hi)
            out.append((label, ranges, int(inside.sum())))
        return sorted(out, key=lambda x: (-x[2], x[0]))

    def _recompute(self, *_):
        reference = self._reference_events()
        tol = self.tolerance.value() / 1000.0
        checked = {self.layer_list.item(i).data(QtCore.Qt.ItemDataRole.UserRole)
                   for i in range(self.layer_list.count())
                   if self.layer_list.item(i).checkState() == QtCore.Qt.CheckState.Checked}
        layers = [lay for lay in self.timeline.layers if lay.layer_id in checked]
        detected = {lay.layer_id: [(e.event_type, e.side, e.toa_s) for e in lay.events] for lay in layers}
        self._results = []

        if self.group_by.currentData() == 'activity':
            classes = self._class_ranges(reference)
            for label, ranges, _ in classes:
                for layer in layers:
                    self._results.append(
                        (layer.name, label, compare_events(reference, detected[layer.layer_id], tol, ranges)))
            if not self.timeline.activities:
                self.summary.setText('No activity annotations loaded: load them to compare per activity class.')
            elif not reference:
                self.summary.setText('No reference events: annotate (or accept and correct) events first.')
            else:
                self.summary.setText(
                    f'{len(classes)} activity classes, reference events per class: '
                    + ', '.join(f'{lab} {n}' for lab, _, n in classes)
                    + f' · tolerance {self.tolerance.value():.0f} ms')
        else:
            ranges, scope_text = self._ranges(reference)
            for layer in layers:
                self._results.append(
                    (layer.name, 'all', compare_events(reference, detected[layer.layer_id], tol, ranges)))
            n_ref = sum(1 for _, _, t in reference if ranges is None or any(lo <= t <= hi for lo, hi in ranges))
            if not reference:
                self.summary.setText('No reference events: annotate (or accept and correct) events first.')
            else:
                self.summary.setText(f'{n_ref} reference events · compared in {scope_text} · tolerance '
                                     f'{self.tolerance.value():.0f} ms')

        per_foot = self.per_foot.isChecked()
        rows = [(name, group, s) for name, group, stats in self._results for s in stats
                if per_foot or s.side == 'both']
        self.table.setAlternatingRowColors(False)
        self.table.setRowCount(len(rows))
        # Alternate the background per activity class block (per layer block when not grouped)
        block_colors = (QtGui.QColor('#12131c'), QtGui.QColor('#191c29'))
        block, last_key = 1, None
        for r, (name, group, s) in enumerate(rows):
            key = group if group != 'all' else name
            if key != last_key:
                block, last_key = (block + 1) % 2, key
            values = stats_row(name, s, group)[:len(self.COLUMNS)]
            for c, v in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(v))
                if c >= self._FIRST_NUMERIC_COLUMN:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                item.setBackground(block_colors[block])
                if s.side == 'both' and s.event_type == 'all':
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def _export_csv(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export Comparison', 'gait_method_comparison.csv',
                                                        'CSV Files (*.csv)')
        if not path:
            return
        note = (f'reference={self.reference.currentText()}; scope={self.scope.currentText()}; '
                f'group_by={self.group_by.currentText()}; tolerance_ms={self.tolerance.value():.0f}; '
                f'exported {time.strftime("%Y-%m-%d %H:%M:%S")}')
        try:
            write_stats_csv(path, self._results, header_note=note)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Export Error', str(e))
