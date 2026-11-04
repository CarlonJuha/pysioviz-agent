"""
PysioViz-Gait Main Window: the PysioViz workspace with activity segmentation replaced
by gait event annotation (heel strike / toe off per foot).
"""

from PyQt6 import QtGui, QtWidgets

from pysioviz.qt.main_window import PysiovizMainWindow
from pysioviz.qt.widgets.gait_event_timeline_dock import (
    EVENT_HOTKEYS,
    EVENT_TYPES,
    SIDES,
    GaitEventTimelineDock,
)


class GaitMainWindow(PysiovizMainWindow):
    """PysioViz window dedicated to gait event annotation."""

    timeline_dock: GaitEventTimelineDock

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle('PysioViz-Gait - Gait Event Annotation')

    def _create_timeline_dock(self) -> QtWidgets.QDockWidget:
        return GaitEventTimelineDock(self.playback_engine, self)

    def _create_menus_and_toolbars(self):
        super()._create_menus_and_toolbars()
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

    def _show_about(self):
        QtWidgets.QMessageBox.information(
            self,
            'About PysioViz-Gait',
            'PysioViz-Gait: gait event annotation tool\n\n'
            'Annotate heel strike and toe off events for the left and right foot\n'
            'on synchronized multimodal recordings.\n\n'
            'Hotkeys: Q / W = Left HS / TO, O / P = Right HS / TO,\n'
            '[ / ] = previous / next event, Delete = remove selected event.',
        )
