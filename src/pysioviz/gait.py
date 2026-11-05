"""
PysioViz-Gait entry point: `pysioviz-gait --base-path <session dir>`.
"""

import argparse
import os
import sys

from PyQt6 import QtCore, QtGui, QtWidgets

from pysioviz.qt.gait_main_window import GaitMainWindow


def main():
    parser = argparse.ArgumentParser(description='PysioViz-Gait - Gait Event Annotation Environment')
    parser.add_argument(
        '--base-path',
        '-p',
        type=str,
        default=os.environ.get('PYSIOVIZ_BASE_PATH', ''),
        help='Path to multimodal recording session directory (containing HDF5 and MKV files)',
    )
    parser.add_argument(
        '--hwaccel',
        type=str,
        default=None,
        help='FFmpeg hardware decoder (e.g. d3d11va, d3d12va, dxva2, cuda, qsv) or "none" for software. '
        'Overrides the PYSIOVIZ_HWACCEL environment variable.',
    )
    parser.add_argument(
        '--video-height',
        type=str,
        default=None,
        help='Height in pixels that videos are decoded at (default 480; e.g. 720, 1080), or "native" '
        'for the recording resolution. Higher is sharper but uses more CPU/GPU and memory. '
        'Overrides the PYSIOVIZ_VIDEO_HEIGHT environment variable.',
    )
    parser.add_argument(
        '--focus-video-height',
        type=str,
        default=None,
        help='Height in pixels that an enlarged (double-clicked) camera is decoded at (default 1080), '
        'or "native". Overrides the PYSIOVIZ_FOCUS_VIDEO_HEIGHT environment variable.',
    )
    args = parser.parse_args()
    if args.hwaccel is not None:
        os.environ['PYSIOVIZ_HWACCEL'] = args.hwaccel
    if args.video_height is not None:
        os.environ['PYSIOVIZ_VIDEO_HEIGHT'] = args.video_height
    if args.focus_video_height is not None:
        os.environ['PYSIOVIZ_FOCUS_VIDEO_HEIGHT'] = args.focus_video_height

    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts)

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName('PysioViz-Gait - HERMES')
    app.setOrganizationName('KU Leuven eMedia Lab')
    app.setFont(QtGui.QFont('Segoe UI', 10))

    session_path = args.base_path if args.base_path and os.path.isdir(args.base_path) else None
    window = GaitMainWindow(session_path=session_path)
    window.show()

    sys.exit(app.exec())


if __name__ == '__main__':
    main()
