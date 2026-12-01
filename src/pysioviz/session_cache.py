"""
Session cache manager for annotating large recordings that live on a OneDrive-synced folder.

The source folder (e.g. the project's OneDrive data folder, Files On-Demand) is treated as read-only: nothing is ever
written into it. Per session the manager shows how much of it is on this device and lets you, only on click:
  - Download originals:  OneDrive 'Always keep on this device'   (attrib +P -U on the session's files)
  - Free up space:       OneDrive 'Free up space'                (attrib -P +U on the session's files)
  - Make local session:  a lightweight copy in the local folder for the gait annotator:
        small files (cameras.hdf5, mvn-analyze.hdf5) are copied, the public activity annotations.csv is added when
        the session maps to a public subject, and every cameras_<id>.mkv becomes a 540p proxy with the SAME frames
        (ffmpeg, libx264 CRF 28, keyframe every 30 frames, frame-exact passthrough; the frame count is checked against
        the original), saved under the original file name so the annotator uses it unchanged.
Reading an original (to copy or convert it) makes OneDrive download it; free it again when done.

    python -m pysioviz.session_cache --source "<OneDrive data folder>" --local "<local sessions folder>"
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import threading
from typing import Dict, List, Optional

from PyQt6 import QtCore, QtGui, QtWidgets

SMALL_FILES = ('cameras.hdf5', 'mvn-analyze.hdf5')
VIDEO_GLOB_PREFIX, VIDEO_SUFFIX = 'cameras_', '.mkv'
PUBLIC_RAW_DEFAULT = os.environ.get('PYSIOVIZ_PUBLIC_RAW', '')  # public RevalExo dataset root, optional
PROXY_ARGS = ['-map', '0:v:0', '-an', '-vf', 'scale=-2:540', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '28',
              '-g', '30', '-fps_mode', 'passthrough']
# Windows file attributes used by OneDrive Files On-Demand
ATTR_OFFLINE, ATTR_RECALL_ON_OPEN, ATTR_RECALL_ON_DATA = 0x1000, 0x40000, 0x400000
ATTR_PINNED, ATTR_UNPINNED = 0x80000, 0x100000
NO_WINDOW = 0x08000000 if sys.platform == 'win32' else 0


def on_device(path: str) -> bool:
    """True if the file's content is on this device (not a cloud-only placeholder)."""
    try:
        attrs = os.stat(path).st_file_attributes
    except (AttributeError, OSError):
        return os.path.exists(path)
    return not attrs & (ATTR_OFFLINE | ATTR_RECALL_ON_OPEN | ATTR_RECALL_ON_DATA)


def pinned(path: str) -> bool:
    try:
        return bool(os.stat(path).st_file_attributes & ATTR_PINNED)
    except (AttributeError, OSError):
        return False


def set_onedrive_state(paths: List[str], keep: bool):
    """OneDrive: 'Always keep on this device' (keep) or 'Free up space' (not keep). Changes only the on-device
    state of the files, never their content."""
    flags = ['+P', '-U'] if keep else ['-P', '+U']
    for p in paths:
        subprocess.run(['attrib', *flags, p], check=False, creationflags=NO_WINDOW, capture_output=True)


def tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for base in (r'C:\Program Files', r'C:\ffmpeg'):
        if os.path.isdir(base):
            for root, _, files in os.walk(base):
                if f'{name}.exe' in files:
                    return os.path.join(root, f'{name}.exe')
    return name


def count_packets(path: str) -> Optional[int]:
    """Number of video packets (= frames) without decoding."""
    r = subprocess.run([tool('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                        'stream=nb_read_packets', '-of', 'csv=p=0', path], capture_output=True, text=True,
                       creationflags=NO_WINDOW)
    try:
        return int(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


class Session:
    def __init__(self, name: str, source_root: str, local_root: str, public_subject: str = ''):
        self.name = name
        self.src = os.path.join(source_root, name)
        self.local = os.path.join(local_root, name)
        self.public_subject = public_subject

    def videos(self) -> List[str]:
        try:
            return sorted(f for f in os.listdir(self.src) if f.startswith(VIDEO_GLOB_PREFIX) and f.endswith(VIDEO_SUFFIX))
        except OSError:
            return []

    def pending_videos(self) -> List[str]:
        """Videos without a verified proxy yet."""
        return [v for v in self.videos() if not os.path.exists(os.path.join(self.local, v + '.verified'))]

    def managed_files(self) -> List[str]:
        return [os.path.join(self.src, f) for f in self.videos() + [s for s in SMALL_FILES
                                                                    if os.path.exists(os.path.join(self.src, s))]]

    def status(self) -> Dict:
        vids = self.videos()
        src_paths = [os.path.join(self.src, v) for v in vids]
        on_dev = [p for p in src_paths if on_device(p)]
        size_dev = sum(os.path.getsize(p) for p in on_dev)
        proxies = [v for v in vids if os.path.exists(os.path.join(self.local, v))]
        verified = [v for v in proxies if os.path.exists(os.path.join(self.local, v + '.verified'))]
        small = all(os.path.exists(os.path.join(self.local, s)) for s in SMALL_FILES)
        ev = os.path.join(self.local, 'gait_events.hdf5')
        return {'n_videos': len(vids), 'on_device': len(on_dev), 'gb_on_device': size_dev / 2 ** 30,
                'pinned': sum(pinned(p) for p in src_paths), 'proxies': len(proxies), 'verified': len(verified),
                'small': small, 'events': os.path.exists(ev)}


class Worker(QtCore.QObject):
    """Builds local sessions one after the other in a background thread."""
    log = QtCore.pyqtSignal(str)
    done = QtCore.pyqtSignal()

    def __init__(self, sessions: List[Session], public_raw: str, free_after: bool):
        super().__init__()
        self.queue, self.public_raw, self.free_after = list(sessions), public_raw, free_after
        self._seen = {q.name for q in self.queue}  # queued, running or done in this run
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        # Prefetch: while one video encodes, a reader thread pulls the next original so OneDrive downloads it now
        self._want: Optional[str] = None
        self._want_evt, self._stop = threading.Event(), threading.Event()
        self._fetched: set = set()

    def cancel(self):
        self._cancel.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()

    def add(self, sessions: List[Session]) -> List[Session]:
        """Queue more sessions while running (called from the GUI thread); returns the newly queued ones."""
        with self._lock:
            new = [s for s in sessions if s.name not in self._seen]
            self._seen.update(s.name for s in new)
            self.queue.extend(new)
            return new

    def _next(self) -> Optional[Session]:
        with self._lock:
            return self.queue.pop(0) if self.queue else None

    def _prefetch_loop(self):
        while not (self._cancel.is_set() or self._stop.is_set()):
            if not self._want_evt.wait(1.0):
                continue
            self._want_evt.clear()
            path = self._want
            if not path or path in self._fetched:
                continue
            self._fetched.add(path)
            if on_device(path):
                continue
            self.log.emit(f'prefetching {os.path.basename(os.path.dirname(path))}/{os.path.basename(path)} '
                          '(OneDrive downloads it while the current video encodes)')
            try:
                with open(path, 'rb') as f:  # read-only
                    while not (self._cancel.is_set() or self._stop.is_set()) and f.read(8 << 20):
                        pass
            except OSError as e:
                self.log.emit(f'prefetch of {os.path.basename(path)} failed ({e}); it is downloaded when encoded')

    def _prefetch(self, path: Optional[str]):
        if path:
            self._want = path
            self._want_evt.set()

    def _next_original(self, s: Session, pending: List[str], v: str) -> Optional[str]:
        """The original encoded after video v: the next one of this session, else the first of the next queued one."""
        i = pending.index(v)
        if i + 1 < len(pending):
            return os.path.join(s.src, pending[i + 1])
        with self._lock:
            nxt = self.queue[0] if self.queue else None
        nxt_pending = nxt.pending_videos() if nxt is not None else []
        return os.path.join(nxt.src, nxt_pending[0]) if nxt_pending else None

    def run(self):
        prefetcher = threading.Thread(target=self._prefetch_loop, daemon=True)
        prefetcher.start()
        try:
            while not self._cancel.is_set():
                s = self._next()
                if s is None:
                    break
                try:
                    self._build(s)
                except Exception as e:  # keep going with the rest of the queue
                    self.log.emit(f'[{s.name}] FAILED: {e}')
        finally:
            self._stop.set()
            prefetcher.join(5)
            self.done.emit()

    def _build(self, s: Session):
        os.makedirs(s.local, exist_ok=True)
        self.log.emit(f'[{s.name}] local folder {s.local}')
        for fn in SMALL_FILES:
            src, dst = os.path.join(s.src, fn), os.path.join(s.local, fn)
            if os.path.exists(src) and not os.path.exists(dst):
                self.log.emit(f'[{s.name}] copying {fn} (downloads it if cloud-only)')
                shutil.copyfile(src, dst + '.part')  # read-only access to the source
                os.replace(dst + '.part', dst)
        if s.public_subject and self.public_raw:
            ann = os.path.join(self.public_raw, s.public_subject, 'annotations.csv')
            if os.path.exists(ann) and not os.path.exists(os.path.join(s.local, 'annotations.csv')):
                shutil.copyfile(ann, os.path.join(s.local, 'annotations.csv'))
                self.log.emit(f'[{s.name}] added activity annotations of {s.public_subject}')
        pending = s.pending_videos()  # the first one is read by ffmpeg itself
        for v in pending:
            if self._cancel.is_set():
                return
            src, dst = os.path.join(s.src, v), os.path.join(s.local, v)
            self._prefetch(self._next_original(s, pending, v))
            self.log.emit(f'[{s.name}] {v}: making 540p proxy (reads the original; OneDrive downloads it)')
            tmp = dst + '.part.mkv'
            self._proc = subprocess.Popen([tool('ffmpeg'), '-y', '-v', 'error', '-i', src, *PROXY_ARGS, tmp],
                                          creationflags=NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                          text=True)
            _, err = self._proc.communicate()
            if self._cancel.is_set():
                if os.path.exists(tmp):
                    os.remove(tmp)
                return
            if self._proc.returncode != 0:
                self.log.emit(f'[{s.name}] {v}: ffmpeg FAILED: {err.strip()[-300:]}')
                continue
            n_src, n_dst = count_packets(src), count_packets(tmp)
            if n_src is None or n_src != n_dst:
                self.log.emit(f'[{s.name}] {v}: frame count mismatch ({n_src} vs {n_dst}) - proxy not used')
                continue
            os.replace(tmp, dst)
            with open(dst + '.verified', 'w') as f:
                f.write(f'frames {n_src}\nsource {src}\nffmpeg args {" ".join(PROXY_ARGS)}\n')
            mb_src, mb_dst = os.path.getsize(src) / 2 ** 20, os.path.getsize(dst) / 2 ** 20
            self.log.emit(f'[{s.name}] {v}: OK, {n_src} frames, {mb_src:.0f} MB -> {mb_dst:.0f} MB')
            if self.free_after:
                set_onedrive_state([src], keep=False)
                self.log.emit(f'[{s.name}] {v}: original freed from this device (OneDrive Free up space)')
        self.log.emit(f'[{s.name}] done')


class SessionCacheWindow(QtWidgets.QMainWindow):
    COLUMNS = ['Session', 'Public subject', 'Originals on device', 'Kept on device', 'Proxies (verified)',
               'Local session', 'Gait events']

    def __init__(self, source_root: str, local_root: str, public_raw: str):
        super().__init__()
        self.source_root, self.local_root, self.public_raw = source_root, local_root, public_raw
        os.makedirs(local_root, exist_ok=True)
        self.setWindowTitle('Session cache manager')
        self.resize(1100, 720)
        self.sessions = self._load_sessions()
        self._thread: Optional[QtCore.QThread] = None
        self._worker: Optional[Worker] = None

        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        info = QtWidgets.QLabel(f'Source (read-only): {source_root}\nLocal sessions: {local_root}')
        info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(info)
        self.disk = QtWidgets.QLabel()
        lay.addWidget(self.disk)

        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        lay.addWidget(self.table, stretch=3)

        buttons = QtWidgets.QHBoxLayout()
        self.btn_download = QtWidgets.QPushButton('Download originals')
        self.btn_download.setToolTip("OneDrive 'Always keep on this device' for the selected sessions' videos")
        self.btn_free = QtWidgets.QPushButton('Free up space')
        self.btn_free.setToolTip("OneDrive 'Free up space': back to cloud-only (content and cloud copy unchanged)")
        self.btn_make = QtWidgets.QPushButton('Make local session')
        self.btn_make.setToolTip('Copy the small files and make verified 540p proxies of all camera videos; '
                                 'click again while busy to queue more sessions')
        self.chk_free_after = QtWidgets.QCheckBox('Free each original after its proxy is verified')
        self.btn_cancel = QtWidgets.QPushButton('Cancel')
        self.btn_cancel.setEnabled(False)
        self.btn_open = QtWidgets.QPushButton('Open local folder')
        self.btn_cmd = QtWidgets.QPushButton('Copy annotator command')
        self.btn_refresh = QtWidgets.QPushButton('Refresh')
        for b in (self.btn_download, self.btn_free, self.btn_make, self.chk_free_after, self.btn_cancel,
                  self.btn_open, self.btn_cmd, self.btn_refresh):
            buttons.addWidget(b)
        buttons.addStretch()
        lay.addLayout(buttons)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        lay.addWidget(self.log, stretch=2)
        self.setCentralWidget(central)

        self.btn_download.clicked.connect(lambda: self._onedrive(keep=True))
        self.btn_free.clicked.connect(lambda: self._onedrive(keep=False))
        self.btn_make.clicked.connect(self._make)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_open.clicked.connect(self._open_local)
        self.btn_cmd.clicked.connect(self._copy_cmd)
        self.btn_refresh.clicked.connect(self.refresh)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(15000)  # OneDrive downloads in the background
        self.refresh()

    def _load_sessions(self) -> List[Session]:
        mapping = {}
        map_csv = os.path.join(self.local_root, 'session_subject_map.csv')
        if os.path.exists(map_csv):
            with open(map_csv, newline='') as f:
                mapping = {r['session']: r.get('public_subject', '') for r in csv.DictReader(f)}
        names = sorted(d for d in os.listdir(self.source_root)
                       if os.path.isdir(os.path.join(self.source_root, d)) and '_P' in d)
        return [Session(n, self.source_root, self.local_root, mapping.get(n, '')) for n in names]

    def _selected(self) -> List[Session]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.sessions[r] for r in rows]

    def refresh(self):
        self.table.setRowCount(len(self.sessions))
        for r, s in enumerate(self.sessions):
            st = s.status()
            cells = [s.name, s.public_subject or '-',
                     f"{st['on_device']}/{st['n_videos']}  ({st['gb_on_device']:.1f} GB)",
                     f"{st['pinned']}/{st['n_videos']}", f"{st['proxies']} ({st['verified']} verified)",
                     'ready' if st['small'] and st['verified'] == st['n_videos'] and st['n_videos'] else
                     ('partial' if st['small'] or st['proxies'] else '-'), 'yes' if st['events'] else '-']
            for c, text in enumerate(cells):
                item = self.table.item(r, c)
                if item is None:
                    item = QtWidgets.QTableWidgetItem()
                    self.table.setItem(r, c, item)
                item.setText(text)
        try:
            free = shutil.disk_usage(self.local_root).free / 2 ** 30
            local = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(self.local_root) for f in fs)
            self.disk.setText(f'Free disk space: {free:.0f} GB  ·  local sessions folder: {local / 2 ** 30:.1f} GB')
        except OSError:
            pass

    def _onedrive(self, keep: bool):
        sel = self._selected()
        if not sel:
            return
        what = 'keep on this device (download)' if keep else 'free up space (back to cloud-only)'
        names = ', '.join(s.name for s in sel)
        if QtWidgets.QMessageBox.question(self, 'OneDrive', f'{what.capitalize()} for: {names}?\n\n'
                                          'Only the OneDrive on-device state changes; file contents and the cloud copy '
                                          'are not touched.') != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        for s in sel:
            set_onedrive_state(s.managed_files(), keep)
            self.log.appendPlainText(f'[{s.name}] OneDrive: {what}')
        self.refresh()

    def _make(self):
        sel = self._selected()
        if not sel:
            return
        if self._worker is not None:
            new = self._worker.add(sel)
            self.log.appendPlainText('Queued: ' + (', '.join(s.name for s in new) or 'nothing new (already queued, running or done)'))
            return
        self.log.appendPlainText('Starting: ' + ', '.join(s.name for s in sel))
        self._worker = Worker(sel, self.public_raw, self.chk_free_after.isChecked())
        self._thread = QtCore.QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.log.connect(self.log.appendPlainText)
        self._worker.done.connect(self._finished)
        self.btn_cancel.setEnabled(True)
        self._thread.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self.log.appendPlainText('Cancelling: stops the current video and clears the queue (verified proxies are kept)...')

    def _finished(self):
        self._thread.quit()
        self._thread.wait()
        self._thread = self._worker = None
        self.btn_cancel.setEnabled(False)
        self.refresh()

    def _open_local(self):
        sel = self._selected()
        path = sel[0].local if sel and os.path.isdir(sel[0].local) else self.local_root
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    def _copy_cmd(self):
        sel = self._selected()
        if not sel:
            return
        cmd = f'uv run --extra tvs-tcn pysioviz-gait --base-path "{sel[0].local}"'
        QtWidgets.QApplication.clipboard().setText(cmd)
        self.log.appendPlainText(f'Copied: {cmd}')

    def closeEvent(self, event):
        if self._worker is not None:
            self._worker.cancel()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(5000)
        super().closeEvent(event)


def main():
    ap = argparse.ArgumentParser(description='Manage locally cached sessions of a OneDrive data folder')
    ap.add_argument('--source', required=True, help='OneDrive data folder (read-only)')
    ap.add_argument('--local', required=True, help='local folder for lightweight sessions')
    ap.add_argument('--public-raw', default=PUBLIC_RAW_DEFAULT, help='public dataset root with SubjectXX_YY/annotations.csv (default: $PYSIOVIZ_PUBLIC_RAW; empty = no annotations)')
    a = ap.parse_args()
    if os.path.normcase(os.path.abspath(a.local)).startswith(os.path.normcase(os.path.abspath(a.source))):
        raise SystemExit('The local folder must not be inside the source folder.')
    app = QtWidgets.QApplication(sys.argv)
    w = SessionCacheWindow(a.source, a.local, a.public_raw)
    w.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
