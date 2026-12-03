# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""Opening a file while the readers still load in the background.

The window imports the file readers on a thread of its own once it is up. On
the first start after an update, with every file read from disk, that took
45 s; Reopen on the last session meanwhile imported the same module on the
window's thread, and Python made it wait: the window stood still, "Not
Responding" (December 2026). Now the window waits with its events running.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gui import measurement_support

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / 'tests' / 'fixtures'
RELEASE_MS = 300            # the background import ends this long after the call
TICK_MS = 20


@pytest.fixture()
def slow_readers(monkeypatch):
    """The background import as if it still ran: done when the event is set."""
    imported = threading.Event()
    monkeypatch.setattr(measurement_support, '_started', True)
    monkeypatch.setattr(measurement_support, '_imported', imported)
    return imported


def _timed(qapp, call, imported):
    """Run *call* on the window's thread with the import ending RELEASE_MS
    later; how long it took and how many timer ticks ran meanwhile."""
    from PySide6.QtCore import QTimer

    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
    timer.start(TICK_MS)
    # Ended from a thread of its own, as the background import ends: a window
    # thread that stands still then shows as no ticks, not as a test that hangs.
    release = threading.Timer(RELEASE_MS / 1000, imported.set)
    release.daemon = True
    start = time.perf_counter()     # before the release, however slow the PC
    release.start()
    try:
        result = call()
    finally:
        end = time.perf_counter()
        timer.stop()
        release.cancel()
    return result, end - start, sum(1 for t in ticks if start <= t <= end)


def test_ready_returns_at_once_when_no_import_began(qapp, monkeypatch):
    monkeypatch.setattr(measurement_support, '_started', False)
    monkeypatch.setattr(measurement_support, '_imported', threading.Event())
    start = time.perf_counter()
    measurement_support.ready()
    assert time.perf_counter() - start < 0.05


def test_ready_waits_for_the_import_with_the_window_answering(qapp, slow_readers):
    _, took, ticks = _timed(qapp, measurement_support.ready, slow_readers)
    assert took >= RELEASE_MS / 1000 * 0.8
    assert ticks >= 5           # timers ran, so the window painted too


@pytest.mark.parametrize('name', [
    'dbc_required_for', 'database_mandatory_for', 'has_mixed_mdf_content',
    'prescan_measurement', 'LoadWorker',
])
def test_every_open_path_waits_for_the_import_first(qapp, slow_readers, tmp_path, name):
    from gui import main_window

    measurement = tmp_path / 'empty.asc'
    measurement.write_text('date Mon Dec 2 10:00:00 2026\nbase hex  timestamps absolute\n')
    stand_in = getattr(main_window, name)
    args = (str(measurement), None) if name == 'LoadWorker' else (str(measurement),)
    _, took, ticks = _timed(qapp, lambda: stand_in(*args), slow_readers)
    assert took >= RELEASE_MS / 1000 * 0.8
    assert ticks >= 5


def test_the_database_manager_waits_for_the_import_too(qapp, slow_readers):
    import core.readers.db_format  # noqa: F401 — loaded, so only a wait takes RELEASE_MS
    from gui.dbc_manager import DBCManagerDialog, _load_database_match_data

    database = FIXTURES / 'sample.dbc'
    _load_database_match_data.cache_clear()
    stat = database.stat()
    (ids, _, _), took, ticks = _timed(
        qapp, lambda: _load_database_match_data(str(database), stat.st_mtime_ns, stat.st_size),
        slow_readers)
    assert took >= RELEASE_MS / 1000 * 0.8 and ticks >= 5 and 256 in ids

    slow_readers.clear()
    warnings, took, ticks = _timed(
        qapp, lambda: DBCManagerDialog.compatibility_warnings(SimpleNamespace(_rows=[])),
        slow_readers)
    assert took >= RELEASE_MS / 1000 * 0.8 and ticks >= 5 and warnings == []


def test_off_the_window_thread_ready_just_waits(qapp, slow_readers):
    done = threading.Event()

    def worker():
        measurement_support.ready()
        done.set()

    threading.Thread(target=worker, daemon=True).start()
    assert not done.wait(0.2)
    slow_readers.set()
    assert done.wait(5)


_AFTER_EXIT_SCRIPT = r"""
import threading, time
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from gui import measurement_support

app = QApplication([])
# As closing the main window does: from now on a new event loop on this
# thread returns at once.
QApplication.exit(0)
measurement_support._started = True
ticks = []
timer = QTimer()
timer.timeout.connect(lambda: ticks.append(1))
timer.start(20)
start = time.perf_counter()     # before the release, however slow the PC
threading.Timer(0.3, measurement_support._imported.set).start()
measurement_support.ready()
print('took s:', round(time.perf_counter() - start, 3))
print('ticks:', len(ticks))
"""


def test_ready_still_waits_once_the_application_was_told_to_exit():
    # In its own process: QApplication.exit() cannot be undone in this one.
    completed = subprocess.run(
        [sys.executable, '-c', _AFTER_EXIT_SCRIPT], cwd=REPO_ROOT,
        env=dict(os.environ, QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(REPO_ROOT)),
        capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    lines = dict(line.split(': ', 1) for line in completed.stdout.splitlines() if ': ' in line)
    assert float(lines['took s']) >= 0.25, completed.stdout
    assert int(lines['ticks']) >= 5, completed.stdout


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    from gui.main_window import MainWindow

    for name in ('warning', 'critical', 'information'):
        monkeypatch.setattr(QMessageBox, name, Mock(return_value=QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    w = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
    yield w
    w.close()
    w.deleteLater()
    qapp.processEvents()


def test_the_blf_content_check_waits_for_the_import_too(qapp, window, slow_readers, tmp_path):
    log = tmp_path / 'empty.blf'
    log.write_bytes(b'')
    accepted, took, ticks = _timed(
        qapp, lambda: window._accept_measurement_content(str(log)), slow_readers)
    assert took >= RELEASE_MS / 1000 * 0.8
    assert ticks >= 5
    assert accepted is False            # no CAN or LIN in it


def test_the_status_says_why_the_window_waits_and_comes_back(qapp, window, slow_readers):
    from PySide6.QtCore import QTimer
    from gui import main_window

    window._update_status('Ready', 'Open a file')
    seen = []
    QTimer.singleShot(RELEASE_MS // 2, lambda: seen.append(window.status_state_label.text()))
    _timed(qapp, lambda: main_window.dbc_required_for('x.asc'), slow_readers)
    assert seen == [f'State: {window.READER_WAIT_STATUS[0]}']
    assert window.status_state_label.text() == 'State: Ready'
    assert window.status_next_step_label.text() == 'Next: Open a file'


_REOPEN_SCRIPT = r"""
import importlib.abc, importlib.machinery, sys, threading, time
from pathlib import Path
from unittest.mock import Mock
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

SLOW_S = 3.0
inside = threading.Event()


class SlowReaders(importlib.abc.MetaPathFinder):
    # The background import of core.readers takes SLOW_S longer, as on a first
    # start that reads every file from disk, and holds the module meanwhile.
    def find_spec(self, name, path, target=None):
        if name != 'core.readers' or threading.current_thread().name != 'Measurement support preload':
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        real = spec.loader

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return real.create_module(spec)

            def exec_module(self, module):
                inside.set()
                time.sleep(SLOW_S)
                real.exec_module(module)

        spec.loader = Loader()
        return spec


sys.meta_path.insert(0, SlowReaders())
app = QApplication([])
for name in ('warning', 'critical', 'information', 'question'):
    setattr(QMessageBox, name, Mock(return_value=QMessageBox.StandardButton.Ok))
from gui.main_window import MainWindow
MainWindow._settings_folder = staticmethod(lambda: Path(%(settings)r))
window = MainWindow('Osvanta Bus Log Analyzer', 'v00.00.99')
window._offer_last_session = lambda: None
window.show()
deadline = time.monotonic() + 120
while not inside.is_set() and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.005)
print('import held:', inside.is_set())
ticks, seen = [], []


def tick():
    ticks.append(time.perf_counter())
    seen.append(window.status_state_label.text())


timer = QTimer()
timer.timeout.connect(tick)
timer.start(20)
start = time.perf_counter()
window._apply_configuration({'measurement_path': %(measurement)r}, 'last session')
end = time.perf_counter()
timer.stop()
during = [start] + [t for t in ticks if start <= t <= end] + [end]
print('call s:', round(end - start, 3))
print('longest gap s:', round(max(b - a for a, b in zip(during, during[1:])), 3))
print('said why:', any('Preparing the file readers' in text for text in seen))
warned = QMessageBox.warning.call_args
print('then:', warned[0][1] if warned else None)
window.close()
"""


def test_reopening_a_session_while_the_readers_load_keeps_the_window_answering(tmp_path):
    # The owner's case: Reopen on the last session while the background
    # import, slowed here by 3 s, still held core.readers. The window used to
    # stand still for all of it.
    measurement = tmp_path / 'log.asc'
    measurement.write_text('date Mon Dec 2 10:00:00 2026\nbase hex  timestamps absolute\n')
    settings = tmp_path / 'settings'
    settings.mkdir()
    completed = subprocess.run(
        [sys.executable, '-c', _REOPEN_SCRIPT % {'settings': str(settings),
                                                 'measurement': str(measurement)}],
        cwd=REPO_ROOT,
        env=dict(os.environ, QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(REPO_ROOT)),
        capture_output=True, text=True, timeout=240,
    )

    assert completed.returncode == 0, completed.stderr[-4000:]
    lines = dict(line.split(': ', 1) for line in completed.stdout.splitlines() if ': ' in line)
    assert lines['import held'] == 'True'
    assert float(lines['call s']) >= 1.0          # it did wait for the import
    assert float(lines['longest gap s']) < 1.0, completed.stdout
    assert lines['said why'] == 'True'
    # And then went on as before: an ASC log with no database is refused.
    assert lines['then'] == 'Incomplete configuration'
