# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""The file readers, imported in the background once the window is up.

Open Measurement and Decode need core.readers and gui.load_worker, and with
them cantools, python-can, asammdf and pandas: over a second of start-up the
window does not need, so preload() imports them on a thread of their own.

Until that import is done, the window's own thread must not import the same
modules: Python lets one thread at a time import a module, so the window
stood still, "Not Responding", for as long as the background import took. On
a first start after an update, with every file read from disk, that was 45 s
after Reopen on the last session (December 2026). ready() waits for the
import instead, with the window still painting.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable

from PySide6.QtCore import QCoreApplication, QEventLoop, QThread, Qt
from PySide6.QtWidgets import QApplication

# The release test waits for this thread by name before it times a load.
THREAD_NAME = 'Measurement support preload'
# How often the waiting window looks whether the import is done.
_POLL_MS = 20

_started = False
_imported = threading.Event()
_notice: weakref.WeakMethod | None = None


def preload(after: Callable[[], None] | None = None) -> None:
    """Import the file readers on a thread of their own, then call *after*
    there."""
    global _started
    _started = True
    imported = _imported

    def load() -> None:
        try:
            import gui.load_worker  # noqa: F401 — imports core.readers too
        except Exception:
            pass  # raised again, in full, where the window imports it
        finally:
            imported.set()
        if after is not None:
            after()

    threading.Thread(target=load, name=THREAD_NAME, daemon=True).start()


def loading() -> bool:
    """Whether the background import has begun and is not done yet."""
    return _started and not _imported.is_set()


def set_notice(method: Callable[[bool], None]) -> None:
    """Have the window's *method* told when it starts (True) and stops
    (False) waiting for the import. Held weakly: a closed window is let go."""
    global _notice
    _notice = weakref.WeakMethod(method)


def _tell(waiting: bool) -> None:
    method = _notice() if _notice is not None else None
    if method is None:
        return
    try:
        method(waiting)
    except RuntimeError:
        pass    # its window is already gone


def ready() -> None:
    """Return once the file readers can be imported without waiting.

    On the window's thread, while the background import still runs, wait for
    it with the window painting and its timers running; a click or key press
    is held until the import is done. On any other thread, just wait."""
    if not loading():
        return
    app = QCoreApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        _imported.wait()
        return
    _tell(True)
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        # Events handled in steps, not by an event loop of its own: once
        # QApplication.exit() has been called, as closing the main window
        # does, a new event loop on this thread returns at once.
        while not _imported.wait(_POLL_MS / 1000):
            QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
    finally:
        QApplication.restoreOverrideCursor()
        _tell(False)
