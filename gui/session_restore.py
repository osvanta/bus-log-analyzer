# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
The last session: the configuration the application was closed with, kept so
that the next start can offer it back.

On close, a session that holds something and differs from the configuration
last saved or opened asks Save / Don't save / Cancel. Unless the answer is
Cancel, the session is written to osvanta_last_session.json in the settings
folder. While the user works it is rewritten once a minute when it has
changed, so a crash loses at most a minute of it. The first start that finds
the file offers to reopen it, once: the answer, Reopen or Don't reopen, is
recorded in the file, and a later start offers nothing until a session is kept
anew. Without that, a session a start declines, or one whose reopening ends in
a frozen and killed instance, would come back at every start.

The file is a configuration as File ▸ Save configuration writes it, plus a
'last_session' entry naming the file it was saved as, if any, so File ▸ Open
configuration opens it too. It names the measurement, the databases and the
plotted signals, so it is kept where the logs are, in the user's own folder.

OSVANTA_SESSION_RESTORE=0 turns all of it off, and a release-test run neither
asks nor writes: its timings and its dialog answering must not meet a
question that only some starts show.
"""
from __future__ import annotations

import json
import os
from enum import Enum
from pathlib import Path

from PySide6.QtWidgets import QMessageBox, QWidget

from gui import configuration, release_test
from gui.user_settings import write_json

FILE_NAME = 'osvanta_last_session.json'
DISABLE_VARIABLE = 'OSVANTA_SESSION_RESTORE'
REFRESH_INTERVAL_MS = 60_000
# After the window has painted, and ahead of the survey request, which waits
# for the next start when it finds this question open.
OFFER_DELAY_MS = 500
_SESSION_KEY = 'last_session'
# Not something the user changed: each version writes its own number.
# Looking at another tab changes nothing worth saving.
_IGNORED_KEYS = frozenset({'version', _SESSION_KEY, 'current_tab'})


class CloseAnswer(Enum):
    SAVE = 'save'
    DISCARD = 'discard'
    CANCEL = 'cancel'


class OfferAnswer(Enum):
    REOPEN = 'reopen'
    LATER = 'later'


def enabled(argv: list[str]) -> bool:
    """Whether this run asks on close, keeps the session and offers it."""
    return (os.environ.get(DISABLE_VARIABLE, '1') != '0'
            and release_test.SCENARIO_FLAG not in argv)


def as_saved(config: dict) -> dict:
    """*config* as a file holds it once read back: lists for tuples, string
    keys. Compare configurations only in this form."""
    return json.loads(json.dumps(config))


def holds_something(config: dict) -> bool:
    """Whether *config* is worth keeping: a measurement, plotted signals or
    calculated signals."""
    return bool(config.get('measurement_path') or _plotted_signals(config)[0]
                or config.get('generated_signals'))


def _plotted_signals(config: dict) -> tuple[int, int]:
    """How many signals *config* plots, and in how many tabs. Its top-level
    signals are its first tab's; 'tabs', when there, describes every tab."""
    tabs = [tab for tab in config.get('tabs') or [] if isinstance(tab, dict)]
    if tabs:
        return sum(len(tab.get('signals') or []) for tab in tabs), len(tabs)
    signals = config.get('signals')
    return (len(signals) if isinstance(signals, list) else 0), 1


def differs(config: dict, snapshot: dict | None) -> bool:
    """Whether *config* holds a change from *snapshot*, the configuration last
    saved or opened (None when there is none). A key the snapshot lacks was
    written by a later version than the file's and does not count, nor does
    one a tab of it lacks."""
    if snapshot is None:
        return True
    current = as_saved(config)
    return any(
        _tabs_differ(value, snapshot[key]) if key == 'tabs' else value != snapshot[key]
        for key, value in current.items()
        if key not in _IGNORED_KEYS and key in snapshot
    )


def _tabs_differ(tabs, before) -> bool:
    if not (isinstance(tabs, list) and isinstance(before, list)) or len(tabs) != len(before):
        return tabs != before
    for tab, old in zip(tabs, before):
        if isinstance(tab, dict) and isinstance(old, dict):
            if any(value != old[key] for key, value in tab.items() if key in old):
                return True
        elif tab != old:
            return True
    return False


def read(path: Path) -> dict | None:
    """The last session kept at *path*, with every value of the kind this
    version expects (see gui.configuration); None when there is none. Raises
    OSError when it cannot be read and ValueError when it is not a
    configuration."""
    try:
        return configuration.read_file(path)
    except FileNotFoundError:
        return None


def write(path: Path, config: dict, saved_to: str | None) -> None:
    """Keep *config* at *path* as the last session, saved as *saved_to* or
    not saved. Written beside it and then moved over it, so a crash part-way
    leaves the previous session whole. Raises OSError."""
    data = dict(config)
    data[_SESSION_KEY] = {'saved_to': saved_to}
    # A temporary file of its own: a second window writing at the same
    # moment no longer shares one .tmp name with this one.
    write_json(path, data)


def offered(data: dict) -> bool:
    """Whether the last session in *data* has been offered at a start
    already. An answered offer is never shown twice."""
    session = data.get(_SESSION_KEY)
    return isinstance(session, dict) and session.get('offered') is True


def mark_offered(path: Path, data: dict) -> None:
    """Record in the file at *path*, which holds *data*, that its session was
    offered and answered. The file stays, with everything else in it, until
    a session is kept anew. Raises OSError."""
    session = data.get(_SESSION_KEY)
    marked = dict(data)
    marked[_SESSION_KEY] = {**(session if isinstance(session, dict) else {}), 'offered': True}
    write_json(path, marked)


def saved_to(data: dict) -> str | None:
    """The file the last session in *data* was saved as; None when it was not
    saved."""
    session = data.get(_SESSION_KEY)
    where = session.get('saved_to') if isinstance(session, dict) else None
    return where if isinstance(where, str) and where else None


def summary(data: dict) -> str:
    """What the last session in *data* holds, in a few lines for the user."""
    measurement = data.get('measurement_path') or data.get('blf_path')
    count, tabs = _plotted_signals(data)
    where = saved_to(data)
    return '\n'.join((
        f'Measurement: {Path(measurement).name if measurement else "none"}',
        f'Plotted signals: {count}' + (f', in {tabs} tabs' if tabs > 1 else ''),
        f'Saved as: {Path(where).name}' if where else 'Not saved',
    ))


def ask_to_save(parent: QWidget | None) -> CloseAnswer:
    """Ask, on close, whether to save the configuration. Closing the question
    counts as Cancel."""
    box = QMessageBox(
        QMessageBox.Icon.Question,
        'Save configuration',
        'Save the configuration before closing?',
        QMessageBox.StandardButton.Save
        | QMessageBox.StandardButton.Discard
        | QMessageBox.StandardButton.Cancel,
        parent,
    )
    box.setInformativeText(
        'It holds the measurement, the databases and the plotted signals. '
        "If you don't save it, the next start still offers to reopen this session."
    )
    box.button(QMessageBox.StandardButton.Discard).setText("Don't save")
    box.setDefaultButton(QMessageBox.StandardButton.Save)
    box.setEscapeButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    clicked = box.standardButton(box.clickedButton()) if box.clickedButton() else None
    if clicked == QMessageBox.StandardButton.Save:
        return CloseAnswer.SAVE
    if clicked == QMessageBox.StandardButton.Discard:
        return CloseAnswer.DISCARD
    return CloseAnswer.CANCEL


def ask_to_reopen(parent: QWidget | None, held: str) -> OfferAnswer:
    """Offer, at start, to reopen the last session, which holds *held*.
    Closing the question counts as Don't reopen."""
    box = QMessageBox(QMessageBox.Icon.Question, 'Last session',
                      'Reopen the last session?', parent=parent)
    box.setInformativeText(f'{held}\n\nThe measurement is read and decoded again. '
                           'It is offered only once.')
    reopen = box.addButton('Reopen', QMessageBox.ButtonRole.AcceptRole)
    later = box.addButton("Don't reopen", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(reopen)
    box.setEscapeButton(later)
    box.exec()
    return OfferAnswer.REOPEN if box.clickedButton() is reopen else OfferAnswer.LATER
