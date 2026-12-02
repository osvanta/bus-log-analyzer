# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""One setting at a time in the user's settings file (a JSON object), the
others kept as they are. A missing or unreadable file reads as defaults."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path


def _settings(path: Path) -> dict:
    try:
        settings = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def read_setting(path: Path, key: str, default=None):
    return _settings(path).get(key, default)


def write_setting(path: Path, key: str, value) -> None:
    """Raises OSError when the file cannot be written."""
    settings = _settings(path)
    settings[key] = value
    write_json(path, settings)


def write_json(path: Path, data) -> None:
    """Write *data* as JSON text to *path* whole or not at all.

    Written to a file of its own beside it, then moved over it: a crash or a
    full disk part-way leaves the previous file as it was, and another copy
    of the application reading it never sees half of one. Raises OSError.
    """
    path = Path(path)
    text = json.dumps(data, indent=2)
    handle, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp',
                                         dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as file:
            file.write(text)
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                # Windows refuses while another program has the file open
                # for a moment, as a second copy of the application reading it.
                if attempt == 4:
                    raise
                time.sleep(0.02)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass
