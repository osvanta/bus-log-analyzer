# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""Cooperative cancellation of a measurement load.

A load runs on a worker thread, and a thread cannot be stopped from outside.
What can be done is this: the owner sets a flag, and the worker and the
readers look at it between the steps of their work (between batches of
frames, windows of records, groups to decode) and stop at the next look by
raising :class:`LoadCancelled`. Nothing a cancelled load built is kept.

``LoadCancelled`` derives from ``BaseException``, not ``Exception``, on
purpose. A cancelled load is not a failed one: the readers catch
``Exception`` in several places to skip one channel or to fall back to a
slower path, and none of those may turn a cancel into a result.
"""

from __future__ import annotations

import threading


class LoadCancelled(BaseException):
    """The load was cancelled; nothing it has built is to be kept."""


class CancelToken:
    """A flag one thread sets and another polls between its steps."""

    __slots__ = ("_event",)

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Ask the work to stop; any thread may call this."""
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        """Raise :class:`LoadCancelled` once :meth:`cancel` was called."""
        if self._event.is_set():
            raise LoadCancelled


class _NeverCancelled(CancelToken):
    """The token of work nobody cancels: the readers' default."""

    __slots__ = ()

    def cancel(self) -> None:
        raise TypeError(
            "NOT_CANCELLED is shared by every reader; give the reader a token of its own"
        )


#: A reader's token until a load gives it one: never set, so check() is a no-op.
NOT_CANCELLED: CancelToken = _NeverCancelled()
