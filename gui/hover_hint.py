# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
A hint that a button is under the mouse: a lighter fill and a line under it.

The Windows 11 style marks a hovered button with a one-pixel outline, or with
a fill a shade lighter, which hardly shows on a dark row. The hint is a child
of the button that draws over it and lets every mouse event through. The
button itself is drawn as before and keeps its size, so nothing on the row
moves, and a button that is switched on stays in its own colour.

A greyed button shows no hint: it does nothing when clicked.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import QAbstractButton, QWidget

#: Of 255: how much of the text colour is laid over the button.
FILL_ALPHA = 36
#: The line under the button, and how round the fill's corners are.
LINE_HEIGHT = 2
RADIUS = 4.0


class HoverHint(QWidget):
    """Drawn over a button while the mouse is on it and it can be clicked."""

    def __init__(self, button: QAbstractButton) -> None:
        super().__init__(button)
        self._button = button
        self._over = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setGeometry(button.rect())
        button.installEventFilter(self)
        self.raise_()
        self.show()

    def shown(self) -> bool:
        """Whether the hint is drawn now."""
        return self._over and self._button.isEnabled()

    def line_color(self) -> QColor:
        """The accent colour; on a button that is switched on, which is drawn
        in the accent colour itself, the text colour."""
        palette = self._button.palette()
        if self._switched_on():
            return palette.color(QPalette.ColorRole.ButtonText)
        return palette.color(QPalette.ColorRole.Accent)

    def _switched_on(self) -> bool:
        return self._button.isCheckable() and self._button.isChecked()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._button:
            kind = event.type()
            if kind == QEvent.Type.Resize:
                self.setGeometry(self._button.rect())
            elif kind == QEvent.Type.Enter:
                self._set_over(True)
            elif kind in (QEvent.Type.Leave, QEvent.Type.Hide):
                # A hidden button gets no Leave: it may be shown again
                # somewhere else, away from the mouse.
                self._set_over(False)
        return False

    def _set_over(self, over: bool) -> None:
        if over != self._over:
            self._over = over
            self.update()

    def paintEvent(self, event) -> None:
        if not self.shown():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        area = QRectF(self.rect())
        if not self._switched_on():
            # A button that is switched on is filled with the accent colour,
            # which a lighter layer would grey.
            fill = QColor(self._button.palette().color(QPalette.ColorRole.ButtonText))
            fill.setAlpha(FILL_ALPHA)
            painter.setBrush(fill)
            painter.drawRoundedRect(area, RADIUS, RADIUS)
        painter.setBrush(self.line_color())
        line = QRectF(area.left() + RADIUS / 2, area.bottom() - LINE_HEIGHT,
                      area.width() - RADIUS, LINE_HEIGHT)
        painter.drawRoundedRect(line, LINE_HEIGHT / 2, LINE_HEIGHT / 2)


def hover_hint(button: QAbstractButton) -> HoverHint | None:
    """The button's hint, if it has one."""
    return button.findChild(HoverHint, options=Qt.FindChildOption.FindDirectChildrenOnly)


def add_hover_hint(button: QAbstractButton) -> HoverHint:
    """Give button its hint; a button that has one keeps it."""
    return hover_hint(button) or HoverHint(button)
