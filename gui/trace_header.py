# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
Two small widgets of the CAN Trace's header and status line.

:class:`FunnelButton` is the "only the frames the search finds" button: a
funnel drawn as an outline in the button's text colour, sharp at any display
scaling, where a text character (⛉) read as a shield.

:class:`ElidedLabel` is a one-line text that may get narrower than its text,
cut with "…" and shown whole in its tooltip, so the Trace as a panel can be
made narrow; the room it asks for stays the same while its text changes, so
the panels beside the Trace do not move as the Trace steps through frames.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QLabel, QSizePolicy, QStyle, QStyleOptionToolButton, QStylePainter, QToolButton, QToolTip,
)

#: The funnel's outline in a unit square, y downwards: a wide rim on top,
#: sides running in to a short narrow spout whose end is cut at a slant.
FUNNEL_POINTS = (
    (0.06, 0.14),       # rim, left
    (0.94, 0.14),       # rim, right
    (0.58, 0.54),       # neck, right
    (0.58, 0.78),       # spout end, right (the higher)
    (0.42, 0.90),       # spout end, left (the lower)
    (0.42, 0.54),       # neck, left
)


def funnel_path(rect: QRectF) -> QPainterPath:
    """The funnel's outline, a closed path filling *rect*."""
    path = QPainterPath()
    points = [QPointF(rect.left() + x * rect.width(), rect.top() + y * rect.height())
              for x, y in FUNNEL_POINTS]
    path.moveTo(points[0])
    for point in points[1:]:
        path.lineTo(point)
    path.closeSubpath()
    return path


class FunnelButton(QToolButton):
    """A tool button that shows a funnel instead of a text or an icon. The
    funnel is painted as a path at paint time, so it is sharp at any scaling
    and takes the button's text colour of the moment: light and dark themes
    alike, on the accent while the button is on, and dimmed while it is
    disabled."""

    #: Drawn as the text of a copy of the button to learn its text colour.
    _SOLID = '█'

    _colour_key: tuple | None = None
    _colour = None

    def sizeHint(self) -> QSize:
        """The size of a tool button whose text is one symbol, as ▲ and ▼
        beside it are."""
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        option.toolButtonStyle = Qt.ToolButtonStyle.ToolButtonTextOnly
        option.text = '▲'
        metrics = self.fontMetrics()
        text = metrics.size(Qt.TextFlag.TextShowMnemonic, option.text)
        text.setWidth(text.width() + 2 * metrics.horizontalAdvance(' '))
        return self.style().sizeFromContents(QStyle.ContentsType.CT_ToolButton, option,
                                             text, self)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def funnel_rect(self) -> QRectF:
        """Where the funnel is drawn: a square of the button's icon size in
        its middle, a little smaller in a button too small for it."""
        icon = self.iconSize()
        side = min(icon.width(), icon.height(), self.width() - 4, self.height() - 4)
        return QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)

    def funnel_colour(self, option: QStyleOptionToolButton | None = None) -> QColor:
        """The colour the style draws this button's text in, in its state of
        the moment. Not always a colour of the palette: the Windows 11 style
        writes on its accent in black or white, whichever reads. So the
        button is drawn once, off screen, with a solid block for its text,
        and the block's middle read back; the palette's button text where
        nothing was drawn there (no font has the block)."""
        if option is None:
            option = QStyleOptionToolButton()
            self.initStyleOption(option)
        group = (QPalette.ColorGroup.Active if self.isEnabled()
                 else QPalette.ColorGroup.Disabled)
        fallback = self.palette().color(group, QPalette.ColorRole.ButtonText)
        key = (option.state.value, self.palette().cacheKey(), id(self.style()),
               option.rect.width(), option.rect.height(), fallback.rgba())
        if key != self._colour_key:
            probe = QStyleOptionToolButton(option)
            probe.text = self._SOLID
            probe.icon = QIcon()
            probe.toolButtonStyle = Qt.ToolButtonStyle.ToolButtonTextOnly
            image = QImage(max(1, option.rect.width()), max(1, option.rect.height()),
                           QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            self.style().drawComplexControl(QStyle.ComplexControl.CC_ToolButton, probe,
                                            painter, self)
            painter.end()
            middle = image.pixelColor(image.width() // 2, image.height() // 2)
            # Without the block (no font has it) the middle is the button's
            # own face, or nothing: neither is a text colour.
            plain = QImage(image.size(), image.format())
            plain.fill(Qt.GlobalColor.transparent)
            painter = QPainter(plain)
            probe.text = ''
            self.style().drawComplexControl(QStyle.ComplexControl.CC_ToolButton, probe,
                                            painter, self)
            painter.end()
            face = plain.pixelColor(plain.width() // 2, plain.height() // 2)
            drawn = middle.alpha() == 255 and middle.rgba() != face.rgba()
            self._colour = middle if drawn else fallback
            self._colour_key = key
        return QColor(self._colour)

    def paintEvent(self, event) -> None:
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        colour = self.funnel_colour(option)
        option.text = ''
        painter = QStylePainter(self)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ToolButton, option)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.funnel_rect()
        pen = QPen(colour, max(1.0, rect.width() / 11))
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(funnel_path(rect))


class ElidedLabel(QLabel):
    """A one-line label that can be narrower than its text: what does not
    fit is cut with "…", and the tooltip then shows the whole text.

    text() is always the whole text. Its size hint is at least the room
    set_room() gives it, so a text that changes length does not change the
    room it asks for; its minimum is a few characters, whatever the text.
    """

    def __init__(self, text: str = '', parent=None) -> None:
        super().__init__(text, parent)
        self._room = 0
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def set_room(self, width: int) -> None:
        """The width this label asks for whatever its text: that of the
        longest text it is expected to show."""
        if width != self._room:
            self._room = width
            self.updateGeometry()

    def room(self) -> int:
        return self._room

    def _text_room(self) -> int:
        """The width the text is drawn in."""
        margin = self.margin()
        return self.contentsRect().width() - 2 * margin

    def is_elided(self) -> bool:
        return self.fontMetrics().horizontalAdvance(self.text()) > self._text_room()

    def shown_text(self) -> str:
        """The text as drawn: cut with "…" when it does not fit."""
        return self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight,
                                             max(0, self._text_room()))

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(max(hint.width(), self._room), hint.height())

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        least = self.fontMetrics().horizontalAdvance('Wa…') + 2 * self.margin()
        return QSize(least, hint.height())

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        margin = self.margin()
        rect = self.contentsRect().adjusted(margin, margin, -margin, -margin)
        self.style().drawItemText(painter, rect, int(self.alignment()), self.palette(),
                                  self.isEnabled(), self.shown_text(), self.foregroundRole())

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip and not self.toolTip():
            if self.is_elided():
                QToolTip.showText(event.globalPos(), self.text(), self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)
