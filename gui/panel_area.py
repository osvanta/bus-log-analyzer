# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
Panels side by side in one plot tab.

A plot tab shows its time plot and, beside or below it, the views opened from
Views ▾: the XY plot, the Table and the CAN Trace. Each of them is a panel,
the time plot too. Splitters tile the panels, and panels put in one place
share it as tabs. A panel can fill the tab (maximise) and give the room back
(restore), close and open again where it was, and move into a window of its
own, on a second monitor say, and dock back where it came from.

Each place is drawn as a card: a thin rounded outline in the plot tabs'
colour, a little room inside it, and an even gap between one card and the
next, where the splitters are dragged. A panel's own header row is a
HeaderBand across the top of its card. Card draws the same card round a
widget beside the panels: the signal table, level with the time plot's card.

A panel's title is drawn as the plot tabs are (gui.tab_drawing). Panels
sharing a place show their titles as a row of tabs, which are how you switch
between them, with the place's buttons at the row's right end. A title row
costs room, as a window's caption would, so a panel alone in its place has
none: it hands over its own header, and its maximise, undock and close
(PanelButtons) stand at that header's right end, always in view, beside the
label it hands over for its name. A panel without a header of its own shows
its title row instead. A panel alone in the whole tab shows neither, so a tab
with only its time plot looks as it always did.

describe() gives the arrangement as a configuration keeps it, and
restore_layout() puts it back. Sizes are kept as fractions of the room, so an
arrangement made on a large screen fits a small one.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.edge_tab import _mix
from gui.tab_drawing import _OUTLINE, STRIP_INDENT, TAB_HEIGHT, TabBar, _NameEditor, _TabStrip

SIDES = ('left', 'right', 'top', 'bottom')

#: A title's buttons, and a panel's own: their size, the room between them
#: and after the last.
STRIP_BUTTON_SIZE = 20
_STRIP_SPACING = 1
_STRIP_RIGHT = 2
#: A place's card: its outline's rounding, how far inside its edge the panel
#: starts (the 1-px outline and the room inside it), and the gap between
#: two cards, where the splitter between them is dragged.
CARD_RADIUS = 6
CARD_INSET = 3
GUTTER = 6
#: A header band's shade off the card, and its hairline's.
_BAND = 0.05
_BAND_LINE = _OUTLINE * 0.5

# How a place shows its title.
ROW = 'row'          # a title row above the panel, always
OWN = 'own'          # none: the panel's own header has its buttons
NONE = 'none'        # none: the panel is alone in the tab


@dataclass
class _Panel:
    key: str
    title: str
    widget: QWidget
    closable: bool
    floatable: bool
    # Where the panel goes when opened again: {'with': key}, {'beside': key,
    # 'side': side, 'share': fraction}, or {'edge': side, 'share': fraction}.
    # A home beside several places at once, along the foot of a row of them
    # say, names all their panels as well: 'span': [key, ...].
    home: dict = field(default_factory=dict)
    name_label: QLabel | None = None
    window: PanelWindow | None = None
    # The panel's own window as it was last left, for the next time.
    window_rect: QRect | None = None
    # Renames the panel: from its menu, or a double-click on its name.
    rename: Callable[[], None] | None = None
    # Opens the panel's settings under the button given: its title's gear.
    settings: Callable[[QWidget], None] | None = None
    # The panel's own gear, in its own row: shown while its title is not.
    settings_button: QWidget | None = None
    # Deletes the panel for good (a view the user added): from its menu.
    delete: Callable[[], None] | None = None
    # The panel's own header, and its buttons at the header's right end.
    header: QWidget | None = None
    buttons: PanelButtons | None = None


def _horizontal(side: str) -> bool:
    return side in ('left', 'right')


def _orientation(side: str) -> Qt.Orientation:
    return Qt.Orientation.Horizontal if _horizontal(side) else Qt.Orientation.Vertical


def _first(side: str) -> bool:
    return side in ('left', 'top')


class _Gutter(QSplitterHandle):
    """The gap between two cards: nothing drawn, dragged to resize them."""

    def paintEvent(self, event) -> None:
        pass


class _Splitter(QSplitter):
    def createHandle(self) -> QSplitterHandle:
        return _Gutter(self.orientation(), self)


def _new_splitter(orientation: Qt.Orientation) -> QSplitter:
    splitter = _Splitter(orientation)
    splitter.setChildrenCollapsible(False)
    splitter.setHandleWidth(GUTTER)
    return splitter


def gutter_splitter(orientation: Qt.Orientation) -> QSplitter:
    """A splitter whose handle is the gap between two cards, as between the
    panels: GUTTER wide, drawn as nothing, dragged to resize them. The
    signal table and the plots beside it are split by one."""
    return _new_splitter(orientation)


class HeaderBand(QWidget):
    """A panel's header: a band across the top of its card, at least as high
    as a title, a shade off the card, with a hairline under it. Its row holds
    the panel's name, a dim reading and the panel's controls."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(TAB_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event) -> None:
        palette = self.palette()
        window = palette.color(QPalette.ColorRole.Window)
        text = palette.color(QPalette.ColorRole.WindowText)
        painter = QPainter(self)
        painter.fillRect(self.rect(), _mix(window, text, _BAND))
        painter.fillRect(0, self.height() - 1, self.width(), 1, _mix(window, text, _BAND_LINE))
        painter.end()


def _fractions(sizes: list[int]) -> list[float]:
    total = sum(sizes)
    if total <= 0:
        return [round(1 / len(sizes), 4)] * len(sizes) if sizes else []
    return [round(size / total, 4) for size in sizes]


def _weights(fractions: list[float]) -> list[int]:
    """Splitter sizes from fractions. setSizes() keeps their proportions, so
    they need not add up to the splitter's size, which a hidden one lacks."""
    return [max(1, int(round(fraction * 10000))) for fraction in fractions]


class _StripButton(QAbstractButton):
    """A small button at the right end of a title: maximise, restore, own
    window or close. Drawn in the title's colours, round under the mouse,
    like a tab's "x"."""

    SIZE = STRIP_BUTTON_SIZE
    TIPS = {'settings': 'Settings',
            'maximise': 'Maximise: fill the tab (Ctrl+Shift+Enter)',
            'restore': 'Restore: give the room back (Ctrl+Shift+Enter)',
            'undock': 'Undock: move this panel into a window of its own',
            'dock': 'Dock back: put this panel back in its place in the tab',
            'close': 'Close this panel (Ctrl+F4)'}

    def __init__(self, kind: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.set_kind(kind)

    def set_kind(self, kind: str) -> None:
        self.kind = kind
        self.setToolTip(self.TIPS[kind])
        self.setAccessibleName(self.TIPS[kind].split(':')[0].split(' (')[0])
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(self.SIZE, self.SIZE)

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event) -> None:
        palette = self.palette()
        window = palette.color(QPalette.ColorRole.Window)
        text = palette.color(QPalette.ColorRole.WindowText)
        hovered = self.underMouse() or self.isDown()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_mix(window, text, 0.28 if self.isDown() else 0.16))
            painter.drawRoundedRect(area, 4, 4)
        pen = QPen(QColor(text) if hovered else _mix(window, text, 0.62), 1.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        c = area.center()
        if self.kind == 'settings':
            # A gear: a hub, a ring and eight teeth.
            painter.drawEllipse(c, 1.6, 1.6)
            painter.drawEllipse(c, 4.2, 4.2)
            pen.setWidthF(2.0)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            for step in range(8):
                angle = step * math.pi / 4
                dx, dy = math.cos(angle), math.sin(angle)
                painter.drawLine(QPointF(c.x() + 4.2 * dx, c.y() + 4.2 * dy),
                                 QPointF(c.x() + 6.4 * dx, c.y() + 6.4 * dy))
        elif self.kind == 'maximise':
            painter.drawRoundedRect(QRectF(c.x() - 4.5, c.y() - 4.5, 9, 9), 1, 1)
        elif self.kind == 'restore':
            painter.drawRoundedRect(QRectF(c.x() - 4.5, c.y() - 2.5, 7, 7), 1, 1)
            painter.drawPolyline([QPointF(c.x() - 2.5, c.y() - 2.5), QPointF(c.x() - 2.5, c.y() - 4.5),
                                  QPointF(c.x() + 4.5, c.y() - 4.5), QPointF(c.x() + 4.5, c.y() + 2.5),
                                  QPointF(c.x() + 2.5, c.y() + 2.5)])
        elif self.kind == 'undock':
            # A box with an arrow leaving it, up and right.
            painter.drawRoundedRect(QRectF(c.x() - 4.5, c.y() - 1.5, 6, 6), 1, 1)
            painter.drawPolyline([QPointF(c.x() - 1, c.y() - 4.5), QPointF(c.x() + 4.5, c.y() - 4.5),
                                  QPointF(c.x() + 4.5, c.y() + 1)])
            painter.drawLine(QPointF(c.x() + 4.5, c.y() - 4.5), QPointF(c.x(), c.y()))
        elif self.kind == 'dock':
            # The same box with the arrow coming back into it.
            painter.drawRoundedRect(QRectF(c.x() - 4.5, c.y() - 1.5, 6, 6), 1, 1)
            painter.drawLine(QPointF(c.x() + 4.5, c.y() - 4.5), QPointF(c.x() - 1, c.y() + 1))
            painter.drawPolyline([QPointF(c.x() - 1, c.y() - 3), QPointF(c.x() - 1, c.y() + 1),
                                  QPointF(c.x() + 3, c.y() + 1)])
        else:
            arm = 3.5
            painter.drawLine(QPointF(c.x() - arm, c.y() - arm), QPointF(c.x() + arm, c.y() + arm))
            painter.drawLine(QPointF(c.x() - arm, c.y() + arm), QPointF(c.x() + arm, c.y() - arm))


class _GroupStrip(_TabStrip):
    """A place's title: its tabs, drawn as the plot tabs are, and its
    buttons."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedHeight(TAB_HEIGHT)


class PanelButtons(QWidget):
    """A panel's maximise (restore while it fills the tab), undock (dock
    back in its own window) and close, at the right end of its own header:
    in view whenever the panel shows no title row. A right-click opens the
    panel's menu."""

    def __init__(self, area: PanelArea, key: str) -> None:
        super().__init__()
        self.key = key
        self.max_button = _StripButton('maximise', self)
        self.window_button = _StripButton('undock', self)
        self.close_button = _StripButton('close', self)
        self.max_button.clicked.connect(lambda: area.maximise(key))
        self.window_button.clicked.connect(lambda: area.move_panel(key))
        self.close_button.clicked.connect(lambda: area.close_panel(key, user=True))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, _STRIP_RIGHT, 0)
        row.setSpacing(_STRIP_SPACING)
        for button in (self.max_button, self.window_button, self.close_button):
            row.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(
            lambda pos: area.show_panel_menu(key, self.mapToGlobal(pos)))

    def show_for(self, panel: _Panel, maximised: bool) -> None:
        """The buttons *panel* has where it is now."""
        in_window = panel.window is not None
        self.max_button.set_kind('restore' if maximised else 'maximise')
        self.max_button.setVisible(not in_window)
        self.window_button.set_kind('dock' if in_window else 'undock')
        self.window_button.setVisible(panel.floatable)
        self.close_button.setVisible(panel.closable)


def card_outline_color(widget: QWidget) -> QColor:
    """A card's outline colour in *widget*'s palette: the plot tabs' colour."""
    palette = widget.palette()
    return _mix(palette.color(QPalette.ColorRole.Window),
                palette.color(QPalette.ColorRole.WindowText), _OUTLINE)


def paint_card(widget: QWidget) -> None:
    """Draw *widget* as a card: a thin rounded outline along its edge."""
    painter = QPainter(widget)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(card_outline_color(widget), 1)
    pen.setCosmetic(True)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(QRectF(widget.rect()).adjusted(0.5, 0.5, -0.5, -0.5),
                            CARD_RADIUS, CARD_RADIUS)
    painter.end()


class Card(QWidget):
    """A card as the panels' places are drawn, for a widget beside them: the
    same outline, and its content as far inside it. Its layout, content,
    takes the widgets."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.content = QVBoxLayout(self)
        self.content.setContentsMargins(CARD_INSET, CARD_INSET, CARD_INSET, CARD_INSET)
        self.content.setSpacing(0)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        paint_card(self)


class PanelGroup(QWidget):
    """One place in the tab: one panel, or several shown one at a time
    under their tabs, drawn as a card."""

    def __init__(self, area: PanelArea, in_window: bool = False) -> None:
        super().__init__()
        self._area = area
        self.in_window = in_window
        self._keys: list[str] = []
        self._mode = NONE

        self.strip = _GroupStrip(self)
        self.bar = TabBar(close_tip='Close panel')
        self.bar.setExpanding(False)
        self.bar.setUsesScrollButtons(True)
        self.bar.setElideMode(Qt.TextElideMode.ElideRight)
        self.bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.bar.currentChanged.connect(self._show_index)
        self.bar.tabCloseRequested.connect(lambda index: self._area.close_panel(self._keys[index], user=True))
        self.bar.customContextMenuRequested.connect(self._bar_menu)
        self.bar.tabBarDoubleClicked.connect(
            lambda index: self._area.rename(self._keys[index]) if 0 <= index < len(self._keys)
            else None)
        self.settings_button = _StripButton('settings', self.strip)
        self.max_button = _StripButton('maximise', self.strip)
        # Undock in the tab, Dock back in the panel's own window: ✕ closes
        # in both, so moving a panel and closing it are never one button.
        self.window_button = _StripButton('dock' if in_window else 'undock', self.strip)
        self.close_button = _StripButton('close', self.strip)
        self.settings_button.clicked.connect(
            lambda: self._area.open_settings(self.current(), self.settings_button))
        self.max_button.clicked.connect(lambda: self._area.maximise(self.current()))
        self.window_button.clicked.connect(self._move)
        self.close_button.clicked.connect(lambda: self._area.close_panel(self.current(), user=True))
        row = QHBoxLayout(self.strip)
        row.setContentsMargins(STRIP_INDENT, 0, _STRIP_RIGHT, 0)
        row.setSpacing(_STRIP_SPACING)
        row.addWidget(self.bar, 0, Qt.AlignmentFlag.AlignBottom)
        row.addStretch(1)
        for button in (self.settings_button, self.max_button, self.window_button,
                       self.close_button):
            row.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.strip.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.strip.customContextMenuRequested.connect(
            lambda pos: self._area.show_panel_menu(self.current(), self.strip.mapToGlobal(pos)))

        self.stack = QStackedWidget()
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(CARD_INSET, CARD_INSET, CARD_INSET, CARD_INSET)
        self._layout.setSpacing(0)
        self._layout.addWidget(self.stack)
        self.strip.hide()

    # ── Its panels ───────────────────────────────────────────────────────

    def keys(self) -> list[str]:
        return list(self._keys)

    def current(self) -> str | None:
        index = self.bar.currentIndex()
        return self._keys[index] if 0 <= index < len(self._keys) else None

    def add(self, key: str, widget: QWidget, title: str) -> None:
        self._keys.append(key)
        self.stack.addWidget(widget)
        self.bar.blockSignals(True)
        try:
            self.bar.addTab(title)
        finally:
            self.bar.blockSignals(False)
        widget.show()
        self.set_current(key)

    def take(self, key: str) -> None:
        """Take a panel out; its widget is the caller's to place."""
        index = self._keys.index(key)
        widget = self.stack.widget(index)
        self._keys.pop(index)
        self.stack.removeWidget(widget)
        self.bar.blockSignals(True)
        try:
            self.bar.removeTab(index)
        finally:
            self.bar.blockSignals(False)
        if self._keys:
            self._show_index(self.bar.currentIndex())

    def set_current(self, key: str) -> None:
        index = self._keys.index(key)
        self.bar.setCurrentIndex(index)
        self._show_index(index)

    def set_title(self, key: str, title: str) -> None:
        self.bar.setTabText(self._keys.index(key), title)

    def _show_index(self, index: int) -> None:
        if 0 <= index < self.stack.count():
            self.stack.setCurrentIndex(index)
        self.update_buttons()

    # ── Its title ────────────────────────────────────────────────────────

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        """Show the title as a row above the panel (ROW), or not at all:
        the panel's own header has its buttons (OWN), or it is alone in the
        tab (NONE)."""
        if mode != self._mode:
            if self._mode == ROW:
                self._layout.removeWidget(self.strip)
            self._mode = mode
            if mode == ROW:
                self._layout.insertWidget(0, self.strip)
                self.strip.show()
            else:
                self.strip.hide()
        self.bar.setTabsClosable(len(self._keys) > 1)
        self.update_buttons()

    def outline_color(self) -> QColor:
        return card_outline_color(self)

    def paintEvent(self, event) -> None:
        # The card: a thin rounded outline in the plot tabs' colour.
        paint_card(self)

    def update_buttons(self) -> None:
        key = self.current()
        panel = self._area.panel(key) if key else None
        if panel is None:
            return
        self.settings_button.setVisible(panel.settings is not None)
        self.max_button.set_kind('restore' if self._area.maximised() == key else 'maximise')
        self.max_button.setVisible(not self.in_window)
        self.window_button.setVisible(panel.floatable)
        self.close_button.setVisible(panel.closable)

    def _move(self) -> None:
        """Undock the panel shown, or, in its own window, dock it back."""
        key = self.current()
        if key is None:
            return
        if self.in_window:
            self._area.dock(key)
        else:
            self._area.float_panel(key)

    def _bar_menu(self, pos: QPoint) -> None:
        index = self.bar.tabAt(pos)
        key = self._keys[index] if 0 <= index < len(self._keys) else self.current()
        self._area.show_panel_menu(key, self.bar.mapToGlobal(pos))


class PanelWindow(QWidget):
    """A panel in a window of its own. Owned by the main window, it stays in
    front of it and goes with it. Its title row has Dock back, which puts the
    panel back in its place in the tab, and ✕, which closes the panel.
    Closing the window by its frame docks the panel back: nothing is lost."""

    def __init__(self, area: PanelArea, key: str) -> None:
        super().__init__(area.window(), Qt.WindowType.Window)
        self._area = area
        self.key = key
        self._docking = False
        self.group = PanelGroup(area, in_window=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.group)

    def closeEvent(self, event) -> None:
        if self._docking:
            super().closeEvent(event)
            return
        event.ignore()
        self._area.dock(self.key)


class PanelArea(QWidget):
    """The panels of one plot tab, tiled by splitters."""

    #: The user closed a panel: by its ✕, its menu, or Ctrl+F4. Its key.
    panelClosed = Signal(str)
    #: A panel opened, closed, moved into its own window or docked back.
    panelsChanged = Signal()
    #: The user renamed a panel by edit_title(): its key and new title.
    panelRenamed = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._panels: dict[str, _Panel] = {}
        self._closed: list[str] = []        # the last closed, last
        self._maximised: str | None = None
        self._hidden: list[QWidget] = []
        self._saved_sizes: dict[QSplitter, list[int]] = {}
        # The fractions a restored layout gave each splitter, described back
        # as given until the user drags it or the places change. Measured
        # again in whole pixels they would differ in the last digit, and a
        # configuration opened and closed unchanged would ask to be saved.
        self._given: dict[QSplitter, list[float]] = {}
        # Where panels not here yet go once they are: from a restored layout.
        self._layout_homes: dict[str, dict] = {}
        #: The title of a panel's own window, from the panel's: set by the
        #: owner to name the plot tab too.
        self.window_title: Callable[[str], str] = lambda title: title

        self._root = _new_splitter(Qt.Orientation.Horizontal)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._root)


    # ── Panels ───────────────────────────────────────────────────────────

    def add(self, key: str, widget: QWidget, title: str, *, closable: bool = True,
            floatable: bool = True, home: dict | None = None,
            name_label: QLabel | None = None,
            rename: Callable[[], None] | None = None,
            settings: Callable[[QWidget], None] | None = None,
            settings_button: QWidget | None = None,
            delete: Callable[[], None] | None = None,
            header: QWidget | None = None) -> None:
        """Make a panel of widget, closed until open_panel() unless it is the first.
        home says where it opens; a restored layout's place wins. rename, if
        given, renames it: offered in its menu and by a double-click on its
        name (edit_title() edits it in place). settings, if given, opens its
        settings under a gear in its title, just left of the title's other
        buttons; settings_button is its own gear, in its own header, shown
        while its title is not. delete, if given, deletes it for good,
        offered in its menu below Close. header, if given, is the panel's own
        header, laid out in a row: its buttons are put at the row's right end,
        and a right-click on it opens its menu. A panel without one shows its
        title row wherever it is not alone in the tab."""
        panel = _Panel(key, title, widget, closable, floatable,
                       dict(self._layout_homes.pop(key, None) or home or {'edge': 'right'}),
                       name_label, rename=rename, settings=settings,
                       settings_button=settings_button, delete=delete)
        self._panels[key] = panel
        if name_label is not None:
            name_label.setText(title)
            if rename is not None:
                name_label.setToolTip('Double-click to rename')
                name_label.installEventFilter(self)
        if header is not None and header.layout() is not None:
            panel.header = header
            panel.buttons = PanelButtons(self, key)
            panel.buttons.hide()
            header.layout().addWidget(panel.buttons, 0, Qt.AlignmentFlag.AlignVCenter)
            if header.contextMenuPolicy() == Qt.ContextMenuPolicy.DefaultContextMenu:
                header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                header.customContextMenuRequested.connect(
                    lambda pos: self.show_panel_menu(key, header.mapToGlobal(pos)))
        widget.setParent(self)
        widget.hide()
        if not self._groups():
            self.open_panel(key)
        else:
            self._refresh()

    def remove(self, key: str) -> QWidget | None:
        """Forget a panel and give its widget back, out of the tab."""
        panel = self._panels.get(key)
        if panel is None:
            return None
        if self.is_open(key):
            self.close_panel(key)
        if key in self._closed:
            self._closed.remove(key)
        del self._panels[key]
        if panel.buttons is not None:
            panel.buttons.setParent(None)
            panel.buttons.deleteLater()
        panel.widget.setParent(None)
        self._refresh()
        return panel.widget

    def panel(self, key: str) -> _Panel | None:
        return self._panels.get(key)

    def keys(self) -> list[str]:
        return list(self._panels)

    def title(self, key: str) -> str:
        return self._panels[key].title

    def set_title(self, key: str, title: str) -> None:
        panel = self._panels[key]
        panel.title = title
        group = self._group_of(key) or (panel.window.group if panel.window else None)
        if group is not None:
            group.set_title(key, title)
        if panel.window is not None:
            panel.window.setWindowTitle(self.window_title(title))
        if panel.name_label is not None:
            panel.name_label.setText(title)

    # ── Names ────────────────────────────────────────────────────────────

    def open_settings(self, key: str | None, anchor: QWidget | None = None) -> None:
        """Open a panel's settings, under anchor if given."""
        panel = self._panels.get(key) if key else None
        if panel is not None and panel.settings is not None:
            panel.settings(anchor)

    def rename(self, key: str) -> None:
        """Rename a panel as its owner asked to, if it can be."""
        panel = self._panels.get(key)
        if panel is not None and panel.rename is not None:
            panel.rename()

    def edit_title(self, key: str, max_length: int = 40) -> None:
        """Edit a panel's title in place, over its name or its tab: Enter
        keeps it, Escape does not. panelRenamed says what it became."""
        panel = self._panels.get(key)
        if panel is None:
            return
        label = panel.name_label
        if label is not None and label.isVisible():
            parent, rect = label, label.rect()
        else:
            group = self._group_of(key) or (panel.window.group if panel.window else None)
            if group is None or not group.strip.isVisible():
                return
            bar = group.bar
            parent, rect = bar, bar.tabRect(group.keys().index(key))
        editor = _NameEditor(parent)
        editor.setMaxLength(max_length)
        editor.setText(panel.title)
        editor.selectAll()
        editor.setGeometry(rect.x(), rect.y(), max(rect.width(), 140), rect.height())

        def finish(keep: bool) -> None:
            name = ' '.join(editor.text().split())[:max_length]
            editor.hide()
            editor.deleteLater()
            if keep and name and name != panel.title and key in self._panels:
                self.set_title(key, name)
                self.panelRenamed.emit(key, name)

        editor.done.connect(finish)
        editor.show()
        editor.setFocus()

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonDblClick:
            for key, panel in self._panels.items():
                if panel.name_label is watched:
                    self.rename(key)
                    return True
        return super().eventFilter(watched, event)

    def is_open(self, key: str) -> bool:
        panel = self._panels.get(key)
        return panel is not None and (panel.window is not None or self._group_of(key) is not None)

    def is_floating(self, key: str) -> bool:
        panel = self._panels.get(key)
        return panel is not None and panel.window is not None

    def has_windows(self) -> bool:
        return any(panel.window is not None for panel in self._panels.values())

    def open_panel(self, key: str) -> None:
        """Show a panel where it was last, or where it belongs."""
        panel = self._panels[key]
        if self.is_open(key):
            return
        self.restore()
        if key in self._closed:
            self._closed.remove(key)
        home = panel.home or {}
        beside = self._group_of(home.get('with')) if home.get('with') else None
        if beside is not None:
            beside.add(key, panel.widget, panel.title)
        else:
            group = self._new_group(key)
            side = home.get('side') if home.get('side') in SIDES else 'right'
            share = home.get('share')
            share = min(max(float(share), 0.05), 0.95) if isinstance(share, (int, float)) else 0.4
            target = self._neighbour(home, side) if self._groups(but=group) else None
            if not self._groups(but=group):
                self._root.addWidget(group)
            elif target is self._root:
                # Beside every place there is: along that edge of the tab.
                self._add_at_edge(group, side, share)
            elif target is not None:
                whole = home.get('whole')
                self._split_beside(target, group, side, share,
                                   whole if isinstance(whole, (int, float)) and 0 < whole < 1 else None)
            else:
                edge = home.get('edge') if home.get('edge') in SIDES else 'right'
                self._add_at_edge(group, edge, share)
        self._refresh()
        self.panelsChanged.emit()

    def close_panel(self, key: str, user: bool = False) -> None:
        """Close a panel; open_panel() brings it back where it was."""
        panel = self._panels.get(key)
        if panel is None or not self.is_open(key):
            return
        if user and not panel.closable:
            return
        if panel.window is not None:
            self._end_window(panel)
        else:
            self.restore()
            panel.home = self._home_of(key)
            self._take_out(key)
        self._closed.append(key)
        self._refresh()
        self.panelsChanged.emit()
        if user:
            self.panelClosed.emit(key)

    def reopen_last(self) -> str | None:
        """Open the panel closed last; its key, or None."""
        while self._closed:
            key = self._closed[-1]
            if key in self._panels:
                self.open_panel(key)
                return key
            self._closed.pop()
        return None

    def closed_keys(self) -> list[str]:
        return [key for key in self._closed if key in self._panels]

    # ── Maximise, restore ────────────────────────────────────────────────

    def maximised(self) -> str | None:
        return self._maximised

    def maximise(self, key: str | None) -> None:
        """Let a panel fill the tab, or, if it does, give the room back."""
        if key is None:
            return
        if self._maximised == key:
            self.restore()
            return
        self.restore()
        group = self._group_of(key)
        if group is None or len(self._groups()) < 2:
            return
        group.set_current(key)
        # Hidden panels have no size: describe() takes these meanwhile.
        self._saved_sizes = {splitter: splitter.sizes() for splitter in self._splitters()}
        self._hidden = []
        widget: QWidget = group
        while widget is not self._root:
            parent = widget.parentWidget()
            for index in range(parent.count()):
                other = parent.widget(index)
                if other is not widget and not other.isHidden():
                    other.hide()
                    self._hidden.append(other)
            widget = parent
        self._maximised = key
        self._refresh()

    def restore(self) -> None:
        if self._maximised is None:
            return
        self._maximised = None
        # Shown again, they take their sizes back: a splitter keeps them.
        for widget in self._hidden:
            widget.show()
        self._hidden, self._saved_sizes = [], {}
        self._refresh()

    # ── A window of its own ──────────────────────────────────────────────

    def float_panel(self, key: str | None, rect: QRect | None = None) -> None:
        """Move a panel into a window of its own."""
        panel = self._panels.get(key) if key else None
        if panel is None or panel.window is not None or not panel.floatable:
            return
        if self.is_open(key):
            self.restore()
            size = self._group_of(key).size()
            panel.home = self._home_of(key)
            self._take_out(key)
        else:
            # Straight from closed, as a configuration's window: the places
            # in the tab stay as they are.
            size = QSize(480, 320)
            if key in self._closed:
                self._closed.remove(key)
        window = PanelWindow(self, key)
        window.group.add(key, panel.widget, panel.title)
        # Its own header holds Dock back and ✕, the window's caption names
        # it; without a header of its own, its title row does both.
        window.group.set_mode(OWN if panel.buttons is not None else ROW)
        window.setWindowTitle(self.window_title(panel.title))
        panel.window = window
        window.setGeometry(rect or panel.window_rect or self._new_window_rect(size))
        window.show()
        window.raise_()
        self._refresh()
        self.panelsChanged.emit()

    def move_panel(self, key: str) -> None:
        """Undock a panel into a window of its own, or dock it back."""
        panel = self._panels.get(key)
        if panel is not None:
            if panel.window is not None:
                self.dock(key)
            else:
                self.float_panel(key)

    def dock(self, key: str) -> None:
        """Put a panel in its own window back where it came from."""
        panel = self._panels.get(key)
        if panel is None or panel.window is None:
            return
        self._end_window(panel)
        self.open_panel(key)

    def dock_all(self) -> None:
        for key, panel in list(self._panels.items()):
            if panel.window is not None:
                self.dock(key)

    def _end_window(self, panel: _Panel) -> None:
        window = panel.window
        panel.window = None
        panel.window_rect = window.geometry()
        window.group.take(panel.key)
        panel.widget.setParent(self)
        panel.widget.hide()
        window._docking = True
        window.close()
        window.deleteLater()

    def _new_window_rect(self, size: QSize) -> QRect:
        size = QSize(max(size.width(), 420), max(size.height(), 280))
        corner = self.mapToGlobal(QPoint(self.width() // 4, self.height() // 6))
        rect = QRect(corner, size)
        screen = QGuiApplication.screenAt(corner) or QGuiApplication.primaryScreen()
        if screen is not None:
            room = screen.availableGeometry()
            rect.moveLeft(max(room.left(), min(rect.left(), room.right() - rect.width())))
            rect.moveTop(max(room.top(), min(rect.top(), room.bottom() - rect.height())))
        return rect

    # ── Menu ─────────────────────────────────────────────────────────────

    def panel_menu(self, key: str | None) -> QMenu:
        menu = QMenu(self)
        panel = self._panels.get(key) if key else None
        if panel is None:
            return menu
        if panel.window is None:
            menu.addAction('Restore' if self._maximised == key else 'Maximise',
                           lambda: self.maximise(key)).setEnabled(len(self._groups()) > 1)
        if panel.floatable:
            if panel.window is None:
                menu.addAction('Undock', lambda: self.float_panel(key))
            else:
                menu.addAction('Dock back', lambda: self.dock(key))
        if panel.settings is not None:
            menu.addAction('Settings…', lambda: self.open_settings(key))
        if panel.rename is not None:
            menu.addAction('Rename…', lambda: self.rename(key))
        menu.addSeparator()
        menu.addAction('Close', lambda: self.close_panel(key, user=True)).setEnabled(panel.closable)
        if panel.delete is not None:
            menu.addAction('Delete', panel.delete).setToolTip(
                'Delete it for good: unlike Close, it is not kept to open again')
        return menu

    def show_panel_menu(self, key: str | None, at: QPoint) -> None:
        if key is None:
            return
        menu = self.panel_menu(key)
        try:
            menu.exec(at)
        finally:
            menu.deleteLater()

    # ── The keyboard ─────────────────────────────────────────────────────

    def key_of(self, widget: QWidget | None) -> str | None:
        """The panel a widget is in, if it is in one of these."""
        widgets = {id(panel.widget): key for key, panel in self._panels.items()}
        while widget is not None:
            if id(widget) in widgets:
                return widgets[id(widget)]
            widget = widget.parentWidget()
        return None

    def focused_key(self) -> str | None:
        return self.key_of(QApplication.focusWidget())

    # ── A configuration ──────────────────────────────────────────────────

    def describe(self) -> dict:
        """The arrangement: the tree of places with their sizes as
        fractions, and the panels in windows of their own."""
        # A tab with one place is that place, not a split of one.
        top = self._root.widget(0) if self._root.count() == 1 else self._root
        layout = {'tree': self._describe(top)}
        windows = []
        for key, panel in self._panels.items():
            if panel.window is None:
                continue
            rect = panel.window.geometry()
            screen = panel.window.screen()
            entry = {'panels': [key], 'rect': [rect.x(), rect.y(), rect.width(), rect.height()]}
            if screen is not None:
                entry['screen'] = screen.name()
            windows.append(entry)
        if windows:
            layout['windows'] = windows
        return layout

    def _describe(self, widget: QWidget) -> dict:
        if isinstance(widget, PanelGroup):
            return {'panels': widget.keys(), 'current': widget.current()}
        sizes = self._saved_sizes.get(widget) or widget.sizes()
        given = self._given.get(widget)
        return {'split': 'row' if widget.orientation() == Qt.Orientation.Horizontal else 'column',
                'sizes': given if given is not None and len(given) == widget.count()
                else _fractions(sizes),
                'children': [self._describe(widget.widget(index)) for index in range(widget.count())]}

    def restore_layout(self, layout: dict) -> None:
        """Arrange the panels as describe() gave them. Panels it names that
        are not here yet go to their place once they come; panels it does not
        name stay closed, but one that cannot close stays open."""
        layout = clean_layout(layout)
        if layout is None:
            return
        self.restore()
        self.dock_all()
        for key in list(self._panels):
            if self.is_open(key):
                self._take_out(key)
        self._closed = []
        tree = layout['tree']
        built = self._build(tree)
        if built is not None:
            if isinstance(built, QSplitter):
                self._replace_root(built)
            else:
                self._root.addWidget(built)
        for key, panel in self._panels.items():
            if not self.is_open(key):
                place = self._home_from_tree(tree, key)
                if place:
                    panel.home = place
                if not panel.closable:
                    self.open_panel(key)
                else:
                    self._closed.append(key)
        self._layout_homes = {key: home for key in _tree_keys(tree)
                              if key not in self._panels
                              and (home := self._home_from_tree(tree, key))}
        for entry in layout.get('windows') or []:
            self._restore_window(entry)
        self._refresh()
        self.panelsChanged.emit()

    def _restore_window(self, entry) -> None:
        if not isinstance(entry, dict):
            return
        keys = [key for key in entry.get('panels') or [] if key in self._panels]
        rect = entry.get('rect')
        if not keys or not (isinstance(rect, list) and len(rect) == 4):
            return
        rect = QRect(*[int(value) for value in rect])
        screens = QGuiApplication.screens()
        named = [screen for screen in screens if screen.name() == entry.get('screen')]
        on = [screen for screen in (named or screens)
              if screen.availableGeometry().intersects(rect)]
        key = keys[0]
        if on:
            self.float_panel(key, rect)
        elif not self.is_open(key):
            self.open_panel(key)              # its screen is gone: docked instead

    def _build(self, node) -> QWidget | None:
        if not isinstance(node, dict):
            return None
        if 'panels' in node:
            keys = [key for key in node.get('panels') or []
                    if isinstance(key, str) and key in self._panels and not self.is_open(key)]
            if not keys:
                return None
            group = PanelGroup(self)
            for key in keys:
                group.add(key, self._panels[key].widget, self._panels[key].title)
            if node.get('current') in keys:
                group.set_current(node['current'])
            return group
        children = node.get('children')
        if not isinstance(children, list):
            return None
        sizes = node.get('sizes') if isinstance(node.get('sizes'), list) else []
        built = []
        for index, child in enumerate(children):
            widget = self._build(child)
            if widget is not None:
                size = sizes[index] if index < len(sizes) else None
                built.append((widget, float(size) if isinstance(size, (int, float)) and size > 0
                              else 1.0 / len(children)))
        if not built:
            return None
        if len(built) == 1:
            return built[0][0]
        splitter = _new_splitter(Qt.Orientation.Horizontal if node.get('split') == 'row'
                                 else Qt.Orientation.Vertical)
        for widget, _size in built:
            splitter.addWidget(widget)
        splitter.setSizes(_weights([size for _widget, size in built]))
        self._given[splitter] = [round(size, 4) for _widget, size in built]
        splitter.splitterMoved.connect(lambda *_args, s=splitter: self._given.pop(s, None))
        return splitter

    def _home_from_tree(self, tree: dict, key: str) -> dict | None:
        """Where a panel lies in a described tree, as a home beside panels
        that are here."""
        path = _path_to(tree, key)
        if path is None:
            return None
        group = path[-1][0]
        others = [other for other in group.get('panels') or []
                  if other != key and other in self._panels]
        if others:
            return {'with': others[0]}
        for node, index in reversed(path[:-1]):
            children = node['children']
            sizes = node.get('sizes') if isinstance(node.get('sizes'), list) else []
            for step in (-1, 1):
                at = index + step
                if 0 <= at < len(children):
                    near = [k for k in _tree_keys(children[at]) if k in self._panels]
                    if near:
                        horizontal = node.get('split') == 'row'
                        side = (('right' if step < 0 else 'left') if horizontal
                                else ('bottom' if step < 0 else 'top'))
                        own = sizes[index] if index < len(sizes) else 0
                        other = sizes[at] if at < len(sizes) else 0
                        share = own / (own + other) if own and other else 0.4
                        home = {'beside': near[0], 'side': side, 'share': share, 'span': near}
                        if own and len(sizes) == len(children):
                            home['whole'] = own / sum(sizes)
                        return home
        return None

    # ── The tree ─────────────────────────────────────────────────────────

    def _groups(self, but: QWidget | None = None) -> list[PanelGroup]:
        found: list[PanelGroup] = []

        def walk(widget: QWidget) -> None:
            if isinstance(widget, PanelGroup):
                if widget is not but:
                    found.append(widget)
            elif isinstance(widget, QSplitter):
                for index in range(widget.count()):
                    walk(widget.widget(index))
        walk(self._root)
        return found

    def _splitters(self) -> list[QSplitter]:
        found: list[QSplitter] = []

        def walk(widget: QWidget) -> None:
            if isinstance(widget, QSplitter):
                found.append(widget)
                for index in range(widget.count()):
                    walk(widget.widget(index))
        walk(self._root)
        return found

    def card_of(self, key: str) -> PanelGroup | None:
        """The card (place) a panel is in here; None while it is closed or
        in a window of its own."""
        return self._group_of(key)

    def _group_of(self, key: str | None) -> PanelGroup | None:
        if key is None:
            return None
        for group in self._groups():
            if key in group.keys():
                return group
        return None

    def _new_group(self, key: str) -> PanelGroup:
        group = PanelGroup(self)
        panel = self._panels[key]
        group.add(key, panel.widget, panel.title)
        return group

    def _home_of(self, key: str) -> dict:
        """Where a panel is now, to come back to."""
        group = self._group_of(key)
        if group is None:
            return dict(self._panels[key].home)
        others = [other for other in group.keys() if other != key]
        if others:
            return {'with': others[0]}
        parent = group.parentWidget()
        index = parent.indexOf(group)
        if not isinstance(parent, QSplitter) or parent.count() < 2:
            return dict(self._panels[key].home)
        at = index - 1 if index > 0 else 1
        near = self._keys_in(parent.widget(at))
        sizes = parent.sizes()
        own, other = sizes[index], sizes[at]
        horizontal = parent.orientation() == Qt.Orientation.Horizontal
        side = (('right' if at < index else 'left') if horizontal
                else ('bottom' if at < index else 'top'))
        share = own / (own + other) if own > 0 and other > 0 else 0.4
        whole = own / sum(sizes) if own > 0 else None
        if not near:
            return {'edge': side}
        # Every panel of the neighbour, which may be several places: a
        # panel along the foot of a row goes back along all of it.
        home = {'beside': near[0], 'side': side, 'share': share, 'span': near}
        if whole is not None:
            home['whole'] = whole
        return home

    def _neighbour(self, home: dict, side: str) -> QWidget | None:
        """What a home says its panel lay beside, as one widget in the tab:
        the place of its 'beside' panel, or, beside several places at once,
        the smallest part of the tab that holds those still here. The panel
        lay along all of them, so it goes back along all of them: a run of a
        splitter's children short of the whole is gathered into a splitter of
        its own first. The root means the whole tab: along its edge."""
        span = home.get('span') if isinstance(home.get('span'), list) else []
        keys = [key for key in span if isinstance(key, str)]
        if not keys and isinstance(home.get('beside'), str):
            keys = [home['beside']]
        groups: list[PanelGroup] = []
        for key in keys:
            group = self._group_of(key)
            if group is not None and group not in groups:
                groups.append(group)
        if len(groups) < 2:
            return groups[0] if groups else None
        common = groups[0].parentWidget()
        while common is not self._root and not all(common.isAncestorOf(group) for group in groups):
            common = common.parentWidget()
        held = [index for index in range(common.count())
                if any(common.widget(index) is group or common.widget(index).isAncestorOf(group)
                       for group in groups)]
        first, last = min(held), max(held)
        if common.orientation() == _orientation(side):
            # The run lies the panel's way: it goes in at the run's end.
            return common.widget(first if _first(side) else last)
        if first == 0 and last == common.count() - 1:
            return common
        return self._gather(common, first, last)

    def _gather(self, splitter: QSplitter, first: int, last: int) -> QSplitter:
        """Gather a splitter's children first to last into a splitter of
        their own, the same way, in their place and their room."""
        sizes = splitter.sizes()
        run = [splitter.widget(index) for index in range(first, last + 1)]
        inner = _new_splitter(splitter.orientation())
        # Inserted first, so it is Qt's to keep, not Python's to collect.
        splitter.insertWidget(first, inner)
        for widget in run:
            inner.addWidget(widget)
            widget.show()
        inner.setSizes(sizes[first:last + 1])
        splitter.setSizes(sizes[:first] + [sum(sizes[first:last + 1])] + sizes[last + 1:])
        return inner

    def _keys_in(self, widget: QWidget) -> list[str]:
        if isinstance(widget, PanelGroup):
            return widget.keys()
        if isinstance(widget, QSplitter):
            return [key for index in range(widget.count()) for key in self._keys_in(widget.widget(index))]
        return []

    def _take_out(self, key: str) -> None:
        """Take a docked panel out of its place, and the place with it if it
        is left empty."""
        group = self._group_of(key)
        if group is None:
            return
        panel = self._panels[key]
        group.take(key)
        panel.widget.setParent(self)
        panel.widget.hide()
        if not group.keys():
            self._remove_group(group)

    def _split_beside(self, target: QWidget, group: PanelGroup, side: str, share: float,
                      whole: float | None = None) -> None:
        """Put group on a side of target, a place or a splitter of places,
        never the root: share is its part of the two, or,
        in a row of more, whole its part of the row, the others giving way
        alike, so a panel reopened gets the size it had."""
        self._given.clear()
        parent = target.parentWidget()
        index = parent.indexOf(target)
        sizes = parent.sizes()
        if parent.orientation() == _orientation(side):
            at = index if _first(side) else index + 1
            total = sum(sizes)
            if whole is not None and total > 0 and len(sizes) > 1:
                new = max(1, int(round(total * whole)))
                sizes = [max(1, int(round(size * (total - new) / total))) for size in sizes]
            else:
                own = sizes[index] or 1000
                new = max(1, int(own * share))
                sizes[index] = max(1, own - new)
            parent.insertWidget(at, group)
            sizes.insert(at, new)
            parent.setSizes(sizes)
        else:
            # A splitter the other way takes target's place, then target and
            # group. insertWidget, unlike replaceWidget, hands the new
            # splitter to Qt, so Python's collector cannot take it, panels and all.
            splitter = _new_splitter(_orientation(side))
            parent.insertWidget(index, splitter)
            pair = [group, target] if _first(side) else [target, group]
            for widget in pair:
                splitter.addWidget(widget)
                widget.show()
            splitter.setSizes(_weights([share, 1 - share] if _first(side) else [1 - share, share]))
            parent.setSizes(sizes)

    def _add_at_edge(self, group: PanelGroup, side: str, share: float) -> None:
        self._given.clear()
        root = self._root
        if root.orientation() != _orientation(side):
            if root.count() < 2:
                root.setOrientation(_orientation(side))
            else:
                new_root = _new_splitter(_orientation(side))
                self._replace_root(new_root)
                new_root.addWidget(root)
                root.show()
                root = new_root
        sizes = root.sizes()
        total = sum(sizes) or 1000 * max(1, len(sizes))
        new = max(1, int(total * share))
        sizes = [max(1, int(size * (total - new) / total)) for size in sizes] if sum(sizes) else [
            max(1, int((total - new) / len(sizes)))] * len(sizes)
        at = 0 if _first(side) else root.count()
        root.insertWidget(at, group)
        sizes.insert(at, new)
        root.setSizes(sizes)

    def _replace_root(self, splitter: QSplitter) -> None:
        old = self._root
        # Parented first, so it is Qt's to keep, not Python's to collect.
        splitter.setParent(self)
        self.layout().replaceWidget(old, splitter)
        old.setParent(None)
        if old is not splitter and old.count() == 0:
            old.deleteLater()
        self._root = splitter
        splitter.show()

    def _remove_group(self, group: PanelGroup) -> None:
        self._given.clear()
        parent = group.parentWidget()
        group.hide()
        group.setParent(None)
        group.deleteLater()
        if isinstance(parent, QSplitter):
            self._collapse(parent)

    def _collapse(self, splitter: QSplitter) -> None:
        """A splitter left with one child gives its place to that child."""
        if splitter is self._root:
            if splitter.count() == 1 and isinstance(splitter.widget(0), QSplitter):
                inner = splitter.widget(0)
                sizes = inner.sizes()
                splitter.setOrientation(inner.orientation())
                for child in [inner.widget(index) for index in range(inner.count())]:
                    splitter.addWidget(child)
                    child.show()
                inner.setParent(None)
                inner.deleteLater()
                splitter.setSizes(sizes)
            return
        if splitter.count() != 1:
            return
        child = splitter.widget(0)
        parent = splitter.parentWidget()
        index = parent.indexOf(splitter)
        sizes = parent.sizes()
        parent.insertWidget(index, child)
        child.show()
        splitter.setParent(None)
        splitter.deleteLater()
        parent.setSizes(sizes)
        if isinstance(child, QSplitter) and child.orientation() == parent.orientation():
            self._merge(parent, child)

    def _merge(self, parent: QSplitter, child: QSplitter) -> None:
        """Lay a child splitter's widgets into its parent of the same way."""
        index = parent.indexOf(child)
        outer, inner = parent.sizes(), child.sizes()
        share, total = outer[index], sum(inner) or len(inner)
        widgets = [child.widget(i) for i in range(child.count())]
        for offset, widget in enumerate(widgets):
            parent.insertWidget(index + offset, widget)
            widget.show()
        child.setParent(None)
        child.deleteLater()
        parent.setSizes(outer[:index] + [max(1, int(share * size / total)) for size in inner]
                        + outer[index + 1:])

    # ── Showing the titles ───────────────────────────────────────────────

    def _refresh(self) -> None:
        groups = self._groups()
        alone = len(groups) == 1 and len(groups[0].keys()) == 1
        for group in groups:
            keys = group.keys()
            if alone:
                mode = NONE            # the tab looks as it did before panels
            elif len(keys) == 1 and self._panels[keys[0]].buttons is not None:
                mode = OWN             # maximised too: its header has Restore
            else:
                mode = ROW
            group.set_mode(mode)
        for key, panel in self._panels.items():
            group = self._group_of(key) or (panel.window.group if panel.window else None)
            mode = group.mode() if group is not None else None
            # Where its title row shows, the title names it and has its
            # gear and buttons; elsewhere its own header does.
            own_row = mode is not None and mode != ROW
            for widget in (panel.name_label, panel.settings_button):
                if widget is not None:
                    widget.setVisible(own_row)
            if panel.buttons is not None:
                panel.buttons.show_for(panel, self._maximised == key)
                panel.buttons.setVisible(mode == OWN)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.PaletteChange:
            for group in self._groups():
                group.update()
        return super().event(event)


def layout_keys(layout) -> list[str]:
    """Every panel a described layout shows, in the tab or in a window."""
    if not isinstance(layout, dict):
        return []
    # The tree read as restore_layout() reads it: a damaged one raised here.
    tree = clean_layout({'tree': layout.get('tree')})
    keys = _tree_keys(tree['tree']) if tree is not None else []
    windows = layout.get('windows')
    for entry in windows if isinstance(windows, list) else []:
        panels = entry.get('panels') if isinstance(entry, dict) else None
        if isinstance(panels, list):
            keys += [key for key in panels if isinstance(key, str)]
    return keys


# How deep a described tree is read, and how far a panel window may lie from
# the screen's origin, in pixels.
_MAX_DEPTH = 16
_MAX_COORDINATE = 100_000


def clean_layout(layout) -> dict | None:
    """*layout*, as describe() gives it, with only what restore_layout() can
    use: None when it holds no tree.

    A configuration is edited by hand or damaged. A size of -1, 1e400 or
    text, a rect that is not four numbers or a panel named twice raised in
    the middle of loading a configuration, or left a panel that could not
    close (break test, December 2026). What is not of its kind is left out:
    a size goes back to an equal share, a place without panels is dropped,
    a panel named again after its first place is left out there.
    """
    if not isinstance(layout, dict):
        return None
    seen: set[str] = set()
    tree = _clean_node(layout.get('tree'), seen, 0)
    if tree is None:
        return None
    out = {'tree': tree}
    windows = []
    for entry in layout.get('windows') or [] if isinstance(layout.get('windows'), list) else []:
        window = _clean_window(entry)
        if window is not None:
            windows.append(window)
    if windows:
        out['windows'] = windows
    return out


def _clean_node(node, seen: set[str], depth: int) -> dict | None:
    if not isinstance(node, dict) or depth > _MAX_DEPTH:
        return None
    if 'panels' in node:
        panels = node.get('panels')
        keys = []
        for key in panels if isinstance(panels, list) else []:
            if isinstance(key, str) and key not in seen:
                seen.add(key)
                keys.append(key)
        if not keys:
            return None
        out = {'panels': keys}
        if node.get('current') in keys:
            out['current'] = node['current']
        return out
    children = node.get('children')
    if not isinstance(children, list):
        return None
    sizes = node.get('sizes') if isinstance(node.get('sizes'), list) else []
    kept, kept_sizes = [], []
    for index, child in enumerate(children):
        cleaned = _clean_node(child, seen, depth + 1)
        if cleaned is None:
            continue
        size = sizes[index] if index < len(sizes) else None
        usable = (isinstance(size, (int, float)) and not isinstance(size, bool)
                  and math.isfinite(size) and 0 < size <= 1)
        kept.append(cleaned)
        kept_sizes.append(float(size) if usable else None)
    if not kept:
        return None
    if len(kept) == 1:
        return kept[0]
    share = round(1 / len(kept), 4)
    return {'split': 'row' if node.get('split') == 'row' else 'column',
            'sizes': [share if size is None else size for size in kept_sizes],
            'children': kept}


def _clean_window(entry) -> dict | None:
    if not isinstance(entry, dict):
        return None
    panels = [key for key in entry.get('panels') or []
              if isinstance(key, str)] if isinstance(entry.get('panels'), list) else []
    rect = entry.get('rect')
    if not panels or not (isinstance(rect, list) and len(rect) == 4):
        return None
    numbers = []
    for value in rect:
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            return None
        numbers.append(int(min(max(value, -_MAX_COORDINATE), _MAX_COORDINATE)))
    if numbers[2] < 1 or numbers[3] < 1:
        return None
    out = {'panels': panels, 'rect': numbers}
    if isinstance(entry.get('screen'), str):
        out['screen'] = entry['screen']
    return out


def _tree_keys(node) -> list[str]:
    if not isinstance(node, dict):
        return []
    if 'panels' in node:
        return [key for key in node.get('panels') or [] if isinstance(key, str)]
    return [key for child in node.get('children') or [] for key in _tree_keys(child)]


def _path_to(node, key: str, path: list | None = None) -> list | None:
    """The nodes from the top of a described tree down to the place holding
    key, each with the index of the child taken."""
    path = path or []
    if not isinstance(node, dict):
        return None
    if 'panels' in node:
        return path + [(node, -1)] if key in (node.get('panels') or []) else None
    for index, child in enumerate(node.get('children') or []):
        found = _path_to(child, key, path + [(node, index)])
        if found is not None:
            return found
    return None
