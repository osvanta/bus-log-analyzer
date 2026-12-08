# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

from __future__ import annotations

import datetime
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (
    Qt, QTimer, Signal, QPoint, QRect, QRectF, QPointF, QSize, QByteArray, QMimeData,
    QItemSelectionModel, QEvent,
)
from PySide6.QtGui import (
    QAction, QBrush, QColor, QCursor, QDrag, QDragEnterEvent, QDropEvent, QFont,
    QKeySequence, QPen, QPainter, QPalette,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QInputDialog,
    QGraphicsRectItem,
    QGraphicsTextItem,
    QColorDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.signal_properties import hex_text
from core.signal_statistics import range_statistics
from core.signal_store import SignalSeries
from core.state_lane import AUTO, LANE, LINE, build_lane, shown_as_lane
from core.export import _column_headers
from gui.configuration import usable_colour
from gui.tabular_view import TabularView
from gui.gps_view import TRACK, TRACK_NAME, GPSView
from gui.xy_view import KIND_NAMES, KINDS, SCATTER, XYView
from gui.edge_tab import _mix
from gui.bin_menu import BinMenu
from gui.panel_area import CARD_INSET, Card, HeaderBand, PanelArea
from gui.plot_painting import (
    GridAxis, LayoutView, PlotView, PreparedViewBox, paint_exposed_part,
)
from gui.plot_tag import TAG_HINT, PlotTag, PlotTagDialog, current_user_name
from gui.signal_tree import SignalTreeWidget
from gui.stack_sections import StackSectionArea
from gui.tab_drawing import _NameEditor
from gui.state_lane import LANE_HEIGHT, LaneAxis, LaneItem, set_lane_view


# A cursor is black on a light plot background and white on a dark one.
_CURSOR_ON_LIGHT = '#000000'
_CURSOR_ON_DARK = '#ffffff'
# Under the mouse a cursor turns red and thicker, which stands out against
# either background.
_CURSOR_HOVER_COLOR = '#ff0000'
# The tag hint's colour, this far from the strip's colour toward its text:
# readable, yet plainly not a tag.
_TAG_HINT_SHADE = 0.55
# A group's row in the signal table, this far from the window colour toward
# its text: the app's own colours, a shade apart from the table's header.
_GROUP_ROW_SHADE = 0.08


def _is_dark(color: str) -> bool:
    """True for a dark plot background. An unreadable colour reads as black."""
    c = QColor(color)
    return (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) / 255 < 0.5


def _cursor_color_on(background: str) -> str:
    return _CURSOR_ON_DARK if _is_dark(background) else _CURSOR_ON_LIGHT


def _cursor_line_font(base: QFont) -> QFont:
    """The font of the line under the plot and of the tag beside it: a point
    larger than the table's, so the cursor readout stands out. A font sized
    in pixels stays as it is."""
    font = QFont(base)
    if base.pointSizeF() > 0:
        font.setPointSizeF(base.pointSizeF() + 1)
    return font


class _CursorLine(pg.InfiniteLine):
    """A draggable vertical cursor: Cursor 1 is solid, Cursor 2 dashed.

    In the stacked layout one cursor is a separate line in every row; `group`
    holds them all, so the mouse over any row lights up the whole cursor.
    """

    def __init__(self, label: str, label_opts: dict, color: str,
                 dashed: bool = False) -> None:
        style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
        super().__init__(
            angle=90, movable=True,
            pen=pg.mkPen(color=color, width=1.5, style=style),
            hoverPen=pg.mkPen(color=_CURSOR_HOVER_COLOR, width=3.0, style=style),
            label=label, labelOpts={**label_opts, 'color': color},
        )
        self._style = style
        self.group: list[_CursorLine] = [self]

    def set_color(self, color: str) -> None:
        """Recolour the line and its label, keeping the dash and any hover."""
        self.pen = pg.mkPen(color=color, width=1.5, style=self._style)
        if getattr(self, 'label', None) is not None:
            self.label.setColor(color)
        self._light_group()

    def setMouseHover(self, hover: bool) -> None:
        super().setMouseHover(hover)
        self._light_group()

    def _light_group(self) -> None:
        # Lit while the mouse is over any line of the group. The mouse moving
        # straight from one row's line to the next enters the new line before
        # it leaves the old one, so the group is lit throughout.
        lit = any(line.mouseHovering for line in self.group)
        for line in self.group:
            pen = line.hoverPen if lit else line.pen
            if line.currentPen is not pen:
                line.currentPen = pen
                line.update()


#: Markers: dashed amber lines, named at the top of the plot.
_MARKER_COLOR = '#E8A317'
#: Where a marker's name stands along its line (1.0 is the top of the plot),
#: the room kept between two names on one row, and around a row [pixels].
_MARKER_NAME_POSITION = 0.97
_MARKER_NAME_GAP = 8.0
_MARKER_ROW_PAD = 2.0


def marker_name_rows(spans: list[tuple[float, float]], rows: int,
                     gap: float = _MARKER_NAME_GAP) -> list[int]:
    """The row for each marker name so that no two names share pixels.

    *spans* are the names' ``(left, right)`` edges in pixels, in any order;
    the answer has one row per span, 0 for the top row.  A name takes the
    highest row that is free where it starts, *gap* pixels clear of the name
    before it.  With every one of the *rows* taken it goes where the least is
    covered: the row whose last name ends first.
    """
    out = [0] * len(spans)
    ends: list[float] = []            # right edge of the last name, per row
    for i in sorted(range(len(spans)), key=lambda k: spans[k]):
        left, right = spans[i]
        row = next((r for r, end in enumerate(ends) if left >= end + gap), None)
        if row is None and len(ends) < max(1, rows):
            ends.append(right)
            row = len(ends) - 1
        elif row is None:
            row = min(range(len(ends)), key=ends.__getitem__)
        ends[row] = max(ends[row], right)
        out[i] = row
    return out


@dataclass(slots=True)
class PlotMarker:
    """A time the user marked, on the plot's time base, and its name."""
    time: float
    name: str


#: The shading of the times a histogram bar covers.
_SPAN_COLOR = '#36aaf9'
_SPAN_ALPHA = 70


class _TimeSpans(pg.GraphicsObject):
    """Stretches of time shaded the plot's full height: the times a clicked
    histogram bar covers. Stretches nearer than a pixel are drawn as one, and
    each is at least a pixel wide, so thousands of them stay quick and none
    vanishes when zoomed out."""

    def __init__(self, spans: list[tuple[float, float]], color: QColor) -> None:
        super().__init__()
        pairs = np.asarray(spans, dtype=np.float64).reshape(-1, 2)
        self._starts, self._ends = pairs[:, 0].copy(), pairs[:, 1].copy()
        self._brush = QBrush(color)
        self.setZValue(-20)    # under the curves

    def spans(self) -> list[tuple[float, float]]:
        return list(zip(self._starts.tolist(), self._ends.tolist()))

    def _view(self):
        view_box = self.getViewBox()
        if view_box is None:
            return None
        return view_box, view_box.viewRange()

    def viewRangeChanged(self) -> None:
        self.prepareGeometryChange()
        self.update()

    def boundingRect(self) -> QRectF:
        view = self._view()
        if view is None or not self._starts.size:
            return QRectF()
        _box, ((x0, x1), (y0, y1)) = view
        return QRectF(x0, y0, x1 - x0, y1 - y0)

    def paint(self, painter, *_args) -> None:
        view = self._view()
        if view is None or not self._starts.size:
            return
        view_box, ((x0, x1), (y0, y1)) = view
        pixel = max(float(view_box.viewPixelSize()[0]), 1e-12)
        first = int(np.searchsorted(self._ends, x0, side='left'))
        last = int(np.searchsorted(self._starts, x1, side='right'))
        if last <= first:
            return
        starts, ends = self._starts[first:last], self._ends[first:last]
        # Join stretches less than a pixel apart.
        breaks = np.flatnonzero(starts[1:] - ends[:-1] >= pixel)
        group_starts = starts[np.concatenate(([0], breaks + 1))]
        group_ends = ends[np.concatenate((breaks, [ends.size - 1]))]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._brush)
        for start, end in zip(group_starts.tolist(), group_ends.tolist()):
            painter.drawRect(QRectF(start, y0, max(end - start, pixel), y1 - y0))


class _MarkerLine(pg.InfiniteLine):
    """One marker's line on one plot. Dragged, it moves the marker (and its
    lines on the other rows); double-clicked, it asks for a new name;
    right-clicked, it offers Rename, Move Cursor 1 here and Delete."""

    def __init__(self, panel: 'PlotPanel', marker: PlotMarker, *, named: bool) -> None:
        style = Qt.PenStyle.DashLine
        super().__init__(
            pos=marker.time, angle=90, movable=True,
            pen=pg.mkPen(color=_MARKER_COLOR, width=1.2, style=style),
            hoverPen=pg.mkPen(color=_MARKER_COLOR, width=3.0, style=style),
            label=marker.name if named else None,
            labelOpts={'position': _MARKER_NAME_POSITION, 'color': _MARKER_COLOR,
                       'movable': False})
        self.marker = marker
        self.siblings: list[_MarkerLine] = [self]
        self._panel = weakref.ref(panel)

    def mouseClickEvent(self, ev) -> None:
        panel = self._panel()
        if panel is not None and ev.button() == Qt.MouseButton.RightButton:
            ev.accept()
            panel.marker_menu(self.marker).exec(QCursor.pos())
            return
        if panel is not None and ev.button() == Qt.MouseButton.LeftButton and ev.double():
            ev.accept()
            panel.rename_marker_interactively(self.marker)
            return
        super().mouseClickEvent(ev)


class _MarkerListMenu(BinMenu):
    """Go to marker: a row per marker, "name · time s", that goes to it, with
    a waste bin at its right that deletes it (gui.bin_menu). The menu
    stays open on the markers left, so several go in a row of clicks; Delete
    deletes the highlighted one."""

    _TEXT_LEFT = 12            # the text's indent, as the plot menus' style has it
    TEXT_LEFT = _TEXT_LEFT
    # The text's indent, and room past the longest text for the bins' column.
    _BIN_ROOM = (f'QMenu::item {{ padding-left: {_TEXT_LEFT}px; '
                 f'padding-right: {BinMenu.BIN_GAP + BinMenu.BIN_AREA + BinMenu.BIN_RIGHT}px; }}')

    def __init__(self, panel: 'PlotPanel', parent: QMenu) -> None:
        super().__init__('Go to marker', parent)
        self._panel = weakref.ref(panel)
        self.setStyleSheet(self._BIN_ROOM)
        for marker in panel.markers():
            action = self.addAction(f'{marker.name}  ·  {marker.time:.3f} s',
                                    lambda *_, m=marker: panel.go_to_marker(m))
            self.add_bin(action, lambda m=marker: self._delete(m), f'Delete {marker.name}')
        self.setEnabled(bool(self.bin_rows()))

    def _delete(self, marker: PlotMarker) -> None:
        panel = self._panel()
        if panel is not None:
            panel.remove_marker(marker)

    def _after_delete(self) -> bool:
        # It closes once no marker is left.
        if not self.bin_rows():
            self.setEnabled(False)
            self.hide()
            return False
        return True


class _LeftAxis(GridAxis):
    """Left AxisItem that keeps its title adjacent to tick labels even when setWidth()
    expands the item far beyond its natural content width.

    Also routes Y-axis drag events to the correct floating ViewBox when in
    multi-axis mode.  The expanded setWidth() causes this item to cover the
    entire left margin, so without the override every drag would pan only the
    main ViewBox regardless of which floating axis the user clicked on.
    """

    def __init__(self) -> None:
        super().__init__('left')
        self._title_x: float | None = None  # if set, overrides pyqtgraph's default x=-5
        self._panel: Any = None             # set by PlotPanel after construction
        self._drag_vb: Any = None           # floating ViewBox claimed at drag start

    def mouseDragEvent(self, event) -> None:
        panel = self._panel
        if panel is not None and panel._extra_axes:
            if event.isStart():
                self._drag_vb = None
                scene_pos = event.buttonDownScenePos()
                for axis, vb in panel._extra_axes:
                    if axis.isVisible() and axis.sceneBoundingRect().contains(scene_pos):
                        self._drag_vb = vb
                        break
            if self._drag_vb is not None:
                self._drag_vb.mouseDragEvent(event, axis=1)
                if event.isFinish():
                    self._drag_vb = None
                return
        super().mouseDragEvent(event)

    def _apply_title_pos(self) -> None:
        """Move the axis label so it sits beside its own tick numbers.

        Called after every label rebuild and on resize so the position stays
        correct regardless of which event triggers a label update.
        """
        title_x = getattr(self, '_title_x', None)
        if title_x is not None and self.label is not None and self.label.isVisible():
            self.label.setX(title_x)

    def resizeEvent(self, ev=None) -> None:
        super().resizeEvent(ev)
        self._apply_title_pos()

    def setLabel(self, text='', units='', unitPrefix='', **args) -> None:
        super().setLabel(text=text, units=units, unitPrefix=unitPrefix, **args)
        # pyqtgraph repositions the label item after setLabel() returns, so
        # defer the anchor correction by one event-loop tick.
        if getattr(self, '_title_x', None) is not None:
            QTimer.singleShot(0, self._apply_title_pos)


class _ZoomViewBox(PreparedViewBox):
    """A plot area that, while Rectangle Zoom is on, turns a left drag into a
    box and zooms the plot to the box when the button is let go. With Shift
    held as it is let go, it zooms out instead.

    The box stays inside the area, so in the stacked layout it stays in the
    row it started in. The middle button still pans and the right button
    still scales, and a drag on a cursor line or an axis is still theirs.
    """

    def __init__(self, panel: PlotPanel, **kwargs) -> None:
        super().__init__(**kwargs)
        self._panel = panel
        self._zooming = False
        self._zoom_box = QGraphicsRectItem(self)
        self._zoom_box.setZValue(1e9)
        self._zoom_box.hide()
        self.show_zoom_cursor()

    def show_zoom_cursor(self) -> None:
        """A cross over the area while Rectangle Zoom is on."""
        if self._panel._rect_zoom:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def mouseDragEvent(self, ev, axis=None) -> None:
        if ev.isStart():
            # Decided once per drag, so a drag already under way finishes
            # the way it started.
            self._zooming = (self._panel._rect_zoom and axis is None
                             and ev.button() == Qt.MouseButton.LeftButton)
            if self._zooming:
                color = QColor(_cursor_color_on(self._panel._background_color))
                self._zoom_box.setPen(pg.mkPen(color, width=1, style=Qt.PenStyle.DashLine))
                color.setAlpha(40)
                self._zoom_box.setBrush(color)
        if not self._zooming:
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        box = QRectF(ev.buttonDownPos(), ev.pos()).normalized().intersected(self.boundingRect())
        if ev.isFinish():
            self._zooming = False
            self._zoom_box.hide()
            zoom_out = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._panel._zoom_to_rect(self, box, zoom_out=zoom_out)
        else:
            self._zoom_box.setRect(box)
            self._zoom_box.show()

    def raiseContextMenu(self, ev) -> None:
        """The plot's right-click menu, with the marker commands for the time
        under the mouse on top of pyqtgraph's own."""
        own = self.getMenu(ev)
        if own is None:
            return
        if hasattr(own, 'updateState'):
            own.updateState()
        menu = self._panel._make_menu()
        self._panel._add_marker_actions(menu, self.mapSceneToView(ev.scenePos()).x())
        menu.addSeparator()
        for action in own.actions():
            menu.addAction(action)
        self.scene().addParentContextMenus(self, menu, ev)
        self._context_menu = menu        # kept while it is open
        menu.popup(ev.screenPos().toPoint())


#: Line styles offered for a plotted signal, in menu order.
#: This dict is the single source of truth: the context menu is built from it,
#: saved configurations store its keys, and any name not found here falls back
#: to DEFAULT_LINE_STYLE — so a config written by a newer version still loads.
LINE_STYLES: dict[str, tuple[str, Qt.PenStyle]] = {
    'solid':   ('Solid',    Qt.PenStyle.SolidLine),
    'dash':    ('Dashed',   Qt.PenStyle.DashLine),
    'dot':     ('Dotted',   Qt.PenStyle.DotLine),
    'dashdot': ('Dash-dot', Qt.PenStyle.DashDotLine),
}

DEFAULT_LINE_STYLE = 'solid'


def normalise_line_style(name: object) -> str:
    """Return a known line-style key, falling back to the default."""
    return str(name) if name in LINE_STYLES else DEFAULT_LINE_STYLE


def pen_style(name: object) -> Qt.PenStyle:
    """Map a line-style key to its Qt pen style."""
    return LINE_STYLES[normalise_line_style(name)][1]


#: A PlottedSignal whose raw encoding (for the Hex column) is not looked up yet.
_UNRESOLVED = object()


@dataclass(slots=True)
class PlottedSignal:
    key: str
    series: SignalSeries
    curve: Any
    color: str
    axis: Any = None
    view_box: Any = None
    scatter: Any = None         # dedicated ScatterPlotItem for adaptive point display
    visible: bool = True        # checkbox state — False hides curve and stacked row
    group: str = ''             # '' = ungrouped; any string = group name
    axis_visible: bool = True   # multi-axis mode: show/hide the Y axis for this signal
    unit_group: str = ''        # multi-axis mode: normalized unit-group key
    own_axis: bool = False      # multi-axis mode: detach onto individual Y axis
    multistack_id: int = -1     # MultiStack row; -1 means not assigned yet
    line_style: str = DEFAULT_LINE_STYLE   # key into LINE_STYLES
    raw_format: Any = _UNRESOLVED   # core RawFormat or None, once the Hex column asks
    show_as: str = AUTO         # '' the signal decides, 'lane' or 'line' the user's choice
    lane: Any = None            # its LaneItem while drawn as a state lane



class _BottomClippedTextItem(QGraphicsTextItem):
    """
    QGraphicsTextItem that clips itself to a caller-specified local x-extent.

    After pyqtgraph rotates the axis label -90 degrees (CCW):
      local +x  →  screen UP
      local +y  →  screen RIGHT (toward data)

    Clipping local x to [0, _max_x] means the label text is only visible
    from the bottom of the row upward for max_x pixels — it never bleeds
    into the row above.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._max_x: float = 1e9   # effectively no clip until set_clip_x called

    def set_clip_x(self, max_x: float) -> None:
        self._max_x = max(0.0, max_x)
        self.update()

    def paint(self, painter, option, widget=None):
        if self._max_x < 1e8:
            br = self.boundingRect()
            # Clip in LOCAL (pre-rotation) space:
            #   x  [0, _max_x]  — along text direction (= screen UP after rotation)
            #   y  covers full font height with generous padding
            painter.setClipRect(
                QRectF(0, br.y() - 4, self._max_x, br.height() + 8)
            )
        super().paint(painter, option, widget)


class _StackedLeftAxis(GridAxis):
    """
    Left axis for stacked mode:
    1. Label anchored to BOTTOM of row  (text start = bottom edge)
    2. Label clipped at TOP of row      (no overflow into row above)

    Coordinate reasoning (pyqtgraph left axis, rotation = -90° CCW):
      In the AxisItem's local coordinate frame:
        label.pos().y()  is the screen-y of the text START
        screen_y = axis_height  →  bottom edge of the row
      After setting pos to (x, ax_h - MARGIN), the text starts at the
      bottom and reads upward.  The clip limits local_x to [0, ax_h - 2*MARGIN]
      so the text stops exactly at the top edge.
    """
    _MARGIN = 3   # pixels gap from top/bottom edges

    def __init__(self, orientation, *args, **kwargs):
        super().__init__(orientation, *args, **kwargs)
        # Replace pyqtgraph's plain QGraphicsTextItem with our clippable subclass.
        # The old label is hidden; pyqtgraph will update self.label going forward.
        if hasattr(self, 'label') and self.label is not None:
            self.label.setVisible(False)          # hide original
            new_lbl = _BottomClippedTextItem(self)  # child of AxisItem
            new_lbl.setRotation(self.label.rotation())
            self.label = new_lbl                  # pyqtgraph uses this reference

    def resizeEvent(self, ev=None):
        # super() positions label at center (y = ax_h / 2)
        super().resizeEvent(ev)
        self._anchor_label_bottom()

    def _anchor_label_bottom(self) -> None:
        if not isinstance(getattr(self, 'label', None), _BottomClippedTextItem):
            return
        ax_h = self.size().height()
        if ax_h <= 0:
            return
        m = self._MARGIN
        label = self.label

        # Keep x (axis-width centering set by super) — change only y
        label.setPos(label.pos().x(), ax_h - m)

        # Clip: prevent text going above top of row
        # Screen_y of text top = ax_h - m - local_x; want >= m → local_x <= ax_h - 2m
        label.set_clip_x(max(0.0, ax_h - 2 * m))


# Manual checkbox paint — QSS ::indicator with SVG mark was unreliable across PySide6 versions.
class _CheckDelegate(QStyledItemDelegate):
    """Paints checkable table cells with theme-aware border, fill,
    and checkmark. Non-checkable cells fall through to default."""

    def __init__(self, panel, parent=None):
        super().__init__(parent)
        self._panel = panel  # PlotPanel — read theme colours from it

    def paint(self, painter: QPainter, option, index):
        flags = index.flags()
        if not (flags & Qt.ItemFlag.ItemIsUserCheckable):
            super().paint(painter, option, index)
            return

        # Background — respect per-item background brush (group header rows use one)
        bg_brush = index.data(Qt.ItemDataRole.BackgroundRole)
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, option.palette.highlight())
        elif bg_brush is not None:
            painter.fillRect(option.rect, bg_brush)
        else:
            painter.fillRect(option.rect, option.palette.base())

        # A group's box suits its row's colour; a signal's, the plot's.
        t = self._panel._theme_colors(
            bg_brush.color().name() if bg_brush is not None else None)
        state = index.data(Qt.ItemDataRole.CheckStateRole)
        checked = (state == Qt.CheckState.Checked.value or
                   state == Qt.CheckState.Checked)
        partial = (state == Qt.CheckState.PartiallyChecked.value or
                   state == Qt.CheckState.PartiallyChecked)

        # Text (group header arrow) — left-aligned; reserve right edge for checkbox
        text = index.data(Qt.ItemDataRole.DisplayRole)
        if text:
            fg_brush = index.data(Qt.ItemDataRole.ForegroundRole)
            if option.state & QStyle.StateFlag.State_Selected:
                painter.setPen(option.palette.highlightedText().color())
            elif fg_brush is not None:
                painter.setPen(fg_brush.color())
            else:
                painter.setPen(option.palette.text().color())
            font = index.data(Qt.ItemDataRole.FontRole)
            if font is not None:
                painter.setFont(font)
            text_rect = option.rect.adjusted(2, 0, -18, 0)
            if text in self._ARROWS:
                self._paint_arrow(painter, text_rect, painter.pen().color(),
                                  down=text == self._ARROWS[0])
            else:
                painter.drawText(text_rect,
                                 Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                                 str(text))

        box = self._BOX
        rect = self.box_rect(option.rect, index)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # Border + fill
        painter.setPen(QPen(QColor(t['check_border']), 1.2))
        painter.setBrush(QBrush(QColor(t['check_bg'])))
        painter.drawRoundedRect(rect, 2, 2)
        # Checkmark
        if checked:
            pen = QPen(QColor(t['check_mark']), 2.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            x, y = rect.x(), rect.y()
            painter.drawPolyline([
                QPointF(x + 3,        y + box * 0.55),
                QPointF(x + box*0.42, y + box * 0.78),
                QPointF(x + box - 3,  y + box * 0.28),
            ])
        elif partial:
            # Dash for partially-checked group header rows
            pen = QPen(QColor(t['check_mark']), 2.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            mid_y = rect.center().y()
            painter.drawLine(
                QPointF(rect.x() + 3, mid_y),
                QPointF(rect.right() - 3, mid_y),
            )
        painter.restore()

    def sizeHint(self, option, index):
        return QSize(22, 22)

    # A group's arrow, open and closed. Drawn, not written: in Segoe UI the
    # two glyphs differ in size, so the closed arrow looked half the size.
    _ARROWS = ('▼', '▶')
    _ARROW = 8  # its width and height

    @classmethod
    def _paint_arrow(cls, painter: QPainter, rect, color: QColor, down: bool) -> None:
        a = cls._ARROW
        x, y = rect.x() + 1, rect.center().y() - a / 2
        points = ([QPointF(x, y + 1), QPointF(x + a, y + 1), QPointF(x + a / 2, y + a - 1)]
                  if down else
                  [QPointF(x + 1, y), QPointF(x + a - 1, y + a / 2), QPointF(x + 1, y + a)])
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPolygon(points)
        painter.restore()

    _BOX = 14
    # A click this close outside the box still hits it.
    _HIT_MARGIN = 3

    @classmethod
    def box_rect(cls, cell, index) -> QRectF:
        """Where the box is drawn in *cell*: at its right when the cell has
        text (a group's arrow), otherwise in its centre."""
        box = cls._BOX
        if index.data(Qt.ItemDataRole.DisplayRole):
            x = cell.right() - box - 2
        else:
            x = cell.center().x() - box // 2
        return QRectF(x, cell.center().y() - box // 2, box, box)

    @classmethod
    def hits_box(cls, cell, index, pos: QPointF) -> bool:
        m = cls._HIT_MARGIN
        return cls.box_rect(cell, index).adjusted(-m, -m, m, m).contains(pos)

    def editorEvent(self, event, model, option, index):
        # The style looks for a click on a box of its own at the cell's left,
        # under a group's arrow; this one answers where the box is drawn.
        mouse = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick,
                 QEvent.Type.MouseButtonRelease)
        if event.type() not in mouse:
            return super().editorEvent(event, model, option, index)  # Space key
        flags = index.flags()
        if not (flags & Qt.ItemFlag.ItemIsUserCheckable
                and flags & Qt.ItemFlag.ItemIsEnabled):
            return False
        if (event.button() != Qt.MouseButton.LeftButton
                or not self.hits_box(option.rect, index, event.position())):
            return False
        if event.type() != QEvent.Type.MouseButtonRelease:
            return True  # the box toggles on the release, as Qt's own does
        state = index.data(Qt.ItemDataRole.CheckStateRole)
        checked = state in (Qt.CheckState.Checked, Qt.CheckState.Checked.value)
        new_state = Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked
        return model.setData(index, new_state, Qt.ItemDataRole.CheckStateRole)


# Rows dragged out of a signal table: their signal keys, one to a line.
ROW_MIME_TYPE = 'application/x-osvanta-row-reorder'
# The time plot's name until the user gives it one: its panel's title.
PLOT_NAME = 'Time plot'
MAX_PLOT_NAME = 40
# The signal table's name column is headed by this, whatever the plot is
# called, in every plot mode and tab.
NAME_COLUMN = 'Signal name'


class _ReorderTable(QTableWidget):
    """QTableWidget that fires a custom internal MIME drag so row-reorder drops
    are distinguishable from external SignalTree drops."""

    _ROW_REORDER_MIME = ROW_MIME_TYPE
    # Present when the drag started on a group's row: the groups that move
    # whole, keeping their names, while _ROW_REORDER_MIME lists their signals.
    _GROUP_REORDER_MIME = 'application/x-osvanta-group-reorder'

    def __init__(self, rows: int, cols: int, parent=None) -> None:
        super().__init__(rows, cols, parent)
        self._panel: Any = None  # set to PlotPanel immediately after creation
        # Whether the last click ended on a box: on a group's box, the panel
        # leaves the group open or closed, as the click was not on its arrow.
        self.released_on_box = False

    def startDrag(self, supported_actions: Qt.DropActions) -> None:  # type: ignore[override]
        panel = self._panel
        if panel is None:
            super().startDrag(supported_actions)
            return
        # Collect selected signal keys in their current _items order so that
        # multi-row drags preserve the existing relative ordering. A selected
        # group's row brings every signal of the group, shown or closed.
        groups = panel.selected_groups()
        sel_set = set(panel.selected_keys())
        keys = [k for k, p in panel._items.items() if k in sel_set or p.group in groups]
        if not keys:
            return
        mime = QMimeData()
        mime.setData(self._ROW_REORDER_MIME,
                     QByteArray('\n'.join(keys).encode('utf-8')))
        if groups:
            mime.setData(self._GROUP_REORDER_MIME,
                         QByteArray('\n'.join(groups).encode('utf-8')))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.MoveAction)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        """Snapshot multi-selection before a checkbox click collapses it.

        QTableWidget normally makes the clicked row the sole selection before
        itemChanged is delivered.  The panel needs the pre-click selection so
        one checkbox can apply to every Shift/Ctrl-selected signal row.
        """
        panel = self._panel
        if panel is not None:
            panel._checkbox_target_keys = []
            index = self.indexAt(event.position().toPoint())
            if index.isValid() and index.column() in (0, 6):
                selected = panel.selected_keys()
                item = self.item(index.row(), 1)
                clicked_key = (
                    str(item.data(Qt.ItemDataRole.UserRole)) if item else ''
                )
                if len(selected) > 1 and clicked_key in selected:
                    panel._checkbox_target_keys = selected
        super().mousePressEvent(event)

    def _box_at(self, pos: QPointF) -> bool:
        index = self.indexAt(pos.toPoint())
        return (index.isValid() and index.column() in (0, 6)
                and bool(index.flags() & Qt.ItemFlag.ItemIsUserCheckable)
                and _CheckDelegate.hits_box(self.visualRect(index), index, pos))

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        self.released_on_box = self._box_at(event.position())
        panel = self._panel
        keep = (panel.selected_keys()
                if self.released_on_box and panel is not None else None)
        super().mouseReleaseEvent(event)
        if keep is not None:
            # On a row already selected Qt now selects that row alone; a
            # click on a box leaves the selection as it was.
            panel._restore_selection(keep)

    def mouseDoubleClickEvent(self, event) -> None:  # type: ignore[override]
        """A quick second click on a box or a group's arrow is a click.

        Two quick clicks tick and untick a box, or close and reopen a group;
        as a double-click the second would be lost.
        """
        index = self.indexAt(event.position().toPoint())
        if (event.button() == Qt.MouseButton.LeftButton
                and index.isValid() and index.column() in (0, 6)):
            self.mousePressEvent(event)
            return
        super().mouseDoubleClickEvent(event)


class _ElidedLabel(QLabel):
    """One line of text after a fixed prefix, shortened with "…" when it is
    too long for the label's width.

    The label never holds its layout wider than the space it is given, and
    shows nothing, not even the prefix, while its text is empty.
    """

    def __init__(self, prefix: str = '',
                 elide: Qt.TextElideMode = Qt.TextElideMode.ElideRight,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._prefix = prefix
        self._elide = elide
        self._full_text = ''
        self.setTextFormat(Qt.TextFormat.PlainText)
        # Ignored: the label takes the width it is given, and its text sets
        # no minimum width for the layout.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str) -> None:
        self._full_text = text
        self._fit_text()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_text()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._fit_text()

    def _fit_text(self) -> None:
        metrics = self.fontMetrics()
        room = max(0, self.width() - metrics.horizontalAdvance(self._prefix))
        text = metrics.elidedText(self._full_text, self._elide, room)
        self.setText(self._prefix + text if text else '')


#: Samples a windowed range looks at per step, bounding its temporary arrays.
_RANGE_CHUNK = 1 << 20

#: The signal table's statistics columns, after its seven others; hidden
#: until turned on from the table header's menu.
STAT_COLUMNS = ('Min', 'Max', 'Mean', 'Std dev', 'RMS', 'Samples')
_STAT_FIRST = 7
#: Cursor 2 minus Cursor 1, per signal. After the statistics by index, shown
#: after Cursor 2.
DELTA_COLUMN = 'Δ C2−C1'
_DELTA_COL = _STAT_FIRST + len(STAT_COLUMNS)
#: Cursor 1's value as the raw value on the bus, in hexadecimal. Last by
#: index, shown after Cursor 1.
HEX_COLUMN = 'Hex'
_HEX_COL = _DELTA_COL + 1
_HEX_TIP = ('Cursor 1 value as the raw value on the bus, in hexadecimal: '
            '(value − offset) / factor from the database, padded to the signal\'s '
            'length; a float signal shows its IEEE 754 bits. A signal no database '
            'defines shows its value in hex when it is a whole number.')
#: The columns the table header's menu shows and hides: name → (columns,
#: shown by default). Cursor columns also need their cursors on (Hex
#: Cursor 1's), and Axis multi-axis mode; ☑ and Signal are always shown.
#: By default the cursor values, their difference and the unit, and the axis
#: columns: in multi-axis mode they are how the user sees which axis is a
#: signal's and gives a signal an axis of its own, so they show there without
#: being asked for, and in no other mode.
OPTIONAL_COLUMNS = {
    'Cursor 1': ((2,), True),
    HEX_COLUMN: ((_HEX_COL,), False),
    'Cursor 2': ((3,), True),
    DELTA_COLUMN: ((_DELTA_COL,), True),
    'Unit': ((4,), True),
    'Axis': ((5, 6), True),
    **{name: ((_STAT_FIRST + i,), False) for i, name in enumerate(STAT_COLUMNS)},
}
#: Saved column choices carry this number under COLUMN_CHOICES_VERSION_KEY.
#: Choices saved without it were made when every column could start on, so
#: they are dropped once and the defaults above shown instead. Under 2 the
#: axis columns started off: an Axis saved as off then was nobody's choice,
#: so it takes its default again and the other choices are kept
#: (saved_column_choices).
COLUMN_CHOICES_VERSION = 3
COLUMN_CHOICES_VERSION_KEY = 'defaults_version'


def saved_column_choices(saved) -> dict:
    """The column choices to apply from what the settings hold: *saved* as
    it is when of this version, without an Axis that was off when of the
    version in which Axis started off, and nothing when older or damaged."""
    if not isinstance(saved, dict):
        return {}
    version = saved.get(COLUMN_CHOICES_VERSION_KEY)
    if version == COLUMN_CHOICES_VERSION:
        return dict(saved)
    if version == 2:
        return {name: shown for name, shown in saved.items() if name != 'Axis' or shown}
    return {}


#: Statistics wait for the view or a cursor to stop moving this long.
_STATS_DEBOUNCE_MS = 120


class _TickMenu(QMenu):
    """A menu that a tick does not close. An action whose ``keep_open``
    property is true runs on a click, Enter or Space and the menu stays
    open; any other action closes it as usual, and so do Esc and a click
    outside it.

    A click counts only when it was pressed on the same action: the release
    of the right-click that opened the menu is not one.
    """

    _pressed_on: QAction | None = None

    @staticmethod
    def _keeps_open(action: QAction | None) -> bool:
        return (action is not None and action.isEnabled()
                and bool(action.property('keep_open')))

    def mousePressEvent(self, event) -> None:
        self._pressed_on = self.actionAt(event.position().toPoint())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        action = self.actionAt(event.position().toPoint())
        pressed, self._pressed_on = self._pressed_on, None
        if self._keeps_open(action):
            if action is pressed:
                action.trigger()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        action = self.activeAction()
        if (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space)
                and self._keeps_open(action)):
            action.trigger()
            event.accept()
            return
        super().keyPressEvent(event)


def _value_range(values) -> tuple[float, float] | None:
    """
    Smallest and largest of *values*, NaN and ±inf ignored; None when there
    are none.

    The same answer as ``min``/``max`` over ``[v for v in values if v == v]``,
    in C and without a Python float per sample: for a signal of millions of
    samples that list took seconds and gigabytes.
    """
    arr = np.asarray(values, dtype=np.float64)
    if not arr.size:
        return None
    low = np.fmin.reduce(arr)       # fmin/fmax skip NaN unless all are NaN
    if low != low:
        return None
    high = np.fmax.reduce(arr)
    if np.isfinite(low) and np.isfinite(high):
        return float(low), float(high)
    # An infinite sample cannot be shown, and a range reaching it cannot be
    # set ("Cannot set range [-inf, inf]"): the finite samples' range, a
    # chunk at a time, so no temporary array is longer than one chunk.
    spans = []
    for start in range(0, arr.size, _RANGE_CHUNK):
        chunk = arr[start:start + _RANGE_CHUNK]
        finite = chunk[np.isfinite(chunk)]
        if finite.size:
            spans.append((float(finite.min()), float(finite.max())))
    return _union_range(spans)


def _window_range(timestamps, values, x_min: float, x_max: float):
    """
    :func:`_value_range` of the samples with ``x_min <= t <= x_max``.

    Read a chunk at a time: the series need not be in time order, and no
    temporary array is longer than one chunk.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    vs = np.asarray(values, dtype=np.float64)
    spans = []
    for start in range(0, min(len(ts), len(vs)), _RANGE_CHUNK):
        t = ts[start:start + _RANGE_CHUNK]
        inside = (t >= x_min) & (t <= x_max)
        if inside.any():
            spans.append(_value_range(vs[start:start + _RANGE_CHUNK][inside]))
    return _union_range(spans)


def _curve_connection(ts: np.ndarray, vs: np.ndarray, connect_mask):
    """
    The ``connect`` argument for a curve, and whether every sample is finite.

    A curve with no break (every sample finite, time never going back) is
    ``'all'``: pyqtgraph then needs no mask the length of the signal, and
    its own finiteness scan can be skipped. Otherwise *connect_mask* (the
    panel's ``_curve_connect_mask``) gives the exact breaks. Checked a chunk
    at a time, so no temporary array is longer than one chunk.
    """
    n = min(ts.size, vs.size)
    for start in range(0, n, _RANGE_CHUNK):
        stop = min(n, start + _RANGE_CHUNK + 1)   # one sample of overlap
        t, v = ts[start:stop], vs[start:stop]
        if not (
            np.isfinite(t).all()
            and np.isfinite(v).all()
            and (t[1:] >= t[:-1]).all()
        ):
            return connect_mask(ts, vs), False
    return 'all', True


def _all_finite(values: np.ndarray) -> bool:
    """Whether every value is finite, checked a chunk at a time."""
    return all(
        bool(np.isfinite(values[start:start + _RANGE_CHUNK]).all())
        for start in range(0, values.size, _RANGE_CHUNK)
    )


def _note_finite(curve, x: np.ndarray, x_finite: bool, y_finite: bool) -> None:
    """Record, for _hook_display_dataset(), what this panel checked of *x* and y."""
    curve._finite_data = (_buffer_address(x), x.size, x_finite, y_finite)


def _buffer_address(array: np.ndarray) -> int:
    return array.__array_interface__['data'][0]


# The most samples a curve draws as steps; see _hook_display_dataset().
# 100,000 across even a 4K screen is over 25 a pixel.
_STEP_MAX_POINTS = 100_000


def _step_points(x: np.ndarray, y: np.ndarray, connect: np.ndarray | None):
    """
    The vertices of a step curve through the samples (x, y), and its mask.

    Each value holds until the next sample, then the curve jumps: sample *i*
    gives the corner (x[i], y[i]) and the end of its hold (x[i+1], y[i]),
    2n - 1 vertices in all. Both segments leaving sample *i*, the hold and
    the jump, are drawn only where *connect* joins it to the next sample
    (None: everywhere).
    """
    n = min(len(x), len(y))
    if n < 2:
        return x, y, connect
    step_x = np.empty(2 * n - 1, dtype=np.float64)
    step_x[0::2] = x[:n]
    step_x[1::2] = x[1:n]
    step_y = np.empty(2 * n - 1, dtype=np.float64)
    step_y[0::2] = y[:n]
    step_y[1::2] = y[:n - 1]
    if connect is None:
        return step_x, step_y, None
    step_connect = np.empty(2 * n - 1, dtype=np.bool_)
    step_connect[0::2] = connect[:n]
    step_connect[1::2] = connect[:n - 1]
    return step_x, step_y, step_connect


# Points a curve is drawn from when zoomed out past automatic down-sampling.
_FAR_OUT_POINTS = 4096


def _display_far_out(item, display):
    """pyqtgraph's display dataset of *item* down-sampled to about
    _FAR_OUT_POINTS points, whatever the view's width. The curve's own
    settings are put back, so the next view change down-samples as usual."""
    opts = item.opts
    dataset = getattr(item, '_dataset', None)
    size = len(dataset.x) if getattr(dataset, 'x', None) is not None else 0
    auto, step = opts.get('autoDownsample'), opts.get('downsample')
    opts['autoDownsample'] = False
    opts['downsample'] = max(1, size // _FAR_OUT_POINTS)
    try:
        return display(item)
    finally:
        opts['autoDownsample'], opts['downsample'] = auto, step


def _has_finite_point(item, shown) -> bool:
    """Whether *shown*, a display dataset of *item*, has a point with a
    finite time and value; True when it has no points at all, which pyqtgraph
    draws safely. Checked once per dataset, since it is asked for often."""
    if shown.xAllFinite and shown.yAllFinite:
        return True
    x, y = shown.x, shown.y
    if x is None or y is None or len(x) == 0 or len(y) == 0:
        return True
    cached = getattr(item, '_finite_shown', None)
    if cached is None or cached[0] is not shown:
        n = min(len(x), len(y))
        cached = (shown, bool(np.any(np.isfinite(x[:n]) & np.isfinite(y[:n]))))
        item._finite_shown = cached
    return cached[1]


def _hook_display_dataset(curve: pg.PlotDataItem) -> None:
    """
    Wrap *curve*'s display step: trust what this panel checked of the data,
    and draw steps while ``curve._step_lines`` is set.

    pyqtgraph's PlotDataItem builds its dataset without finiteness flags, so
    the first display of new data works them out over the whole signal: a
    finite-values-only copy of x for auto-downsampling and a mask for the
    data bounds, about 9 bytes per sample, gigabytes for a long signal. The
    flags are set first from the record _note_finite() left — only while the
    curve still holds the very array the record describes.

    Steps are made from what pyqtgraph is about to draw, already clipped to
    the view and down-sampled, so they cost nothing per sample of the signal.
    Past _STEP_MAX_POINTS (the whole signal, handed over before the view has
    a size, or samples too dense to down-sample) the lines stay straight: at
    many samples a pixel steps and lines look the same, and stepping would
    copy the signal twice over. (pyqtgraph's own stepMode takes no connect
    mask, which every curve with a gap has.) Both do nothing should
    pyqtgraph's private
    ``_getDisplayDataset`` or ``_dataset`` go away: the lines are then
    straight.
    """
    display = getattr(type(curve), '_getDisplayDataset', None)
    if display is None:
        return
    ref = weakref.ref(curve)    # no reference cycle through the curve

    def get_display_dataset():
        item = ref()
        dataset = getattr(item, '_dataset', None)
        known = getattr(item, '_finite_data', None)
        x = getattr(dataset, 'x', None)
        if (
            known is not None and isinstance(x, np.ndarray)
            and (_buffer_address(x), x.size) == known[:2]
        ):
            if known[2] and getattr(dataset, 'xAllFinite', True) is None:
                dataset.xAllFinite = True
            if known[3] and getattr(dataset, 'yAllFinite', True) is None:
                dataset.yAllFinite = True
        try:
            shown = display(item)
        except (ValueError, OverflowError):
            # Zoomed out so far (a view 1e30 s wide) that the automatic
            # down-sampling asks for more samples a point than an array can
            # hold ("Maximum allowed dimension exceeded"). The whole curve
            # is then a pixel or two wide: drawn from a fixed step instead.
            shown = _display_far_out(item, display)
        if shown is not None and not _has_finite_point(item, shown):
            # Nothing finite to draw in this view. pyqtgraph's line drawing
            # then has no finite point to fill the gaps of a connect mask
            # from, and wrote past its buffer: an access violation that ended
            # the application (a signal of 20,000 samples, all NaN; release
            # test, December 2026). None hides the curve until there is one.
            return None
        if (
            shown is None or not getattr(item, '_step_lines', False)
            or len(shown.x) > _STEP_MAX_POINTS
        ):
            return shown
        # Asked for often between redraws: made once per display dataset.
        cached = getattr(item, '_stepped', None)
        if cached is None or cached[0] is not shown:
            step_x, step_y, step_connect = _step_points(shown.x, shown.y, shown.connect)
            cached = (shown, type(shown)(step_x, step_y, shown.xAllFinite,
                                         shown.yAllFinite, step_connect))
            item._stepped = cached
        return cached[1]

    curve._getDisplayDataset = get_display_dataset


# The widest a plot axis is set to by Fit: past it pyqtgraph's own
# arithmetic overflows, and a range of ±1.7e308 left the axis at [nan, nan].
_LARGEST_SHOWN = 1e300


def _shown(low: float, high: float) -> tuple[float, float]:
    """*low* to *high*, within ±_LARGEST_SHOWN."""
    return (min(max(low, -_LARGEST_SHOWN), _LARGEST_SHOWN),
            min(max(high, -_LARGEST_SHOWN), _LARGEST_SHOWN))


def _padded(low: float, high: float) -> tuple[float, float]:
    """*low* to *high* with 5 % of room above and below, as Fit shows a
    range: a flat signal gets room around its value. A range so wide that
    the room would not be a finite number is shown without it, and none
    reaches past ±_LARGEST_SHOWN."""
    low, high = _shown(low, high)
    pad = (high - low) * 0.05 if low != high else (1.0 if low == 0 else abs(low) * 0.05)
    padded = (low - pad, high + pad)
    if all(np.isfinite(padded)) and padded[0] < padded[1]:
        return padded
    return (low, high) if low < high else (low - 1.0, high + 1.0)


def _union_range(spans) -> tuple[float, float] | None:
    """The range covering every (low, high) in *spans*; None entries skipped."""
    low = high = None
    for span in spans:
        if span is None:
            continue
        low = span[0] if low is None else min(low, span[0])
        high = span[1] if high is None else max(high, span[1])
    return None if low is None else (low, high)


class PlotPanel(QWidget):
    selectionChanged = Signal(str)
    signalDropped = Signal(list)
    signalDroppedToStack = Signal(list, int)
    backgroundColorChanged = Signal(str)
    signalColorChanged = Signal(str, str)
    signalLineStyleChanged = Signal(str, str)
    # Time under a left click inside a plot area, except on a cursor line.
    plotAreaClicked = Signal(float)
    # The same for a left click with Shift held.
    plotAreaShiftClicked = Signal(float)
    # The user changed or removed the tag under the signal table (a PlotTag).
    tagChanged = Signal(object)
    # A column was shown or hidden from the table header: {name: shown}.
    columnChoicesChanged = Signal(dict)
    # "Show measurement events" was ticked or unticked in a plot's menu.
    eventsToggled = Signal(bool)
    # Cursor 1 is on and at this time, moved by any means: the Trace follows.
    cursor1Moved = Signal(float)
    # "Remove all signals" in the signal table's menu: the main window clears
    # the plot, as its Clear Plot button does.
    clearRequested = Signal()
    # "Properties…" in a signal's menu: the main window shows its definition.
    propertiesRequested = Signal(str)
    # A marker was added, deleted, renamed or dragged, or all of them were
    # replaced: the other tabs take the same markers.
    markersChanged = Signal()
    # Signals to move to another tab: their keys, and that tab's position,
    # or -1 for a new tab.
    moveToTabRequested = Signal(list, int)
    # The user closed one of the tab's panels: 'table', an XY view's key
    # ('xy', 'histogram-2', ...) or 'trace'.
    panelClosedByUser = Signal(str)
    # The user renamed the time plot: its new name.
    plotNameChanged = Signal(str)
    # The shaded stretches of time changed (a lane click, a view's bar, or
    # letting go of them).
    timeSpansChanged = Signal()

    # Adaptive data-point display: symbols are drawn only when the number of
    # samples visible in the current X viewport is at or below this cap (per
    # curve). Above it, the curve renders as a line only — this keeps huge
    # files fast while still revealing individual samples when zoomed in.
    _POINTS_VISIBLE_THRESHOLD: int = 2000
    # Debounce for recomputing the visible point slice on X-range changes, so
    # nothing is recomputed during an interactive drag-zoom (ms).
    _POINTS_DEBOUNCE_MS: int = 120
    _LINE_WIDTH: float = 2.8
    _SELECTED_LINE_WIDTH: float = 5.0
    _POINTS_LINE_WIDTH: float = 1.2
    _SELECTED_POINTS_LINE_WIDTH: float = 2.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: dict[str, PlottedSignal] = {}
        self._current_key: str | None = None
        self._cursor_label_base = 'Click the plot to place Cursor 1'
        self._show_points = False
        self._hide_lines = False
        # Each value held until the next sample; off: straight lines between them.
        self._step_lines = True
        # Adaptive-point machinery: a single-shot debounce timer coalesces the
        # bursts of sigXRangeChanged emitted during a drag-zoom into one
        # recompute, and _xrange_vb tracks which ViewBox we're currently
        # listening to (recreated on every rebuild / mode switch).
        self._points_timer = QTimer(self)
        self._points_timer.setSingleShot(True)
        self._points_timer.timeout.connect(self._update_adaptive_points)
        self._stats_timer = QTimer(self)
        self._stats_timer.setSingleShot(True)
        self._stats_timer.timeout.connect(self._update_statistics)
        self._xrange_vb: Any = None
        self._multi_axis = False
        self._stacked_mode = False
        self._multistack_mode = False
        # (key, series) -> core RawFormat or None; set by the main window.
        self._raw_format_lookup = None
        self._extra_axes: list[tuple[Any, Any]] = []
        self._stacked_plots: list[pg.PlotItem] = []
        self._stacked_row_keys: list[list[str]] = []
        self._stacked_stack_ids: list[int] = []
        self._stacked_vlines: list[pg.InfiniteLine] = []   # legacy (unused)
        # Per-row cursor line instances for stacked mode
        # (one InfiniteLine per row — they cannot be shared across scenes)
        self._stacked_c1_lines: list[pg.InfiniteLine] = []
        self._stacked_c2_lines: list[pg.InfiniteLine] = []
        # Stacked rows that are state lanes: the lane's key, None for curves.
        self._stacked_lane_rows: list[str | None] = []
        # key -> (series id, show_as, Lane or None): a signal's lane, worked
        # out once per series.
        self._lane_cache: dict[str, tuple[int, str, Any]] = {}
        # The state whose stretches a lane click shaded, and which of them
        # Cursor 1 is on; the next click on that state goes to the next one.
        self._lane_pick: tuple[str, float] | None = None
        self._lane_pick_index = 0
        self._lane_click_claimed = False
        self._proxy = None          # legacy name kept; now stores the connected scene
        # Whether these hooks are connected now. They are connected only in
        # some plot modes, and disconnecting one that is not makes PySide6 warn.
        self._multi_axis_resize_hooked = False
        self._stacked_click_hooked = False
        self._row_lookup: dict[str, int] = {}   # key → table row; rebuilt by _refresh_table
        self._color_cycle = cycle([
            '#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00',
            '#a65628', '#f781bf', '#17becf', '#bcbd22', '#1f77b4',
        ])
        self._background_color = '#000000'
        # Undo stack — stores (items_snapshot, current_key) tuples
        # Each snapshot is a shallow copy of _items key order + color.
        # Limited to _UNDO_DEPTH entries (oldest dropped first).
        self._undo_stack: list[tuple[dict, str | None]] = []
        self._UNDO_DEPTH: int = 3
        # Line styles waiting for their series to be added. A configuration is
        # loaded before the measurement finishes decoding, so the style has to
        # survive until add_series() sees the key. Entries are consumed on use.
        self._pending_line_styles: dict[str, str] = {}
        # Colours waiting the same way, for the signals of a saved tab: given
        # as each is added, the table is not refreshed once per signal.
        self._pending_colors: dict[str, str] = {}
        self._cursor1_enabled: bool = True   # MainWindow syncs it to its Cursor 1 button
        # Signal name display flags (default: signal name only)
        self._name_show_channel: bool = False
        self._name_show_message: bool = False
        self._collapsed_groups: dict[str, bool] = {}
        self._group_colors: dict[str, str] = {}  # name → '#rrggbb'; absent = theme
        self._cursor2_enabled: bool = False
        self._rect_zoom: bool = False           # Rectangle Zoom: a left drag zooms to a box
        # In Rectangle Zoom a click on the plot waits to see whether it is the
        # first half of a double-click, which fits the whole recording and
        # must not move a cursor on the way.
        self._pending_click: tuple[bool, float] | None = None   # (Shift held, time)
        self._pending_click_timer = QTimer(self)
        self._pending_click_timer.setSingleShot(True)
        self._pending_click_timer.timeout.connect(self._on_pending_click_timeout)
        self._checkbox_target_keys: list[str] = []  # pre-click multi-row snapshot
        self._batch_mode: bool = False          # True while batch-adding signals; suppresses per-add rebuilds
        self._rebuild_seq: int = 0              # bumped each rebuild and by fit_to_window(); lets deferred restores detect staleness
        # The other tabs signals can move to, as (position, name); set by the
        # tabs. Without it the signal menu has no "Move to tab".
        self.move_targets: Callable[[], list[tuple[int, str]]] | None = None
        self.setAcceptDrops(True)

        # ── Normal / multi-axis plot ──────────────────────────────────────
        _left_axis = _LeftAxis()
        self.plot = PlotView(axisItems={'left': _left_axis, 'bottom': GridAxis('bottom')},
                             viewBox=_ZoomViewBox(self))
        _left_axis._panel = self  # enables multi-axis drag routing in mouseDragEvent
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel('bottom', 'Time (seconds)')
        self.plot.setBackground(self._background_color)
        # Measurement events (MF4): (time on the plot's time base, name), and
        # the markers drawn for them while the plot menu's action is ticked.
        self._events: list[tuple[float, str]] = []
        self._event_lines: list[tuple[object, object]] = []
        self.events_action = QAction('Show measurement events', self)
        self.events_action.setCheckable(True)
        self.events_action.toggled.connect(self._on_events_toggled)
        # Markers the user set, by time, and the lines drawn for them.
        self._markers: list[PlotMarker] = []
        self._marker_lines: list[tuple[object, _MarkerLine]] = []
        # The times a clicked histogram bar covers, shaded on the plots.
        self._time_spans: list[tuple[float, float]] = []
        self._span_items: list[tuple[object, _TimeSpans]] = []
        # The view the marker names are laid out in (the top plot's).
        self._marker_names_view = None
        self._install_plot_background_menu()
        self._install_plot_click_deselect()

        self.plot_host = QWidget()
        _host_layout = QGridLayout(self.plot_host)
        _host_layout.setContentsMargins(0, 0, 0, 0)
        _host_layout.addWidget(self.plot, 0, 0)

        self.overlay_label = QLabel()
        self.overlay_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.overlay_label.setWordWrap(True)
        self.overlay_label.setStyleSheet(
            'QLabel { color: white; font-size: 20px; font-weight: 600; '
            'background-color: rgba(0,0,0,110); padding: 18px; border-radius: 8px; }'
        )
        _host_layout.addWidget(self.overlay_label, 0, 0, alignment=Qt.AlignmentFlag.AlignCenter)
        # State lanes under the Multi-Axis plot, above its time axis.
        _host_layout.setVerticalSpacing(0)
        self.lane_strip = LayoutView()
        self.lane_strip.setBackground(self._background_color)
        self.lane_strip.ci.setContentsMargins(0, 0, 0, 0)
        self.lane_strip.ci.setSpacing(0)
        self.lane_strip.hide()
        self.lane_strip.scene().sigMouseClicked.connect(self._on_strip_click)
        _host_layout.addWidget(self.lane_strip, 1, 0)
        self._strip_plots: list[pg.PlotItem] = []
        self._strip_lines: list[tuple[pg.InfiniteLine, pg.InfiniteLine]] = []
        self.plot.getAxis('left').geometryChanged.connect(self._fit_strip_axes)

        # ── Stacked plot (GraphicsLayoutWidget) ──────────────────────────
        self.glw = LayoutView()
        self.glw.setBackground(self._background_color)
        self.glw.setAcceptDrops(True)
        self.glw.viewport().setAcceptDrops(True)
        self.glw.dragEnterEvent = self._stacked_drag_enter
        self.glw.dragMoveEvent = self._stacked_drag_move
        self.glw.dragLeaveEvent = self._stacked_drag_leave
        self.glw.dropEvent = self._stacked_drop

        # MultiStack-only drop cue.  This is a child overlay rather than a
        # GraphicsLayout row so showing it cannot resize or shift any plots.
        self._new_stack_drop_indicator = QLabel(
            'Create new stack', self.glw.viewport()
        )
        self._new_stack_drop_indicator.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self._new_stack_drop_indicator.setStyleSheet(
            'QLabel { color: white; background-color: rgba(61, 158, 240, 210); '
            'border: 1px solid #8dccff; border-radius: 4px; '
            'font-weight: 600; padding: 2px 8px; }'
        )
        self._new_stack_drop_indicator.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )
        self._new_stack_drop_indicator.hide()

        # ── View switcher ─────────────────────────────────────────────────
        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(self.plot_host)   # index 0 – normal
        self.view_stack.addWidget(self.glw)          # index 1 – stacked

        # ── Cursor readout ────────────────────────────────────────────────
        # How to plot signals is told on the empty plot, so no hint line
        # under the plot repeats it.
        self.cursor_label = QLabel(self._cursor_label_base)
        self.cursor_label.setFont(_cursor_line_font(self.font()))
        # In the time plot's header band, in its own card: it gives way, cut
        # at its end, rather than hold the plot wider than the panels beside
        # it leave it.
        self.cursor_label.setMinimumWidth(1)
        self.cursor_label.hide()
        # On the line under the plots: which file the plotted signals come
        # from. A long name keeps its start and its extension.
        self.file_name_label = _ElidedLabel('', Qt.TextElideMode.ElideMiddle)
        self.file_name_label.setFont(self.cursor_label.font())
        self.file_name_label.hide()

        # ── Cursor 1: draggable vertical line (ON by default) ─────────────
        self.v_line = _CursorLine('C1', {'position': 0.95},
                                  _cursor_color_on(self._background_color))
        self.h_line = pg.InfiniteLine(angle=0, movable=False,
                                      pen=pg.mkPen(color='#555', width=1))
        self.v_line.sigPositionChanged.connect(self._on_cursor1_moved)
        self.plot.addItem(self.v_line, ignoreBounds=True)
        self.plot.addItem(self.h_line, ignoreBounds=True)

        # ── Cursor 2: draggable, off by default ──────────────────────────
        self.v_line2 = _CursorLine('C2', {'position': 0.85},
                                   _cursor_color_on(self._background_color),
                                   dashed=True)
        self.v_line2.sigPositionChanged.connect(self._on_cursor2_moved)
        # v_line2 not added to plot until cursor 2 is enabled

        # ── Signal table ──────────────────────────────────────────────────
        self.table = _ReorderTable(0, _HEX_COL + 1)
        self.table.setHorizontalHeaderLabels(
            ['☑', NAME_COLUMN, 'Cursor 1', 'Cursor 2', 'Unit', 'Ax', 'Axis', *STAT_COLUMNS,
             DELTA_COLUMN, HEX_COLUMN])
        self._column_choices = {name: shown for name, (_c, shown) in OPTIONAL_COLUMNS.items()}
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self._emit_selection)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.table.itemDoubleClicked.connect(self._on_table_item_double_clicked)
        self.table.cellClicked.connect(self._on_table_cell_clicked)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_table_menu)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(0)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)      # ☑
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive) # Signal
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive) # Cursor 1
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive) # Cursor 2
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive) # Unit
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)      # Ax
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)      # Axis
        self.table.setColumnWidth(0, 36)    # ☑ checkbox + group arrow
        self.table.setColumnWidth(1, 190)   # Signal
        self.table.setColumnWidth(2, 90)    # Cursor 1
        self.table.setColumnWidth(3, 90)    # Cursor 2
        self.table.setColumnWidth(4, 55)    # Unit
        self.table.setColumnWidth(5, 16)    # Ax swatch (multi-axis mode only)
        self.table.setColumnWidth(6, 36)    # Axis checkbox (multi-axis mode only)
        for col in range(_STAT_FIRST, self.table.columnCount()):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, 70)
        self.table.setColumnWidth(_DELTA_COL, 90)
        self.table.setColumnWidth(_HEX_COL, 80)
        hdr.moveSection(hdr.visualIndex(_DELTA_COL), hdr.visualIndex(3) + 1)
        hdr.moveSection(hdr.visualIndex(_HEX_COL), hdr.visualIndex(2) + 1)
        self.table.horizontalHeaderItem(_DELTA_COL).setToolTip(
            'Cursor 2 value minus Cursor 1 value.')
        self.table.horizontalHeaderItem(_HEX_COL).setToolTip(_HEX_TIP)
        self._apply_column_visibility()
        hdr.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        hdr.customContextMenuRequested.connect(self._show_table_header_menu)

        self.table_panel = QWidget()
        _panel_layout = QVBoxLayout(self.table_panel)
        _panel_layout.setContentsMargins(0, 0, 0, 0)
        _panel_layout.setSpacing(0)
        # The table is drawn as a card, as the time plot beside it is
        # (gui.panel_area), and lines up with the plot's card: the two cards
        # start on one line, the table's header is as tall as what heads the
        # plot, so its first row starts level with the plot, and they end on
        # one line (_match_table_to_plot). Above the card, the room beside
        # the plot buttons.
        self._table_top_gap = QWidget()
        self._table_top_gap.setObjectName('tableTopGap')
        self._table_top_gap.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._table_top_gap.setFixedHeight(0)
        _panel_layout.addWidget(self._table_top_gap)
        self.table_card = Card()
        self.table_card.setObjectName('tableCard')
        self.table_card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        _panel_layout.addWidget(self.table_card, stretch=1)
        _tbl_layout = self.table_card.content
        _tbl_layout.addWidget(self.table, stretch=1)
        # MultiStack: the table shrinks to its header, and under it each
        # stack gets a section of it, level with the stack.
        self._tbl_layout = _tbl_layout
        self._sections_on = False
        self._stack_sections = StackSectionArea(self, lambda view: _CheckDelegate(self, view))
        self._stack_sections.hide()
        _tbl_layout.addWidget(self._stack_sections, stretch=0)
        self._sections_timer = QTimer(self)
        self._sections_timer.setSingleShot(True)
        self._sections_timer.setInterval(0)
        self._sections_timer.timeout.connect(self._place_stack_sections)
        self.table_panel.installEventFilter(self)
        # As tall as what lies under the plots, the panel's margin and the
        # file name's line, so the table ends level with the plots.
        self._table_bottom_gap = QWidget()
        self._table_bottom_gap.setObjectName('tableBottomGap')
        self._table_bottom_gap.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._table_bottom_gap.setFixedHeight(0)
        _panel_layout.addWidget(self._table_bottom_gap)
        # The user's tag, on the file name's line. A double-click on the
        # strip, or its right-click menu, edits it.
        self._tag = PlotTag()
        self.tag_label = _ElidedLabel()
        self.tag_label.setObjectName('plotTag')
        self.tag_label.setFont(self.cursor_label.font())
        self.tag_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.tag_label.hide()
        # In the tag's place while there is none: how to add one.
        self.tag_hint = _ElidedLabel()
        self.tag_hint.setObjectName('plotTagHint')
        self.tag_hint.setFont(self.cursor_label.font())
        self.tag_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.tag_hint.set_full_text(TAG_HINT)
        self.tag_hint.hide()
        self._tag_layout = QHBoxLayout(self._table_bottom_gap)
        self._tag_layout.setSpacing(0)
        self._tag_layout.addWidget(self.tag_label)
        self._tag_layout.addWidget(self.tag_hint)
        self._table_bottom_gap.installEventFilter(self)
        # A tag with the date shows the new date from midnight on.
        self._tag_date_timer = QTimer(self)
        self._tag_date_timer.setSingleShot(True)
        self._tag_date_timer.timeout.connect(self._show_tag)
        self._show_tag()
        # Drag-and-drop onto the signal table:
        #   • Internal drags (row reorder) use _ReorderTable.startDrag → custom MIME
        #   • External drags (from SignalTreeWidget) use SignalTreeWidget.MIME_TYPE
        # Both paths share the same dragEnter / drop handlers below.
        self.table.setAcceptDrops(True)
        self.table.viewport().setAcceptDrops(True)
        self.table.setDragEnabled(True)
        self.table.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.table.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.table._panel = self  # back-reference used by _ReorderTable.startDrag
        self.table.dragEnterEvent  = self._table_drag_enter
        self.table.dragMoveEvent   = self._table_drag_move
        self.table.dragLeaveEvent  = self._table_drag_leave
        self.table.dropEvent       = self._table_drop

        # Thin horizontal line shown during internal row-reorder drags to mark
        # exactly where the dragged signal(s) will land.  It is a plain child
        # widget of the viewport so it floats above table content without any
        # paintEvent override.
        self._drop_indicator = QFrame(self.table.viewport())
        self._drop_indicator.setFixedHeight(2)
        self._drop_indicator.setStyleSheet('background-color: #3d9ef0;')
        self._drop_indicator.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._drop_indicator.hide()
        self._apply_panel_background()
        self._check_delegate = _CheckDelegate(self, self.table)
        self.table.setItemDelegateForColumn(0, self._check_delegate)
        self.table.setItemDelegateForColumn(6, self._check_delegate)

        # ── Root layout ───────────────────────────────────────────────────
        _root = QVBoxLayout(self)
        # None on the left: the gap between the signal table's card and
        # the plot's is the splitter's gutter alone (gui.main_window).
        _root.setContentsMargins(0, 4, 4, 4)
        # The tab's panels (gui.panel_area): the plots, and beside them the
        # views opened from Views: the plotted signals as a table
        # (set_table_view), XY plots, histograms and residency maps, as many
        # as wanted (add_xy_view), and the window's CAN Trace. view_stack
        # switches between the plots' two layouts as they are rebuilt.
        self.tabular = TabularView()
        # The plots set the height, never the table: its minimum height would
        # make the plot area taller.
        self.tabular.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        self.tabular.timeClicked.connect(self.plotAreaClicked.emit)
        self._table_view_on = False
        # The XY views by panel key, open or closed, in the order made: made
        # when first opened, so a tab without them pays nothing.
        self._xy_views: dict[str, XYView] = {}
        # Those open and given the plotted signals.
        self._xy_live: set[str] = set()
        self._plot_name = PLOT_NAME
        # The time plot's card: its header band, then the plots. The band
        # holds the cursor readout. It keeps its height under the empty plot,
        # so plotting the first signals resizes neither the plot nor the
        # table beside it, which would draw every stacked row once more.
        self.plot_header = HeaderBand()
        _header = QHBoxLayout(self.plot_header)
        # Right: the panel's maximise, beside other panels (gui.panel_area).
        _header.setContentsMargins(6, 0, 0, 0)
        _header.setSpacing(0)
        _header.addWidget(self.cursor_label, stretch=1)
        self.plot_card = QWidget()
        _card = QVBoxLayout(self.plot_card)
        _card.setContentsMargins(0, 0, 0, 0)
        _card.setSpacing(0)
        _card.addWidget(self.plot_header)
        _card.addWidget(self.view_stack, stretch=1)
        self.panels = PanelArea()
        # The time plot stays: a tab keeps one.
        self.panels.add('plot', self.plot_card, self._plot_name,
                        closable=False, floatable=False, home={'edge': 'left'},
                        rename=self.rename_plot, header=self.plot_header)
        # Where the table opens the first time: right of the plots. XY views
        # go right of everything (_make_xy_view).
        self.panels.add('table', self.tabular, 'Table',
                        home={'beside': 'plot', 'side': 'right', 'share': self._TABLE_VIEW_SHARE},
                        name_label=self.tabular.name_label, header=self.tabular.header)
        self.panels.panelClosed.connect(self._on_panel_closed)
        self.panels.panelsChanged.connect(self._sync_xy_views)
        _root.addWidget(self.panels, stretch=1)
        # The file name's line, under the plots, level with the tag under
        # the table. It keeps a line's height without a file name, but no
        # width, for the same reason as the band.
        self._file_line = QWidget()
        self._file_line.setMinimumHeight(self.file_name_label.sizeHint().height())
        _file_line = QHBoxLayout(self._file_line)
        _file_line.setContentsMargins(0, 0, 0, 0)
        _file_line.setSpacing(0)
        _file_line.addWidget(self.file_name_label, stretch=1)
        _root.addWidget(self._file_line)
        self.view_stack.installEventFilter(self)

        self._setup_mouse_proxy()
        self._update_empty_state_ui()

    # ── Drag / drop ───────────────────────────────────────────────────────

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(SignalTreeWidget.MIME_TYPE):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        if not event.mimeData().hasFormat(SignalTreeWidget.MIME_TYPE):
            event.ignore()
            return
        payload = bytes(event.mimeData().data(SignalTreeWidget.MIME_TYPE)).decode('utf-8')
        keys = [p.strip() for p in payload.splitlines() if p.strip()]
        if keys:
            self.signalDropped.emit(keys)
            event.acceptProposedAction()
        else:
            event.ignore()

    def _stacked_drag_enter(self, event) -> None:
        mime = event.mimeData()
        if mime.hasFormat(SignalTreeWidget.MIME_TYPE):
            event.acceptProposedAction()
        elif (self._multistack_mode and
              mime.hasFormat(_ReorderTable._ROW_REORDER_MIME)):
            event.acceptProposedAction()
        else:
            event.ignore()

    def _stacked_drag_move(self, event) -> None:
        mime = event.mimeData()
        if (self._multistack_mode and
                mime.hasFormat(_ReorderTable._ROW_REORDER_MIME)):
            event.acceptProposedAction()
            is_new_stack, _before_stack, indicator_y = (
                self._stacked_new_stack_target(event)
            )
            if is_new_stack:
                self._show_new_stack_drop_indicator(indicator_y)
            else:
                self._hide_new_stack_drop_indicator()
            return
        self._hide_new_stack_drop_indicator()
        self._stacked_drag_enter(event)

    def _stacked_drag_leave(self, event) -> None:
        self._hide_new_stack_drop_indicator()

    def _show_new_stack_drop_indicator(self, y: int) -> None:
        indicator = self._new_stack_drop_indicator
        viewport = self.glw.viewport()
        height = 26
        width = max(120, viewport.width() - 16)
        top = max(0, min(int(y) - height // 2, viewport.height() - height))
        indicator.setGeometry(8, top, width, height)
        indicator.show()
        indicator.raise_()

    def _hide_new_stack_drop_indicator(self) -> None:
        self._new_stack_drop_indicator.hide()

    def _stacked_new_stack_target(
        self, event
    ) -> tuple[bool, int | None, int]:
        """Return a between-row MultiStack target for an internal drag.

        The second result is the stack that the new row should be inserted
        before; ``None`` means append after the final row.  The final result is
        the viewport Y coordinate used by the temporary visual cue.
        """
        if not self._multistack_mode or not self._stacked_plots:
            return False, None, 0
        try:
            local = event.position().toPoint()
            scene_pos = self.glw.mapToScene(local)
        except Exception:
            return False, None, 0

        rows: list[tuple[QRectF, int]] = []
        for row, plot in enumerate(self._stacked_plots):
            if row >= len(self._stacked_stack_ids):
                continue
            rows.append((plot.sceneBoundingRect(), self._stacked_stack_ids[row]))
        if not rows:
            return False, None, 0

        boundaries: list[tuple[float, int | None]] = [
            (rows[0][0].top(), rows[0][1])
        ]
        for index in range(1, len(rows)):
            previous_rect = rows[index - 1][0]
            next_rect, next_stack = rows[index]
            if next_stack == rows[index - 1][1]:
                continue   # a stack's lane under its curves, not between stacks
            boundaries.append((
                (previous_rect.bottom() + next_rect.top()) / 2.0,
                next_stack,
            ))
        boundaries.append((rows[-1][0].bottom(), None))

        boundary_y, before_stack = min(
            boundaries, key=lambda entry: abs(scene_pos.y() - entry[0])
        )
        # Keep the target narrow enough that dropping in the body of a plot
        # continues to mean "add to this stack".
        if abs(scene_pos.y() - boundary_y) > 18.0:
            return False, None, local.y()
        try:
            indicator_y = self.glw.mapFromScene(
                QPointF(scene_pos.x(), boundary_y)
            ).y()
        except Exception:
            indicator_y = local.y()
        return True, before_stack, indicator_y

    def _stacked_drop_target(self, event) -> int | None:
        """Return the MultiStack row ID underneath a GraphicsLayout drop."""
        try:
            local = event.position().toPoint()
            scene_pos = self.glw.mapToScene(local)
        except Exception:
            return None
        for row, plot in enumerate(self._stacked_plots):
            if plot.sceneBoundingRect().contains(scene_pos):
                if row < len(self._stacked_stack_ids):
                    return self._stacked_stack_ids[row]
                return None
        return None

    @staticmethod
    def _decode_signal_mime(mime, mime_type: str) -> list[str]:
        payload = bytes(mime.data(mime_type)).decode('utf-8')
        return [part.strip() for part in payload.splitlines() if part.strip()]

    def _stacked_drop(self, event) -> None:
        self._hide_new_stack_drop_indicator()
        mime = event.mimeData()
        if mime.hasFormat(SignalTreeWidget.MIME_TYPE):
            keys = self._decode_signal_mime(mime, SignalTreeWidget.MIME_TYPE)
            if not keys:
                event.ignore()
                return
            target_stack = self._stacked_drop_target(event)
            if self._multistack_mode and target_stack is not None:
                self.signalDroppedToStack.emit(keys, target_stack)
            else:
                self.signalDropped.emit(keys)
            event.acceptProposedAction()
            return

        if (self._multistack_mode and
                mime.hasFormat(_ReorderTable._ROW_REORDER_MIME)):
            keys = self._decode_signal_mime(mime, _ReorderTable._ROW_REORDER_MIME)
            is_new_stack, before_stack, _indicator_y = (
                self._stacked_new_stack_target(event)
            )
            if is_new_stack:
                if self.move_signals_to_new_stack(
                    keys, before_stack, at_drop_position=True
                ):
                    event.acceptProposedAction()
                else:
                    event.ignore()
                return
            target_stack = self._stacked_drop_target(event)
            if target_stack is not None and self.move_signals_to_stack(keys, target_stack):
                event.acceptProposedAction()
            else:
                event.ignore()
            return
        event.ignore()

    @staticmethod
    def _normalized_unit(unit: str | None) -> str:
        return (unit or '').strip().casefold()

    def multistack_units_mismatch(
        self,
        keys: list[str],
        target_stack: int,
        extra_units: list[str] | None = None,
    ) -> bool:
        """Return whether a proposed row would contain unlike units."""
        units = {
            self._normalized_unit(plotted.series.unit)
            for plotted in self._items.values()
            if plotted.multistack_id == target_stack and plotted.visible
        }
        units.update(
            self._normalized_unit(self._items[key].series.unit)
            for key in keys if key in self._items
        )
        units.update(self._normalized_unit(unit) for unit in (extra_units or []))
        return len(units) > 1

    def confirm_multistack_units(
        self,
        keys: list[str],
        target_stack: int,
        extra_units: list[str] | None = None,
    ) -> bool:
        """Ask before overlaying signals with different units in one stack."""
        if not self.multistack_units_mismatch(keys, target_stack, extra_units):
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle('MultiStack unit warning')
        box.setText('To have proper scale, drop signal with same unit.')
        continue_button = box.addButton('Continue', QMessageBox.ButtonRole.AcceptRole)
        box.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is continue_button

    def move_signals_to_stack(
        self,
        keys: list[str],
        target_stack: int,
        *,
        confirm_units: bool = True,
    ) -> bool:
        """Move already-plotted signals into a MultiStack row."""
        if not self._multistack_mode:
            return False
        moved = [key for key in keys if key in self._items]
        if not moved:
            return False
        if not any(item.multistack_id == target_stack for item in self._items.values()):
            return False
        changed = [key for key in moved
                   if self._items[key].multistack_id != target_stack]
        if not changed:
            return True
        if confirm_units and not self.confirm_multistack_units(changed, target_stack):
            return False
        self._push_undo()
        for key in changed:
            self._items[key].multistack_id = target_stack
        self._rebuild_curves(preserve_selection=True)
        self._restore_selection(moved)
        return True

    def can_move_signals_to_new_stack(self, keys: list[str]) -> bool:
        """Return whether detaching *keys* would create a different stack."""
        if not self._multistack_mode:
            return False
        moved = {key for key in keys if key in self._items}
        if not moved:
            return False
        source_stacks = {self._items[key].multistack_id for key in moved}
        if len(source_stacks) != 1:
            return True
        source_stack = next(iter(source_stacks))
        source_members = {
            key for key, item in self._items.items()
            if item.multistack_id == source_stack
        }
        return moved != source_members

    def _confirm_new_multistack_units(self, keys: list[str]) -> bool:
        units = {
            self._normalized_unit(self._items[key].series.unit)
            for key in keys if key in self._items
        }
        if len(units) <= 1:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle('MultiStack unit warning')
        box.setText('To have proper scale, drop signal with same unit.')
        continue_button = box.addButton(
            'Continue', QMessageBox.ButtonRole.AcceptRole
        )
        box.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is continue_button

    def _multistack_y_ranges_by_signal(self) -> dict[str, list[float]]:
        ranges: dict[str, list[float]] = {}
        for row, keys in enumerate(self._stacked_row_keys):
            if row >= len(self._stacked_plots):
                continue
            try:
                y_range = list(self._stacked_plots[row].vb.viewRange()[1])
            except Exception:
                continue
            for key in keys:
                ranges[key] = y_range
        return ranges

    def _restore_multistack_y_ranges_by_signal(
        self, ranges: dict[str, list[float]], rebuild_seq: int
    ) -> None:
        def restore() -> None:
            if self._rebuild_seq != rebuild_seq:
                return
            for row, keys in enumerate(self._stacked_row_keys):
                if row >= len(self._stacked_plots):
                    continue
                y_range = next((ranges[key] for key in keys if key in ranges), None)
                if not y_range:
                    continue
                try:
                    plot = self._stacked_plots[row]
                    plot.setYRange(y_range[0], y_range[1], padding=0)
                    plot.vb.enableAutoRange(x=False, y=False)
                    plot.vb.setAutoVisible(x=False, y=False)
                except Exception:
                    pass

        restore()
        QTimer.singleShot(0, restore)

    def move_signals_to_new_stack(
        self,
        keys: list[str],
        before_stack: int | None = None,
        *,
        at_drop_position: bool = False,
    ) -> bool:
        """Detach selected signals into one new MultiStack row.

        ``before_stack`` is supplied by the between-row drop target.  For the
        context-menu command, the new row is inserted immediately below the
        first selected signal's current row.
        """
        requested = set(keys)
        moved = [key for key in self._items if key in requested]
        if not self.can_move_signals_to_new_stack(moved):
            return False
        if not self._confirm_new_multistack_units(moved):
            return False

        y_ranges = self._multistack_y_ranges_by_signal()
        old_order = sorted({item.multistack_id for item in self._items.values()})
        source_stack = self._items[moved[0]].multistack_id
        if before_stack is None and not at_drop_position:
            source_index = old_order.index(source_stack)
            if source_index + 1 < len(old_order):
                before_stack = old_order[source_index + 1]

        moved_set = set(moved)
        groups: list[tuple[int | None, list[str]]] = []
        for stack_id in old_order:
            members = [
                key for key, item in self._items.items()
                if item.multistack_id == stack_id and key not in moved_set
            ]
            if members:
                groups.append((stack_id, members))

        insert_at = len(groups)
        if before_stack is not None:
            old_before_index = old_order.index(before_stack)
            for index, (stack_id, _members) in enumerate(groups):
                if old_order.index(stack_id) >= old_before_index:
                    insert_at = index
                    break
        groups.insert(insert_at, (None, moved))

        self._push_undo()
        for new_stack_id, (_old_stack_id, members) in enumerate(groups):
            for key in members:
                self._items[key].multistack_id = new_stack_id

        self._rebuild_curves(preserve_selection=True)
        self._restore_selection(moved)
        self._restore_multistack_y_ranges_by_signal(
            y_ranges, self._rebuild_seq
        )
        return True

    # ── Public setters ────────────────────────────────────────────────────

    def set_show_points(self, show: bool) -> None:
        """Toggle adaptive data-point display.

        Points live on a per-curve ScatterPlotItem that is only ever fed the
        visible slice (see :meth:`_update_adaptive_points`), so toggling is
        instant even on multi-million-sample files — no data is re-pushed into
        the line.
        """
        self._show_points = bool(show)
        if not self._show_points:
            self._hide_lines = False
        # Keep the data-point markers prominent: use a finer line while they
        # are displayed, then restore the normal line widths when hidden.
        self._refresh_highlight()
        # In stacked mode each PlotItem triggers its own repaint when its scene
        # changes.  Suppress individual paint events so all N rows coalesce into
        # one repaint pass when setUpdatesEnabled(True) is restored.
        if self._stacked_mode:
            self.glw.setUpdatesEnabled(False)
        try:
            if self._show_points:
                # Create a scatter for each visible curve, then fill the
                # currently-visible slice in one pass.
                self._ensure_scatters()
                self._update_adaptive_points()
            else:
                # Tear the scatters down entirely so nothing lingers to repaint.
                for plotted in self._items.values():
                    self._remove_scatter(plotted)
        finally:
            if self._stacked_mode:
                self.glw.setUpdatesEnabled(True)

    def set_step_lines(self, step: bool) -> None:
        """Draw each value held until the next sample, or straight lines.

        Only the drawing changes: each curve redraws what is in view from the
        data it already holds.
        """
        self._step_lines = bool(step)
        if self._stacked_mode:
            self.glw.setUpdatesEnabled(False)
        try:
            for plotted in self._items.values():
                if plotted.curve is not None:
                    plotted.curve._step_lines = self._step_lines
                    plotted.curve.updateItems(styleUpdate=False)
        finally:
            if self._stacked_mode:
                self.glw.setUpdatesEnabled(True)

    def step_lines(self) -> bool:
        return self._step_lines

    def set_hide_lines(self, hide: bool) -> None:
        """Hide curve lines only while point markers are enabled."""
        self._hide_lines = bool(hide and self._show_points)
        self._refresh_highlight()
        if self._hide_lines:
            # Adaptive points are normally omitted when zoomed far out. In
            # point-only mode refresh them immediately so the plot stays non-empty.
            self._ensure_scatters()
            self._update_adaptive_points()

    def set_multi_axis(self, enabled: bool) -> None:
        saved_x_range = self._visible_x_range()
        self._multi_axis = bool(enabled)
        if enabled:
            self._stacked_mode = False
            self._multistack_mode = False
        self._apply_column_visibility()   # Ax swatch and Axis checkbox
        self._rebuild_curves(
            preserve_selection=True,
            preserved_x_range=saved_x_range,
            preserve_y_range=False,
        )

    def _visible_x_range(self) -> list[float] | None:
        """Return the X range of the plot layout currently shown to the user."""
        try:
            if self.view_stack.currentIndex() == 1 and self._stacked_plots:
                return list(self._stacked_plots[0].vb.viewRange()[0])
            return list(self.plot.plotItem.vb.viewRange()[0])
        except Exception:
            return None

    def _unit_key(self, unit: str | None, signal_key: str, own_axis: bool = False) -> str:
        """Normalize a unit string to a group key.

        Signals with the same normalized unit share one Y axis in multi-axis mode.
        Empty/None units are never merged — each gets its own unique key.
        own_axis=True forces a per-signal key regardless of unit.
        """
        if own_axis:
            return f'__own__{signal_key}'
        if unit and unit.strip():
            return unit.strip().lower()
        return f'__no_unit__{signal_key}'

    def _current_view_centre(self) -> float:
        """Return the x-centre of the currently visible range (any mode)."""
        try:
            if self._stacked_mode and self._stacked_plots:
                xr = self._stacked_plots[0].vb.viewRange()[0]
            else:
                xr = self.plot.plotItem.vb.viewRange()[0]
            return (xr[0] + xr[1]) / 2.0
        except Exception:
            return 0.0

    def set_cursor1_enabled(self, enabled: bool) -> None:
        """Show/hide Cursor 1 and its table column. When turned ON, always
        centres it in the current view."""
        self._cursor1_enabled = bool(enabled)
        self._apply_column_visibility()
        self._show_cursor1_lines()
        if enabled:
            self.move_cursor1(self._current_view_centre())
        else:
            self._update_cursor_labels()

    def _show_cursor1_lines(self) -> None:
        """Show or hide every Cursor 1 line to match _cursor1_enabled.

        Hidden rather than removed or drawn with a transparent pen: a hidden
        line takes no hover or drag, where a transparent one still turned red
        under the mouse and could be dragged while Cursor 1 was off.
        """
        for line in (self.v_line, *self._stacked_c1_lines):
            line.setVisible(self._cursor1_enabled)

    def move_cursor1(self, x: float) -> None:
        """Put Cursor 1 at time x in every layout and refresh its values."""
        self.v_line.blockSignals(True)
        self.v_line.setPos(x)
        self.v_line.blockSignals(False)
        self._syncing_c1 = True
        try:
            for line in self._stacked_c1_lines:
                line.setPos(x)
        finally:
            self._syncing_c1 = False
        if self._items:
            self._update_table_values(x, col=2)
        self._update_cursor_labels()

    def move_cursor2(self, x: float) -> None:
        """Put Cursor 2 at time x in every layout and refresh its values."""
        self.v_line2.blockSignals(True)
        self.v_line2.setPos(x)
        self.v_line2.blockSignals(False)
        self._syncing_c2 = True
        try:
            for line in self._stacked_c2_lines:
                line.setPos(x)
        finally:
            self._syncing_c2 = False
        if self._items and self._cursor2_enabled:
            self._update_table_values(x, col=3)
        self._update_cursor_labels()

    def _bring_cursors_into(self, x_min: float, x_max: float) -> None:
        """Move a cursor that lies outside [x_min, x_max] into it.

        After an earlier, longer recording a cursor can be left far past the
        end of the one now plotted, out of view.
        """
        width = x_max - x_min
        if not x_min <= self.v_line.value() <= x_max:
            self.move_cursor1(x_min + width / 2)
        if not x_min <= self.v_line2.value() <= x_max:
            self.move_cursor2(x_min + width * 0.6)

    def set_cursor2_enabled(self, enabled: bool) -> None:
        """Show/hide Cursor 2. When turned ON, always centres it in the current view."""
        self._cursor2_enabled = bool(enabled)
        cx = self._current_view_centre()
        try:
            if self._stacked_mode and self._stacked_plots:
                xr = self._stacked_plots[0].vb.viewRange()[0]
            else:
                xr = self.plot.plotItem.vb.viewRange()[0]
        except Exception:
            xr = [0.0, 10.0]
        # A tenth of the visible width right of the centre keeps Cursor 2 in
        # view however short or long the visible section is.
        cx2 = cx + abs(xr[1] - xr[0]) * 0.1
        self.v_line2.setPos(cx2)
        if enabled:
            if self._stacked_mode:
                # Rebuild stacked rows with C2 lines (triggers _rebuild_curves)
                # If lines already exist, just show them
                if self._stacked_c2_lines:
                    for line in self._stacked_c2_lines:
                        line.setPos(cx2)
                        line.setVisible(True)
                else:
                    # Rebuild to add C2 lines to all rows
                    self._rebuild_curves(preserve_selection=True)
            else:
                try: self.plot.addItem(self.v_line2, ignoreBounds=True)
                except Exception: pass
            self._apply_column_visibility()
            if self._items:
                self._update_table_values(cx2, col=3)
        else:
            if self._stacked_mode:
                # Hidden, not drawn transparent, so it takes no hover or drag.
                for line in self._stacked_c2_lines:
                    line.setVisible(False)
            else:
                try: self.plot.removeItem(self.v_line2)
                except Exception: pass
            self._apply_column_visibility()
        self._update_cursor_labels()

    def set_stacked(self, enabled: bool) -> None:
        """Toggle INCA/CANdb-style stacked layout (one row per signal, shared X)."""
        saved_x_range = self._visible_x_range()
        self._stacked_mode = bool(enabled)
        self._multistack_mode = False
        if enabled:
            self._multi_axis = False
        self._rebuild_curves(
            preserve_selection=True,
            preserved_x_range=saved_x_range,
            preserve_y_range=False,
        )

    def set_multistack(self, enabled: bool) -> None:
        """Toggle stacked rows that can contain multiple overlaid signals."""
        saved_x_range = self._visible_x_range()
        self._multistack_mode = bool(enabled)
        self._stacked_mode = bool(enabled)
        if enabled:
            self._multi_axis = False
            self._ensure_multistack_assignments()
        self._rebuild_curves(
            preserve_selection=True,
            preserved_x_range=saved_x_range,
            preserve_y_range=False,
        )

    def _next_multistack_id(self) -> int:
        used = [item.multistack_id for item in self._items.values()
                if item.multistack_id >= 0]
        return (max(used) + 1) if used else 0

    def _ensure_multistack_assignments(self) -> None:
        """Give every unassigned signal its own row without changing saved rows."""
        next_id = self._next_multistack_id()
        for plotted in self._items.values():
            if plotted.multistack_id < 0:
                plotted.multistack_id = next_id
                next_id += 1

    def add_series(self, key: str, series: SignalSeries, color: str | None = None) -> None:
        if key in self._items:
            return
        if not self._batch_mode:
            self._push_undo()
        # A queued colour takes the place of the next one, which is still used
        # up, so the signals added after it get the colours they always got.
        color = usable_colour(color)
        default = next(self._color_cycle) if color is None else None
        color = color or self._pending_colors.pop(key, None) or default
        was_empty = not self._items
        multistack_id = self._next_multistack_id() if self._multistack_mode else -1
        self._items[key] = PlottedSignal(
            key=key,
            series=series,
            curve=None,
            color=color,
            multistack_id=multistack_id,
            line_style=self._pending_line_styles.pop(key, DEFAULT_LINE_STYLE),
        )
        if self._current_key is None:
            self._current_key = key
        if not self._batch_mode:
            self._rebuild_curves(preserve_selection=True)
            self._update_empty_state_ui()
            # Only auto-fit when adding the very first signal; otherwise
            # _rebuild_curves has already restored the saved view range.
            if was_empty:
                self.fit_to_window()

    def take_series(self, signals: list[PlottedSignal]) -> list[str]:
        """Plot signals moved here from another tab, as they looked there.

        Each keeps its colour, line style, visibility, group and axis, and
        signals that shared a MultiStack row share one here too. A signal
        already plotted here stays as it is. One undo step; returns the keys
        added.
        """
        signals = [moved for moved in signals if moved.key not in self._items]
        if not signals:
            return []
        rows: dict[int, int] = {}
        self.begin_batch_add()
        try:
            for moved in signals:
                self.add_series(moved.key, moved.series, color=moved.color)
                plotted = self._items[moved.key]
                plotted.visible = moved.visible
                plotted.group = moved.group
                plotted.axis_visible = moved.axis_visible
                plotted.own_axis = moved.own_axis
                plotted.line_style = moved.line_style
                plotted.show_as = moved.show_as
                if moved.multistack_id >= 0:
                    if moved.multistack_id not in rows:
                        rows[moved.multistack_id] = (
                            plotted.multistack_id if plotted.multistack_id >= 0
                            else self._next_multistack_id())
                    plotted.multistack_id = rows[moved.multistack_id]
        finally:
            self.end_batch_add()
        return [moved.key for moved in signals]

    def replace_series(self, key: str, series: SignalSeries, redraw: bool = True) -> bool:
        """Replace plotted data without changing its visual or viewport state.

        With ``redraw`` False the curve shows the old data until the next
        rebuild, so replacing several series costs one rebuild, not one each.
        """
        plotted = self._items.get(key)
        if plotted is None:
            return False
        plotted.series = series
        plotted.raw_format = _UNRESOLVED
        # Undo snapshots must not retain the previous calculated arrays.
        for snapshot, _current_key in self._undo_stack:
            if key in snapshot:
                snapshot[key].series = series
        if redraw:
            self.redraw()
        return True

    def redraw(self) -> None:
        """Rebuild every curve from its series, keeping the view and selection."""
        self._rebuild_curves(preserve_selection=True, preserve_y_range=True)

    def rename_series_key(self, old_key: str, new_key: str) -> bool:
        """Rename a plotted key without losing order, styling, view, or history."""
        if old_key not in self._items:
            return False
        if new_key in self._items:
            raise ValueError(f"A plotted signal already uses key: {new_key}")

        selected = [
            new_key if key == old_key else key for key in self.selected_keys()
        ]
        plotted = self._items[old_key]
        plotted.key = new_key
        for view in self._xy_views.values():
            view.rename_signal(old_key, new_key)
        self._items = {
            (new_key if key == old_key else key): item
            for key, item in self._items.items()
        }
        if self._current_key == old_key:
            self._current_key = new_key

        renamed_history = []
        for snapshot, current_key in self._undo_stack:
            if old_key in snapshot:
                snapshot[old_key].key = new_key
                snapshot = {
                    (new_key if key == old_key else key): item
                    for key, item in snapshot.items()
                }
            if current_key == old_key:
                current_key = new_key
            renamed_history.append((snapshot, current_key))
        self._undo_stack = renamed_history

        self._rebuild_curves(preserve_selection=False, preserve_y_range=True)
        if selected:
            self._restore_selection(selected)
        return True

    def forget_series(self, key: str) -> None:
        """Remove a series and purge it from undo history to release its data."""
        self.remove_series(key)
        cleaned = []
        for snapshot, current_key in self._undo_stack:
            snapshot.pop(key, None)
            cleaned.append((snapshot, None if current_key == key else current_key))
        self._undo_stack = cleaned

    def discard_undo_history(self) -> None:
        """Drop snapshots when the underlying measurement is being replaced."""
        self._undo_stack.clear()

    def begin_batch_add(self) -> None:
        """Start a batch-add session. Suppresses per-signal rebuilds; call end_batch_add() when done."""
        self._push_undo()
        self._batch_mode = True
        self._batch_started_empty = not bool(self._items)

    def end_batch_add(self) -> None:
        """Finish a batch-add session. Triggers a single rebuild + fit for all queued signals."""
        self._batch_mode = False
        if self._items:
            self._rebuild_curves(preserve_selection=True)
            self._update_empty_state_ui()
            # Auto-fit only when the plot was empty before the batch (e.g. loading
            # a config into an empty plot); otherwise preserve the existing view.
            if self._batch_started_empty:
                self.fit_to_window()

    # ── Internal: clear all rendered items ────────────────────────────────

    def _clear_rendered_items(self) -> None:
        # Disconnect resize hook before clearing
        if self._multi_axis_resize_hooked:
            self.plot.plotItem.vb.sigResized.disconnect(self._update_multi_axis_views)
            self._multi_axis_resize_hooked = False

        # Stop listening for X-range changes and cancel any pending point
        # recompute — the ViewBoxes and scatters are about to be destroyed.
        self._points_timer.stop()
        if self._xrange_vb is not None:
            try:
                self._xrange_vb.sigXRangeChanged.disconnect(self._on_xrange_changed)
            except Exception:
                pass
            self._xrange_vb = None

        try:
            self.plot.plotItem.clear()
        except Exception:
            pass

        # Scatters are children of the main plot / extra ViewBoxes / stacked
        # plots, so plotItem.clear(), the extra-axis scene removal below, and
        # glw.clear() all destroy them — just drop our references.
        for plotted in self._items.values():
            plotted.curve = None
            plotted.scatter = None
            plotted.axis = None
            plotted.view_box = None
            plotted.lane = None
        self._clear_lane_strip()

        for axis, vb in self._extra_axes:
            try:
                self.plot.plotItem.scene().removeItem(axis)
            except Exception:
                pass
            try:
                self.plot.plotItem.scene().removeItem(vb)
            except Exception:
                pass
        self._extra_axes.clear()

        self.plot.showAxis('right', False)
        self.plot.getAxis('right').setLabel('')
        self.plot.setLabel('left', 'Value')
        self.plot.getAxis('left').setWidth(55)

        # Save cursor positions before destroying the old InfiniteLines
        _saved_c1 = self.v_line.value() if hasattr(self, 'v_line') else 0.0
        _saved_c2 = self.v_line2.value() if (self._cursor2_enabled and hasattr(self, 'v_line2')) else 0.0

        # Recreate draggable cursor lines preserving movable=True
        self.v_line = _CursorLine('C1', {'position': 0.95},
                                  _cursor_color_on(self._background_color))
        self.v_line.setPos(_saved_c1)   # restore position immediately
        self.v_line.setVisible(self._cursor1_enabled)
        self.h_line = pg.InfiniteLine(angle=0, movable=False,
                                      pen=pg.mkPen(color='#555', width=1))
        self.v_line.sigPositionChanged.connect(self._on_cursor1_moved)
        self.plot.addItem(self.v_line, ignoreBounds=True)
        self.plot.addItem(self.h_line, ignoreBounds=True)
        # Re-add cursor 2 if it was enabled
        if self._cursor2_enabled:
            try:
                self.v_line2.sigPositionChanged.disconnect()
            except Exception:
                pass
            self.v_line2 = _CursorLine('C2', {'position': 0.85},
                                       _cursor_color_on(self._background_color),
                                       dashed=True)
            self.v_line2.setPos(_saved_c2)  # restore position immediately
            self.v_line2.sigPositionChanged.connect(self._on_cursor2_moved)
            self.plot.addItem(self.v_line2, ignoreBounds=True)

        # Clear stacked items
        # Fix 2: disconnect stacked right-click before clearing scene
        if self._stacked_click_hooked:
            self.glw.scene().sigMouseClicked.disconnect(self._on_stacked_scene_click)
            self._stacked_click_hooked = False
        self._stacked_vlines.clear()
        self._stacked_c1_lines.clear()  # per-row C1 lines (each row owns its instance)
        self._stacked_c2_lines.clear()  # per-row C2 lines
        self._stacked_plots.clear()
        self._stacked_row_keys.clear()
        self._stacked_stack_ids.clear()
        self._stacked_lane_rows.clear()
        try:
            self.glw.clear()
        except Exception:
            pass

    # ── Internal: rebuild ─────────────────────────────────────────────────

    def _rebuild_curves(
        self,
        preserve_selection: bool = False,
        preserved_x_range: list[float] | None = None,
        preserve_y_range: bool = True,
    ) -> None:
        selected = self.selected_keys() if preserve_selection else []

        # Save X and Y view ranges before destroying rendered items so that
        # add/remove operations don't snap the viewport back to full extent.
        _saved_xr: list | None = preserved_x_range
        _saved_yr: list | None = None           # standard overlay: one shared Y range
        _saved_yr_by_key: dict[object, list] = {}  # stacked: per-signal/stack key
        _saved_yr_by_unit: dict[str, list] = {} # multi-axis: per-unit-group key

        if self._stacked_mode and self._stacked_plots:
            if _saved_xr is None:
                try:
                    _saved_xr = list(self._stacked_plots[0].vb.viewRange()[0])
                except Exception:
                    pass
            if preserve_y_range:
                for i, row_keys in enumerate(self._stacked_row_keys):
                    if i >= len(self._stacked_plots) or not row_keys or self._is_lane_row(i):
                        continue
                    row_key = (
                        self._stacked_stack_ids[i]
                        if self._multistack_mode and i < len(self._stacked_stack_ids)
                        else row_keys[0]
                    )
                    try:
                        _saved_yr_by_key[row_key] = list(
                            self._stacked_plots[i].vb.viewRange()[1])
                    except Exception:
                        pass
        elif not self._stacked_mode:
            if _saved_xr is None:
                try:
                    _saved_xr = list(self.plot.plotItem.vb.viewRange()[0])
                except Exception:
                    pass
            if preserve_y_range and self._multi_axis:
                # Save one Y range per unit group (keyed by normalized unit).
                # Multiple signals sharing a ViewBox get the same range entry.
                _seen_ukeys: set[str] = set()
                for key, plotted in self._items.items():
                    if not plotted.visible or plotted.lane is not None:
                        continue
                    ukey = self._unit_key(plotted.series.unit, key, plotted.own_axis)
                    if ukey in _seen_ukeys:
                        continue
                    _seen_ukeys.add(ukey)
                    try:
                        if plotted.view_box is None:
                            _saved_yr_by_unit[ukey] = list(
                                self.plot.plotItem.vb.viewRange()[1])
                        else:
                            _saved_yr_by_unit[ukey] = list(
                                plotted.view_box.viewRange()[1])
                    except Exception:
                        pass
            elif preserve_y_range:
                try:
                    _saved_yr = list(self.plot.plotItem.vb.viewRange()[1])
                except Exception:
                    pass

        self._clear_rendered_items()

        if not self._items:
            self._refresh_table()
            self._update_empty_state_ui()
            return

        # Each rebuild gets a unique sequence number.  The closures below
        # capture it so a deferred restore can bail out if fit_to_window()
        # or a newer rebuild has run in the meantime.
        self._rebuild_seq += 1
        _seq = self._rebuild_seq

        if self._stacked_mode:
            self.view_stack.setCurrentIndex(1)
            self._rebuild_stacked()

            def _restore_stacked() -> None:
                # Bail if a newer rebuild or fit_to_window() supersedes us.
                if self._rebuild_seq != _seq:
                    return
                if _saved_xr and self._stacked_plots:
                    try:
                        self._stacked_plots[0].setXRange(_saved_xr[0], _saved_xr[1], padding=0)
                    except Exception:
                        pass
                if _saved_yr_by_key and self._stacked_plots:
                    for i, row_keys in enumerate(self._stacked_row_keys):
                        if i >= len(self._stacked_plots) or not row_keys or self._is_lane_row(i):
                            continue
                        row_key = (
                            self._stacked_stack_ids[i]
                            if self._multistack_mode and i < len(self._stacked_stack_ids)
                            else row_keys[0]
                        )
                        if row_key not in _saved_yr_by_key:
                            continue
                        try:
                            yr = _saved_yr_by_key[row_key]
                            self._stacked_plots[i].setYRange(
                                yr[0], yr[1], padding=0)
                        except Exception:
                            pass
                # Disable auto-range so pyqtgraph's deferred updateAutoRange()
                # (queued by curve.setData inside _rebuild_stacked) cannot
                # override the restored ranges. fit_to_window() re-enables it.
                for p in self._stacked_plots:
                    try:
                        p.vb.enableAutoRange(x=False, y=False)
                        p.vb.setAutoVisible(x=False, y=False)
                    except Exception:
                        pass

            # Synchronous pass locks in the range before Qt paints the frame.
            # Deferred pass (singleShot 0) runs after pyqtgraph's own
            # singleShot-0 auto-range update that setData() queues.
            _restore_stacked()
            QTimer.singleShot(0, _restore_stacked)
        else:
            self.view_stack.setCurrentIndex(0)
            self._rebuild_overlay()

            def _restore_overlay() -> None:
                # Bail if a newer rebuild or fit_to_window() supersedes us.
                if self._rebuild_seq != _seq:
                    return
                if _saved_xr:
                    try:
                        self.plot.setXRange(_saved_xr[0], _saved_xr[1], padding=0)
                    except Exception:
                        pass
                if self._multi_axis and _saved_yr_by_unit:
                    # Restore one Y range per unit group (first visible signal
                    # in the group gives us the right ViewBox reference).
                    _restored_groups: set[str] = set()
                    for key, plotted in self._items.items():
                        if not plotted.visible or plotted.lane is not None:
                            continue
                        ukey = plotted.unit_group
                        if ukey in _restored_groups or ukey not in _saved_yr_by_unit:
                            continue
                        _restored_groups.add(ukey)
                        yr = _saved_yr_by_unit[ukey]
                        try:
                            vb = (self.plot.plotItem.vb
                                  if plotted.view_box is None else plotted.view_box)
                            vb.setYRange(yr[0], yr[1], padding=0)
                        except Exception:
                            pass
                elif _saved_yr:
                    try:
                        self.plot.setYRange(_saved_yr[0], _saved_yr[1], padding=0)
                    except Exception:
                        pass
                # Auto-fit Y for unit groups that have no saved range (newly added).
                if self._multi_axis:
                    # Collect union Y range per ViewBox for unsaved groups.
                    _new_vb_ranges: dict[int, list[float]] = {}
                    _new_vb_objs:   dict[int, Any]         = {}
                    for key, plotted in self._items.items():
                        if not plotted.visible or plotted.lane is not None:
                            continue
                        if plotted.unit_group in _saved_yr_by_unit:
                            continue
                        vb = (self.plot.plotItem.vb
                              if plotted.view_box is None else plotted.view_box)
                        vb_id = id(vb)
                        _new_vb_objs[vb_id] = vb
                        try:
                            y = np.asarray(plotted.series.values, dtype=np.float64)
                            finite = y[np.isfinite(y)]
                            if len(finite):
                                ymin, ymax = float(finite.min()), float(finite.max())
                                if vb_id in _new_vb_ranges:
                                    _new_vb_ranges[vb_id][0] = min(
                                        _new_vb_ranges[vb_id][0], ymin)
                                    _new_vb_ranges[vb_id][1] = max(
                                        _new_vb_ranges[vb_id][1], ymax)
                                else:
                                    _new_vb_ranges[vb_id] = [ymin, ymax]
                        except Exception:
                            pass
                    for vb_id, (ymin, ymax) in _new_vb_ranges.items():
                        if ymin == ymax:
                            ymin, ymax = ymin - 0.5, ymax + 0.5
                        pad = (ymax - ymin) * 0.05
                        try:
                            _new_vb_objs[vb_id].setYRange(ymin - pad, ymax + pad, padding=0)
                        except Exception:
                            pass
                # Disable auto-range on every affected ViewBox so pyqtgraph's
                # deferred updateAutoRange() (queued by curve.setData inside
                # _rebuild_overlay) cannot override the restored ranges.
                # fit_to_window() re-enables it explicitly when needed.
                try:
                    vb = self.plot.plotItem.vb
                    vb.enableAutoRange(x=False, y=False)
                    vb.setAutoVisible(x=False, y=False)
                except Exception:
                    pass
                if self._multi_axis:
                    _seen_vbs: set[int] = set()
                    for plotted in self._items.values():
                        if plotted.view_box is not None:
                            vb_id = id(plotted.view_box)
                            if vb_id not in _seen_vbs:
                                _seen_vbs.add(vb_id)
                                try:
                                    plotted.view_box.enableAutoRange(x=False, y=False)
                                    plotted.view_box.setAutoVisible(x=False, y=False)
                                except Exception:
                                    pass

            # Synchronous pass locks in the range before Qt paints the frame.
            # Deferred pass (singleShot 0) runs after pyqtgraph's own
            # singleShot-0 auto-range update that setData() queues.
            _restore_overlay()
            QTimer.singleShot(0, _restore_overlay)

        self._set_axis_label(self._current_key)
        self._refresh_table_and_cursors()
        self._update_empty_state_ui()
        if selected:
            self._restore_selection(selected)
        self._refresh_highlight()
        self._setup_mouse_proxy()
        # Points: (re)attach the X-range listener for the new ViewBoxes, then —
        # if points are on — create a fresh scatter per curve and fill in the
        # currently-visible slice. Deferred so it runs after the range-restore
        # above has settled the viewport.
        self._connect_xrange_signals()
        if self._show_points:
            self._ensure_scatters()
            QTimer.singleShot(0, self._update_adaptive_points)

    def _rebuild_overlay(self) -> None:
        """Normal or multi-axis: all signals on one PlotWidget, extra axes to the left."""
        main_axis = self.plot.getAxis('left')
        lanes = [key for key, plotted in self._items.items()
                 if plotted.visible and self.lane_of(key) is not None]
        self._build_lane_strip(lanes)

        if not self._multi_axis:
            # ── Single-axis mode ─────────────────────────────────────────────
            for key, plotted in self._items.items():
                if not plotted.visible or plotted.lane is not None:
                    plotted.curve      = None
                    plotted.unit_group = ''
                    continue
                curve = self.plot.plot([], [], name=key)
                self._configure_curve(curve)
                plotted.curve      = curve
                plotted.axis       = main_axis
                plotted.view_box   = None
                plotted.unit_group = ''
                self._apply_curve_style(plotted)
            if isinstance(main_axis, _LeftAxis):
                main_axis._title_x = None
            return

        # ── Multi-axis mode: group visible signals by unit ───────────────────
        # Assign unit_group for invisible signals first (needed for table swatch
        # and axis-visibility sync even when the signal has no curve).
        for key, plotted in self._items.items():
            if not plotted.visible:
                plotted.curve      = None
                plotted.unit_group = self._unit_key(plotted.series.unit, key, plotted.own_axis)

        # Build ordered unit groups (insertion-order of first visible signal per unit)
        unit_groups: dict[str, list[str]] = {}
        for key, plotted in self._items.items():
            if not plotted.visible or plotted.lane is not None:
                continue
            ukey = self._unit_key(plotted.series.unit, key, plotted.own_axis)
            if ukey not in unit_groups:
                unit_groups[ukey] = []
            unit_groups[ukey].append(key)

        if not unit_groups:
            if isinstance(main_axis, _LeftAxis):
                main_axis._title_x = None
            return

        for group_idx, (ukey, keys) in enumerate(unit_groups.items()):
            first         = self._items[keys[0]]
            axis_color    = first.color
            unit_label    = self._axis_group_label(keys)
            ax_vis        = first.axis_visible   # first signal's state drives the group

            if group_idx == 0:
                # First group → main left axis + main ViewBox
                group_axis = main_axis
                group_vb   = None
                if ax_vis:
                    self.plot.setLabel('left', unit_label, color=axis_color)
                    main_axis.setTextPen(pg.mkPen(axis_color))
                    main_axis.setStyle(showValues=True)
                    main_axis.setVisible(True)
                else:
                    # Fake-hide: blanking content preserves layout space that
                    # floating extra axes depend on (setVisible(False) collapses it).
                    self.plot.setLabel('left', '')
                    main_axis.setTextPen(pg.mkPen(None))
                    main_axis.setStyle(showValues=False)
            else:
                # Extra group → new floating AxisItem + ViewBox
                axis = GridAxis('left')
                vb   = _ZoomViewBox(self)
                # Disable auto-range before X-linking so the first setData()
                # doesn't propagate an auto-range reset to the main plot.
                vb.enableAutoRange(x=False, y=False)
                vb.setAutoVisible(x=False, y=False)
                self.plot.plotItem.scene().addItem(vb)
                self.plot.plotItem.scene().addItem(axis)
                axis.linkToView(vb)
                vb.setXLink(self.plot.plotItem.vb)
                axis.setLabel(unit_label, color=axis_color)
                axis.setTextPen(pg.mkPen(axis_color))
                axis.setWidth(self._EXTRA_AXIS_W)
                axis.setStyle(autoExpandTextSpace=False, tickTextOffset=2)
                axis.setVisible(ax_vis)
                group_axis = axis
                group_vb   = vb
                self._extra_axes.append((axis, vb))

            # Add one curve per signal in this group — all share the same ViewBox.
            for key in keys:
                plotted              = self._items[key]
                plotted.unit_group   = ukey
                plotted.axis         = group_axis
                plotted.view_box     = group_vb
                plotted.axis_visible = ax_vis   # keep all group members in sync
                if group_idx == 0:
                    curve = self.plot.plot([], [], name=key)
                else:
                    curve = pg.PlotDataItem()
                    group_vb.addItem(curve)
                self._configure_curve(curve)
                plotted.curve = curve
                self._apply_curve_style(plotted)

        if self._extra_axes:
            n_vis        = sum(1 for axis, _ in self._extra_axes if axis.isVisible())
            total_left_w = self._compute_main_axis_width(n_vis)
            main_axis.setWidth(total_left_w)
            main_axis.setStyle(autoExpandTextSpace=False, tickTextOffset=3)
            # Anchor the main axis title adjacent to its tick labels rather than at
            # the far-left of the expanded axis item (pyqtgraph default is x = -5).
            if isinstance(main_axis, _LeftAxis):
                main_axis._title_x = total_left_w - self._MAIN_AXIS_W - 5
                # setLabel() was called above before _title_x was known (group_idx==0
                # branch), so schedule the anchor now in case setWidth() doesn't fire
                # a resizeEvent (e.g. same width after signal reorder).
                QTimer.singleShot(0, main_axis._apply_title_pos)
            if not self._multi_axis_resize_hooked:
                self.plot.plotItem.vb.sigResized.connect(self._update_multi_axis_views)
                self._multi_axis_resize_hooked = True
            QTimer.singleShot(10, self._update_multi_axis_views)
        else:
            if isinstance(main_axis, _LeftAxis):
                main_axis._title_x = None

    def _rebuild_stacked(self) -> None:
        """
        Build shared-time stacked rows.

        Ordinary Stacked keeps one signal per row. MultiStack groups signals by
        ``multistack_id`` and overlays every member of a row on one Y scale.
        """
        visible_keys = [key for key, item in self._items.items() if item.visible]
        lanes = {key for key in visible_keys if self.lane_of(key) is not None}
        # (stack, keys, the lane's key or None for a row of curves)
        rows: list[tuple[int, list[str], str | None]] = []
        if self._multistack_mode:
            self._ensure_multistack_assignments()
            grouped: dict[int, list[str]] = {}
            for key in visible_keys:
                stack_id = self._items[key].multistack_id
                grouped.setdefault(stack_id, []).append(key)
            for stack_id in sorted(grouped):
                keys = grouped[stack_id]
                curves = [key for key in keys if key not in lanes]
                if curves:
                    rows.append((stack_id, curves, None))
                # A stack's lanes sit under its curves.
                rows.extend((stack_id, [key], key) for key in keys if key in lanes)
        else:
            rows = [(idx, [key], key if key in lanes else None)
                    for idx, key in enumerate(visible_keys)]

        self._stacked_stack_ids = [stack_id for stack_id, _, _ in rows]
        self._stacked_row_keys = [list(keys) for _, keys, _ in rows]
        self._stacked_lane_rows = [lane_key for _, _, lane_key in rows]
        n = len(rows)
        ref_plot: pg.PlotItem | None = None
        # The cursors' names go on the lowest row of curves: a lane is too
        # short to hold one whole. With lanes only, no row names them; the
        # band above the plot does, as for the lanes under a Multi-Axis plot.
        named_row = max((idx for idx, (_, _, lane_key) in enumerate(rows) if lane_key is None),
                        default=None)

        for idx, (_stack_id, row_keys, lane_key) in enumerate(rows):
            first = self._items[row_keys[0]]
            if lane_key is not None:
                p = self._add_lane_row(self.glw, idx, lane_key, 85)
            else:
                # Use custom axis: bottom-anchored, row-clipped label
                _left_ax = _StackedLeftAxis('left')
                p: pg.PlotItem = self.glw.addPlot(
                    row=idx, col=0,
                    axisItems={'left': _left_ax, 'bottom': GridAxis('bottom')},
                    viewBox=_ZoomViewBox(self),
                )
                p.showGrid(x=True, y=True, alpha=0.25)
                p.setMenuEnabled(False)

                names = ', '.join(self._items[key].series.signal_name for key in row_keys)
                units = []
                for key in row_keys:
                    unit = (self._items[key].series.unit or '').strip()
                    if unit and unit not in units:
                        units.append(unit)
                if units:
                    ylabel = (
                        f'{names}<br><span style="font-size:80%">'
                        f'({" / ".join(units)})</span>'
                    )
                else:
                    ylabel = names
                p.setLabel('left', ylabel, color=first.color)
                p.getAxis('left').setTextPen(pg.mkPen(first.color))
                p.getAxis('left').setWidth(85)
                p.showAxis('right', False)
                p.showAxis('top',   False)

            # X axis: tick labels only on the bottom row
            if idx < n - 1:
                p.getAxis('bottom').setStyle(showValues=False)
                p.getAxis('bottom').setLabel('')
                p.getAxis('bottom').setHeight(0)
            else:
                p.setLabel('bottom', 'Time (seconds)')

            # Link X axis to first row
            if ref_plot is None:
                ref_plot = p
            else:
                p.setXLink(ref_plot)

            for key in row_keys if lane_key is None else ():
                plotted = self._items[key]
                curve = pg.PlotDataItem()
                p.addItem(curve)
                # PlotItem.addItem resets clip/downsample settings, so configure
                # only after the curve belongs to its row.
                self._configure_curve(curve)
                plotted.curve = curve
                plotted.axis = p.getAxis('left')
                plotted.view_box = p.vb
                self._apply_curve_style(plotted)

            # Each row gets its own InfiniteLine instance.
            # A QGraphicsItem can only belong to ONE scene — sharing across
            # GLW rows causes crashes. Sync is done in _on_stacked_c1/c2_moved.
            _c1_label     = 'C1' if idx == named_row else ''
            _c1_labelOpts = {'position': 0.95} if idx == named_row else {}
            c1 = _CursorLine(_c1_label, _c1_labelOpts,
                             _cursor_color_on(self._background_color))
            c1.setPos(self.v_line.value())
            c1.sigPositionChanged.connect(self._on_stacked_c1_moved)
            # Respect current cursor1 toggle state on rebuild
            c1.setVisible(self._cursor1_enabled)
            p.addItem(c1, ignoreBounds=True)
            self._stacked_c1_lines.append(c1)

            if self._cursor2_enabled:
                _c2_label     = 'C2' if idx == named_row else ''
                _c2_labelOpts = {'position': 0.85} if idx == named_row else {}
                c2 = _CursorLine(_c2_label, _c2_labelOpts,
                                 _cursor_color_on(self._background_color), dashed=True)
                c2.setPos(self.v_line2.value())
                c2.sigPositionChanged.connect(self._on_stacked_c2_moved)
                p.addItem(c2, ignoreBounds=True)
                self._stacked_c2_lines.append(c2)

            stacked_menu = getattr(p, 'ctrlMenu', None)
            if stacked_menu is not None:
                stacked_menu.addAction(self.events_action)
            # MultiStack: its section of the table follows its plot area.
            p.vb.sigResized.connect(self._schedule_stack_sections)
            p.geometryChanged.connect(self._schedule_stack_sections)
            self._stacked_plots.append(p)

        # Each cursor's row lines light up together under the mouse.
        for lines in (self._stacked_c1_lines, self._stacked_c2_lines):
            for line in lines:
                line.group = list(lines)
        self._lay_out_stacked_rows()

    def _lay_out_stacked_rows(self) -> None:
        """Lay the stacked rows out at their final size now.

        A new row's axes get their size inside the row's own layout, which
        Qt otherwise runs only after the rows have been drawn once. Drawn at
        the old size, every row was drawn again.

        The rows also get the whole view again. Rows of lanes only are no
        taller than the lanes, and Qt shrinks the rows' layout to that; it
        grows it back only when the view is resized, so curve rows added
        after them shared the lanes' few pixels.
        """
        self._fix_lane_heights(self.glw, self._stacked_plots, self._stacked_lane_rows)
        for plot in self._stacked_plots:
            plot.layout.activate()
        self.glw.ci.setGeometry(QRectF(0.0, 0.0, self.glw.width(), self.glw.height()))
        self.glw.ci.layout.activate()

    # ── State lanes ──────────────────────────────────────────────────────

    def lane_of(self, key: str):
        """The signal's lane (core.state_lane.Lane) when it is drawn as one,
        otherwise None. Worked out once per series and choice."""
        plotted = self._items.get(key)
        if plotted is None:
            return None
        cached = self._lane_cache.get(key)
        if cached is not None and cached[0] == id(plotted.series) \
                and cached[1] == plotted.show_as:
            return cached[2]
        kind = shown_as_lane(plotted.series, plotted.show_as)
        lane = build_lane(plotted.series, kind) if kind is not None else None
        self._lane_cache[key] = (id(plotted.series), plotted.show_as, lane)
        return lane

    def lane_keys(self) -> list[str]:
        """The plotted signals drawn as lanes now."""
        return [key for key, plotted in self._items.items() if plotted.lane is not None]

    def _is_lane_row(self, row: int) -> bool:
        return row < len(self._stacked_lane_rows) and self._stacked_lane_rows[row] is not None

    def _add_lane_row(self, layout, row: int, key: str, axis_width: int) -> pg.PlotItem:
        """A lane's row at *row* of *layout*: its name on the left, the lane
        filling the plot area."""
        plotted = self._items[key]
        lane = self.lane_of(key)
        p: pg.PlotItem = layout.addPlot(
            row=row, col=0,
            axisItems={'left': LaneAxis(plotted.series.signal_name, plotted.color, axis_width),
                       'bottom': GridAxis('bottom')},
            viewBox=_ZoomViewBox(self),
        )
        p.setMenuEnabled(False)
        p.showGrid(x=True, y=False, alpha=0.25)
        p.showAxis('right', False)
        p.showAxis('top', False)
        set_lane_view(p)
        item = LaneItem(lane, on_click=lambda i, t, k=key: self._on_lane_clicked(k, i, t))
        p.addItem(item, ignoreBounds=True)
        plotted.lane = item
        plotted.curve = None
        plotted.axis = p.getAxis('left')
        plotted.view_box = p.vb
        plotted.unit_group = ''
        return p

    @staticmethod
    def _fix_lane_heights(layout_widget, plots, lane_rows) -> None:
        """Lane rows as tall as a lane, and the time axis if they carry it.
        Set on the rows' own plots, which every rebuild makes anew, so the
        layout itself keeps no trace once the lanes are gone."""
        if not any(key is not None for key in lane_rows):
            return
        for plot, lane_key in zip(plots, lane_rows):
            if lane_key is None:
                # Curve rows ask for the same height, so they share what the
                # lanes leave alike.
                plot.setPreferredHeight(1000)
                continue
            bottom = plot.getAxis('bottom')
            extra = bottom.maximumHeight() if bottom.style['showValues'] else 0.0
            height = LANE_HEIGHT + 2 + min(float(extra), 80.0)
            plot.setMinimumHeight(height)
            plot.setMaximumHeight(height)
            plot.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def _build_lane_strip(self, keys: list[str]) -> None:
        """Lanes under the Multi-Axis plot, one row each in table order; the
        last carries the time axis, so the plot above drops its own."""
        if not keys:
            return
        n = len(keys)
        main = self.plot.plotItem
        width = max(int(self.plot.getAxis('left').width()), 55)
        cursor_color = _cursor_color_on(self._background_color)
        for row, key in enumerate(keys):
            p = self._add_lane_row(self.lane_strip, row, key, width)
            p.setXLink(main)
            bottom = p.getAxis('bottom')
            if row < n - 1:
                bottom.setStyle(showValues=False)
                bottom.setLabel('')
                bottom.setHeight(0)
            else:
                p.setLabel('bottom', 'Time (seconds)')
            c1 = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(cursor_color, width=1))
            c2 = pg.InfiniteLine(angle=90, movable=False,
                                 pen=pg.mkPen(cursor_color, width=1, style=Qt.PenStyle.DashLine))
            for line in (c1, c2):
                p.addItem(line, ignoreBounds=True)
            self._strip_plots.append(p)
            self._strip_lines.append((c1, c2))
        bottom = main.getAxis('bottom')
        bottom.setStyle(showValues=False)
        bottom.setLabel('')
        bottom.setHeight(0)
        lane_rows = list(keys)
        self._fix_lane_heights(self.lane_strip, self._strip_plots, lane_rows)
        for plot in self._strip_plots:
            plot.layout.activate()
        self.lane_strip.ci.layout.activate()
        self.lane_strip.setFixedHeight(
            int(sum(plot.maximumHeight() for plot in self._strip_plots)) + 2)
        self.lane_strip.show()
        self._sync_strip_cursors()
        QTimer.singleShot(0, self._fit_strip_axes)

    def _clear_lane_strip(self) -> None:
        if not self._strip_plots and self.lane_strip.isHidden():
            return
        self._strip_plots.clear()
        self._strip_lines.clear()
        try:
            self.lane_strip.clear()
        except Exception:
            pass
        self.lane_strip.hide()
        bottom = self.plot.getAxis('bottom')
        bottom.setStyle(showValues=True)
        bottom.setHeight(None)
        self.plot.setLabel('bottom', 'Time (seconds)')

    def _fit_strip_axes(self, *_args) -> None:
        """The strip's name column as wide as the plot's axes, so the lanes'
        time lines up with the plot's."""
        if not self._strip_plots:
            return
        width = int(round(self.plot.getAxis('left').width()))
        for plot in self._strip_plots:
            axis = plot.getAxis('left')
            if int(round(axis.width())) != width:
                axis.setWidth(width)

    def _sync_strip_cursors(self) -> None:
        for c1, c2 in self._strip_lines:
            c1.setPos(self.v_line.value())
            c1.setVisible(self._cursor1_enabled)
            c2.setPos(self.v_line2.value())
            c2.setVisible(self._cursor2_enabled)

    def _on_lane_clicked(self, key: str, index: int, t: float) -> None:
        """A click on a stretch: shade every stretch with its state and put
        Cursor 1 at the clicked one's start. Clicking that state again goes
        to its next stretch."""
        lane = self.lane_of(key)
        if lane is None or not 0 <= index < lane.size:
            return
        value = float(lane.values[index])
        spans = lane.spans_of(value)
        if not spans:
            return
        if self._lane_pick == (key, value):
            position = (self._lane_pick_index + 1) % len(spans)
        else:
            start = float(lane.starts[index])
            position = next((k for k, (s0, _e) in enumerate(spans) if s0 == start), 0)
        self.set_time_spans(spans)
        self._lane_pick = (key, value)
        self._lane_pick_index = position
        # The scene's own click handling must not move Cursor 1 again.
        self._lane_click_claimed = True
        QTimer.singleShot(0, self._release_lane_click)
        self.plotAreaClicked.emit(float(spans[position][0]))

    def _release_lane_click(self) -> None:
        self._lane_click_claimed = False

    def lane_pick(self) -> tuple[str, float] | None:
        """The signal and state a lane click shaded, or None."""
        return self._lane_pick

    def set_series_show_as(self, keys: list[str], show_as: str) -> None:
        """Draw these signals as lanes ('lane'), as lines ('line'), or as
        each signal decides (''); the choice is kept per signal in the tab."""
        if show_as not in (AUTO, LANE, LINE):
            return
        changed = False
        for key in keys:
            plotted = self._items.get(key)
            if plotted is not None and plotted.show_as != show_as:
                plotted.show_as = show_as
                changed = True
        if changed:
            self._rebuild_curves(preserve_selection=True)

    def _on_strip_click(self, event) -> None:
        """In the lane strip a right-click opens the lane's signal menu and a
        left-click elsewhere than a stretch places Cursor 1, as on the plot."""
        try:
            button = event.button()
            pos = event.scenePos()
        except Exception:
            return
        for plot in self._strip_plots:
            if not plot.sceneBoundingRect().contains(pos):
                continue
            keys = [key for key in self.lane_keys()
                    if self._items[key].view_box is plot.vb]
            if button == Qt.MouseButton.RightButton and keys:
                self._restore_selection(keys)
                self._show_signal_menu(keys, QCursor.pos(),
                                       time_s=plot.vb.mapSceneToView(pos).x())
                event.accept()
            elif button == Qt.MouseButton.LeftButton:
                self._emit_plot_area_click(event, [plot.vb])
            return

    # ── Curve configuration & style ──────────────────────────────────────

    @staticmethod
    def _configure_curve(curve: pg.PlotDataItem) -> None:
        """One-time performance settings applied to every new PlotDataItem.

        clipToView  — pyqtgraph only sends samples inside the current
                      viewport to the renderer; the rest are never touched.
                      For a 150 MB file this keeps every redraw O(visible)
                      instead of O(total).
        autoDownsample / peak — when many samples map to the same pixel,
                      collapse them to min+max so fault spikes are never
                      missed even at high zoom-out levels.
        """
        curve.setClipToView(True)
        curve.setDownsampling(auto=True, method='peak')   # kwarg is 'method', not 'mode'
        _hook_display_dataset(curve)
        # A cursor moving over the plot repaints two thin columns: only the
        # curve's segments there are drawn, not the curve from end to end.
        paint_exposed_part(curve.curve)

    @staticmethod
    def _curve_connect_mask(ts: np.ndarray, vs: np.ndarray) -> np.ndarray:
        """Return the pyqtgraph mask for safe adjacent-sample connections.

        ``connect[i]`` controls the segment from sample *i* to *i + 1*.
        Besides the usual non-finite gaps, break the curve whenever time moves
        backwards.  Some measurement channels contain a timestamp reset or an
        out-of-order tail sample; joining across it draws a misleading diagonal
        from the end of the recording back to its first point.

        An explicit array is required here: ``connect='finite'`` considers both
        sides of a timestamp reset valid and therefore joins them.
        """
        connect = np.zeros(ts.size, dtype=np.bool_)
        if ts.size < 2:
            return connect

        # A chunk at a time (one sample of overlap), so the only array the
        # length of the signal is the mask itself.
        for start in range(0, ts.size - 1, _RANGE_CHUNK):
            stop = min(ts.size, start + _RANGE_CHUNK + 1)
            t, v = ts[start:stop], vs[start:stop]
            finite = np.isfinite(t) & np.isfinite(v)
            connect[start:stop - 1] = finite[:-1] & finite[1:] & (t[1:] >= t[:-1])
        return connect

    def _apply_curve_style(self, plotted: PlottedSignal,
                           selected: bool = False,
                           set_data: bool = True) -> None:
        """Apply the line pen.  Selected curves are drawn thicker.

        The PlotDataItem is **line only** — data points are never drawn via its
        built-in symbol.  Feeding the full multi-million-sample array to the
        symbol path costs ~7 s per add/rebuild on a 5 M-sample file, because the
        internal ScatterPlotItem processes every sample.  Instead points live on
        a separate ScatterPlotItem (``plotted.scatter``) that is fed only the
        searchsorted-sliced visible window, capped at
        ``_POINTS_VISIBLE_THRESHOLD`` — see :meth:`_update_adaptive_points`.

        (Historical note: the old code toggled ``curve.setSymbol('o')``.  The
        subtlety there was that ``updateItems(styleUpdate=True)`` only restyles
        existing spots and never populates an empty scatter, so symbol=None → 'o'
        needed a full setData.  That whole class of problem is gone now that the
        scatter is managed explicitly.)

        set_data=True  (default, called on initial add): pushes the full line
            buffer into pyqtgraph via setData().
        set_data=False (highlight change): uses the cheap setPen() setter so the
            data arrays are never re-read.
        """
        if plotted.curve is None:
            return
        plotted.curve._step_lines = self._step_lines
        if self._hide_lines:
            pen = pg.mkPen(None)
        elif self._show_points:
            width = (self._SELECTED_POINTS_LINE_WIDTH if selected
                     else self._POINTS_LINE_WIDTH)
            pen = pg.mkPen(color=plotted.color, width=width,
                           style=pen_style(plotted.line_style))
        else:
            width = self._SELECTED_LINE_WIDTH if selected else self._LINE_WIDTH
            pen = pg.mkPen(color=plotted.color, width=width,
                           style=pen_style(plotted.line_style))

        if set_data:
            # np.asarray on array.array('d') is zero-copy via the buffer
            # protocol and returns a writable view — required by pyqtgraph.
            ts = np.asarray(plotted.series.timestamps, dtype=np.float64)
            vs = np.asarray(plotted.series.values,     dtype=np.float64)
            connect, all_finite = _curve_connection(ts, vs, self._curve_connect_mask)
            _note_finite(plotted.curve, ts, all_finite or _all_finite(ts), all_finite)
            plotted.curve.setData(ts, vs, pen=pen, connect=connect,
                                  skipFiniteCheck=all_finite)
        else:
            plotted.curve.setPen(pen)

    def _refresh_highlight(self) -> None:
        """Update curve thickness to reflect current table selection."""
        sel = set(self.selected_keys())
        for key, plotted in self._items.items():
            if plotted.curve is not None and plotted.visible:
                self._apply_curve_style(plotted, selected=(key in sel),
                                        set_data=False)

    # ── Adaptive data-point display ───────────────────────────────────────

    def _scatter_container(self, plotted: PlottedSignal) -> Any:
        """The graphics container a curve's scatter must live in.

        Mirrors the rule used for curves: ``view_box is None`` means the main
        PlotWidget (normal mode, or the first unit group in multi-axis); any
        other value is a floating multi-axis ViewBox or a stacked-row ViewBox.
        """
        return self.plot if plotted.view_box is None else plotted.view_box

    def _make_scatter(self, plotted: PlottedSignal) -> Any:
        """Create + attach an empty ScatterPlotItem for *plotted* and return it.

        Kept deliberately cheap so pyqtgraph reuses one cached spot pixmap for
        every dot: uniform size, a single shared brush, and ``pen=None`` (no
        per-spot outline).  Started empty; data is pushed by
        :meth:`_update_adaptive_points`.
        """
        sc = pg.ScatterPlotItem(
            size=5, pen=None, brush=pg.mkBrush(plotted.color), pxMode=True,
        )
        sc.setData(x=[], y=[])
        try:
            self._scatter_container(plotted).addItem(sc)
        except Exception:
            pass
        plotted.scatter = sc
        return sc

    def _ensure_scatters(self) -> None:
        """Create a scatter for every visible, rendered curve that lacks one.

        Runs after a rebuild (curves already exist) so the scatters are added
        on top of the lines. No-op when points are off.
        """
        if not self._show_points:
            return
        for plotted in self._items.values():
            if (plotted.visible and plotted.curve is not None
                    and plotted.scatter is None):
                self._make_scatter(plotted)

    def _remove_scatter(self, plotted: PlottedSignal) -> None:
        """Detach and drop *plotted*'s scatter, if any."""
        sc = plotted.scatter
        if sc is None:
            return
        try:
            self._scatter_container(plotted).removeItem(sc)
        except Exception:
            pass
        plotted.scatter = None

    def _driving_vb(self) -> Any:
        """ViewBox whose X range governs what's visible in every curve.

        Floating (multi-axis) and stacked ViewBoxes are all X-linked, so a
        single X range applies to the whole plot.
        """
        if self._stacked_mode and self._stacked_plots:
            return self._stacked_plots[0].vb
        return self.plot.plotItem.vb

    def _on_xrange_changed(self, *args) -> None:
        """sigXRangeChanged slot — (re)arm the debounce so recompute happens
        once the view stops moving, never during an interactive drag-zoom."""
        if self._show_points:
            self._points_timer.start(self._POINTS_DEBOUNCE_MS)
        self._schedule_statistics()
        for view in self._open_xy_views():
            view.set_time_range(self.time_range())

    def _connect_xrange_signals(self) -> None:
        """Listen to the current driving ViewBox's sigXRangeChanged.

        Called after each rebuild because the driving ViewBox changes with the
        mode (stacked rows are recreated every rebuild; the overlay vb is
        stable but reconnecting is harmless and keeps the logic uniform).
        """
        vb = self._driving_vb()
        if self._xrange_vb is vb:
            return
        if self._xrange_vb is not None:
            try:
                self._xrange_vb.sigXRangeChanged.disconnect(self._on_xrange_changed)
            except Exception:
                pass
        self._xrange_vb = vb
        if vb is not None:
            try:
                vb.sigXRangeChanged.connect(self._on_xrange_changed)
            except Exception:
                pass

    def _update_adaptive_points(self) -> None:
        """Refresh every scatter to hold only the visible slice of its series.

        For each visible curve we searchsorted the (monotonic) timestamp array
        for the current X range and, if the number of samples in view is at or
        below the threshold, push just that slice into the scatter. Above the
        threshold markers are normally omitted; in point-only mode a capped,
        evenly sampled slice is retained so the plot can never appear empty.
        """
        if not self._show_points or not self._items:
            for plotted in self._items.values():
                if plotted.scatter is not None:
                    plotted.scatter.setData(x=[], y=[])
            return
        try:
            xr = self._driving_vb().viewRange()[0]
        except Exception:
            return
        x0, x1 = xr[0], xr[1]
        thr = self._POINTS_VISIBLE_THRESHOLD
        for plotted in self._items.values():
            sc = plotted.scatter
            if sc is None or not plotted.visible:
                continue
            ts = np.asarray(plotted.series.timestamps, dtype=np.float64)
            if ts.size == 0:
                sc.setData(x=[], y=[])
                continue
            lo = int(np.searchsorted(ts, x0, side='left'))
            hi = int(np.searchsorted(ts, x1, side='right'))
            count = hi - lo
            if 0 < count <= thr:
                vs = np.asarray(plotted.series.values, dtype=np.float64)
                sc.setData(x=ts[lo:hi], y=vs[lo:hi])
            elif count > thr and self._hide_lines:
                vs = np.asarray(plotted.series.values, dtype=np.float64)
                indices = np.linspace(lo, hi - 1, num=thr, dtype=np.int64)
                sc.setData(x=ts[indices], y=vs[indices])
            else:
                # Zoomed out past the threshold (or nothing in view) → line only.
                sc.setData(x=[], y=[])

    # ── Multi-axis geometry (called via sigResized) ───────────────────────

    # Width constants for multi-axis layout
    _MAIN_AXIS_W: int = 50        # width of the main (first) left axis ticks+labels
    _MAIN_AXIS_TITLE_W: int = 5  # extra reserve for the rotated axis title (renders at far-left of setWidth area)
    _EXTRA_AXIS_W: int = 50       # width of each additional floating axis (60px fits 5-digit tick text)
    _EXTRA_AXIS_GAP: int = 4      # gap between adjacent axis panels

    def _compute_main_axis_width(self, n_vis: int) -> int:
        """Total left-margin width: main axis + title reserve + visible floating axes."""
        return (self._MAIN_AXIS_W + self._MAIN_AXIS_TITLE_W
                + n_vis * (self._EXTRA_AXIS_W + self._EXTRA_AXIS_GAP))

    def _update_multi_axis_views(self) -> None:
        """
        Position floating ViewBoxes + axes to the LEFT of main plot.
        Only VISIBLE extra axes occupy layout slots — hidden axes are parked
        off-screen so their space is reclaimed by the viewport.
        Called on sigResized so geometry stays correct after window resize.
        """
        if not self._extra_axes:
            return
        rect = self.plot.plotItem.vb.sceneBoundingRect()
        if rect.width() < 10:                       # widget not yet painted
            QTimer.singleShot(20, self._update_multi_axis_views)
            return
        aw  = self._EXTRA_AXIS_W
        gap = self._EXTRA_AXIS_GAP
        mw  = self._MAIN_AXIS_W
        # Update ViewBox geometry for all axes (visible and hidden).
        for axis, vb in self._extra_axes:
            vb.setGeometry(rect)
            vb.linkedViewChanged(self.plot.plotItem.vb, vb.XAxis)

        slot = 0
        for axis, vb in reversed(self._extra_axes):
            if axis.isVisible():
                x = rect.left() - mw - gap - aw - slot * (aw + gap)
                axis.setGeometry(QRectF(x, rect.top(), aw, rect.height()))
                slot += 1
            else:
                # Park off-screen — invisible, no overlap with plot area
                axis.setGeometry(QRectF(-9999, rect.top(), 1, rect.height()))

    # ── Mouse proxy management ────────────────────────────────────────────

    def _setup_mouse_proxy(self) -> None:
        # Disconnect the previous scene first
        if self._proxy is not None:
            try:
                self._proxy.sigMouseMoved.disconnect(self._mouse_moved)
            except Exception:
                pass
            self._proxy = None

        scene = (
            self.glw.scene()
            if (self._stacked_mode and self._stacked_plots)
            else self.plot.scene()
        )
        # Direct connection — no SignalProxy throttle, so the h-line and cursor
        # updates fire immediately on every mouse-move instead of up to 16 ms late.
        scene.sigMouseMoved.connect(self._mouse_moved)
        self._proxy = scene   # keep ref so we can disconnect on next rebuild
        # Fix 2: connect right-click handler for stacked mode
        if self._stacked_mode and self._stacked_plots and not self._stacked_click_hooked:
            self.glw.scene().sigMouseClicked.connect(self._on_stacked_scene_click)
            self._stacked_click_hooked = True

    # ── Cursor handlers ──────────────────────────────────────────────────────

    def _on_stacked_c1_moved(self) -> None:
        """Sync all stacked C1 lines when any one is dragged."""
        # ── Re-entry guard ──────────────────────────────────────────────────
        # setPos() on each non-sender line re-fires sigPositionChanged, which
        # would call this handler again for every line — O(n²) updates per
        # drag event.  The flag is set BEFORE the loop and checked HERE so the
        # recursive call returns immediately.
        if getattr(self, '_syncing_c1', False):
            return
        if not self._stacked_c1_lines:
            return
        x = self.sender().value() if self.sender() else self._stacked_c1_lines[0].value()
        # Sync v_line silently — blockSignals prevents _on_cursor1_moved from
        # firing and doing a redundant _update_table_values pass.
        self.v_line.blockSignals(True)
        self.v_line.setPos(x)
        self.v_line.blockSignals(False)
        # Batch all per-row line moves into one scene repaint.
        self._syncing_c1 = True
        self.glw.setUpdatesEnabled(False)
        try:
            for line in self._stacked_c1_lines:
                if line is not self.sender():
                    line.setPos(x)
        finally:
            self._syncing_c1 = False
            self.glw.setUpdatesEnabled(True)
        self._update_table_values(x, col=2)
        self._update_cursor_labels()

    def _on_stacked_c2_moved(self) -> None:
        """Sync all stacked C2 lines when any one is dragged."""
        if getattr(self, '_syncing_c2', False):
            return
        if not self._stacked_c2_lines:
            return
        x = self.sender().value() if self.sender() else self._stacked_c2_lines[0].value()
        self.v_line2.blockSignals(True)
        self.v_line2.setPos(x)
        self.v_line2.blockSignals(False)
        self._syncing_c2 = True
        self.glw.setUpdatesEnabled(False)
        try:
            for line in self._stacked_c2_lines:
                if line is not self.sender():
                    line.setPos(x)
        finally:
            self._syncing_c2 = False
            self.glw.setUpdatesEnabled(True)
        self._update_table_values(x, col=3)
        self._update_cursor_labels()

    def _on_cursor1_moved(self) -> None:
        """Called when Cursor 1 InfiniteLine is dragged."""
        x = self.v_line.value()
        self._update_table_values(x, col=2)
        self._update_cursor_labels()

    def _on_cursor2_moved(self) -> None:
        """Called when Cursor 2 InfiniteLine is dragged."""
        if not self._cursor2_enabled:
            return
        self._update_table_values(self.v_line2.value(), col=3)
        self._update_cursor_labels()

    def _update_cursor_labels(self) -> None:
        self._schedule_statistics()   # between the cursors, they may have moved
        self._sync_strip_cursors()
        if self.table_view_active() and self._cursor1_enabled:
            self.tabular.select_time(self.v_line.value())
        if self.xy_view_active():
            self._show_xy_cursors()
        if self._cursor1_enabled:
            self.cursor1Moved.emit(float(self.v_line.value()))
        x1 = self.v_line.value()
        x2 = self.v_line2.value()
        if self._cursor1_enabled and self._cursor2_enabled:
            # A time delta needs both cursors on the plot.
            dt   = abs(x2 - x1)
            txt = f'C1: t={x1:.4f} s   |   C2: t={x2:.4f} s   |   ΔT={dt:.4f} s'
        elif self._cursor1_enabled:
            txt = f'C1: t={x1:.4f} s'
        elif self._cursor2_enabled:
            txt = f'C2: t={x2:.4f} s'
        else:
            txt = self._cursor_label_base
        self.cursor_label.setText(txt)

    # ── Mouse cursor (hover tracking for h-line only) ─────────────────────

    def _mouse_moved(self, pos) -> None:
        """Track mouse for horizontal reference line only.
        Vertical position is now controlled by draggable InfiniteLines."""
        if not self._items:
            return
        if self._stacked_mode:
            return   # stacked rows handle cursors via sigPositionChanged
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        mp = self.plot.plotItem.vb.mapSceneToView(pos)
        self.h_line.setPos(mp.y())

    # ── Measurement events ────────────────────────────────────────────────

    def set_events(self, events: list[tuple[float, str]]) -> None:
        """The measurement's events, as (time on the plot's time base, name).
        An empty list also unticks "Show measurement events"."""
        self._events = list(events)
        if not self._events and self.events_action.isChecked():
            was_blocked = self.events_action.blockSignals(True)
            self.events_action.setChecked(False)
            self.events_action.blockSignals(was_blocked)
        self._draw_events()

    def events(self) -> list[tuple[float, str]]:
        return list(self._events)

    def _on_events_toggled(self, on: bool) -> None:
        self._draw_events()
        self.eventsToggled.emit(bool(on))

    def _draw_events(self) -> None:
        for plot_item, line in self._event_lines:
            try:
                plot_item.removeItem(line)
            except Exception:
                pass   # its plot was rebuilt away
        self._event_lines = []
        if not (self.events_action.isChecked() and self._events):
            return
        targets = self._row_targets()
        color = _cursor_color_on(self._background_color)
        pen = pg.mkPen(color=color, width=1, style=Qt.PenStyle.DashLine)
        for plot_item in targets:
            for time_s, name in self._events:
                line = pg.InfiniteLine(
                    pos=time_s, angle=90, movable=False, pen=pen, label=name or None,
                    labelOpts={'position': 0.92, 'color': color, 'movable': False})
                plot_item.addItem(line, ignoreBounds=True)
                self._event_lines.append((plot_item, line))

    # ── Markers ───────────────────────────────────────────────────────────

    def markers(self) -> list[PlotMarker]:
        """The markers, in time order."""
        return list(self._markers)

    def markers_config(self) -> list[dict]:
        return [{'time': m.time, 'name': m.name} for m in self._markers]

    def set_markers(self, markers) -> None:
        """Replace every marker, from {'time', 'name'} dicts or (time, name)
        pairs, as a configuration loads; anything unreadable is left out."""
        parsed: list[PlotMarker] = []
        for item in markers or ():
            try:
                time_s, name = ((item.get('time'), item.get('name'))
                                if isinstance(item, dict) else item)
                time_s = float(time_s)
            except (TypeError, ValueError):
                continue
            if np.isfinite(time_s):
                parsed.append(PlotMarker(time_s, str(name or '').strip()
                                         or self._next_marker_name(parsed)))
        self._markers = sorted(parsed, key=lambda m: m.time)
        self._draw_markers()
        self.markersChanged.emit()

    def _next_marker_name(self, markers: list[PlotMarker] | None = None) -> str:
        """M1, M2, …: the first not taken."""
        taken = {m.name for m in (self._markers if markers is None else markers)}
        number = 1
        while f'M{number}' in taken:
            number += 1
        return f'M{number}'

    def add_marker(self, time_s: float, name: str | None = None) -> PlotMarker:
        marker = PlotMarker(float(time_s), (name or '').strip() or self._next_marker_name())
        self._markers.append(marker)
        self._markers.sort(key=lambda m: m.time)
        self._draw_markers()
        self.markersChanged.emit()
        return marker

    def add_marker_at_cursor1(self) -> PlotMarker | None:
        """A marker where Cursor 1 is; None while Cursor 1 is off."""
        if not self._cursor1_enabled:
            return None
        return self.add_marker(self.v_line.value())

    def rename_marker(self, marker: PlotMarker, name: str) -> None:
        name = name.strip()
        if name and marker in self._markers:
            marker.name = name
            self._draw_markers()
            self.markersChanged.emit()

    def rename_marker_interactively(self, marker: PlotMarker) -> None:
        name, ok = QInputDialog.getText(self, 'Rename marker', 'Name:', text=marker.name)
        if ok:
            self.rename_marker(marker, name)

    def remove_marker(self, marker: PlotMarker) -> None:
        if marker in self._markers:
            self._markers.remove(marker)
            self._draw_markers()
            self.markersChanged.emit()

    def remove_all_markers(self) -> None:
        self.set_markers([])

    def go_to_marker(self, marker: PlotMarker) -> None:
        """Centre the view on *marker*, keeping the zoom."""
        span = self._visible_x_range()
        half = (span[1] - span[0]) / 2 if span else 1.0
        self.center_on_time(marker.time, half)

    def marker_menu(self, marker: PlotMarker) -> QMenu:
        menu = self._make_menu()
        menu.addAction('Rename…', lambda *_: self.rename_marker_interactively(marker))
        # As a click on the plot does: Cursor 1 there, switched on if off.
        menu.addAction('Move Cursor 1 here', lambda *_: self.plotAreaClicked.emit(marker.time))
        menu.addAction('Delete marker', lambda *_: self.remove_marker(marker))
        return menu

    def delete_markers_menu(self) -> QMenu:
        """Delete all markers, then each marker to delete it alone: the menu
        of the plot buttons' Delete Markers."""
        menu = self._make_menu()
        menu.addAction(f'Delete all markers ({len(self._markers)})',
                       lambda *_: self.remove_all_markers())
        menu.addSeparator()
        for marker in self._markers:
            menu.addAction(f'{marker.name}  ·  {marker.time:.3f} s',
                           lambda *_, m=marker: self.remove_marker(m))
        return menu

    def _add_marker_actions(self, menu: QMenu, time_s: float | None = None) -> None:
        """Add marker here (given a time), Add marker at Cursor 1, Go to
        marker (each row with a bin that deletes it) and Show measurement
        events, to a right-click menu."""
        if time_s is not None:
            menu.addAction('Add marker here', lambda *_: self.add_marker(time_s))
        at_cursor = menu.addAction('Add marker at Cursor 1',
                                   lambda *_: self.add_marker_at_cursor1())
        at_cursor.setShortcut(QKeySequence('M'))
        at_cursor.setShortcutVisibleInContextMenu(True)
        at_cursor.setEnabled(self._cursor1_enabled)
        menu.addMenu(_MarkerListMenu(self, menu))
        menu.addAction(self.events_action)

    def _draw_markers(self) -> None:
        for plot_item, line in self._marker_lines:
            try:
                plot_item.removeItem(line)
            except Exception:
                pass   # its plot was rebuilt away
        self._marker_lines = []
        self._watch_marker_names_view(None)
        if not self._markers:
            return
        targets = self._row_targets()
        for marker in self._markers:
            # Named on the top row only: the name once, the line on each row.
            lines = [_MarkerLine(self, marker, named=row == 0)
                     for row in range(len(targets))]
            for plot_item, line in zip(targets, lines):
                line.siblings = lines
                line.sigDragged.connect(self._on_marker_dragged)
                line.sigPositionChangeFinished.connect(self._on_marker_moved)
                plot_item.addItem(line, ignoreBounds=True)
                self._marker_lines.append((plot_item, line))
        self._watch_marker_names_view(targets[0].getViewBox())
        self._place_marker_names()

    def _watch_marker_names_view(self, view) -> None:
        """Lay the marker names out again whenever *view*, the plot they are
        written in, is zoomed, panned or resized; None watches nothing."""
        old = self._marker_names_view
        if old is not None:
            try:
                old.sigXRangeChanged.disconnect(self._place_marker_names)
                old.sigResized.disconnect(self._place_marker_names)
            except (RuntimeError, TypeError):
                pass   # the plot was rebuilt away
        self._marker_names_view = view
        if view is not None:
            view.sigXRangeChanged.connect(self._place_marker_names)
            view.sigResized.connect(self._place_marker_names)

    def _place_marker_names(self, *_args) -> None:
        """Put marker names that would write over each other on rows of
        their own, the one that starts further left on the top row.

        Two markers closer than a name is wide had their names on top of
        each other, and neither could be read.  The rows follow the zoom: the
        same markers, zoomed in far enough, stand on one row again.  A plot
        too low for another row (a stack of many signals) keeps what fits.
        """
        view = self._marker_names_view
        named = [line for _plot, line in self._marker_lines
                 if getattr(line, 'label', None) is not None]
        if view is None or not named:
            return
        (x0, x1), width, height = view.viewRange()[0], view.width(), view.height()
        if not (x1 > x0 and width > 0 and height > 0):
            return
        per_second, centre = width / (x1 - x0), 0.5 * (x0 + x1)
        spans, shown, name_height, margin = [], [], 0.0, 0.0
        for line in named:
            box = line.label.boundingRect()
            x = (line.value() - x0) * per_second
            # A name stands right of its line in the left half of the view
            # and left of it in the right half, as the plotting library
            # places it, so that it stays inside the plot.
            left = x if line.value() < centre else x - box.width()
            if left < width and left + box.width() > 0:      # in view, at least in part
                spans.append((left, left + box.width()))
                shown.append(line)
                name_height = max(name_height, box.height())
                margin = line.label.textItem.document().documentMargin()
        if not shown:
            return
        # A name's rectangle has an empty margin around its letters.  Rows
        # and edges are measured on the letters: the rows stand a line of
        # text apart, and a margin may lie over the next row or the edge.
        letters = max(1.0, name_height - 2.0 * margin)
        step = letters + _MARKER_ROW_PAD
        # The top row as high as it always was, but in a low plot no higher
        # than the letters fit under the plot's upper edge.  [pixels down
        # from that edge to the middle of the top row]
        first = max((1.0 - _MARKER_NAME_POSITION) * height,
                    _MARKER_ROW_PAD + 0.5 * letters)
        fit = 1 + int(max(0.0, height - _MARKER_ROW_PAD - 0.5 * letters - first) // step)
        rows = marker_name_rows(spans, fit)
        for line, row in zip(shown, rows):
            position = 1.0 - (first + row * step) / height
            if abs(line.label.orthoPos - position) > 1e-9:
                line.label.setPosition(position)

    def set_time_spans(self, spans: list[tuple[float, float]]) -> None:
        """Shade these stretches of time on the plots; empty clears them."""
        self._time_spans = [(float(start), float(end)) for start, end in spans]
        self._lane_pick = None
        self._draw_time_spans()
        self.timeSpansChanged.emit()

    def clear_time_spans(self) -> None:
        """Let go of the shaded time, and of the bar or box that shaded it:
        Esc, a plain click on the plot and the menu's Clear shaded time."""
        for view in list(self._xy_views.values()):
            view.pick_bar(None)
        self.set_time_spans([])

    def _row_targets(self) -> list:
        """Every plot a time-wide mark is drawn on: the stacked rows, or the
        plot and the lanes under it."""
        if self._stacked_mode and self._stacked_plots:
            return list(self._stacked_plots)
        return [self.plot.plotItem, *self._strip_plots]

    def time_spans(self) -> list[tuple[float, float]]:
        return list(self._time_spans)

    def _draw_time_spans(self) -> None:
        for plot_item, item in self._span_items:
            try:
                plot_item.removeItem(item)
            except Exception:
                pass   # its plot was rebuilt away
        self._span_items = []
        if not self._time_spans:
            return
        targets = self._row_targets()
        color = QColor(_SPAN_COLOR)
        color.setAlpha(_SPAN_ALPHA)
        for plot_item in targets:
            item = _TimeSpans(self._time_spans, color)
            plot_item.addItem(item, ignoreBounds=True)
            self._span_items.append((plot_item, item))

    def _on_marker_dragged(self, line: _MarkerLine) -> None:
        for other in line.siblings:
            if other is not line:
                other.blockSignals(True)
                other.setPos(line.value())
                other.blockSignals(False)
        self._place_marker_names()

    def _on_marker_moved(self, line: _MarkerLine) -> None:
        line.marker.time = float(line.value())
        self._markers.sort(key=lambda m: m.time)
        self._place_marker_names()
        self.markersChanged.emit()

    # ── Table view ────────────────────────────────────────────────────────

    def table_view_active(self) -> bool:
        return getattr(self, '_table_view_on', False)   # False while being built

    #: The table's share of the width the first time it is shown.
    _TABLE_VIEW_SHARE = 0.38

    def set_table_view(self, on: bool) -> None:
        """Open the Table panel, the plotted signals as a table, or close it.
        It opens where it was last, right of the plots the first time."""
        on = bool(on)
        if on == self._table_view_on:
            return
        self._table_view_on = on
        if on:
            self._fill_tabular()
            self.panels.open_panel('table')
            if self._cursor1_enabled:
                self.tabular.select_time(self.v_line.value())
        else:
            self.panels.close_panel('table')

    def _fill_tabular(self) -> None:
        self.tabular.set_series(
            [p.series for p in self._items.values() if p.visible])

    # ── XY views: XY plots, histograms, residency maps ────────────────────

    #: The first XY view's share of the width.
    _XY_VIEW_SHARE = 0.4
    #: Each kind's panel key, and the start of the keys of its later views.
    _XY_KEYS = {'scatter': 'xy', 'histogram': 'histogram', 'residency': 'residency',
                'track': 'gps'}
    #: Every kind of view beside the time plot, and its name.
    VIEW_KINDS = (*KINDS, TRACK)
    VIEW_NAMES = {**KIND_NAMES, TRACK: TRACK_NAME}

    def xy_views(self) -> dict[str, XYView]:
        """The tab's XY views by panel key, open or closed, in the order made."""
        return dict(getattr(self, '_xy_views', {}))

    @property
    def xy_view(self) -> XYView:
        """The tab's first XY plot ('xy'), made if it is not yet."""
        view = self._xy_views.get('xy')
        return view if view is not None else self._make_xy_view('xy', SCATTER)

    def _open_xy_views(self) -> list[XYView]:
        views = getattr(self, '_xy_views', {})   # none while being built
        return [view for key, view in views.items() if key in self._xy_live]

    def xy_view_active(self) -> bool:
        """Whether an XY view is open in the tab."""
        return bool(self._open_xy_views())

    def set_xy_view(self, on: bool) -> None:
        """Open the tab's first XY plot, or close it. It opens where it was
        last, right of everything the first time, and keeps its settings."""
        if on:
            self.open_xy_view('xy')
        elif 'xy' in self._xy_views:
            self.panels.close_panel('xy')

    def open_xy_view(self, key: str) -> None:
        """Open an XY view where it was last; 'xy' is made as an XY plot if
        it is not yet."""
        if key == 'xy' and key not in self._xy_views:
            self._make_xy_view('xy', SCATTER)
        if key in self._xy_views:
            self.panels.open_panel(key)

    def add_xy_view(self, kind: str) -> str:
        """Open a new view of kind (SCATTER, HISTOGRAM, RESIDENCY or TRACK)
        beside the others; its key."""
        prefix = self._XY_KEYS.get(kind, 'xy')
        key, number = prefix, 2
        while key in self._xy_views or self.panels.panel(key) is not None:
            key, number = f'{prefix}-{number}', number + 1
        self._make_xy_view(key, kind)
        self.panels.open_panel(key)
        return key

    def _new_xy_name(self, kind: str) -> str:
        """XY plot, then XY plot 2, ...: the first free."""
        base = self.VIEW_NAMES.get(kind, KIND_NAMES[SCATTER])
        names = {self.panels.title(key) for key in self._xy_views}
        name, number = base, 2
        while name in names:
            name, number = f'{base} {number}', number + 1
        return name

    def _make_xy_view(self, key: str, kind: str, name: str | None = None) -> XYView:
        view = GPSView() if kind == TRACK else XYView(kind)
        view.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        view.timeClicked.connect(self.plotAreaClicked.emit)
        view.spansChosen.connect(lambda spans, key=key: self._on_xy_spans(key, spans))
        view.set_colors(self._background_color, _cursor_color_on(self._background_color))
        name = name or self._new_xy_name(kind)
        # The first right of everything, as before there were panels; the
        # next under the last one open in the tab, so they share that side,
        # each an equal part of it.
        shown = [other for other in self._xy_views
                 if self.panels.is_open(other) and not self.panels.is_floating(other)]
        home = ({'beside': shown[-1], 'side': 'bottom', 'share': 0.5,
                 'whole': 1 / (len(shown) + 1)} if shown
                else {'edge': 'right', 'share': self._XY_VIEW_SHARE})
        self._xy_views[key] = view
        self.panels.add(key, view, name, home=home, name_label=view.name_label,
                        rename=lambda: self.panels.edit_title(key, MAX_PLOT_NAME),
                        settings=view.open_settings, settings_button=view.settings_button,
                        delete=lambda: self.delete_xy_view(key), header=view.header)
        return view

    def delete_xy_view(self, key: str) -> None:
        """Delete an XY view: its panel, its settings and its name go, open or
        closed. The next one added of its kind may take its name again."""
        self._remove_xy_view(key)

    def _remove_xy_view(self, key: str) -> None:
        view = self._xy_views.pop(key, None)
        if view is None:
            return
        view.pick_bar(None)
        self._xy_live.discard(key)
        self.panels.remove(key)
        view.deleteLater()

    def _sync_xy_views(self) -> None:
        """Views opened get the plotted signals; those closed let go of the
        times they shaded."""
        for key, view in list(self._xy_views.items()):
            shown = self.panels.is_open(key)
            if shown and key not in self._xy_live:
                self._xy_live.add(key)
                self._fill_xy_view(view)
            elif not shown and key in self._xy_live:
                self._xy_live.discard(key)
                view.pick_bar(None)    # its shading goes with it

    def _on_xy_spans(self, key: str, spans: list) -> None:
        """One view's bar or cell shades its times; another's then lets go."""
        if spans:
            for other_key, other in self._xy_views.items():
                if other_key != key:
                    other.pick_bar(None)
        self.set_time_spans(spans)

    def _on_panel_closed(self, key: str) -> None:
        """The user closed a panel by its ✕, its menu or the keyboard."""
        if key == 'table':
            self._table_view_on = False
        self.panelClosedByUser.emit(key)

    # ── The time plot's name ──────────────────────────────────────────────

    def plot_name(self) -> str:
        return self._plot_name

    def set_plot_name(self, name: str) -> None:
        """Name the time plot: its panel's title. The signal table's name
        column keeps its own header (NAME_COLUMN)."""
        name = ' '.join(str(name or '').split())[:MAX_PLOT_NAME] or PLOT_NAME
        self._plot_name = name
        self.panels.set_title('plot', name)

    def rename_plot(self) -> None:
        """Edit the plot's name in place, over the plot's header band: Enter
        keeps it, Escape does not."""
        band = self.plot_header
        editor = _NameEditor(band)
        editor.setMaxLength(MAX_PLOT_NAME)
        editor.setText(self._plot_name)
        editor.selectAll()
        editor.setGeometry(0, 0, max(min(band.width() // 2, 240), 120), band.height())

        def finish(keep: bool) -> None:
            if keep and editor.text().strip() and editor.text().strip() != self._plot_name:
                self.set_plot_name(editor.text())
                self.plotNameChanged.emit(self._plot_name)
            editor.deleteLater()

        editor.done.connect(finish)
        editor.show()
        editor.setFocus()

    def restore_panels(self, layout: dict) -> None:
        """Arrange the tab's panels as a configuration saved them
        (PanelArea.describe), the views among them opened or closed."""
        self.panels.restore_layout(layout)
        table = self.panels.is_open('table')
        if table != self._table_view_on:
            self._table_view_on = table
            if table:
                self._fill_tabular()

    def _fill_xy(self) -> None:
        for view in self._open_xy_views():
            self._fill_xy_view(view)

    def _fill_xy_view(self, view: XYView) -> None:
        plotted = list(self._items.items())
        names = _column_headers([p.series for _key, p in plotted])
        view.set_signals([(key, name, p.series, p.color)
                          for (key, p), name in zip(plotted, names)])
        if isinstance(view, GPSView):
            view.set_decoded(self._decoded_signals())
        view.set_time_range(self.time_range())
        self._show_xy_cursors([view])

    def set_decoded_source(self, source) -> None:
        """How the tab finds every decoded signal: *source()* gives the
        measurement's SignalStore, or None while there is none. A GPS track
        finds its latitude and longitude there."""
        self._decoded_source = source

    def _decoded_signals(self) -> list[tuple[str, SignalSeries]]:
        source = getattr(self, '_decoded_source', None)
        store = source() if source is not None else None
        if store is None:
            return []
        found = ((key, store.get_series(key)) for key in store.all_keys())
        return [(key, series) for key, series in found if series is not None]

    def refresh_decoded(self) -> None:
        """The decoded measurement changed: GPS tracks open take its signals,
        those closed let go of the last one's until they open again. Every
        closed view lets go of the signals it was last given, which held the
        last measurement in memory: it is given them again when it opens."""
        signals = None
        for key, view in self._xy_views.items():
            if key not in self._xy_live:
                view.set_signals([])
            if not isinstance(view, GPSView):
                continue
            if key in self._xy_live:
                if signals is None:
                    signals = self._decoded_signals()
                view.set_decoded(signals)
            else:
                view.set_decoded([])

    def _show_xy_cursors(self, views: list[XYView] | None = None) -> None:
        cursor1 = float(self.v_line.value()) if self._cursor1_enabled else None
        cursor2 = float(self.v_line2.value()) if self._cursor2_enabled else None
        for view in self._open_xy_views() if views is None else views:
            view.set_cursors(cursor1, cursor2)

    def xy_views_state(self) -> list[dict]:
        """The XY views as a configuration keeps them, open or closed: each
        with its key, name, kind ('view') and settings. Which are open, and
        where, the panels say (PanelArea.describe)."""
        return [{'key': key, 'name': self.panels.title(key), **view.state()}
                for key, view in self._xy_views.items()]

    def set_xy_views_state(self, entries: list) -> None:
        """Make the XY views a configuration names, with their names and
        settings, closed until restore_panels() opens those it shows. Views
        it does not name go."""
        named = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            key, kind = entry.get('key'), entry.get('view')
            if (not isinstance(key, str) or not key or key in named
                    or key in ('plot', 'table', 'trace') or kind not in self.VIEW_KINDS):
                continue
            view = self._xy_views.get(key)
            if view is not None and view.kind() != kind:
                self._remove_xy_view(key)
                view = None
            name = ' '.join(str(entry.get('name') or '').split())[:MAX_PLOT_NAME]
            if view is None:
                view = self._make_xy_view(key, kind, name or None)
            elif name:
                self.panels.set_title(key, name)
            view.restore(entry)
            named.append(key)
        for key in [key for key in self._xy_views if key not in named]:
            self._remove_xy_view(key)

    def set_xy_state(self, state: dict) -> None:
        """A configuration from before views of their own: its one XY view,
        Scatter, Histogram or Residency by its 'view', and whether shown."""
        if not isinstance(state, dict):
            return
        kind = state.get('view') if state.get('view') in KINDS else SCATTER
        chosen = any(state.get(role) for role in ('x', 'y', 'color'))
        if not (state.get('shown') or chosen or 'xy' in self._xy_views):
            return              # never used: nothing to make
        self.set_xy_views_state([{**state, 'key': 'xy', 'view': kind}])
        if 'shown' in state:
            if state['shown']:
                self.panels.open_panel('xy')
            else:
                self.panels.close_panel('xy')

    # ── Column choice (table header menu) ─────────────────────────────────

    def column_choices(self) -> dict[str, bool]:
        """Which optional columns the user wants shown, by name."""
        return dict(self._column_choices)

    def set_column_choices(self, choices: dict) -> None:
        """Show or hide optional columns by name; unknown names are ignored.
        A cursor column still waits for its cursor, Axis for multi-axis."""
        changed = False
        for name, shown in (choices or {}).items():
            if name in self._column_choices and self._column_choices[name] != bool(shown):
                self._column_choices[name] = bool(shown)
                changed = True
        if not changed:
            return
        self._apply_column_visibility()
        self._update_statistics()
        self._update_delta()
        self._update_hex()
        self.columnChoicesChanged.emit(self.column_choices())

    def set_column_shown(self, name: str, shown: bool) -> None:
        self.set_column_choices({name: shown})

    def _column_available(self, name: str) -> bool:
        if name in ('Cursor 1', HEX_COLUMN):
            return self._cursor1_enabled
        if name == 'Cursor 2':
            return self._cursor2_enabled
        if name == DELTA_COLUMN:
            return self._cursor1_enabled and self._cursor2_enabled
        if name == 'Axis':
            return self._multi_axis
        return True

    def _apply_column_visibility(self) -> None:
        for name, (columns, _default) in OPTIONAL_COLUMNS.items():
            hidden = not (self._column_choices[name] and self._column_available(name))
            for col in columns:
                self.table.setColumnHidden(col, hidden)
        sections = getattr(self, '_stack_sections', None)
        if sections is not None:
            sections.mirror_columns()

    def _show_table_header_menu(self, position) -> None:
        menu = self._table_header_menu()
        # First, the plot's name, which heads the name column.
        rename = QAction('Rename plot…', menu)
        rename.setToolTip('Name this time plot: the name heads this column.')
        rename.triggered.connect(self.rename_plot)
        first = menu.actions()[0] if menu.actions() else None
        menu.insertAction(first, rename)
        menu.insertSeparator(first)
        menu.exec(self.table.horizontalHeader().mapToGlobal(position))

    def _table_header_menu(self) -> QMenu:
        """The columns, each a tick, then All, None and Defaults. A tick does
        not close the menu, so several columns change with one right-click."""
        menu = _TickMenu(self)
        menu.setStyleSheet(self._MENU_STYLE)
        menu.setToolTipsVisible(True)
        ticks: dict[str, QAction] = {}

        def show_ticks() -> None:
            for name, act in ticks.items():
                act.blockSignals(True)
                act.setChecked(self._column_choices[name])
                act.blockSignals(False)

        def choose(choices: dict) -> None:
            self.set_column_choices(choices)
            show_ticks()

        needs = {'Cursor 1': 'Shown while Cursor 1 is on.',
                 HEX_COLUMN: _HEX_TIP + ' Shown while Cursor 1 is on.',
                 'Cursor 2': 'Shown while Cursor 2 is on.',
                 DELTA_COLUMN: 'Cursor 2 value minus Cursor 1 value; '
                               'shown while both cursors are on.',
                 'Axis': 'Shown in Multi-Axis mode.'}
        for name in OPTIONAL_COLUMNS:
            if name == STAT_COLUMNS[0]:
                menu.addSeparator()
            act = QAction(name, menu)
            act.setCheckable(True)
            act.setChecked(self._column_choices[name])
            if name in needs:
                act.setToolTip(needs[name])
            elif name == 'Std dev':
                act.setToolTip('Standard deviation over the samples (divided by their '
                               'number), between the cursors when both are on, else in '
                               'the visible range.')
            elif name in STAT_COLUMNS:
                act.setToolTip('Sample-based, between the cursors when both are on, '
                               'else in the visible range.')
            act.setProperty('keep_open', True)
            act.toggled.connect(lambda shown, n=name: self.set_column_shown(n, shown))
            menu.addAction(act)
            ticks[name] = act
        menu.addSeparator()
        for text, tip, choices in (
                ('All', 'Show every column.',
                 {name: True for name in OPTIONAL_COLUMNS}),
                ('None', 'Hide every column but the signal names.',
                 {name: False for name in OPTIONAL_COLUMNS}),
                ('Defaults', 'Cursor 1, Cursor 2, Δ C2−C1 and Unit, and in Multi-Axis '
                             'mode the axis columns.',
                 {name: shown for name, (_c, shown) in OPTIONAL_COLUMNS.items()})):
            act = QAction(text, menu)
            act.setToolTip(tip)
            act.setProperty('keep_open', True)
            act.triggered.connect(lambda _checked=False, c=choices: choose(c))
            menu.addAction(act)
        return menu

    # ── Statistics columns ────────────────────────────────────────────────

    def statistics_columns_visible(self) -> bool:
        """Whether any of the statistics columns is shown."""
        return any(not self.table.isColumnHidden(_STAT_FIRST + i)
                   for i in range(len(STAT_COLUMNS)))

    def statistics_range(self) -> tuple[float, float, str] | None:
        """The range the statistics are over: between the cursors when both
        are on, else the visible range; with its name. None before anything
        is shown."""
        if self._cursor1_enabled and self._cursor2_enabled:
            a, b = self.v_line.value(), self.v_line2.value()
            return min(a, b), max(a, b), 'between the cursors'
        visible = self._visible_x_range()
        if not visible:
            return None
        return float(visible[0]), float(visible[1]), 'in the visible range'

    def _schedule_statistics(self) -> None:
        if self.statistics_columns_visible():
            self._stats_timer.start(_STATS_DEBOUNCE_MS)

    def _update_statistics(self) -> None:
        """Fill the statistics columns for every shown signal. A sample shown
        as text (a value table's "SNA", an enum state) is left out, so a
        signal shown all as text, like a hidden signal, stays blank."""
        if not self.statistics_columns_visible():
            return
        span = self.statistics_range()
        tip = (('Sample-based, ' + span[2] if span else 'Sample-based')
               + '. Values shown as text, such as SNA, are left out.')
        for col in range(_STAT_FIRST, _STAT_FIRST + len(STAT_COLUMNS)):
            header = self.table.horizontalHeaderItem(col)
            if header is not None:
                header.setToolTip(tip)
        was_blocked = self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        try:
            for key, row in self._row_lookup.items():
                plotted = self._items.get(key)
                stats = None
                if span and plotted is not None and plotted.visible:
                    # A signal with a value table that names only special
                    # values (Tesla's "SNA") is a number everywhere else;
                    # skipping such signals whole left them blank.
                    series = plotted.series
                    stats = range_statistics(
                        series.timestamps, series.values, span[0], span[1], hold=True,
                        labels=series.raw_values if series.has_labels else None)
                texts = ([''] * len(STAT_COLUMNS) if stats is None else
                         [f'{stats.minimum:.3f}', f'{stats.maximum:.3f}',
                          f'{stats.mean:.3f}', f'{stats.std:.3f}', f'{stats.rms:.3f}',
                          f'{stats.samples:,}'])
                # In the signal's colour, as its name and cursor values are.
                brush = QBrush(QColor(plotted.color if plotted is not None and plotted.visible
                                      else '#606060'))
                for offset, text in enumerate(texts):
                    col = _STAT_FIRST + offset
                    item = self.table.item(row, col)
                    if item is None:
                        item = QTableWidgetItem()
                        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                        item.setData(Qt.ItemDataRole.UserRole, key)
                        self.table.setItem(row, col, item)
                    item.setText(text)
                    item.setForeground(brush)
        finally:
            self.table.setUpdatesEnabled(True)
            self.table.blockSignals(was_blocked)

    def _update_table_values(self, x: float, col: int = 2) -> None:
        """Update Cursor 1 (col=2) or Cursor 2 (col=3) value column."""
        # Each cell that changes is repainted, and Qt paints them together
        # once this returns. Updates switched off and on again round the loop
        # repainted the whole table with every move of a cursor.
        for key, plotted in self._items.items():
            if not plotted.visible:
                continue
            row = self._row_lookup.get(key)
            if row is None:
                continue
            cell = self.table.item(row, col)
            if cell is None:
                continue
            idx = self._nearest_index(plotted.series.timestamps, x)
            if idx is None:
                continue
            value = plotted.series.display_value_at(idx)
            if isinstance(value, str):
                cell.setText(value)
            else:
                try:
                    cell.setText(f"{float(value):.3f}")
                except (TypeError, ValueError):
                    cell.setText(str(value))
        self._update_delta()
        if col == 2:
            self._update_hex(x)

    def _update_delta(self) -> None:
        """Fill the Δ column: each signal's Cursor 2 value minus its Cursor 1
        value, at the same samples the cursor columns show. Blank where
        either value is shown as text (a value table's "SNA", an enum
        state)."""
        if self.table.isColumnHidden(_DELTA_COL):
            return
        x1, x2 = self.v_line.value(), self.v_line2.value()
        for key, plotted in self._items.items():
            if not plotted.visible:
                continue
            row = self._row_lookup.get(key)
            cell = self.table.item(row, _DELTA_COL) if row is not None else None
            if cell is None:
                continue
            text = ''
            series = plotted.series
            i1 = self._nearest_index(series.timestamps, x1)
            i2 = self._nearest_index(series.timestamps, x2)
            # A signal with a value table is a number wherever its value has
            # no label; only a value shown as text has no difference.
            if i1 is not None and i2 is not None and not (
                    series.has_labels and any(
                        isinstance(series.display_value_at(i), str) for i in (i1, i2))):
                try:
                    text = f'{float(series.values[i2]) - float(series.values[i1]):.3f}'
                except (TypeError, ValueError, IndexError):
                    text = ''
            cell.setText(text)

    # ── Hex column ────────────────────────────────────────────────────────

    def set_raw_format_lookup(self, lookup) -> None:
        """Set how the Hex column finds a signal's raw encoding:
        ``lookup(key, series)`` returns a core RawFormat, or None when no
        database defines the signal. Without one, every signal is shown as
        one no database defines."""
        self._raw_format_lookup = lookup
        for plotted in self._items.values():
            plotted.raw_format = _UNRESOLVED
        self._update_hex()

    def _raw_format_of(self, plotted: PlottedSignal):
        """The signal's raw encoding, looked up once and kept with it."""
        if plotted.raw_format is _UNRESOLVED:
            lookup = self._raw_format_lookup
            plotted.raw_format = (lookup(plotted.key, plotted.series)
                                  if lookup is not None else None)
        return plotted.raw_format

    def _update_hex(self, x: float | None = None) -> None:
        """Fill the Hex column: each signal's Cursor 1 value, at the sample
        the Cursor 1 column shows, as its raw value in hexadecimal."""
        if self.table.isColumnHidden(_HEX_COL):
            return
        if x is None:
            x = self.v_line.value()
        for key, plotted in self._items.items():
            if not plotted.visible:
                continue
            row = self._row_lookup.get(key)
            cell = self.table.item(row, _HEX_COL) if row is not None else None
            if cell is None:
                continue
            text = ''
            idx = self._nearest_index(plotted.series.timestamps, x)
            if idx is not None:
                try:
                    value = plotted.series.values[idx]
                except IndexError:
                    value = None
                if value is not None:
                    text = hex_text(value, self._raw_format_of(plotted))
            cell.setText(text)

    # ── Fit to window ─────────────────────────────────────────────────────

    def fit_to_window(self) -> None:
        # Cancel any deferred range-restore queued by _rebuild_curves so that
        # an explicit fit is not silently overwritten on the next event-loop tick.
        self._rebuild_seq += 1
        if not self._items:
            if not self._stacked_mode:
                self.plot.enableAutoRange()
                self.plot.autoRange()
            return

        vis = [p for p in self._items.values() if p.visible]
        x_span = _union_range(
            _value_range(p.series.timestamps) for p in (vis or self._items.values())
        )
        if x_span is None:
            return
        x_min, x_max = _shown(*x_span)
        if x_min == x_max:
            x_max += 1.0
        self._bring_cursors_into(x_min, x_max)

        if self._stacked_mode:
            if self._stacked_plots:
                # Row 0 only; the link carries it to the other rows. A row
                # just added is not laid out yet, and setting the range on it
                # would reach row 0 shifted by its stale geometry, hiding the
                # start of the recording.
                self._stacked_plots[0].setXRange(x_min, x_max, padding=0.02)
            for i, row_keys in enumerate(self._stacked_row_keys):
                if i >= len(self._stacked_plots):
                    break
                p = self._stacked_plots[i]
                y_span = _union_range(
                    _value_range(self._items[key].series.values) for key in row_keys
                )
                if y_span is not None:
                    p.setYRange(*_padded(*y_span), padding=0)
        elif self._multi_axis:
            self.plot.setXRange(x_min, x_max, padding=0.02)
            # Geometry must be current before setYRange on floating ViewBoxes
            self._update_multi_axis_views()
            # Union Y range across all signals that share the same ViewBox.
            _vb_y: dict[int, list[float]] = {}
            _vb_obj: dict[int, Any] = {}
            for key, plotted in self._items.items():
                if not plotted.visible:
                    continue
                y_span = _value_range(plotted.series.values)
                if y_span is None:
                    continue
                y_min, y_max = y_span
                vb    = self.plot.plotItem.vb if plotted.view_box is None else plotted.view_box
                vb_id = id(vb)
                _vb_obj[vb_id] = vb
                if vb_id in _vb_y:
                    _vb_y[vb_id][0] = min(_vb_y[vb_id][0], y_min)
                    _vb_y[vb_id][1] = max(_vb_y[vb_id][1], y_max)
                else:
                    _vb_y[vb_id] = [y_min, y_max]
            for vb_id, (y_min, y_max) in _vb_y.items():
                _vb_obj[vb_id].disableAutoRange()
                _vb_obj[vb_id].setYRange(*_padded(y_min, y_max), padding=0)
        else:
            self.plot.setXRange(x_min, x_max, padding=0.02)
            y_span = _union_range(
                _value_range(it.series.values) for it in self._items.values()
                if it.lane is None
            )
            if y_span is not None:
                self.plot.setYRange(*_padded(*y_span), padding=0)

    def zoom_to_time(self, t_start: float, t_end: float, margin: float = 0.5) -> None:
        """Zoom X to [t_start - margin, t_end + margin] and rescale Y to match."""
        # Cancel any deferred range-restore queued by _rebuild_curves (e.g. from
        # an add/remove just before this call) so it can't silently overwrite
        # this explicit zoom on the next event-loop tick.
        self._rebuild_seq += 1
        x0 = t_start - margin
        x1 = t_end + margin
        if x0 >= x1:
            x1 = x0 + 1.0
        if self._stacked_mode:
            if self._stacked_plots:
                # Rows 1+ are X-linked to row 0 (see _rebuild_stacked) — set it
                # once and let the link propagate. Looping setXRange across all
                # linked views causes feedback drift in the settled range.
                self._stacked_plots[0].setXRange(x0, x1, padding=0)
        elif self._multi_axis:
            self.plot.setXRange(x0, x1, padding=0)
            self._update_multi_axis_views()
        else:
            self.plot.setXRange(x0, x1, padding=0)
        self.fit_vertical()

    # ── The time shown, which tabs share (see gui.plot_tabs) ────────────────

    def time_range(self) -> tuple[float, float] | None:
        """The time range on screen, or None while nothing is plotted."""
        x_range = self._visible_x_range() if self._items else None
        return (x_range[0], x_range[1]) if x_range else None

    def show_time_range(self, x_min: float, x_max: float) -> None:
        """Show time x_min to x_max, keeping each row's height as it is."""
        # As zoom_to_time does, a range restore queued by an earlier rebuild
        # must not overwrite this one.
        self._rebuild_seq += 1
        if self._stacked_mode:
            if self._stacked_plots:
                # The other rows follow row 0 through their X link.
                self._stacked_plots[0].setXRange(x_min, x_max, padding=0)
        else:
            self.plot.setXRange(x_min, x_max, padding=0)
            if self._multi_axis:
                self._update_multi_axis_views()

    def cursor_state(self) -> tuple[bool, float, bool, float]:
        """Whether Cursor 1 is on and its time, then the same for Cursor 2."""
        return (self._cursor1_enabled, float(self.v_line.value()),
                self._cursor2_enabled, float(self.v_line2.value()))

    def center_on_time(
        self,
        center: float,
        half_width: float,
        data_min: float | None = None,
        data_max: float | None = None,
    ) -> None:
        """
        Center X on *center* with a fixed +/-half_width span, clamped to
        [data_min, data_max] (shifts rather than shrinks the window, unless
        the data span itself is narrower than 2*half_width). Falls back to
        bounds derived from currently-plotted signals if data_min/data_max
        are not supplied.
        """
        if data_min is None or data_max is None:
            x_span = _union_range(
                _value_range(p.series.timestamps) for p in self._items.values()
            )
            data_min, data_max = x_span if x_span is not None else (None, None)

        x0, x1 = center - half_width, center + half_width
        if data_min is not None and data_max is not None and data_max > data_min:
            span = x1 - x0
            if span >= (data_max - data_min):
                x0, x1 = data_min, data_max
            elif x0 < data_min:
                x0, x1 = data_min, data_min + span
            elif x1 > data_max:
                x0, x1 = data_max - span, data_max

        self.zoom_to_time(x0, x1, margin=0)

    def fit_vertical(self) -> None:
        """
        Fit Y axis to the data currently visible in the X range.
        Does NOT change the X range — only rescales Y to match visible data.
        Works for normal, multi-axis, and stacked modes.
        """
        if not self._items:
            return

        def _y_range_for_visible(series, x_min: float, x_max: float):
            """Return (y_min, y_max, pad) for samples within [x_min, x_max]."""
            y_span = _window_range(series.timestamps, series.values, x_min, x_max)
            return None if y_span is None else _padded(*y_span)

        if self._stacked_mode:
            for i, row_keys in enumerate(self._stacked_row_keys):
                if i >= len(self._stacked_plots):
                    break
                p = self._stacked_plots[i]
                try:
                    xr = p.vb.viewRange()[0]
                except Exception:
                    continue
                row_ranges = [
                    result
                    for key in row_keys
                    if (result := _y_range_for_visible(
                        self._items[key].series, xr[0], xr[1]
                    )) is not None
                ]
                if row_ranges:
                    p.setYRange(
                        min(result[0] for result in row_ranges),
                        max(result[1] for result in row_ranges),
                        padding=0,
                    )

        elif self._multi_axis:
            self._update_multi_axis_views()  # ensure geometry is current
            # Union Y range for the visible data within each ViewBox's X range.
            _fv_y: dict[int, list[float]] = {}
            _fv_obj: dict[int, Any] = {}
            for key, plotted in self._items.items():
                if not plotted.visible:
                    continue
                vb    = self.plot.plotItem.vb if plotted.view_box is None else plotted.view_box
                vb_id = id(vb)
                _fv_obj[vb_id] = vb
                try:
                    xr = vb.viewRange()[0]
                except Exception:
                    continue
                result = _y_range_for_visible(plotted.series, xr[0], xr[1])
                if result is None:
                    continue
                if vb_id in _fv_y:
                    _fv_y[vb_id][0] = min(_fv_y[vb_id][0], result[0])
                    _fv_y[vb_id][1] = max(_fv_y[vb_id][1], result[1])
                else:
                    _fv_y[vb_id] = list(result)
            for vb_id, (y_min, y_max) in _fv_y.items():
                _fv_obj[vb_id].disableAutoRange()
                _fv_obj[vb_id].setYRange(y_min, y_max, padding=0)

        else:
            # Normal mode: all signals share one Y axis
            try:
                xr = self.plot.plotItem.vb.viewRange()[0]
            except Exception:
                return
            y_span = _union_range(
                _window_range(plotted.series.timestamps, plotted.series.values,
                              xr[0], xr[1])
                for plotted in self._items.values() if plotted.lane is None
            )
            if y_span is not None:
                self.plot.setYRange(*_padded(*y_span), padding=0)

    # A box narrower or flatter than this, in pixels, is a slip of the mouse
    # and zooms nowhere.
    _MIN_ZOOM_RECT_PX: int = 4

    def set_rect_zoom(self, enabled: bool) -> None:
        """Rectangle Zoom: while on, a left drag on the plot draws a box and
        zooms to it, or out of it with Shift, and a double-click fits the
        whole recording. A click still places Cursor 1."""
        self._rect_zoom = bool(enabled)
        views = [self.plot.plotItem.vb, *(vb for _, vb in self._extra_axes),
                 *(p.vb for p in self._stacked_plots)]
        for vb in views:
            vb.show_zoom_cursor()

    def _zoom_to_rect(self, source, rect: QRectF, zoom_out: bool = False) -> None:
        """Zoom to *rect*, a box drawn in the plot area *source*, in its pixels:
        the time range to the box's width, the height to its height.

        With *zoom_out*, the plot zooms out around the box's centre instead:
        by the square root of how many times the box fits into the plot, so
        a box half the plot's width shows 1.4 times the time, and one a tenth
        of it 3.2 times.

        In the stacked layout only the box's row changes height. In
        Multi-Axis every axis does, each to its own values across the box.
        """
        if rect.width() < self._MIN_ZOOM_RECT_PX or rect.height() < self._MIN_ZOOM_RECT_PX:
            return
        # As in zoom_to_time: a deferred range-restore must not undo the zoom.
        self._rebuild_seq += 1
        if self._multi_axis and not self._stacked_mode:
            self._update_multi_axis_views()  # ensure geometry is current
        scene_rect = source.mapRectToScene(rect)

        def in_values(vb) -> QRectF:
            return QRectF(vb.mapSceneToView(scene_rect.topLeft()),
                          vb.mapSceneToView(scene_rect.bottomRight())).normalized()

        def target(shown: list[float], low: float, high: float) -> tuple[float, float]:
            if not zoom_out:
                return low, high
            # The full ratio, shrinking the plot into the box, sent a small
            # box far past the recording; its square root is gentler.
            scale = ((shown[1] - shown[0]) / (high - low)) ** 0.5
            centre = (low + high) / 2
            return centre - (centre - shown[0]) * scale, centre + (shown[1] - centre) * scale

        if self._stacked_mode:
            views = [source]
        else:
            views = [self.plot.plotItem.vb, *(vb for _, vb in self._extra_axes)]
        # Every range is read before any is set, which would move the others.
        x = in_values(source)
        x_range = target(source.viewRange()[0], x.left(), x.right())
        y_ranges = [(vb, target(vb.viewRange()[1], y.top(), y.bottom()))
                    for vb in views for y in (in_values(vb),)]
        # One time range for every row and axis: set where the others follow.
        self._driving_vb().setXRange(*x_range, padding=0)
        for vb, y_range in y_ranges:
            vb.setYRange(*y_range, padding=0)

    # ── Color / background ────────────────────────────────────────────────

    def set_series_color(self, key: str, color: str) -> None:
        """Colour one series. A colour that cannot be drawn is ignored: kept,
        it raised at every redraw from then on and was saved with the plot."""
        color = usable_colour(color)
        if key not in self._items or color is None:
            return
        self._push_undo()
        plotted = self._items[key]
        plotted.color = color
        self._apply_curve_style(plotted)
        # Recolor the point scatter too (cheap: restyles existing spots only).
        if plotted.scatter is not None:
            plotted.scatter.setBrush(pg.mkBrush(color))
        self._refresh_table_and_cursors()
        self._set_axis_label(self._current_key)
        self.signalColorChanged.emit(key, color)

    def series_colors(self) -> dict[str, str]:
        return {k: v.color for k, v in self._items.items()}

    def set_series_line_style(self, key: str, style: str) -> None:
        """Set one series' line style. Unknown names fall back to the default."""
        plotted = self._items.get(key)
        if plotted is None:
            return
        style = normalise_line_style(style)
        if plotted.line_style == style:
            return
        self._push_undo()
        plotted.line_style = style
        # Cheap pen-only update: the data arrays are not re-read.
        self._apply_curve_style(plotted, set_data=False,
                                selected=key in self.selected_keys())
        self.signalLineStyleChanged.emit(key, style)

    def series_line_styles(self) -> dict[str, str]:
        return {k: v.line_style for k, v in self._items.items()}

    def set_pending_line_styles(self, styles: dict[str, str]) -> None:
        """Queue line styles for series that are not plotted yet.

        A configuration is applied before its measurement has finished
        decoding, so styles have to wait for ``add_series`` to see each key.
        Replaces any previous queue; each entry is consumed once.
        """
        self._pending_line_styles = {
            str(key): normalise_line_style(style)
            for key, style in (styles or {}).items()
        }

    def set_pending_colors(self, colors: dict[str, str]) -> None:
        """Queue colours for series that are not plotted yet, as
        set_pending_line_styles does line styles. Replaces any previous queue;
        each entry is consumed once. One that cannot be drawn is left out,
        so its series gets the next colour as if none had been queued."""
        usable = {str(key): usable_colour(color) for key, color in (colors or {}).items()}
        self._pending_colors = {key: color for key, color in usable.items()
                                if color is not None}

    def set_background_color(self, color: str) -> None:
        """Colour the plot's background; a colour that cannot be drawn is
        ignored."""
        color = usable_colour(color)
        if color is None:
            return
        self._background_color = color
        self.plot.setBackground(color)
        self.glw.setBackground(color)
        self.lane_strip.setBackground(color)
        self._apply_panel_background()
        cursor_color = _cursor_color_on(color)
        for c1, c2 in self._strip_lines:
            c1.setPen(pg.mkPen(cursor_color, width=1))
            c2.setPen(pg.mkPen(cursor_color, width=1, style=Qt.PenStyle.DashLine))
        for line in (self.v_line, self.v_line2,
                     *self._stacked_c1_lines, *self._stacked_c2_lines):
            line.set_color(cursor_color)
        for view in self._xy_views.values():
            view.set_colors(color, cursor_color)
        self.table.viewport().update()
        self.backgroundColorChanged.emit(color)

    def background_color(self) -> str:
        return self._background_color

    # ── Overlay (empty state) ─────────────────────────────────────────────

    def set_status_overlay(self, state: str, next_step: str) -> None:
        if self._items:
            self.overlay_label.hide()
            return
        text = f"{state}\n{next_step}".strip()
        self.overlay_label.setText(text)
        self.overlay_label.setVisible(bool(text))

    def set_measurement_file(self, path: str | None) -> None:
        """Name, on the line under the plots, the file the plotted signals
        come from; None or '' names none. The full path is the label's
        tooltip."""
        self.file_name_label.set_full_text(Path(path).name if path else '')
        self.file_name_label.setToolTip(path or '')
        self.file_name_label.setVisible(bool(self._items) and bool(path))

    def _update_empty_state_ui(self) -> None:
        has_items = bool(self._items)
        self.overlay_label.setVisible((not has_items) and bool(self.overlay_label.text()))
        self.cursor_label.setVisible(has_items)
        self.file_name_label.setVisible(has_items and bool(self.file_name_label.full_text()))
        self._show_tag()
        if has_items and self._stacked_mode:
            self.view_stack.setCurrentIndex(1)
        else:
            self.view_stack.setCurrentIndex(0)

    # ── Axis label ────────────────────────────────────────────────────────

    def _axis_group_label(self, keys: list[str]) -> str:
        """Compute the Y-axis label for a unit group.

        Single-member group: 'unit (Name)' when unit is present, else just 'Name'.
        Multi-member group:  unit string only (all members share the same unit).
        Signal names longer than 20 chars are truncated with an ellipsis.
        """
        first = self._items[keys[0]]
        unit = (first.series.unit or '').strip()
        if len(keys) == 1:
            name = first.series.signal_name
            if len(name) > 20:
                name = name[:19] + '…'
            return f'{unit} ({name})' if unit else name
        return unit

    def _set_axis_label(self, key: str | None) -> None:
        if self._stacked_mode:
            return   # each row already has its own label
        if key in self._items and self._items[key].lane is not None:
            # A lane has no Y axis: the plot is named after its first curve.
            key = next((k for k, p in self._items.items()
                        if p.visible and p.lane is None), None)
        if not key or key not in self._items:
            self.plot.setLabel('left', 'Value')
            return
        if self._multi_axis:
            # Build axis_id → keys map (visible signals only) so _axis_group_label
            # can distinguish single- from multi-member groups.
            axis_keys: dict[int, list[str]] = {}
            for k, p in self._items.items():
                if p.visible and p.axis is not None and p.lane is None:
                    axis_keys.setdefault(id(p.axis), []).append(k)
            _seen_axes: set[int] = set()
            for k, p in self._items.items():
                if not p.visible or p.axis is None:
                    continue
                ax_id = id(p.axis)
                if ax_id in _seen_axes:
                    continue
                _seen_axes.add(ax_id)
                unit_lbl = self._axis_group_label(axis_keys.get(ax_id, [k]))
                if p.view_box is None:
                    # Main left axis
                    if p.axis_visible:
                        self.plot.setLabel('left', unit_lbl, color=p.color)
                        self.plot.getAxis('left').setTextPen(pg.mkPen(p.color))
                        self.plot.getAxis('left').setStyle(showValues=True)
                else:
                    if p.axis_visible:
                        p.axis.setLabel(unit_lbl, color=p.color)
                        p.axis.setTextPen(pg.mkPen(p.color))
        else:
            series = self._items[key].series
            label  = series.signal_name + (f' ({series.unit})' if series.unit else '')
            self.plot.setLabel('left', label, color=self._items[key].color)
            self.plot.getAxis('left').setTextPen(pg.mkPen(self._items[key].color))

    # ── Table ─────────────────────────────────────────────────────────────

    def _format_signal_label(self, key: str) -> str:
        """
        Build the display label for a signal in the selected-signal table.
        Default: signal name only.  Channel and/or message name are prepended
        when the corresponding display flags are on.

        Key format: 'CH0::EEC1::EngSpeed'  →  parts[0]=CH0, [1]=EEC1, [2]=EngSpeed
        """
        parts = key.split('::')
        if len(parts) < 3:
            return key   # unexpected format — show as-is
        ch_part  = parts[0]       # e.g. CH0
        msg_part = parts[1]       # e.g. EEC1
        sig_part = '::'.join(parts[2:])  # signal name (may contain :: itself)
        label = sig_part
        if self._name_show_message:
            label = msg_part + '::' + label
        if self._name_show_channel:
            label = ch_part + '::' + label
        return label

    @staticmethod
    def _is_generated_signal_key(key: str) -> bool:
        """Return whether *key* belongs to the calculated-signal tree group."""
        parts = key.split('::', 2)
        return len(parts) == 3 and parts[1] == 'Generate Signals'

    def _refresh_table(self) -> None:
        self.table.blockSignals(True)

        # Pre-compute unit-group axis colors (first visible signal per group).
        # Used for the Ax swatch column in multi-axis mode.
        _unit_axis_colors: dict[str, str] = {}
        for key, plotted in self._items.items():
            if not plotted.visible:
                continue
            ukey = self._unit_key(plotted.series.unit, key, plotted.own_axis)
            if ukey not in _unit_axis_colors:
                _unit_axis_colors[ukey] = plotted.color

        # Build ordered list: group headers interleaved with signal rows
        rows: list[tuple[str, str | None]] = []  # (type, key): type='group'|'signal'
        seen_groups: set[str] = set()
        for key, plotted in self._items.items():
            g = plotted.group
            if g and g not in seen_groups:
                rows.append(('group', g))
                seen_groups.add(g)
            rows.append(('signal', key))

        self.table.setRowCount(len(rows))
        for row_idx, (rtype, rval) in enumerate(rows):
            if rtype == 'group':
                self._set_group_header_row(row_idx, rval)
            else:
                key     = rval
                plotted = self._items[key]
                indent  = '  ' if plotted.group else ''
                chk_item = QTableWidgetItem()
                chk_item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable |
                    Qt.ItemFlag.ItemIsEnabled |
                    Qt.ItemFlag.ItemIsSelectable
                )
                chk_item.setCheckState(
                    Qt.CheckState.Checked if plotted.visible
                    else Qt.CheckState.Unchecked
                )
                chk_item.setData(Qt.ItemDataRole.UserRole, key)
                sig_item = QTableWidgetItem(indent + self._format_signal_label(key))
                sig_item.setData(Qt.ItemDataRole.UserRole, key)
                if self._is_generated_signal_key(key):
                    generated_font = sig_item.font()
                    generated_font.setItalic(True)
                    sig_item.setFont(generated_font)
                c1_item  = QTableWidgetItem('')
                c2_item  = QTableWidgetItem('')
                dl_item  = QTableWidgetItem('')
                hx_item  = QTableWidgetItem('')
                un_item  = QTableWidgetItem(plotted.series.unit)
                brush = QBrush(QColor(
                    plotted.color if plotted.visible else '#606060'
                ))
                for item in (sig_item, c1_item, c2_item, dl_item, hx_item, un_item):
                    item.setForeground(brush)
                chk_item.setForeground(brush)
                # Col 5: Ax — colored swatch showing the unit-group axis color
                ukey         = self._unit_key(plotted.series.unit, key, plotted.own_axis)
                swatch_color = _unit_axis_colors.get(ukey, '#606060')
                sw_item = QTableWidgetItem('▮')
                sw_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                sw_item.setForeground(QBrush(QColor(swatch_color)))
                sw_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                # Col 6: Axis visibility checkbox (multi-axis mode only)
                ax_item = QTableWidgetItem()
                ax_item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable |
                    Qt.ItemFlag.ItemIsEnabled |
                    Qt.ItemFlag.ItemIsSelectable
                )
                ax_item.setCheckState(
                    Qt.CheckState.Checked if plotted.axis_visible
                    else Qt.CheckState.Unchecked
                )
                ax_item.setData(Qt.ItemDataRole.UserRole, f'__axis__{key}')
                self.table.setItem(row_idx, 0, chk_item)
                self.table.setItem(row_idx, 1, sig_item)
                self.table.setItem(row_idx, 2, c1_item)
                self.table.setItem(row_idx, 3, c2_item)
                self.table.setItem(row_idx, 4, un_item)
                self.table.setItem(row_idx, 5, sw_item)
                self.table.setItem(row_idx, 6, ax_item)
                self.table.setItem(row_idx, _DELTA_COL, dl_item)
                self.table.setItem(row_idx, _HEX_COL, hx_item)
        self.table.blockSignals(False)
        self._apply_collapse_state()
        self._schedule_statistics()
        if self.table_view_active():
            self._fill_tabular()
        if self.xy_view_active():
            self._fill_xy()
        self._draw_events()   # on whichever plots the rebuild made
        self._draw_markers()
        self._draw_time_spans()
        # Rebuild the key→row index used by _update_table_values on every cursor drag.
        self._row_lookup = {}
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 1)
            if item:
                key = str(item.data(Qt.ItemDataRole.UserRole))
                if not key.startswith('__'):
                    self._row_lookup[key] = row
        # widths are user-controlled — no resizeColumnsToContents
        self._update_table_mode()

    def _refresh_table_and_cursors(self) -> None:
        """_refresh_table() blanks the Cursor 1/2 columns for every row —
        repopulate them from the current cursor positions afterward."""
        self._refresh_table()
        if self._cursor1_enabled:
            self._update_table_values(self.v_line.value(), col=2)
        if self._cursor2_enabled:
            self._update_table_values(self.v_line2.value(), col=3)

    # ── MultiStack: a section of the table per stack ──────────────────────

    def stack_sections(self) -> StackSectionArea:
        """The table's per-stack sections (shown in MultiStack mode)."""
        return self._stack_sections

    def _table_header_height(self) -> int:
        header = self.table.horizontalHeader()
        # As tall as it is made to be (_match_table_to_plot), else as it asks.
        height = max(header.height(), header.minimumHeight(), header.sizeHint().height())
        return min(height, header.maximumHeight()) + 2 * self.table.frameWidth()

    def _update_table_mode(self) -> None:
        """MultiStack shows the table as its header over one section per
        stack (gui.stack_sections); every other layout, the whole table."""
        sections = self._multistack_mode and bool(self._items)
        if sections != self._sections_on:
            self._sections_on = sections
            policy = (Qt.ScrollBarPolicy.ScrollBarAlwaysOff if sections
                      else Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            self.table.setVerticalScrollBarPolicy(policy)
            self.table.setHorizontalScrollBarPolicy(policy)
            if not sections:                # _place_stack_sections shrinks it
                self.table.setMinimumHeight(0)
                self.table.setMaximumHeight(16777215)    # QWIDGETSIZE_MAX
            self._tbl_layout.setStretchFactor(self.table, 0 if sections else 1)
            self._tbl_layout.setStretchFactor(self._stack_sections, 1 if sections else 0)
            self._stack_sections.setVisible(sections)
        self._place_stack_sections()

    def _schedule_stack_sections(self) -> None:
        if self._sections_on:
            self._sections_timer.start()

    def _place_stack_sections(self) -> None:
        """Put each stack's section level with the stack's plot area and as
        tall as it; signals of stacks with no plot row go under the last."""
        area = self._stack_sections
        if not self._sections_on:
            if area.sections() or area.hidden_section() is not None:
                area.clear()
            return
        height = self._table_header_height()
        if self.table.height() != height:
            self.table.setFixedHeight(height)
        stacks, shown = [], set()
        # A stack's lanes are rows under its curves; its section spans them all.
        spans: dict[int, list[float]] = {}
        for stack_id, plot in zip(self._stacked_stack_ids, self._stacked_plots):
            try:
                rect = self.glw.mapFromScene(plot.vb.sceneBoundingRect()).boundingRect()
            except RuntimeError:          # a row being deleted by a rebuild
                continue
            top = area.mapFromGlobal(self.glw.mapToGlobal(rect.topLeft())).y()
            if stack_id in spans:
                spans[stack_id][1] = top + rect.height()
            else:
                spans[stack_id] = [top, top + rect.height()]
        for stack_id, (top, bottom) in spans.items():
            shown.add(stack_id)
            members = [key for key, item in self._items.items()
                       if item.multistack_id == stack_id]
            stacks.append((stack_id, members, top, bottom - top))
        hidden = [key for key, item in self._items.items() if item.multistack_id not in shown]
        area.set_stacks(stacks, hidden)

    def drop_on_stack(self, keys: list[str], stack_id: int,
                      before_key: str | None = None) -> bool:
        """Signals dropped on a stack's section: they join that stack (with
        the unit warning a drop on the plot gives) and sit before
        *before_key*, or after the stack's last signal. One undo step."""
        if not self._multistack_mode:
            return False
        wanted = set(keys)
        moved = [key for key in self._items if key in wanted]
        if not moved or not any(item.multistack_id == stack_id
                                for item in self._items.values()):
            return False
        changed = [key for key in moved if self._items[key].multistack_id != stack_id]
        if changed and not self.confirm_multistack_units(changed, stack_id):
            return False
        remaining = [key for key in self._items if key not in wanted]
        if before_key in remaining:
            at = remaining.index(before_key)
        else:
            members = [i for i, key in enumerate(remaining)
                       if self._items[key].multistack_id == stack_id]
            at = members[-1] + 1 if members else len(remaining)
        order = remaining[:at] + moved + remaining[at:]
        if not changed and order == list(self._items):
            return True
        self._push_undo()
        for key in changed:
            self._items[key].multistack_id = stack_id
        self._items = {key: self._items[key] for key in order}
        self._rebuild_curves(preserve_selection=True)
        self._restore_selection(moved)
        return True

    def _emit_selection(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            self._refresh_highlight()
            return
        # Signal key lives in col 1; group header key lives in col 0
        item = self.table.item(row, 1) or self.table.item(row, 0)
        if not item or not item.isSelected():
            self._refresh_highlight()
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        # Skip group header rows
        if isinstance(key, str) and key.startswith('__'):
            return
        if key and key in self._items:
            self._current_key = str(key)
            self._set_axis_label(self._current_key)
            self.selectionChanged.emit(str(key))
        self._refresh_highlight()

    # ── Series management ─────────────────────────────────────────────────

    # ── Undo ──────────────────────────────────────────────────────────────

    def _push_undo(self) -> None:
        """
        Snapshot current plot state onto the undo stack.
        Snapshot captures: signal key order, per-signal color and line style,
        current selection.
        SeriesSignal objects are NOT deep-copied (their data is immutable after load).
        """
        snapshot = {
            k: PlottedSignal(
                key=v.key, series=v.series,
                curve=None,          # curves are always rebuilt
                color=v.color,
                axis=None,
                view_box=None,
                visible=v.visible,
                group=v.group,
                axis_visible=v.axis_visible,
                own_axis=v.own_axis,
                multistack_id=v.multistack_id,
                line_style=v.line_style,
            )
            for k, v in self._items.items()
        }
        self._undo_stack.append((snapshot, self._current_key))
        if len(self._undo_stack) > self._UNDO_DEPTH:
            self._undo_stack.pop(0)

    def undo(self) -> None:
        """Restore the previous plot state (up to _UNDO_DEPTH levels)."""
        if not self._undo_stack:
            return
        snapshot, prev_key = self._undo_stack.pop()
        self._items = snapshot
        self._current_key = prev_key if prev_key in snapshot else next(iter(snapshot), None)
        self._rebuild_curves(preserve_selection=False)
        self._set_axis_label(self._current_key)
        self._update_empty_state_ui()
        if self._items:
            self.fit_to_window()

    def remove_series(self, key: str) -> None:
        if key not in self._items:
            return
        self._push_undo()
        self._items.pop(key)
        if self._current_key == key:
            self._current_key = next(iter(self._items), None)
        self._rebuild_curves(preserve_selection=False)
        self._set_axis_label(self._current_key)
        self._update_empty_state_ui()

    def remove_series_many(self, keys) -> None:
        """Remove multiple keys in one undo step / one rebuild. No-ops for
        keys not currently plotted."""
        present = [k for k in keys if k in self._items]
        if not present:
            return
        self._push_undo()
        for key in present:
            self._items.pop(key, None)
            if self._current_key == key:
                self._current_key = None
        if self._current_key is None:
            self._current_key = next(iter(self._items), None)
        self._rebuild_curves(preserve_selection=False)
        self._set_axis_label(self._current_key)
        self._update_empty_state_ui()

    def remove_selected_series(self) -> None:
        self._push_undo()
        for key in list(self.selected_keys()):
            self._items.pop(str(key), None)
        self._current_key = next(iter(self._items), None)
        self._rebuild_curves(preserve_selection=False)
        self._set_axis_label(self._current_key)
        self._update_empty_state_ui()

    def clear_all(self) -> None:
        self._push_undo()
        self._items.clear()
        if self.xy_view_active():
            self._fill_xy()   # open views let go of the signals cleared
        self.set_events([])   # they belong to the measurement being cleared
        # Markers stay: they mark times of the measurement, not signals, and a
        # configuration sets them before its Decode clears the plot.
        self._clear_rendered_items()
        self.table.setRowCount(0)
        self._update_table_mode()
        self._current_key = None
        self.plot.setLabel('left', 'Value')
        self.cursor_label.setText(self._cursor_label_base)
        self._update_empty_state_ui()
        self.plot.enableAutoRange()
        self.plot.autoRange()

    def selected_keys(self) -> list[str]:
        keys: list[str] = []
        seen: set[str]  = set()
        for index in self.table.selectionModel().selectedRows():
            # Signal key is in col 1 (col 0 is checkbox / group arrow)
            item = self.table.item(index.row(), 1)
            if not item:
                continue
            key = item.data(Qt.ItemDataRole.UserRole)
            if key and str(key) not in seen and not str(key).startswith('__'):
                seen.add(str(key))
                keys.append(str(key))
        if not keys:
            row = self.table.currentRow()
            if row >= 0:
                item = self.table.item(row, 1)
                if item:
                    key = item.data(Qt.ItemDataRole.UserRole)
                    if key and not str(key).startswith('__'):
                        keys.append(str(key))
        return keys

    def selected_groups(self) -> list[str]:
        """Names of the groups whose own row is selected, top to bottom."""
        groups: list[str] = []
        for index in sorted(self.table.selectionModel().selectedRows(),
                            key=lambda index: index.row()):
            item = self.table.item(index.row(), 0)
            key = item.data(Qt.ItemDataRole.UserRole) if item else None
            if isinstance(key, str) and key.startswith('__group__'):
                name = key[len('__group__'):]
                if name not in groups:
                    groups.append(name)
        return groups

    def plotted_series(self) -> list[SignalSeries]:
        return [item.series for item in self._items.values()]

    def plotted_keys(self) -> list[str]:
        return list(self._items.keys())

    def refresh_plotted_curves(self) -> None:
        """
        Re-read data from live SignalSeries references and update curves.
        Called periodically during decode so plots grow in real time.
        Thread-safe in CPython: array.array.append() is GIL-protected.
        """
        if not self._items:
            return
        for plotted in self._items.values():
            if plotted.curve is not None:
                self._apply_curve_style(plotted)
        # Auto-fit x range as data grows
        try:
            x_span = _union_range(
                _value_range(it.series.timestamps) for it in self._items.values()
            )
            if x_span is not None:
                x_min, x_max = x_span
                if self._stacked_mode:
                    for p in self._stacked_plots:
                        p.setXRange(x_min, x_max, padding=0.02)
                else:
                    self.plot.setXRange(x_min, x_max, padding=0.02)
        except Exception:
            pass

    def table_column_widths(self) -> list[int]:
        """Return current widths of the 5 table columns (for config save)."""
        return [self.table.columnWidth(i) for i in range(5)]

    def set_table_column_widths(self, widths: list[int]) -> None:
        """Restore column widths saved in a configuration file."""
        for i, w in enumerate(widths):
            if i < 5 and isinstance(w, int) and w > 0:
                self.table.setColumnWidth(i, w)


    # ── Drag-and-drop onto the signal table ─────────────────────────────

    # ── Shared helper: insertion-point from a viewport y coordinate ───────

    def _reorder_insert_row(self, vp_y: int) -> int:
        """Convert a y position in VIEWPORT coordinates to a logical insert row.

        Returns a value in [0, rowCount()] where rowCount() means "append at
        end".  Correctly handles the edge cases where rowAt() returns -1:
          • y above the first visible row → insert before that row (= first row)
          • y below the last row's bottom  → append (= rowCount())
        """
        n = self.table.rowCount()
        if n == 0:
            return 0

        drop_row = self.table.rowAt(vp_y)
        if drop_row == -1:
            # rowAt returns -1 for y above the content area OR below the last row.
            # Distinguish by comparing against the first visible row's top edge.
            for r in range(n):
                if not self.table.isRowHidden(r):
                    top = self.table.visualRect(
                        self.table.model().index(r, 0)
                    ).top()
                    return r if vp_y < top else n
            return n  # all rows hidden

        rect = self.table.visualRect(self.table.model().index(drop_row, 0))
        if vp_y < rect.top() + rect.height() / 2:
            return drop_row      # top half → insert before this row
        else:
            return drop_row + 1  # bottom half → insert after this row

    def _group_drop_row(self, insert_row: int, moving: list[str]) -> int:
        """Where whole groups land when dropped at *insert_row*.

        Never inside another group: in its upper half they land above it, in
        its lower half below it, and below a closed group's row, below it.
        """
        for header in range(self.table.rowCount()):
            item = self.table.item(header, 0)
            key = item.data(Qt.ItemDataRole.UserRole) if item else None
            if not (isinstance(key, str) and key.startswith('__group__')):
                continue
            name = key[len('__group__'):]
            if name in moving:
                continue
            end = header  # the group's last row, shown or not
            while end + 1 < self.table.rowCount():
                below = self.table.item(end + 1, 0)
                below_key = below.data(Qt.ItemDataRole.UserRole) if below else None
                plotted = self._items.get(below_key) if isinstance(below_key, str) else None
                if plotted is None or plotted.group != name:
                    break
                end += 1
            if header < insert_row <= end:
                if self._collapsed_groups.get(name, False):
                    return end + 1
                return header if insert_row - header <= end + 1 - insert_row else end + 1
        return insert_row

    def _drop_row(self, mime, vp_y: int) -> int:
        """The insert row for a reorder drag carrying *mime* at *vp_y*."""
        insert_row = self._reorder_insert_row(vp_y)
        if mime.hasFormat(_ReorderTable._GROUP_REORDER_MIME):
            moving = bytes(mime.data(_ReorderTable._GROUP_REORDER_MIME)).decode('utf-8')
            insert_row = self._group_drop_row(insert_row, moving.splitlines())
        return insert_row

    # ── Indicator show / hide ─────────────────────────────────────────────

    def _show_drop_indicator(self, insert_row: int) -> None:
        """Position and show the blue drop-indicator line inside the viewport."""
        n = self.table.rowCount()
        vp_w = self.table.viewport().width()

        if insert_row >= n:
            # Append: line below the last visible row
            y = 0
            for r in range(n - 1, -1, -1):
                if not self.table.isRowHidden(r):
                    y = self.table.visualRect(
                        self.table.model().index(r, 0)
                    ).bottom()
                    break
        else:
            # Find the first non-hidden row at or after insert_row and use its top
            y = 0
            for r in range(insert_row, n):
                if not self.table.isRowHidden(r):
                    y = self.table.visualRect(
                        self.table.model().index(r, 0)
                    ).top()
                    break
            else:
                # All rows from insert_row onward are hidden (collapsed) →
                # fall back to the bottom of the last visible row before insert_row
                for r in range(insert_row - 1, -1, -1):
                    if not self.table.isRowHidden(r):
                        y = self.table.visualRect(
                            self.table.model().index(r, 0)
                        ).bottom()
                        break

        # Clamp so the indicator stays inside the viewport
        y = max(0, min(y, self.table.viewport().height() - 2))
        self._drop_indicator.setGeometry(0, y, vp_w, 2)
        self._drop_indicator.show()
        self._drop_indicator.raise_()

    def _hide_drop_indicator(self) -> None:
        self._drop_indicator.hide()

    # ── Table drag / drop event handlers ─────────────────────────────────

    def _table_drag_enter(self, event) -> None:
        if (event.mimeData().hasFormat(SignalTreeWidget.MIME_TYPE) or
                event.mimeData().hasFormat(_ReorderTable._ROW_REORDER_MIME)):
            event.acceptProposedAction()
        else:
            event.ignore()

    def _table_drag_move(self, event) -> None:
        """Accept the move event; show the indicator only for internal reorder drags."""
        mime = event.mimeData()
        if mime.hasFormat(_ReorderTable._ROW_REORDER_MIME):
            event.acceptProposedAction()
            # event.position() is already in viewport coordinates (the
            # monkey-patch receives events forwarded from the viewport).
            vp_y = event.position().toPoint().y()
            self._show_drop_indicator(self._drop_row(mime, vp_y))
        elif mime.hasFormat(SignalTreeWidget.MIME_TYPE):
            event.acceptProposedAction()
            self._hide_drop_indicator()
        else:
            event.ignore()
            self._hide_drop_indicator()

    def _table_drag_leave(self, event) -> None:
        self._hide_drop_indicator()

    def _table_drop(self, event) -> None:
        self._hide_drop_indicator()
        mime = event.mimeData()
        if mime.hasFormat(_ReorderTable._ROW_REORDER_MIME):
            self._handle_row_reorder_drop(event)
        elif mime.hasFormat(SignalTreeWidget.MIME_TYPE):
            payload = bytes(mime.data(SignalTreeWidget.MIME_TYPE)).decode('utf-8')
            keys = [p.strip() for p in payload.splitlines() if p.strip()]
            if keys:
                self.signalDropped.emit(keys)
                event.acceptProposedAction()
            else:
                event.ignore()
        else:
            event.ignore()

    def _handle_row_reorder_drop(self, event) -> None:
        """Reorder self._items when the user drags and drops signal rows internally."""
        payload = bytes(
            event.mimeData().data(_ReorderTable._ROW_REORDER_MIME)
        ).decode('utf-8')
        dragged_keys = [
            k.strip() for k in payload.splitlines()
            if k.strip() and k.strip() in self._items
        ]
        if not dragged_keys:
            event.ignore()
            return
        event.acceptProposedAction()

        # event.position() is already in viewport coordinates — no mapping needed.
        # (The monkey-patch receives the event that Qt forwards from the viewport,
        # so the position is already relative to the viewport widget.)
        vp_y = event.position().toPoint().y()
        whole_groups = event.mimeData().hasFormat(_ReorderTable._GROUP_REORDER_MIME)
        insert_row = self._drop_row(event.mimeData(), vp_y)

        # ── Build list of (row, type, key) for visible rows ───────────────
        rows_info: list[tuple[int, str, str]] = []
        for row in range(self.table.rowCount()):
            if self.table.isRowHidden(row):
                continue
            item0 = self.table.item(row, 0)
            if not item0:
                continue
            k = item0.data(Qt.ItemDataRole.UserRole)
            if isinstance(k, str) and k.startswith('__group__'):
                rows_info.append((row, 'group', k[len('__group__'):]))
            elif isinstance(k, str) and k in self._items:
                rows_info.append((row, 'signal', k))

        # ── Determine target group at the insertion point ──────────────────
        # Scan forward through visible rows; track "current group" as each
        # group header is passed.  An ungrouped signal resets the group context
        # (so dropping after an ungrouped signal yields no group).
        target_group = ''
        for row, rtype, rkey in rows_info:
            if row >= insert_row:
                break
            if rtype == 'group':
                target_group = rkey
            elif rtype == 'signal':
                sig_group = self._items[rkey].group if rkey in self._items else ''
                if not sig_group:
                    target_group = ''  # ungrouped signal resets group context

        # ── Find the signal key the dragged block should be inserted before ─
        # Uses _row_lookup (key→row, rebuilt by _refresh_table); correctly
        # handles hidden rows in collapsed groups (their real row indices are
        # stored in _row_lookup even when they are not visible).
        dragged_set = set(dragged_keys)
        insert_before_key: str | None = None
        for key in self._items:
            if key in dragged_set:
                continue
            row = self._row_lookup.get(key)
            if row is not None and row >= insert_row:
                insert_before_key = key
                break

        # ── Compute new key order ──────────────────────────────────────────
        remaining = [k for k in self._items if k not in dragged_set]
        if insert_before_key is None:
            new_order = remaining + dragged_keys
        else:
            idx = remaining.index(insert_before_key)
            new_order = remaining[:idx] + dragged_keys + remaining[idx:]

        # ── Snapshot state BEFORE mutation (consistent with existing convention)
        self._push_undo()

        # ── Apply group assignment ─────────────────────────────────────────
        # Whole groups keep their names; they land beside other groups, never
        # inside one (_group_drop_row).
        if not whole_groups:
            for k in dragged_keys:
                self._items[k].group = target_group

        # ── Reorder _items (dict order = display order) ────────────────────
        self._items = {k: self._items[k] for k in new_order}

        # ── Rebuild all views; view ranges are preserved by _rebuild_curves ─
        self._rebuild_curves(preserve_selection=True)

    def _restore_selection(self, keys: list[str]) -> None:
        self.table.clearSelection()
        key_set = set(keys)
        selection_model = self.table.selectionModel()
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item and item.data(Qt.ItemDataRole.UserRole) in key_set:
                selection_model.select(
                    self.table.model().index(row, 0),
                    QItemSelectionModel.SelectionFlag.Select
                    | QItemSelectionModel.SelectionFlag.Rows,
                )

    # ── Context menus ─────────────────────────────────────────────────────

    _MENU_STYLE = """
        QMenu {
            background-color: #2b2b2b;
            color: #f0f0f0;
            border: 1px solid #555555;
        }
        QMenu::item {
            background-color: transparent;
            color: #f0f0f0;
            padding: 5px 24px 5px 12px;
        }
        QMenu::item:selected {
            background-color: #3d6a9e;
            color: #ffffff;
        }
        QMenu::item:disabled {
            color: #777777;
        }
        QMenu::separator {
            height: 1px;
            background: #555555;
            margin: 3px 0;
        }
    """

    def _make_menu(self, parent=None) -> QMenu:
        """Create a QMenu with a fixed dark style (Fix 3: immune to white background)."""
        menu = QMenu(parent or self)
        menu.setStyleSheet(self._MENU_STYLE)
        return menu

    # ── Group header rows ────────────────────────────────────────────────

    def _set_group_header_row(self, row_idx: int, group_name: str) -> None:
        """Render a collapsible group header row spanning all columns.

        Every cell of the row can be dragged: a drag from anywhere on it moves
        the whole group (_ReorderTable.startDrag).
        """
        arrow = self._group_arrow(self._collapsed_groups.get(group_name, False))
        draggable = (Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                     | Qt.ItemFlag.ItemIsDragEnabled)

        # Group visibility state for checkbox (right side)
        keys_in_group = [k for k, p in self._items.items() if p.group == group_name]
        vis_states = [self._items[k].visible for k in keys_in_group]
        if all(vis_states):
            grp_cs = Qt.CheckState.Checked
        elif any(vis_states):
            grp_cs = Qt.CheckState.PartiallyChecked
        else:
            grp_cs = Qt.CheckState.Unchecked

        row_bg, row_text = self._group_colors_of(group_name)
        bg = QBrush(QColor(row_bg))
        fg = QBrush(QColor(row_text))

        # Col 0: collapse arrow + group visibility checkbox
        arrow_item = QTableWidgetItem(arrow)
        arrow_item.setData(Qt.ItemDataRole.UserRole, f'__group__{group_name}')
        arrow_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        arrow_item.setFlags(draggable | Qt.ItemFlag.ItemIsUserCheckable)
        arrow_item.setCheckState(grp_cs)
        arrow_item.setBackground(bg)
        arrow_item.setForeground(fg)
        f = arrow_item.font()
        f.setBold(True)
        arrow_item.setFont(f)
        self.table.setItem(row_idx, 0, arrow_item)

        # Col 1: GROUP NAME in Signal column — bold, clearly visible
        name_item = QTableWidgetItem(f'  {group_name}')
        name_item.setData(Qt.ItemDataRole.UserRole, f'__group__{group_name}')
        # Not editable: a double-click renames through a dialog
        # (_on_table_item_double_clicked); an editor in the cell would follow
        # it and change nothing.
        name_item.setFlags(draggable)
        name_item.setBackground(bg)
        f2 = name_item.font()
        f2.setBold(True)
        name_item.setFont(f2)
        name_item.setForeground(fg)
        self.table.setItem(row_idx, 1, name_item)

        # Cols 2-6: empty, same background
        for col in range(2, self.table.columnCount()):
            cell = QTableWidgetItem('')
            cell.setFlags(draggable)
            cell.setBackground(bg)
            self.table.setItem(row_idx, col, cell)

    @staticmethod
    def _group_arrow(collapsed: bool) -> str:
        opened, closed = _CheckDelegate._ARROWS
        return closed if collapsed else opened

    def _apply_collapse_state(self) -> None:
        """Show/hide signal rows according to _collapsed_groups state, and
        point each group's arrow right while it is closed."""
        was_blocked = self.table.blockSignals(True)  # the arrow shares a cell with the box
        try:
            for row in range(self.table.rowCount()):
                item0 = self.table.item(row, 0)
                if not item0:
                    continue
                key = item0.data(Qt.ItemDataRole.UserRole)
                if isinstance(key, str) and key.startswith('__group__'):
                    self.table.setRowHidden(row, False)
                    item0.setText(self._group_arrow(
                        self._collapsed_groups.get(key[len('__group__'):], False)))
                else:
                    plotted = self._items.get(key)
                    row_group = plotted.group if plotted else ''
                    hidden = bool(row_group and self._collapsed_groups.get(row_group, False))
                    self.table.setRowHidden(row, hidden)
        finally:
            self.table.blockSignals(was_blocked)

    # ── Visibility toggle ─────────────────────────────────────────────────

    def _checkbox_targets(self, clicked_key: str) -> list[str]:
        """Return selected signal keys affected by a checkbox toggle."""
        snapshot = self._checkbox_target_keys
        self._checkbox_target_keys = []
        if clicked_key in snapshot and len(snapshot) > 1:
            return [key for key in snapshot if key in self._items]
        selected = self.selected_keys()
        if clicked_key in selected and len(selected) > 1:
            return [key for key in selected if key in self._items]
        return [clicked_key] if clicked_key in self._items else []

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        """Handle checkbox changes in the signal table."""
        if not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable):
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(key, str):
            return

        # Col 5: Axis visibility toggle (multi-axis mode)
        if key.startswith('__axis__'):
            sig_key = key[len('__axis__'):]
            if sig_key in self._items:
                self._toggle_axis_visibility_many(
                    self._checkbox_targets(sig_key),
                    item.checkState() == Qt.CheckState.Checked,
                )
            return

        if key.startswith('__grpchk__'):
            # Legacy col-4 group checkbox (kept for safety)
            group_name = key[len('__grpchk__'):]
            checked    = item.checkState() == Qt.CheckState.Checked
            self._push_undo()
            for k, p in self._items.items():
                if p.group == group_name:
                    p.visible = checked
            self._apply_visibility()

        elif key.startswith('__group__'):
            # Col-0 group checkbox+arrow — the box shows or hides the group
            if not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable):
                return
            group_name = key[len('__group__'):]
            checked    = item.checkState() == Qt.CheckState.Checked
            self._push_undo()
            for k, p in self._items.items():
                if p.group == group_name:
                    p.visible = checked
            self._apply_visibility()

        elif key in self._items:
            # Individual signal checkbox
            checked = item.checkState() == Qt.CheckState.Checked
            target_keys = self._checkbox_targets(key)
            changed = [
                target_key for target_key in target_keys
                if self._items[target_key].visible != checked
            ]
            if changed:
                self._push_undo()
                for target_key in changed:
                    self._items[target_key].visible = checked
                self._apply_visibility()
                self._restore_selection(target_keys)

    def _apply_visibility(self) -> None:
        """
        Apply current .visible state to curves without a full rebuild.

        For normal / multi-axis mode: simply show/hide existing curves.
        For stacked mode: full rebuild is required (rows must be added/removed).
        The cursor lines are NOT touched — they persist regardless of signal visibility.
        """
        selected = self.selected_keys()
        # Newly-enabled signals have no curve yet — _rebuild_overlay skipped them
        # last pass. The lightweight setVisible toggle can't materialise a curve,
        # so fall through to a full rebuild.
        # Multi-axis mode also always rebuilds: axis colors depend on the first
        # visible signal per unit group, which can change on any visibility toggle.
        needs_rebuild = self._stacked_mode or self._multi_axis or any(
            (p.visible and p.curve is None) or p.lane is not None
            for p in self._items.values()
        )
        if needs_rebuild:
            self._rebuild_curves(preserve_selection=True)
            return
        # Lightweight path — every visible signal already has a curve,
        # just toggle setVisible on existing PlotDataItems.
        for key, plotted in self._items.items():
            if plotted.curve is not None:
                plotted.curve.setVisible(plotted.visible)
        # Refresh table to update checkbox states and row colours
        self._refresh_table_and_cursors()
        self._restore_selection(selected)
        self._refresh_highlight()

    def _toggle_axis_visibility(self, key: str, visible: bool) -> None:
        """Compatibility wrapper for a one-signal axis visibility change."""
        self._toggle_axis_visibility_many([key], visible)

    def _toggle_axis_visibility_many(self, keys: list[str], visible: bool) -> None:
        """Show or hide the Y axis for the unit group of the given signal.

        All selected signals and all signals sharing their unit groups get
        their axis_visible state synchronized.
        Hiding an axis frees its layout slot so the plot area expands to fill
        the gap.  Showing it re-inserts it at the next available slot.
        """
        keys = [key for key in keys if key in self._items]
        if not keys:
            return

        target_ukeys = {
            self._unit_key(
                self._items[key].series.unit, key, self._items[key].own_axis
            )
            for key in keys
        }
        for key, plotted in self._items.items():
            ukey = self._unit_key(plotted.series.unit, key, plotted.own_axis)
            if ukey in target_ukeys:
                plotted.axis_visible = visible

        # Apply each affected shared axis once.
        for target_ukey in target_ukeys:
            group_keys = [
                key for key, plotted in self._items.items()
                if self._unit_key(
                    plotted.series.unit, key, plotted.own_axis
                ) == target_ukey
            ]
            if not group_keys:
                continue
            representative = next(
                (self._items[key] for key in group_keys
                 if self._items[key].axis is not None),
                self._items[group_keys[0]],
            )
            axis = representative.axis
            if axis is None:
                continue
            if representative.view_box is None:
                # Keep the main left-axis layout slot; hide only its content.
                if visible:
                    axis.setLabel(
                        self._axis_group_label(group_keys),
                        color=representative.color,
                    )
                    axis.setTextPen(pg.mkPen(representative.color))
                    axis.setStyle(showValues=True)
                else:
                    axis.setLabel('')
                    axis.setTextPen(pg.mkPen(None))
                    axis.setStyle(showValues=False)
            else:
                axis.setVisible(visible)

        if self._multi_axis and self._extra_axes:
            n_vis = sum(1 for axis, _ in self._extra_axes if axis.isVisible())
            new_w = self._compute_main_axis_width(n_vis)
            main_axis = self.plot.getAxis('left')
            main_axis.setWidth(new_w)
            if isinstance(main_axis, _LeftAxis):
                main_axis._title_x = new_w - self._MAIN_AXIS_W - 5
                QTimer.singleShot(0, main_axis._apply_title_pos)
            QTimer.singleShot(15, self._update_multi_axis_views)

        self._refresh_table_and_cursors()
        self._restore_selection(keys)

    def _set_own_axis(self, keys: list[str], enabled: bool) -> None:
        """Detach or rejoin signals onto their own individual Y axis in multi-axis mode."""
        self._push_undo()
        for key in keys:
            if key in self._items:
                self._items[key].own_axis = enabled
        self._rebuild_curves(preserve_selection=True)

    def _on_table_item_double_clicked(self, item: QTableWidgetItem) -> None:
        """Double-click on a group's name → rename the group.

        A double-click on its arrow or box is two clicks; see
        _ReorderTable.mouseDoubleClickEvent.
        """
        key = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not isinstance(key, str) or not key.startswith('__group__'):
            return
        self._rename_group_dialog(key[len('__group__'):])

    def _on_table_cell_clicked(self, row: int, col: int) -> None:
        """Click on a group header → close or open the group.

        Except on the box in its first cell, which the delegate has already
        toggled: that shows or hides the group's signals.
        """
        item0 = self.table.item(row, 0)
        if not item0:
            return
        key = item0.data(Qt.ItemDataRole.UserRole)
        if isinstance(key, str) and key.startswith('__group__'):
            if col == 0 and self.table.released_on_box:
                return
            group_name = key[len('__group__'):]
            self._collapsed_groups[group_name] = not self._collapsed_groups.get(group_name, False)
            self._apply_collapse_state()

    # ── Group operations (called from context menu) ───────────────────────

    def group_selected(self) -> None:
        """Group currently selected signals under a user-supplied name."""
        keys = [k for k in self.selected_keys() if k in self._items]
        if not keys:
            return
        name, ok = QInputDialog.getText(
            self.parent(), 'New Group', 'Group name:'
        )
        if not ok or not name.strip():
            return
        self._push_undo()
        for k in keys:
            self._items[k].group = name.strip()
        self._rebuild_curves(preserve_selection=True)

    def ungroup_selected(self, group_name: str) -> None:
        """Remove all signals from a group (they go back to ungrouped)."""
        self._push_undo()
        for p in self._items.values():
            if p.group == group_name:
                p.group = ''
        self._collapsed_groups.pop(group_name, None)
        self._group_colors.pop(group_name, None)
        self._rebuild_curves(preserve_selection=True)

    def _show_table_menu(self, position) -> None:
        selected_keys = self.selected_keys()
        row  = self.table.currentRow()
        item1 = self.table.item(row, 1) if row >= 0 else None
        item0 = self.table.item(row, 0) if row >= 0 else None
        item  = item1 or item0
        key   = item.data(Qt.ItemDataRole.UserRole) if item else None
        # Check if right-click is on a group header row
        if isinstance(key, str) and key.startswith('__group__'):
            group_name = key[len('__group__'):]
            self._show_group_header_menu(group_name, self.table.viewport().mapToGlobal(position))
            return
        if key and str(key) not in selected_keys and not str(key).startswith('__'):
            selected_keys = [str(key)]
        self._show_signal_menu(selected_keys, self.table.viewport().mapToGlobal(position))

    def _show_group_header_menu(self, group_name: str, global_pos) -> None:
        """Context menu shown when right-clicking a group header row."""
        self._group_header_menu(group_name).exec(global_pos)

    def _group_header_menu(self, group_name: str) -> QMenu:
        menu = self._make_menu()
        rename_act = QAction(f'Rename "{group_name}"…', menu)
        rename_act.triggered.connect(lambda: self._rename_group_dialog(group_name))
        menu.addAction(rename_act)
        ungroup_act = QAction('Ungroup', menu)
        ungroup_act.triggered.connect(lambda: self.ungroup_selected(group_name))
        menu.addAction(ungroup_act)
        menu.addSeparator()
        color_act = QAction('Change group color...', menu)
        color_act.triggered.connect(lambda: self._choose_group_color(group_name))
        menu.addAction(color_act)
        default_act = QAction('Default group color', menu)
        default_act.setEnabled(group_name in self._group_colors)
        default_act.triggered.connect(lambda: self.set_group_color(group_name, None))
        menu.addAction(default_act)
        return menu

    def _rename_group_dialog(self, old_name: str) -> None:
        new_name, ok = QInputDialog.getText(
            self.parent(), 'Rename Group', 'Group name:', text=old_name
        )
        if not ok or not new_name.strip() or new_name.strip() == old_name:
            return
        new_name = new_name.strip()
        for p in self._items.values():
            if p.group == old_name:
                p.group = new_name
        if old_name in self._collapsed_groups:
            self._collapsed_groups[new_name] = self._collapsed_groups.pop(old_name)
        if old_name in self._group_colors:
            self._group_colors[new_name] = self._group_colors.pop(old_name)
        self._rebuild_curves(preserve_selection=True)

    def _show_signal_menu(self, selected_keys: list, global_pos,
                          time_s: float | None = None) -> None:
        """Shared signal context menu used by table and stacked plot right-click;
        *time_s*, the time under a right-click on a plot, offers a marker there."""
        menu = self._make_menu()
        has_sel   = bool(selected_keys)
        has_one   = len(selected_keys) == 1
        has_items = bool(self._items)   # any signal plotted at all

        # Change color — only when exactly one signal selected
        act_color = QAction('Change signal color...', menu)
        if has_one:
            act_color.triggered.connect(lambda: self._choose_color_for_key(str(selected_keys[0])))
        act_color.setEnabled(has_one)
        menu.addAction(act_color)

        # Line style — same single-selection rule as colour
        key_one = str(selected_keys[0]) if has_one else ''
        current_style = (
            self._items[key_one].line_style if key_one in self._items else None
        )
        style_menu = self._make_menu(menu)
        style_menu.setTitle('Line style')
        for name, (label, _qt_style) in LINE_STYLES.items():
            style_act = QAction(label, style_menu, checkable=True)
            style_act.setChecked(name == current_style)
            if has_one:
                style_act.triggered.connect(
                    lambda _checked=False, k=key_one, n=name:
                    self.set_series_line_style(k, n)
                )
            style_menu.addAction(style_act)
        style_menu.setEnabled(has_one)
        menu.addMenu(style_menu)
        self._add_show_as_menu(menu, selected_keys)
        menu.addSeparator()

        rm_label = ('Remove selected signals' if len(selected_keys) > 1
                    else 'Remove selected signal')
        rm = QAction(rm_label, menu)
        rm.triggered.connect(self.remove_selected_series)
        rm.setEnabled(has_sel)
        menu.addAction(rm)
        self._add_remove_all_action(menu)
        if self.move_targets is not None:
            self._add_move_to_tab_menu(menu, selected_keys)
        menu.addSeparator()
        grp_act = QAction('Group selected…', menu)
        grp_act.triggered.connect(self.group_selected)
        grp_act.setEnabled(has_sel)
        menu.addAction(grp_act)
        if self._multistack_mode:
            menu.addSeparator()
            self._add_move_to_new_stack_action(menu, selected_keys)
        # Multi-axis: individual axis option
        if self._multi_axis:
            menu.addSeparator()
            sel_signals = [k for k in selected_keys if k in self._items]
            all_own = bool(sel_signals) and all(self._items[k].own_axis for k in sel_signals)
            own_act = QAction('Individual axis', menu)
            own_act.setCheckable(True)
            own_act.setChecked(all_own)
            own_act.setEnabled(has_sel)
            _keys_snap = list(selected_keys)
            own_act.triggered.connect(
                lambda checked, ks=_keys_snap: self._set_own_axis(ks, checked)
            )
            menu.addAction(own_act)
        # Signal display sub-menu
        menu.addSeparator()
        disp_menu = self._make_menu(menu)
        disp_menu.setTitle('Signal name display')
        ch_act = QAction('Show channel', disp_menu, checkable=True)
        ch_act.setChecked(self._name_show_channel)
        ch_act.triggered.connect(self._toggle_name_channel)
        disp_menu.addAction(ch_act)
        msg_act = QAction('Show message', disp_menu, checkable=True)
        msg_act.setChecked(self._name_show_message)
        msg_act.triggered.connect(self._toggle_name_message)
        disp_menu.addAction(msg_act)
        menu.addMenu(disp_menu)
        # Set plot background accessible from table right-click
        menu.addSeparator()
        bg_act = QAction('Set plot background color...', menu)
        bg_act.triggered.connect(self._choose_plot_background_color)
        menu.addAction(bg_act)
        menu.addSeparator()
        self._add_marker_actions(menu, time_s)
        menu.addSeparator()
        properties = QAction('Properties…', menu)
        if has_one:
            properties.triggered.connect(
                lambda _checked=False, k=key_one: self.propertiesRequested.emit(k)
            )
        properties.setEnabled(has_one)
        menu.addAction(properties)
        menu.exec(global_pos)

    def _add_show_as_menu(self, menu: QMenu, selected_keys: list) -> QMenu:
        """Show as ▸ Automatic / Lane / Line for the selected signals; ticked
        when they all share the choice. Returned for UI tests."""
        keys = [str(key) for key in selected_keys if str(key) in self._items]
        choices = {self._items[key].show_as for key in keys}
        show_menu = self._make_menu(menu)
        show_menu.setTitle('Show as')
        for value, label in ((AUTO, 'Automatic'), (LANE, 'State lane'), (LINE, 'Line')):
            action = QAction(label, show_menu, checkable=True)
            action.setChecked(choices == {value})
            action.triggered.connect(
                lambda _checked=False, ks=list(keys), v=value: self.set_series_show_as(ks, v))
            show_menu.addAction(action)
        show_menu.setEnabled(bool(keys))
        menu.addMenu(show_menu)
        if self._time_spans:
            clear = QAction('Clear shaded time', menu)
            clear.triggered.connect(lambda _checked=False: self.clear_time_spans())
            menu.addAction(clear)
        return show_menu

    def _add_remove_all_action(self, menu: QMenu) -> QAction:
        """Add "Remove all signals", as the Clear Plot button, and return it for UI tests."""
        action = QAction('Remove all signals', menu)
        action.setEnabled(bool(self._items))
        action.triggered.connect(self.clearRequested.emit)
        menu.addAction(action)
        return action
    def _add_move_to_tab_menu(self, menu: QMenu, selected_keys: list) -> QMenu:
        """Add "Move to tab", with the other tabs and a new one, and return it
        for UI tests."""
        keys = [str(key) for key in selected_keys if str(key) in self._items]
        tabs = self._make_menu(menu)
        tabs.setTitle('Move to tab')
        for index, name in self.move_targets():
            # A "&" in a tab's name is not a shortcut.
            action = QAction(name.replace('&', '&&'), tabs)
            action.triggered.connect(
                lambda _checked=False, k=list(keys), i=index:
                self.moveToTabRequested.emit(k, i)
            )
            tabs.addAction(action)
        if tabs.actions():
            tabs.addSeparator()
        new_tab = QAction('New tab', tabs)
        new_tab.triggered.connect(
            lambda _checked=False, k=list(keys): self.moveToTabRequested.emit(k, -1)
        )
        tabs.addAction(new_tab)
        tabs.setEnabled(bool(keys))
        menu.addMenu(tabs)
        return tabs

    def _add_move_to_new_stack_action(
        self, menu: QMenu, selected_keys: list
    ) -> QAction:
        """Add the MultiStack detach command and return it for UI tests."""
        action = QAction('Move to new stack', menu)
        keys = [str(key) for key in selected_keys if str(key) in self._items]
        action.setEnabled(self.can_move_signals_to_new_stack(keys))
        action.triggered.connect(
            lambda _checked=False, selected=list(keys):
            self.move_signals_to_new_stack(selected)
        )
        menu.addAction(action)
        return action

    def _toggle_name_channel(self, checked: bool) -> None:
        self._name_show_channel = bool(checked)
        self._refresh_table_and_cursors()

    def _toggle_name_message(self, checked: bool) -> None:
        self._name_show_message = bool(checked)
        self._refresh_table_and_cursors()

    def _on_stacked_scene_click(self, event) -> None:
        """Left-click → clear selection. Right-click → signal context menu."""
        try:
            btn = event.button()
        except Exception:
            return
        if btn == Qt.MouseButton.LeftButton:
            self.table.blockSignals(True)
            self.table.clearSelection()
            self.table.setCurrentCell(-1, -1)
            self.table.blockSignals(False)
            self._refresh_highlight()
            self._emit_plot_area_click(event, [p.vb for p in self._stacked_plots])
            return
        if btn != Qt.MouseButton.RightButton:
            return
        pos = event.scenePos()
        for i, p in enumerate(self._stacked_plots):
            if p.sceneBoundingRect().contains(pos):
                if i < len(self._stacked_row_keys):
                    keys = self._stacked_row_keys[i]
                    self._restore_selection(keys)
                    # QCursor.pos() is always reliable for screen coordinates
                    self._show_signal_menu(keys, QCursor.pos(),
                                           time_s=p.vb.mapSceneToView(pos).x())
                    try:
                        event.accept()
                    except Exception:
                        pass
                return

    def _install_plot_click_deselect(self) -> None:
        """Left-click anywhere in the plot area clears selection and resets highlight."""
        try:
            vb = self.plot.plotItem.vb
            vb.scene().sigMouseClicked.connect(self._on_plot_area_click)
        except Exception:
            pass

    def _on_plot_area_click(self, event) -> None:
        """Left-click in any non-stacked plot area → clear selection and reset thickness."""
        try:
            if event.button() != Qt.MouseButton.LeftButton:
                return
        except Exception:
            return
        try:
            vb = self.plot.plotItem.vb
            if not vb.sceneBoundingRect().contains(event.scenePos()):
                return
        except Exception:
            pass
        # Block itemSelectionChanged so _emit_selection can't re-highlight
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setCurrentCell(-1, -1)
        self.table.blockSignals(False)
        self._refresh_highlight()
        self._emit_plot_area_click(event, [self.plot.plotItem.vb])

    def _emit_plot_area_click(self, event, view_boxes) -> None:
        """Emit plotAreaClicked, or plotAreaShiftClicked with Shift held, with
        the time under a left click in one of view_boxes. A click on a cursor
        line is left alone, since it is the start of a drag that never moved;
        one cursor would otherwise jump onto the other.

        In Rectangle Zoom a double-click fits the whole recording, and a click
        is emitted once it is clear that it was not the first half of one."""
        if not self._items:
            return
        if self._lane_click_claimed:
            self._lane_click_claimed = False
            return
        pos = event.scenePos()
        for vb in view_boxes:
            if not vb.sceneBoundingRect().contains(pos):
                continue
            if self._rect_zoom and event.double():
                self._pending_click = None
                self._pending_click_timer.stop()
                self.fit_to_window()
                return
            for item in vb.scene().items(pos):
                while item is not None:   # a line's label is its child
                    if isinstance(item, pg.InfiniteLine) and item.movable:
                        return
                    item = item.parentItem()
            if self._time_spans:
                self.clear_time_spans()   # a click on the plot lets go of the shaded time
            x = vb.mapSceneToView(pos).x()
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if self._rect_zoom:
                self._flush_pending_click()   # one too long ago to pair with this
                self._pending_click = (shift, x)
                self._pending_click_timer.start(QApplication.doubleClickInterval())
            elif shift:
                self.plotAreaShiftClicked.emit(x)
            else:
                self.plotAreaClicked.emit(x)
            return

    def _on_pending_click_timeout(self) -> None:
        # The wait starts when the first click is let go, but a double-click
        # is timed from its press, so a second press can still be down now.
        # Its release decides: a double-click takes the waiting click away.
        if QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            self._pending_click_timer.start(50)
            return
        self._flush_pending_click()

    def _flush_pending_click(self) -> None:
        """Emit the click waiting in Rectangle Zoom, if there is one."""
        self._pending_click_timer.stop()
        pending, self._pending_click = self._pending_click, None
        if pending is None:
            return
        shift, x = pending
        if shift:
            self.plotAreaShiftClicked.emit(x)
        else:
            self.plotAreaClicked.emit(x)

    def _install_plot_background_menu(self) -> None:
        pi   = getattr(self.plot, 'plotItem', None)
        menu = getattr(pi, 'ctrlMenu', None)
        if menu is not None:
            menu.addSeparator()
            act = QAction('Set Plot Background Color...', menu)
            act.triggered.connect(self._choose_plot_background_color)
            menu.addAction(act)
            menu.addAction(self.events_action)
        else:
            self.plot.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            self.plot.customContextMenuRequested.connect(self._show_plot_menu)

    def _choose_color_for_key(self, key: str) -> None:
        if key not in self._items:
            return
        chosen = QColorDialog.getColor(QColor(self._items[key].color), self, 'Choose signal color')
        if chosen.isValid():
            self.set_series_color(key, chosen.name())

    def _choose_plot_background_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._background_color), self, 'Choose plot background color')
        if chosen.isValid():
            self.set_background_color(chosen.name())

    def _choose_group_color(self, group_name: str) -> None:
        chosen = QColorDialog.getColor(
            QColor(self._group_colors_of(group_name)[0]), self, 'Choose group color')
        if chosen.isValid():
            self.set_group_color(group_name, chosen.name())

    def group_colors(self) -> dict[str, str]:
        """The colours chosen for groups, by name; the rest follow the theme."""
        return dict(self._group_colors)

    def set_group_color(self, group_name: str, color: str | None) -> None:
        """Give a group's row *color*, or with None the theme's colour again."""
        if color:
            self._group_colors[group_name] = QColor(color).name()
        else:
            self._group_colors.pop(group_name, None)
        self._recolor_group_rows()

    def set_group_colors(self, colors: dict[str, str]) -> None:
        """Replace every chosen group colour, as a configuration loads."""
        self._group_colors = {
            str(name): QColor(color).name() for name, color in colors.items()
            if QColor(color).isValid()
        }
        self._recolor_group_rows()

    def _show_plot_menu(self, position) -> None:
        menu = self._make_menu()
        act  = QAction('Set Plot Background Color...', menu)
        act.triggered.connect(self._choose_plot_background_color)
        menu.addAction(act)
        menu.exec(self.plot.mapToGlobal(position))

    def _theme_colors(self, background: str | None = None) -> dict:
        """Return palette dict used by _CheckDelegate for theme-aware checkbox
        colours, on *background* or else on the plot background."""
        if _is_dark(background or self._background_color):
            return {'check_border': '#808080', 'check_bg': '#2a2a2a', 'check_mark': '#ffffff'}
        return {'check_border': '#606060', 'check_bg': '#ffffff', 'check_mark': '#101010'}

    @staticmethod
    def _header_colors() -> tuple[str, str, str]:
        """Background, text and border of the signal table's header.

        The header follows the application's light or dark theme, not the
        plot background: the window colour, like the plot buttons level with
        it, and the window's text colour, so black in light mode and white in
        dark mode.
        """
        palette = QApplication.palette()
        window = palette.color(QPalette.ColorRole.Window)
        text = palette.color(QPalette.ColorRole.WindowText)
        # A fifth of the way from the window colour to the text colour.
        border = QColor(*(round(w + (t - w) * 0.2) for w, t in (
            (window.red(), text.red()), (window.green(), text.green()),
            (window.blue(), text.blue()))))
        return window.name(), text.name(), border.name()

    @classmethod
    def _group_row_colors(cls) -> tuple[str, str]:
        """Background and text of a group's row in the signal table.

        Like the header, the row follows the application's light or dark
        theme, not the plot background; a shade apart from the header, so it
        is not taken for it.
        """
        window, text, _border = cls._header_colors()
        return _mix(QColor(window), QColor(text), _GROUP_ROW_SHADE).name(), text

    def _group_colors_of(self, group_name: str) -> tuple[str, str]:
        """Background and text of *group_name*'s row: its chosen colour, with
        black or white text, whichever reads on it; else the theme's."""
        chosen = self._group_colors.get(group_name)
        if chosen is None:
            return self._group_row_colors()
        return chosen, '#ffffff' if _is_dark(chosen) else '#000000'

    def _recolor_group_rows(self) -> None:
        """Give every group's row its colours, after a switch between light
        and dark mode or a colour chosen for the group."""
        was_blocked = self.table.blockSignals(True)
        try:
            for row in range(self.table.rowCount()):
                first = self.table.item(row, 0)
                key = first.data(Qt.ItemDataRole.UserRole) if first else None
                if not (isinstance(key, str) and key.startswith('__group__')):
                    continue
                bg, fg = (QBrush(QColor(color))
                          for color in self._group_colors_of(key[len('__group__'):]))
                for col in range(self.table.columnCount()):
                    item = self.table.item(row, col)
                    if item is not None:
                        item.setBackground(bg)
                        if col in (0, 1):  # the arrow and the name
                            item.setForeground(fg)
        finally:
            self.table.blockSignals(was_blocked)

    def eventFilter(self, watched, event) -> bool:
        # The garbage collector empties a panel caught in a reference cycle
        # before Qt deletes it, and the children it watches still send their
        # last events here while Qt does.
        if not self.__dict__:
            return False
        if watched is self.view_stack and event.type() in (QEvent.Type.Resize,
                                                           QEvent.Type.Move):
            self._match_table_to_plot()
            self._schedule_stack_sections()
        elif watched is self.table_panel and event.type() in (QEvent.Type.Resize,
                                                              QEvent.Type.Show):
            self._schedule_stack_sections()
        elif watched is self._table_bottom_gap:
            if (event.type() == QEvent.Type.MouseButtonDblClick
                    and event.button() == Qt.MouseButton.LeftButton):
                self.edit_tag()
                return True
            if event.type() == QEvent.Type.ContextMenu:
                self._show_tag_menu(event.globalPos())
                return True
        return super().eventFilter(watched, event)

    def _match_table_to_plot(self) -> None:
        # The table and this panel both reach the bottom of the main
        # window's splitter, so the space under the plots here is the space
        # to leave under the table.
        plot = self.panels.geometry()   # the plots, and the panels beside them
        self._table_bottom_gap.setFixedHeight(max(0, self.height() - plot.y() - plot.height()))
        # The tag lies as far under the table as the file name's line under
        # the plots, and as tall, so the two read as one line.
        root = self.layout()
        margins = root.contentsMargins()
        self._tag_layout.setContentsMargins(
            margins.left(), root.spacing(), margins.right(), margins.bottom())
        # The table's card starts level with the time plot's card, and its
        # header is as tall as the plot's band (and its title, while titles
        # are shown), so the first row starts level with the plot. Only
        # while both are on screen in one window: the plot hides while
        # another panel fills the tab.
        card = self.panels.card_of('plot')
        if (card is None or not card.isVisible() or not self.table_panel.isVisible()
                or self.table_panel.window() is not card.window()):
            return
        top = self.table_panel.mapFromGlobal(card.mapToGlobal(QPoint(0, 0))).y()
        self._table_top_gap.setFixedHeight(max(0, top))
        heading = self.view_stack.mapTo(card, QPoint(0, 0)).y() - CARD_INSET
        header = self.table.horizontalHeader()
        if heading > 0 and (header.minimumHeight(), header.maximumHeight()) != (heading, heading):
            header.setFixedHeight(heading)
            # The rows move down under it now, not on the next pass.
            self.table.updateGeometries()
            self._schedule_stack_sections()

    # ── Tag ───────────────────────────────────────────────────────────────

    def tag(self) -> PlotTag:
        return self._tag

    def set_tag(self, tag: PlotTag) -> None:
        self._tag = tag
        self._show_tag()

    def edit_tag(self) -> None:
        dialog = PlotTagDialog(self._tag, self)
        if dialog.exec() and dialog.tag() != self._tag:
            self.set_tag(dialog.tag())
            self.tagChanged.emit(self._tag)

    def _remove_tag(self) -> None:
        self.set_tag(PlotTag())
        self.tagChanged.emit(self._tag)

    def _tag_menu(self) -> QMenu:
        has_tag = self._tag != PlotTag()
        menu = QMenu(self)
        menu.addAction('Edit Tag…' if has_tag else 'Add Tag…', self.edit_tag)
        if has_tag:
            menu.addAction('Remove Tag', self._remove_tag)
        return menu

    def _show_tag_menu(self, global_pos) -> None:
        self._tag_menu().exec(global_pos)

    def _show_tag(self) -> None:
        text = self._tag.compose(current_user_name(), datetime.date.today())
        self.tag_label.set_full_text(text)
        self.tag_label.setVisible(bool(self._items) and bool(text))
        self.tag_hint.setVisible(bool(self._items) and not text)
        self._table_bottom_gap.setToolTip(
            'Double-click to edit the tag' if text
            else 'Double-click to add a tag: your text, user name or the date')
        self._tag_date_timer.stop()
        if self._tag.date:
            now = datetime.datetime.now()
            midnight = datetime.datetime.combine(
                now.date() + datetime.timedelta(days=1), datetime.time())
            # A second past midnight, so the new day has begun.
            self._tag_date_timer.start(int((midnight - now).total_seconds() * 1000) + 1000)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        # A switch between light and dark mode while the application runs.
        # None until the panel is built and styled for the first time.
        applied = getattr(self, '_applied_header_colors', None)
        if (event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange)
                and applied is not None and self._header_colors() != applied):
            self._apply_panel_background()
            self._recolor_group_rows()

    def _apply_panel_background(self) -> None:
        bg = self._background_color
        header_bg, header_text, header_border = self._applied_header_colors = self._header_colors()
        tag_hint = _mix(QColor(header_bg), QColor(header_text), _TAG_HINT_SHADE).name()
        # MultiStack: the line across the table where one stack meets the
        # next, and the sections' grid, in the table's grid colour: one line.
        self._stack_sections.set_line_color(QColor(header_border))
        # No frame, and no line above or left of the header: the table sits
        # flush in the panel's top-left corner, and the header row, the window
        # colour across the panel's width, joins the window around it as the
        # plot buttons' row beside it does. A frame would be painted in the
        # plot background, a dark ring around the header on a dark plot.
        self.table_panel.setStyleSheet(f'''
            QWidget {{ background-color: {bg}; }}
            QLabel  {{ background-color: {bg}; color: white; }}
            QTableView {{
                background-color: {bg};
                alternate-background-color: {bg};
                gridline-color: {header_border};
                color: white;
                selection-background-color: #2d4f7c;
                border: none;
            }}
            QHeaderView, QWidget#tableTopGap, QWidget#tableCard, QWidget#tableBottomGap {{
                background-color: {header_bg};
                border: none;
            }}
            QLabel#plotTag {{ background-color: {header_bg}; color: {header_text}; }}
            QLabel#plotTagHint {{ background-color: {header_bg}; color: {tag_hint}; }}
            QHeaderView::section {{
                background-color: {header_bg};
                color: {header_text};
                border: none;
                border-right: 1px solid {header_border};
                border-bottom: 1px solid {header_border};
                font-weight: bold;
                padding: 3px;
            }}
        ''')

    # ── Nearest-sample lookup ─────────────────────────────────────────────

    @staticmethod
    def _nearest_index(values, target: float) -> int | None:
        n = len(values)
        if n == 0:
            return None
        # Zero-copy view; searchsorted runs in C (O(log n), no Python loop).
        arr = np.frombuffer(values, dtype=np.float64)
        idx = int(np.searchsorted(arr, target, side='left'))
        if idx >= n:
            return n - 1
        if idx == 0:
            return 0
        return idx if (arr[idx] - target) <= (target - arr[idx - 1]) else idx - 1
