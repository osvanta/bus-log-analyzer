# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
The CAN Trace's header and status line: the "only the frames the search
finds" button drawn as a funnel, and a Trace that can be made narrow: its
status and cursor texts cut with "…", its header row folding its buttons
under » as room runs out, so a view beside it can be widened.

Requires a Qt platform plugin; skipped (not failed) if none is available.
"""
from __future__ import annotations

from unittest.mock import Mock

import pytest

from tests.test_panel_docking_window import _frames, _series, _settle

_TIMES = [0.0, 1.0, 2.0, 3.0, 4.0]


@pytest.fixture()
def trace(qapp, tmp_path):
    """A Trace of 500 frames, shown as a window of its own."""
    from gui.raw_frame_dialog import RawFrameDialog
    store = _frames(500)
    dialog = RawFrameDialog(store, settings_path=tmp_path / 'settings.json')
    dialog.resize(900, 400)
    dialog.show()
    qapp.processEvents()
    yield dialog
    dialog.close()
    dialog.deleteLater()
    qapp.processEvents()
    store.close()


def _width(dialog, qapp, width: int) -> None:
    dialog.resize(width, dialog.height())
    qapp.processEvents()


# ── The funnel (issue 50) ────────────────────────────────────────────────


def test_the_only_hits_button_is_a_drawn_funnel_not_a_character(trace):
    from gui.trace_header import FunnelButton
    button = trace.only_hits_button
    assert isinstance(button, FunnelButton)
    assert button.text() == '' and button.isCheckable()
    assert button.toolTip() == 'Show only the frames the search finds'


def test_it_is_sized_as_the_buttons_beside_it(trace):
    assert trace.only_hits_button.height() == trace.prev_button.height()
    assert abs(trace.only_hits_button.width() - trace.prev_button.width()) <= 4


def test_the_funnels_outline():
    """A wide rim on top, sides running in to a short narrow spout whose end
    is cut at a slant, as in the owner's sketch."""
    from PySide6.QtCore import QRectF
    from gui.trace_header import FUNNEL_POINTS, funnel_path
    rim_left, rim_right, neck_right, end_right, end_left, neck_left = FUNNEL_POINTS
    assert rim_left[1] == rim_right[1] and rim_right[0] - rim_left[0] >= 0.8
    spout = neck_right[0] - neck_left[0]
    assert spout <= 0.2 and end_right[0] - end_left[0] == pytest.approx(spout)
    assert neck_left[1] == neck_right[1] > rim_left[1]
    assert end_left[1] - end_right[1] >= 0.1                         # cut at a slant
    assert min(end_left[1], end_right[1]) - neck_right[1] >= 0.2     # a spout, short
    path = funnel_path(QRectF(10, 20, 100, 100))
    box = path.boundingRect()
    assert box.left() == pytest.approx(16) and box.right() == pytest.approx(104)
    assert box.top() == pytest.approx(34) and box.bottom() == pytest.approx(110)
    first, last = path.elementAt(0), path.elementAt(path.elementCount() - 1)
    assert (first.x, first.y) == (last.x, last.y)                    # closed


def _drawn(button, scale: float = 2.25):
    """The button as painted on a screen at *scale*."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage
    image = QImage(round(button.width() * scale), round(button.height() * scale),
                   QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(scale)
    image.fill(Qt.GlobalColor.transparent)
    button.render(image)
    return image


def _pixels_like(image, colour, tolerance: int = 40) -> list[tuple[int, int]]:
    hits = []
    for y in range(image.height()):
        for x in range(image.width()):
            c = image.pixelColor(x, y)
            if (abs(c.red() - colour.red()) + abs(c.green() - colour.green())
                    + abs(c.blue() - colour.blue())) <= tolerance:
                hits.append((x, y))
    return hits


@pytest.fixture()
def funnel(qapp):
    from PySide6.QtGui import QColor, QPalette
    from gui.trace_header import FunnelButton
    button = FunnelButton()
    button.setCheckable(True)
    palette = button.palette()
    palette.setColor(QPalette.ColorRole.Button, QColor(60, 60, 60))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(255, 0, 0))
    button.setPalette(palette)
    button.resize(26, 24)
    yield button
    button.deleteLater()


def test_the_funnel_is_an_outline_in_the_text_colour_sharp_when_scaled(funnel):
    from PySide6.QtGui import QColor
    red = QColor(255, 0, 0)
    image = _drawn(funnel)
    lines = _pixels_like(image, red)
    assert len(lines) > 40
    assert len(_pixels_like(image, red, tolerance=6)) > 10    # whole pixels: sharp
    # Outline only: the middle of the rim's triangle is not painted.
    rect = funnel.funnel_rect()
    inside = image.pixelColor(round((rect.left() + 0.5 * rect.width()) * 2.25),
                              round((rect.top() + 0.3 * rect.height()) * 2.25))
    assert inside.red() < 200
    # Wide on top, narrow at the foot.
    ys = [y for _x, y in lines]
    top = [x for x, y in lines if y <= min(ys) + 2]
    foot = [x for x, y in lines if y >= max(ys) - 2]
    assert max(top) - min(top) > 3 * (max(foot) - min(foot))


def test_the_funnel_follows_the_palette_and_is_dimmed_when_disabled(funnel):
    from PySide6.QtGui import QColor, QPalette
    palette = funnel.palette()
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(0, 0, 255))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText,
                     QColor(0, 255, 0))
    funnel.setPalette(palette)
    image = _drawn(funnel)
    assert _pixels_like(image, QColor(0, 0, 255)) and not _pixels_like(image, QColor(255, 0, 0))
    funnel.setEnabled(False)
    image = _drawn(funnel)
    assert _pixels_like(image, QColor(0, 255, 0)) and not _pixels_like(image, QColor(0, 0, 255))


def _style_writing_on(colour):
    """A style that writes a switched-on tool button's text in *colour*, not
    in a colour of the palette, as the Windows 11 style does on its accent."""
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QProxyStyle, QStyle

    class Style(QProxyStyle):
        def drawComplexControl(self, control, option, painter, widget=None):
            if control != QStyle.ComplexControl.CC_ToolButton:
                return super().drawComplexControl(control, option, painter, widget)
            painter.fillRect(option.rect, QColor(60, 60, 60))
            if option.text:
                on = bool(option.state & QStyle.StateFlag.State_On)
                middle = QRect(0, 0, 6, 6)
                middle.moveCenter(option.rect.center())
                painter.fillRect(middle, colour if on else option.palette.buttonText().color())

    return Style('fusion')


def test_switched_on_it_takes_the_colour_the_style_writes_in(funnel):
    from PySide6.QtGui import QColor
    style = _style_writing_on(QColor(255, 255, 0))
    funnel.setStyle(style)
    assert _pixels_like(_drawn(funnel), QColor(255, 0, 0))           # off: the text colour
    funnel.setChecked(True)
    image = _drawn(funnel)
    assert _pixels_like(image, QColor(255, 255, 0)) and not _pixels_like(image, QColor(255, 0, 0))
    funnel.setChecked(False)
    assert _pixels_like(_drawn(funnel), QColor(255, 0, 0))
    funnel.setStyle(None)


def test_a_style_that_draws_no_text_leaves_the_palettes_colour(funnel):
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QProxyStyle, QStyle

    class Blank(QProxyStyle):
        def drawComplexControl(self, control, option, painter, widget=None):
            if control == QStyle.ComplexControl.CC_ToolButton:
                painter.fillRect(option.rect, QColor(60, 60, 60))
            else:
                super().drawComplexControl(control, option, painter, widget)

    style = Blank('fusion')
    funnel.setStyle(style)
    funnel.setChecked(True)
    assert _pixels_like(_drawn(funnel), QColor(255, 0, 0))
    funnel.setStyle(None)


# ── A Trace that can be made narrow (issue 51) ───────────────────────────


def test_the_status_and_cursor_lines_may_be_narrower_than_their_text(trace, qapp):
    trace.follow_time(1.234567)
    _width(trace, qapp, 900)
    status, cursor = trace.status_label, trace.cursor_label
    whole = status.text()
    assert status.minimumSizeHint().width() * 4 < status.fontMetrics().horizontalAdvance(whole)
    assert cursor.minimumSizeHint().width() * 2 < cursor.fontMetrics().horizontalAdvance(
        cursor.text())
    _width(trace, qapp, trace.minimumSizeHint().width())
    assert status.is_elided() and status.shown_text().endswith('…')
    assert status.text() == whole                                  # the text itself stays
    assert status.width() < status.fontMetrics().horizontalAdvance(whole)
    assert cursor.is_elided() and cursor.text() == 'Cursor 1: 1.234567 s'
    assert cursor.width() < cursor.fontMetrics().horizontalAdvance(cursor.text())


def test_a_cut_line_shows_its_whole_text_as_a_tooltip(qapp, monkeypatch):
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QToolTip
    from gui.trace_header import ElidedLabel
    shown = Mock()
    monkeypatch.setattr(QToolTip, 'showText', shown)
    label = ElidedLabel('Showing frames 1–5,000 of 123,456 shown | Total in file: 123,456')
    label.resize(60, 20)
    tip = QHelpEvent(QEvent.Type.ToolTip, QPoint(5, 5), QPoint(5, 5))
    label.event(tip)
    assert shown.call_args.args[1] == label.text()
    shown.reset_mock()
    label.resize(label.fontMetrics().horizontalAdvance(label.text()) + 20, 20)
    label.event(tip)
    assert not shown.called and not label.is_elided()
    label.deleteLater()


def test_the_room_a_line_asks_for_does_not_follow_its_text(qapp):
    from gui.trace_header import ElidedLabel
    label = ElidedLabel('short')
    label.set_room(300)
    assert label.sizeHint().width() == 300
    label.setText('a little longer')
    assert label.sizeHint().width() == 300
    label.deleteLater()


def test_the_trace_needs_less_room_than_its_widest_row(trace):
    """It held 589 px beside a view on a 2.25x screen: as wide as its status
    text, cursor time and full row of buttons, whatever room the plot left."""
    narrowest = trace.minimumSizeHint().width()
    status = trace.status_label
    least, useful = trace.search_room()
    assert useful == max(least, trace.search_edit.fontMetrics().horizontalAdvance('x') * 14)
    assert narrowest < status.fontMetrics().horizontalAdvance(status.text()) / 2
    assert narrowest < trace._row_needs(0, useful) / 2
    assert trace.header.minimumWidth() == trace._row_needs(4, least)


def _shown(dialog):
    widgets = ('hit_label', 'prev_button', 'next_button', 'filter_button', 'follow_button',
               'follow_short_button', 'more_button')
    return {name for name in widgets if not getattr(dialog, name).isHidden()}


def _laid_out(dialog) -> bool:
    """The header row's shown widgets, left to right, each at least its
    least width, none over another, the last inside the header: as laid out,
    not only as the layout's sums say."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget
    from gui.raw_frame_dialog import _least_width
    row = dialog._header_row
    shown = sorted((w for w in dialog.header.findChildren(
        QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)
        if row.indexOf(w) >= 0), key=row.indexOf)
    right = -1
    for widget in (w for w in shown if not w.isHidden()):
        if widget.x() <= right or widget.width() < _least_width(widget):
            return False
        right = widget.geometry().right()
    return right < dialog.header.width()


@pytest.mark.parametrize('filtered', [False, True])
def test_the_header_row_folds_as_room_runs_out_and_never_clips(trace, qapp, filtered):
    if filtered:                                    # "Filter (1) ▾", in bold: wider
        trace.set_filter(tx=False)
        assert trace.filter_button.text().startswith('Filter (1)')
    trace.search_edit.setText('123')
    trace._on_filter_changed()
    qapp.processEvents()
    everything = {'hit_label', 'prev_button', 'next_button', 'filter_button', 'follow_button'}
    expected = {
        0: everything,
        1: everything - {'follow_button'} | {'follow_short_button'},
        2: {'hit_label', 'prev_button', 'next_button', 'more_button'},
        3: {'prev_button', 'next_button', 'more_button'},
        4: {'more_button'},
    }
    search = trace.search_edit
    _least, useful = trace.search_room()
    seen = []
    row = trace._header_row
    for width in range(trace.minimumSizeHint().width(), 1000, 9):
        _width(trace, qapp, width)
        fold = trace.header_fold()
        seen.append(fold)
        assert _shown(trace) == expected[fold], (width, fold)
        # What is shown fits: the layout's least width is the header's.
        assert row.minimumSize().width() <= trace.header.width(), (width, fold)
        assert _laid_out(trace), (width, fold)
        # And nothing is folded that the room would hold, with a search box
        # of a useful width.
        if fold:
            assert trace._row_needs(fold - 1, useful) > trace.header.width(), (width, fold)
        # Until the last fold, the search box keeps that useful width.
        if fold < 4:
            assert trace._row_needs(fold, useful) <= trace.header.width(), (width, fold)
            assert search.width() >= useful, (width, fold)
    assert seen == sorted(seen, reverse=True)       # wider, never more folded
    assert set(seen) == {0, 1, 2, 3, 4}


def test_a_wider_filter_button_folds_the_row_again(trace, qapp):
    """"Filter (1) ▾", in bold, is wider than "Filter ▾": a row that only
    just held every button folds once a filter is set."""
    _least, useful = trace.search_room()
    snug = trace._row_needs(0, useful)
    _width(trace, qapp, trace.width() - trace.header.width() + snug)
    assert trace.header.width() == snug and trace.header_fold() == 0
    trace.set_filter(tx=False)
    qapp.processEvents()
    assert trace.header_fold() == 1
    assert trace._header_row.minimumSize().width() <= trace.header.width()


def test_the_name_in_the_row_counts(trace, qapp):
    _width(trace, qapp, 900)
    least = trace.header.minimumWidth()
    trace.name_label.show()
    qapp.processEvents()
    assert trace.header.minimumWidth() > least


def test_measuring_the_row_leaves_no_layout_item_with_python(trace, qapp):
    """PySide keeps the object of a layout item it was asked for while the
    row lives, and Qt frees the item when its widget leaves the row: the
    next Qt object at that address came back as a QWidgetItem (a new
    table's model, failing a Trace test once in some twenty runs)."""
    import shiboken6
    from PySide6.QtWidgets import QWidget

    extra = QWidget()
    trace._header_row.addWidget(extra)
    qapp.processEvents()
    assert trace.header_extras() == [extra]
    for width in (900, 520, 900):               # every fold measures the row
        _width(trace, qapp, width)
    # What PySide holds for the row: its parent, and no item of it.
    assert 'QWidgetItem' not in shiboken6.dump(trace._header_row)


def test_what_another_puts_in_the_row_counts_and_is_never_folded(trace, qapp):
    """The panel's maximise, undock and close, put at the row's right end
    by the panel area: the row makes room for them at every fold."""
    from PySide6.QtWidgets import QWidget
    from gui.raw_frame_dialog import _HEADER_SPACING
    _width(trace, qapp, 900)
    least = trace.header.minimumWidth()
    extra = QWidget()
    extra.setFixedSize(64, 20)
    trace._header_row.addWidget(extra)
    qapp.processEvents()
    assert trace.header_extras() == [extra]
    assert trace.header.minimumWidth() == least + _HEADER_SPACING + 64
    folds = set()
    for width in range(trace.minimumSizeHint().width(), 1000, 23):
        _width(trace, qapp, width)
        folds.add(trace.header_fold())
        assert not extra.isHidden()
        assert trace._header_row.minimumSize().width() <= trace.header.width(), width
        assert _laid_out(trace), width
    assert folds == {0, 1, 2, 3, 4}
    extra.hide()                                    # its title row has them instead
    qapp.processEvents()
    assert trace.header_extras() == [] and trace.header.minimumWidth() == least


def test_a_widget_in_the_row_that_grows_makes_the_row_refold(trace, qapp):
    """The panel's buttons stay shown while one of them comes or goes:
    docked back from its own window, Maximise comes back."""
    from PySide6.QtWidgets import QHBoxLayout, QWidget
    from gui.raw_frame_dialog import _HEADER_SPACING
    _width(trace, qapp, 900)
    least = trace.header.minimumWidth()
    extra = QWidget()
    row = QHBoxLayout(extra)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(0)
    one, two = QWidget(), QWidget()
    for part in (one, two):
        part.setFixedSize(20, 20)
        row.addWidget(part)
    two.hide()
    trace._header_row.addWidget(extra)
    qapp.processEvents()
    assert trace.header.minimumWidth() == least + _HEADER_SPACING + 20
    two.show()
    qapp.processEvents()
    assert trace.header.minimumWidth() == least + _HEADER_SPACING + 40
    _width(trace, qapp, trace.minimumSizeHint().width())
    assert _laid_out(trace)


def test_a_widget_in_the_row_refolds_it_when_shown_or_hidden_not_resized(trace, qapp,
                                                                         monkeypatch):
    """The row's layout resizes the widgets in it; a fold then, inside that
    pass, came too late for it: on Windows the Trace in its own window was
    left laid out as before the fold, its name under the search box and its
    close cut off."""
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QResizeEvent
    from PySide6.QtWidgets import QApplication, QWidget
    extra = QWidget()
    extra.setFixedSize(40, 20)
    trace._header_row.addWidget(extra)
    qapp.processEvents()
    folds = []
    monkeypatch.setattr(trace, '_fold_header', lambda: folds.append(1))
    for widget in (extra, trace.name_label):
        QApplication.sendEvent(widget, QResizeEvent(QSize(50, 20), QSize(40, 20)))
    assert folds == []
    extra.hide()
    trace.name_label.show()
    assert len(folds) == 2
    QApplication.sendEvent(trace.header, QResizeEvent(QSize(500, 30), QSize(600, 30)))
    assert len(folds) == 3                          # the header's own: yes


def _more(dialog):
    return {a.text(): a for a in dialog.more_menu().actions() if not a.isSeparator()}


def test_more_lists_what_is_folded_and_does_what_it_does(trace, qapp, monkeypatch):
    trace.search_edit.setText('123')
    trace._on_filter_changed()
    trace.find(forward=True)
    qapp.processEvents()
    _width(trace, qapp, trace.minimumSizeHint().width())
    assert trace.header_fold() == 4
    actions = _more(trace)
    assert list(actions) == [trace.hit_label.text(), '▲ Previous hit', '▼ Next hit',
                             'Filter…', '⇄ Follow Cursor 1']
    assert not actions[trace.hit_label.text()].isEnabled()
    steps = []
    monkeypatch.setattr(trace, 'find', lambda forward: steps.append(forward))
    actions['▼ Next hit'].trigger()
    actions['▲ Previous hit'].trigger()
    assert steps == [True, False]
    following = trace.follow_button.isChecked()
    assert actions['⇄ Follow Cursor 1'].isChecked() == following
    actions['⇄ Follow Cursor 1'].trigger()
    assert trace.follow_button.isChecked() is not following
    anchors = _anchors(monkeypatch)
    actions['Filter…'].trigger()
    popup = trace._filter_popup
    assert popup.isVisible() and anchors == [trace.more_button]
    popup.close()


def _anchors(monkeypatch) -> list:
    """The buttons Filter popups are opened under, in order. Where the popup
    then lands (under or above, kept on the screen) is its own affair, tested
    with it in test_trace_window_find."""
    from gui.raw_frame_dialog import FilterPopup
    anchors = []
    real = FilterPopup.open_under

    def open_under(popup, button):
        anchors.append(button)
        real(popup, button)

    monkeypatch.setattr(FilterPopup, 'open_under', open_under)
    return anchors


def test_more_lists_only_what_is_folded(trace, qapp):
    for fold in range(5):
        trace._fold = fold
        listed = set(_more(trace))
        assert ('Filter…' in listed) == (fold >= 2)
        assert ('▼ Next hit' in listed) == (fold >= 4)


def test_follow_and_its_short_form_are_one_choice(trace, qapp):
    trace.follow_short_button.setChecked(False)
    assert not trace.follow_button.isChecked()
    trace.follow_button.setChecked(True)
    assert trace.follow_short_button.isChecked()
    trace.set_option('follow_cursor', False)
    assert not trace.follow_button.isChecked() and not trace.follow_short_button.isChecked()


def test_filter_opens_under_its_button_while_it_is_shown(trace, qapp, monkeypatch):
    _width(trace, qapp, 1000)
    assert not trace.filter_button.isHidden()
    anchors = _anchors(monkeypatch)
    popup = trace.show_filter()
    assert popup.isVisible() and anchors == [trace.filter_button]
    popup.close()


def _unfolded_header(trace) -> int:
    """The width the Trace's header row needs with nothing folded."""
    return trace._row_needs(0, trace.search_room()[1])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QMessageBox
    from gui.main_window import MainWindow

    for name in ('warning', 'critical', 'information'):
        monkeypatch.setattr(QMessageBox, name, Mock(return_value=QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    w = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
    panel = w.plot_panel
    panel.add_series('Speed', _series('Speed', _TIMES, [10, 20, 30, 40, 50]))
    panel.add_series('Torque', _series('Torque', _TIMES, [1, 2, 3, 4, 5]))
    panel._rebuild_curves(preserve_selection=True)
    w.store = SimpleNamespace(raw_frame_store=_frames())
    w._update_action_states()
    w.resize(1262, 760)
    w.show()
    qapp.processEvents()
    yield w
    for each in w.plot_tabs.panels():
        each.panels.dock_all()
    w._close_trace_window()
    w.store = None
    w.close()
    w.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize('kind', ['scatter', 'histogram', 'residency', 'track'])
def test_a_view_beside_the_trace_can_be_widened_over_it(window, qapp, kind):
    """The owner's case: the Trace along the plot's foot, a view on the
    right; the gutter between them would not move left of the Trace's
    least width, 589 px on the owner's screen: what its header needed
    with nothing folded. Measured against that, in the same fonts and
    style, the check holds on Windows and Linux alike."""
    panel = window.plot_panel
    window.show_raw_frames()
    _settle(qapp)
    panel.add_xy_view(kind)
    _settle(qapp)
    trace = window._raw_frame_dialog
    root = panel.panels._root
    total = sum(root.sizes())
    root.setSizes([1, total - 1])
    _settle(qapp)
    left = root.sizes()[0]
    assert trace.header_fold() == 4
    assert left < _unfolded_header(trace) / 2
    assert trace.width() <= left
    assert trace._header_row.minimumSize().width() <= trace.header.width()
    # Its panel's maximise, undock and close stay, whole, at the row's end.
    buttons = panel.panels.panel('trace').buttons
    assert buttons.isVisible() and buttons.parentWidget() is trace.header
    assert buttons.geometry().right() == trace.header.width() - 1
    assert _laid_out(trace)


def test_the_trace_in_its_own_window_can_be_made_as_narrow(window, qapp):
    window.show_raw_frames()
    area = window.plot_panel.panels
    area.float_panel('trace')
    _settle(qapp)
    trace = window._raw_frame_dialog
    own = trace.window()
    own.resize(1, own.height())
    _settle(qapp)
    assert own.width() < _unfolded_header(trace) / 2
    assert trace.header_fold() == 4
    assert trace._header_row.minimumSize().width() <= trace.header.width()
    buttons = area.panel('trace').buttons           # Dock back and close
    assert buttons.isVisible() and buttons.geometry().right() == trace.header.width() - 1
    # Laid out as folded, name and all, not left as before the fold.
    assert trace.name_label.isVisible() and _laid_out(trace)
