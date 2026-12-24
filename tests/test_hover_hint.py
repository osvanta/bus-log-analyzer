# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""Tests for the hint that a button is under the mouse (gui/hover_hint.py),
and for the rows whose buttons have it: the top row and the plot's buttons."""
from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QSize, Qt
from PySide6.QtGui import QColor, QEnterEvent, QImage, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton, QApplication, QPushButton, QToolBar, QWidget

from gui.hover_hint import FILL_ALPHA, LINE_HEIGHT, add_hover_hint, hover_hint

SIZE = QSize(90, 30)


@pytest.fixture()
def button(qapp):
    """A shown button with the hint, in a parent that owns it."""
    parent = QWidget()
    parent.resize(200, 80)
    b = QPushButton('Fit', parent)
    b.setGeometry(20, 20, SIZE.width(), SIZE.height())
    add_hover_hint(b)
    parent.show()
    qapp.processEvents()
    yield b
    parent.deleteLater()
    qapp.processEvents()


def _enter(b: QAbstractButton) -> None:
    centre = QPointF(b.rect().center())
    QApplication.sendEvent(b, QEnterEvent(centre, centre, QPointF(b.mapToGlobal(centre.toPoint()))))
    QApplication.processEvents()


def _leave(b: QAbstractButton) -> None:
    QApplication.sendEvent(b, QEvent(QEvent.Type.Leave))
    QApplication.processEvents()


def _picture(b: QAbstractButton) -> QImage:
    return b.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)


def _line_pixel(b: QAbstractButton) -> QColor:
    """The colour in the middle of the line under the button."""
    image = _picture(b)
    scale = image.devicePixelRatio()
    return image.pixelColor(int(b.width() / 2 * scale),
                            int((b.height() - LINE_HEIGHT / 2) * scale))


def _layer_pixel(b: QAbstractButton) -> QColor:
    """What the hint alone draws on the button's face, left of its middle."""
    image = hover_hint(b).grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
    scale = image.devicePixelRatio()
    return image.pixelColor(QPoint(int(6 * scale), int(b.height() / 2 * scale)))


def _near(a: QColor, b: QColor) -> bool:
    return all(abs(x - y) <= 6 for x, y in zip(a.getRgb()[:3], b.getRgb()[:3]))


def test_a_button_under_the_mouse_gets_a_fill_and_an_accent_line(button):
    plain = _picture(button)

    _enter(button)

    assert hover_hint(button).shown()
    hovered = _picture(button)
    assert hovered != plain
    assert _near(_line_pixel(button), button.palette().color(QPalette.ColorRole.Accent))
    # The fill, away from the line: the hint's own layer, since the style may
    # change the button's face under the mouse as well.
    assert _layer_pixel(button).alpha() == pytest.approx(FILL_ALPHA, abs=3)


def test_the_hint_goes_when_the_mouse_leaves(button):
    plain = _picture(button)
    _enter(button)

    _leave(button)

    assert not hover_hint(button).shown()
    assert _picture(button) == plain


def test_a_greyed_button_shows_no_hint(button):
    button.setEnabled(False)
    QApplication.processEvents()
    plain = _picture(button)

    _enter(button)

    assert not hover_hint(button).shown()
    assert _picture(button) == plain


def test_a_button_greyed_under_the_mouse_loses_its_hint(button):
    _enter(button)
    assert hover_hint(button).shown()

    button.setEnabled(False)
    QApplication.processEvents()
    greyed = _picture(button)
    _leave(button)

    assert _picture(button) == greyed


def test_a_switched_on_button_keeps_its_colour_and_gets_the_line_in_the_text_colour(button):
    button.setCheckable(True)
    button.setChecked(True)
    QApplication.processEvents()

    _enter(button)

    assert _near(_line_pixel(button), button.palette().color(QPalette.ColorRole.ButtonText))
    # No layer over the accent colour: the hint itself leaves the face alone.
    assert _layer_pixel(button).alpha() == 0


def test_the_hint_leaves_the_button_its_size_and_its_clicks(qapp, button):
    twin = QPushButton('Fit', button.parentWidget())
    clicks = []
    button.clicked.connect(lambda: clicks.append(1))

    assert button.sizeHint() == twin.sizeHint()
    assert button.minimumSizeHint() == twin.minimumSizeHint()
    # The mouse is on the button, not on the hint over it.
    assert button.childAt(button.rect().center()) is None
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert clicks == [1]


def test_the_hint_covers_the_button_at_any_size(button):
    button.resize(140, 44)
    QApplication.processEvents()

    assert hover_hint(button).geometry() == button.rect()


def test_a_button_hidden_under_the_mouse_is_shown_again_without_the_hint(button):
    _enter(button)

    button.hide()
    button.show()
    QApplication.processEvents()

    assert not hover_hint(button).shown()


def test_a_button_is_given_one_hint_only(button):
    first = hover_hint(button)

    assert add_hover_hint(button) is first
    assert len(button.findChildren(type(first))) == 1


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    from gui.main_window import MainWindow

    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    w = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
    yield w
    w.deleteLater()
    qapp.processEvents()


def test_every_button_of_the_top_row_has_the_hint(window):
    toolbar = window.title_row.findChild(QToolBar)
    buttons = toolbar.findChildren(QAbstractButton)

    named = {b.text() for b in buttons}
    assert {'File', 'Open Measurement', 'Databases', 'Decode', 'Calculated Signal',
            'Tools', 'Help'} <= named
    assert [b.text() for b in buttons if hover_hint(b) is None] == []


def test_every_button_of_the_plot_row_has_the_hint(window):
    row = window.plot_button_row
    buttons = row.findChildren(QAbstractButton)

    for expected in (window.btn_layout, window.btn_fit, window.btn_fit_v, window.btn_zoom_rect,
                     window.btn_cursor1, window.btn_cursor2, window.btn_markers,
                     window.btn_display, window.btn_views, window.btn_sync_tabs,
                     window.btn_more, row.more_button):
        assert expected in buttons
    assert [b.text() or b.accessibleName() for b in buttons if hover_hint(b) is None] == []
