# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import json
import os
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QPoint, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QAction, QCursor, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QSizePolicy,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QDockWidget,
    QHeaderView,
    QAbstractItemView,
)

from core.export import ExportService, ExportTimebase
from core.calculated_signals import (
    LARGE_OUTPUT_WARNING_POINTS,
    TIME_SIGNAL_KEY,
    CalculatedSignalDefinition,
    CalculatedSignalError,
    CalculatedSignalManager,
    ImportReport,
    available_memory,
    build_time_signal,
    estimate_peak_bytes,
    formula_references,
    parse_formula,
)
from core.bus_types import (
    BusChannel,
    BusType,
    channel_label,
    decode_key,
    encode_key,
    sort_key,
)
from core.channel_config import ChannelConfig
from gui import (
    app_data, app_log, configuration, measurement_support, session_restore, survey_prompt,
)
from gui.bin_menu import BinMenu
from gui.brand_logo import BrandLogo, leave_logo_unframed
from gui.dbc_manager import DBCManagerDialog
from gui.edge_tab import EdgeTab
from gui.help_menu import HelpMenu
from gui.user_settings import read_setting, write_json, write_setting
from core.signal_store import SignalStore
from gui.hover_hint import add_hover_hint
from gui.overflow_row import OverflowButtonRow
from gui.plot_icons import icon_button, plot_icon
from gui.plot_toolbar import (
    LAYOUT_NAMES, LAYOUTS, MENU_MARK, MenuButton,
)
from gui.plot_tabs import (
    MAX_NAME_LENGTH,
    PLOT_TYPES,
    PlotTabs,
    SavedTabs,
    TimeView,
    describe_tab,
    plot_type,
    signal_entries,
)
from gui.plot_tag import PlotTag, load_plot_tag, save_plot_tag
from gui.panel_area import GUTTER, gutter_splitter, layout_keys
from gui.plot_widget import (
    COLUMN_CHOICES_VERSION, COLUMN_CHOICES_VERSION_KEY, PlotPanel, saved_column_choices,
)
from gui.signal_tree import MARGIN as SIGNAL_PANEL_MARGIN, SignalTreeWidget
from gui.calculated_signal_dialog import CalculatedSignalDialog, CalculationWorker
from gui.raw_frame_dialog import RawFrameDialog
from gui.load_debug_window import LoadDebugWindow, LoadDebugWorker
from gui.top_row import FileMenu, MainStepButton, ToolsMenu
from gui.window_frame import CaptionlessWindow, TitleRow, captionless_frame_supported
from core.debug_inspector import (
    format_runtime_failure,
    inspect_databases,
    inspect_measurement,
)

if TYPE_CHECKING:
    from gui.load_worker import LoadWorker as _LoadWorker


# Open Measurement and Decode need core.readers and gui.load_worker, which
# import cantools, python-can and asammdf: over a second of start-up that the
# window does not need. These stand-ins import them on first use, and keep the
# names here, where the tests patch them. Once the window is up,
# _preload_measurement_support() imports them in the background, so the first
# Open Measurement does not wait either. Each first lets that import finish,
# with the window painting (measurement_support.ready()).
def LoadWorker(*args, **kwargs) -> _LoadWorker:  # noqa: N802 — stands in for the class
    measurement_support.ready()
    from gui.load_worker import LoadWorker
    return LoadWorker(*args, **kwargs)


def dbc_required_for(path: str) -> bool:
    measurement_support.ready()
    from core.readers import dbc_required_for
    return dbc_required_for(path)


def database_mandatory_for(path: str) -> bool:
    measurement_support.ready()
    from core.readers import database_mandatory_for
    return database_mandatory_for(path)


def has_mixed_mdf_content(path: str) -> bool:
    measurement_support.ready()
    from core.readers import has_mixed_mdf_content
    return has_mixed_mdf_content(path)


def prescan_measurement(*args, **kwargs):
    measurement_support.ready()
    from core.readers import prescan_measurement
    return prescan_measurement(*args, **kwargs)


# core.readers.ALL_SUFFIXES, for the Open Measurement dialog. A copy, so the dialog
# opens at once rather than after core.readers has finished loading; a test
# keeps the two equal.
_MEASUREMENT_SUFFIXES = ('.asc', '.blf', '.csv', '.mdf', '.mf4', '.trc')

# The logo's height in the status bar: the smallest at which OSVANTA, under
# the name, can still be read. The bar grows by a few pixels to hold it.
BRAND_LOGO_HEIGHT = 28


def _preload_measurement_support() -> None:
    measurement_support.preload(after=_remove_leftover_trace_files)


def _remove_leftover_trace_files() -> None:
    """Free the Trace files earlier versions left in the temp folder.

    Each of those sessions left the trace of its last bus log behind, up to
    hundreds of MB each; see core.raw_frame_store._create_data_file().
    """
    try:
        from core.raw_frame_store import remove_leftover_files
        removed, freed = remove_leftover_files()
    except Exception:
        return
    if removed:
        app_log.record(
            f'Removed {removed} Trace file(s) left in the temp folder, '
            f'{freed / 1_000_000:,.1f} MB.'
        )
    removed, freed = remove_leftover_recovery_copies()
    if removed:
        app_log.record(
            f'Removed {removed} repaired measurement cop(ies) left in the temp folder, '
            f'{freed / 1_000_000:,.1f} MB.'
        )


# core.readers.mdf_recovery names its copies so; see make_bounded_mdf4_copy().
_RECOVERY_COPY_PATTERN = 'osvanta_recovered_*'

# Lines the Log and Diagnostics panels keep; older ones are dropped.
LOG_PANEL_MAX_LINES = 5000
# Missing signals of one batch named one per line; the rest are counted.
MISSING_SIGNALS_NAMED = 20
# A CSV export of more rows than this asks first; past the most, it is refused.
CSV_ASK_ROWS = 5_000_000
CSV_MOST_ROWS = 100_000_000


def remove_leftover_recovery_copies(directory: str | os.PathLike | None = None) -> tuple[int, int]:
    """Delete repaired MDF copies a crashed or killed session left behind.

    Each is a whole copy of a customer's measurement, and a session removes
    its own only when the file is closed. Another running copy of the
    application is not disturbed: Windows refuses to delete a file it still
    has open. Returns how many files were deleted and the bytes freed.
    """
    import tempfile

    removed = freed = 0
    folder = Path(directory) if directory is not None else Path(tempfile.gettempdir())
    try:
        candidates = list(folder.glob(_RECOVERY_COPY_PATTERN))
    except OSError:
        return 0, 0
    for path in candidates:
        try:
            if not path.is_file():
                continue
            size = path.stat().st_size
            path.unlink()
        except OSError:
            continue
        removed += 1
        freed += size
    return removed, freed


def _let_go(dialog: QWidget | None) -> None:
    """Close and delete a dialog shown before, which a new one replaces: a
    window's child is otherwise kept, hidden, until the window goes, one
    more for every time it was opened."""
    if dialog is None:
        return
    try:
        dialog.close()
        dialog.deleteLater()
    except RuntimeError:
        pass        # Qt deleted it already


def path_answers(path: str, wait_s: float = 3.0) -> bool | None:
    """Whether *path* exists, as Path.exists() says; None when no answer came
    within *wait_s* seconds.

    A network share that does not answer holds Path.exists() 21 to 42 s,
    and on the window's thread that froze the window as long (break test,
    November 2026). The question is asked on a thread of its own, left to
    finish by itself when the answer is late.
    """
    answer: list[bool] = []

    def ask() -> None:
        try:
            answer.append(Path(path).exists())
        except (OSError, ValueError):
            answer.append(False)

    asking = threading.Thread(target=ask, name='path-answers', daemon=True)
    asking.start()
    asking.join(wait_s)
    return answer[0] if answer else None


class MainWindow(QMainWindow):
    # Carries (kind, generation, inspector) to the debug worker. ``object``
    # is what lets PySide6 marshal the callable across the thread boundary.
    debugInspectionRequested = Signal(object)
    # Cursor 1 of the tab on screen moved, to this time: the Trace follows.
    plotCursor1Moved = Signal(float)

    # Set once the toolbar is built; Windows sends no message before then.
    _window_frame: CaptionlessWindow | None = None

    def __init__(self, app_name: str, version: str, parent: QWidget | None = None, splash=None) -> None:
        super().__init__(parent)
        # The status shown, and the one before a wait for the file readers,
        # put back after it (_show_reader_wait).
        self._status_args: tuple[str, str] | None = None
        self._status_before_reader_wait: tuple[str, str] | None = None
        self.app_name = app_name
        self.version = version
        self.setWindowTitle(f'{app_name} {version}')
        room = self.screen().availableGeometry()
        if captionless_frame_supported() and (room.width() < 1700 or room.height() < 950):
            # Less room above the taskbar than 1700 x 950, as on a laptop at
            # 225 %: Qt fits the window with its caption, the top row takes
            # the caption off, and the window overhung the screen, the status
            # bar behind the taskbar. Maximized, it fits; restored, it takes
            # nine tenths of the room.
            self.resize(room.width() * 9 // 10, room.height() * 9 // 10)
            self.setWindowState(Qt.WindowState.WindowMaximized)
        else:
            self.resize(1700, 950)

        self._splash = splash
        self.measurement_path: str | None = None
        # Multi-DBC channel configuration — persists between measurement loads
        self.channel_config: ChannelConfig = ChannelConfig()
        # Legacy single-DBC alias for config backward-compat
        self.dbc_path: str | None = None
        self.blf_path: str | None = None  # deprecated alias
        self.store: SignalStore | None = None
        self.calculated_signals = CalculatedSignalManager()
        self._calc_thread: QThread | None = None
        self._calc_worker: CalculationWorker | None = None
        self._calc_active_request: tuple[CalculatedSignalDefinition, str, bool] | None = None
        # source_series is None for chained entries: a dependency's series does not
        # exist yet at enqueue time, so it is resolved when the entry is dispatched.
        self._calc_queue: list[
            tuple[CalculatedSignalDefinition, str, bool, dict | None]
        ] = []
        self._calc_source_store: SignalStore | None = None
        # Calculated signals that could not be recalculated by themselves (for
        # a tab or a configuration), as (name, reason), told in one message.
        self._skipped_calculations: list[tuple[str, str]] = []
        # Generated signals calculated since the queue was last empty, to plot
        # or redraw together once it empties. A plot rebuild recreates every
        # row, so one per finished signal made restoring them after Load +
        # Decode slower with each signal added.
        self._calc_plot_keys: list[str] = []
        # Tabs other than the one on screen that show a recalculated signal,
        # drawn again with the rest once the queue is empty.
        self._calc_redraw_panels: list[PlotPanel] = []
        # What every tab shows, and so a tab added later too: the file the
        # plotted signals come from, and the status on an empty plot.
        self._plotted_file: str | None = None
        self._status_overlay = ('', '')
        self._spreading_background = False
        self._sharing_markers = False
        # Pre-scan cache: (path, channels, ids_per_channel)
        self._prescan_cache: tuple[
            str, list[BusChannel], dict[BusChannel, set[int]],
            dict[BusChannel, dict[int, int]],
        ] | None = None
        # Full RawFrameStore channel/ID summaries are built only on an explicit
        # Database Manager refresh, then reused while this decoded store lives.
        self._channel_data_cache: tuple[
            tuple[str | None, int, int, int],
            list[int],
            dict[int, set[int]],
        ] | None = None
        self._mixed_mdf_notices_shown: set[str] = set()
        self._thread: QThread | None = None
        self._worker: _LoadWorker | None = None
        # The tabs to plot once the measurement has decoded: a configuration's,
        # or the last measurement's.
        self._pending_tabs: SavedTabs | None = None
        # The look of generated signals plotted once calculated, and the tabs
        # that wait for each.
        self._pending_plot_colors: dict[str, str] = {}
        self._pending_plot_visible: dict[str, bool] = {}
        self._pending_plot_groups:  dict[str, str]  = {}
        self._pending_plot_axis_visible: dict[str, bool] = {}
        self._pending_plot_own_axis: dict[str, bool] = {}
        self._pending_plot_multistack: dict[str, int] = {}
        self._calc_plot_targets: dict[str, list[PlotPanel]] = {}
        # Signals a batch of adds could not find, told in one summary at its
        # end; None outside a batch.
        self._missing_keys: list[str] | None = None
        self._temporary_plot_handoff: dict | None = None
        self._temporary_plot_config_path = (
            self._settings_folder() / 'osvanta_temp_plot_config.json'
        )
        # The user's own settings, such as the tag under the signal table.
        self._user_settings_path = (
            self._settings_folder() / 'osvanta_user_settings.json'
        )
        # Store keys plotted by the most recent plot_finding() call — cleared
        # and replaced (not accumulated) on each subsequent finding click.
        self._finding_plot_keys: set[str] = set()
        self._raw_frame_dialog = None
        # Set when the window is closed while a worker thread still runs:
        # the window is hidden, results still arriving are dropped, and the
        # close is retried until the last thread has stopped.
        self._closing = False
        self._close_retry = QTimer(self)
        self._close_retry.setInterval(100)
        self._close_retry.timeout.connect(self.close)
        self._measurement_support_preloaded = False
        measurement_support.set_notice(self._show_reader_wait)
        # Counts this start once the window is up, and asks for the user
        # survey when it is due: see gui.survey_prompt.
        self._survey_start_counted = False
        self._survey_timer = QTimer(self)
        self._survey_timer.setSingleShot(True)
        self._survey_timer.setInterval(survey_prompt.REQUEST_DELAY_MS)
        self._survey_timer.timeout.connect(self._count_start_and_ask_for_survey)
        # The last session, asked about on close, kept up to date while the
        # user works and offered at the next start: see gui.session_restore.
        self._session_restore = session_restore.enabled(sys.argv)
        self._session_path = self._settings_folder() / session_restore.FILE_NAME
        self._session_offered = False
        self._session_settled = False
        # The last written session, as (configuration, saved as).
        self._session_written: tuple[dict, str | None] | None = None
        self._session_timer = QTimer(self)
        self._session_timer.setInterval(session_restore.REFRESH_INTERVAL_MS)
        self._session_timer.timeout.connect(self._refresh_last_session)
        # The configuration file last saved or opened, and what it holds.
        self._config_path: str | None = None
        self._config_snapshot: dict | None = None
        # Hidden, session-only CAN load forensics (Ctrl+Alt+D).
        self._debug_mode = False
        self._debug_window: LoadDebugWindow | None = None
        # One thread and one worker for the whole debug session; never
        # recreated per inspection.
        self._debug_thread: QThread | None = None
        self._debug_worker: LoadDebugWorker | None = None
        self._debug_busy = False
        self._debug_generation = 0
        self._debug_active_generation = -1
        self._debug_pending_inspections: list[
            tuple[str, int, Callable[[], str]]
        ] = []
        self._debug_runtime_lines: list[str] = []
        self._debug_measurement_summary = ''
        # Auto-launch on a load/database failure. Suppress with
        # OSVANTA_AUTO_DEBUG=0; the guard flag stops an inspector that
        # fails from re-triggering the launcher.
        self._debug_auto_launching = False
        self._debug_auto_launched = False

        self._splash_status('Initialising plot panel...')
        self._build_ui()
        self._splash_status('Building toolbar...')
        self._build_toolbar()
        self._build_shortcuts()
        self._update_action_states()  # grey-out on startup
        self._set_ready_status()

        # Hidden diagnostics feature — Ctrl+Shift+A. No menu/toolbar entry.
        # Disable with env var OSVANTA_DIAGNOSTICS=0.
        # The package is not part of this repo, so a build without it must still start.
        try:
            from gui.diagnostics.activation import install_shortcut
        except ImportError:
            pass
        else:
            install_shortcut(self)

        self._log(f'{self.app_name} {self.version} started.')
        if app_log.log_path() is not None:
            self._log(f'App log file: {app_log.log_path()}')
        self._update_measurement_tab()

    def nativeEvent(self, event_type, message):
        # The title bar's work, done by the top row: see gui.window_frame.
        if self._window_frame is not None:
            answer = self._window_frame.native_event(message)
            if answer is not None:
                return answer
        return super().nativeEvent(event_type, message)

    @property
    def plot_panel(self) -> PlotPanel:
        """The plot panel of the tab on screen."""
        return self.plot_tabs.current()

    def _new_plot_panel(self) -> PlotPanel:
        """The panel of a tab being added, wired to this window.

        A tab after the first starts as the application does, in Stacked
        with the cursors off, and looks like the tab on screen. What every
        tab shares comes with it: the markers, the measurement's events, the
        signal table's columns, the line mode and Rectangle Zoom.
        """
        panel = PlotPanel()
        # The signal panel's tree band is as high as this tab's time plot band.
        panel.plot_header.installEventFilter(self)
        panel.set_tag(self._plot_tag)
        panel.set_column_choices(self._saved_column_choices())
        panel.set_raw_format_lookup(self._raw_format_of)
        panel.set_decoded_source(lambda: self.store)
        if self.plot_tabs.count():
            shown = self.plot_panel
            panel.set_background_color(shown.background_color())
            panel._name_show_channel = shown._name_show_channel
            panel._name_show_message = shown._name_show_message
            panel.set_table_column_widths(shown.table_column_widths())
            panel.set_measurement_file(self._plotted_file)
            panel.set_status_overlay(*self._status_overlay)
            panel.set_stacked(True)
            panel.set_cursor1_enabled(False)
            panel.set_step_lines(shown.step_lines())
            panel.set_rect_zoom(self.btn_zoom_rect.isChecked())
            panel.set_markers(shown.markers_config())
            self._show_events_in(panel, shown.events_action.isChecked(), shown.events())
        panel.selectionChanged.connect(self._on_plot_selection_changed)
        panel.signalDropped.connect(self.add_signals_to_plot)
        panel.signalDroppedToStack.connect(self._add_signals_to_multistack)
        panel.backgroundColorChanged.connect(self._on_background_color_changed)
        panel.signalColorChanged.connect(self._on_signal_color_changed)
        panel.signalLineStyleChanged.connect(self._on_signal_line_style_changed)
        panel.plotAreaClicked.connect(self._place_cursor1)
        panel.plotAreaShiftClicked.connect(self._place_cursor2)
        panel.tagChanged.connect(self._save_plot_tag)
        panel.propertiesRequested.connect(self.show_signal_properties)
        panel.columnChoicesChanged.connect(self._save_column_choices)
        panel.eventsToggled.connect(self._toggle_measurement_events)
        panel.markersChanged.connect(lambda p=panel: self._share_markers(p))
        panel.clearRequested.connect(self.clear_plot)
        panel.cursor1Moved.connect(lambda x, p=panel: self._forward_cursor1(p, x))
        # Its panels: an own window named after the tab.
        panel.panels.window_title = lambda title, p=panel: self._window_title_for(p, title)
        panel.panelClosedByUser.connect(lambda key, p=panel: self._on_panel_closed(p, key))
        panel.panels.panelsChanged.connect(self._panels_changed)
        panel.timeSpansChanged.connect(self._update_escape)
        return panel

    def _share_markers(self, panel: PlotPanel) -> None:
        """A marker marks a moment of the measurement, so every tab has the
        markers that one tab was just given. That tab keeps its own: a marker
        line it is still dragging is not drawn again under the mouse."""
        if not self._sharing_markers:
            self._set_markers(panel.markers_config(), but=panel)

    def _set_markers(self, markers, but: PlotPanel | None = None) -> None:
        """Give every tab, but *but*, these markers, as PlotPanel.set_markers
        reads them."""
        self._sharing_markers = True
        try:
            for panel in self.plot_tabs.panels():
                if panel is not but:
                    panel.set_markers(markers)
        finally:
            self._sharing_markers = False
        self.btn_delete_markers.setEnabled(bool(self.plot_panel.markers()))

    def _forward_cursor1(self, panel: PlotPanel, x: float) -> None:
        """Cursor 1 of the tab on screen moved: the Trace follows it, and so
        do synchronized tabs with a panel in a window of its own, which is on
        screen while its tab is not."""
        if panel is not self.plot_panel:
            return
        self.plotCursor1Moved.emit(x)
        if self.plot_tabs.synchronized:
            view = TimeView.of(panel)
            for other in self.plot_tabs.panels():
                if other is not panel and other.panels.has_windows():
                    view.show_in(other)

    def _show_plot_tab(self, panel: PlotPanel) -> None:
        """Set the plot buttons to the tab now on screen, without acting on it."""
        checked = {
            self.btn_multi_axis: panel._multi_axis,
            self.btn_stacked: panel._stacked_mode and not panel._multistack_mode,
            self.btn_multistack: panel._multistack_mode,
            self.btn_cursor1: panel._cursor1_enabled,
            self.btn_cursor2: panel._cursor2_enabled,
            self.btn_points: panel._show_points,
            self.btn_hide_line: panel._hide_lines,
            self.btn_table: panel._table_view_on,
        }
        for button, state in checked.items():
            button.blockSignals(True)
            button.setChecked(state)
            button.blockSignals(False)
        self.btn_hide_line.setEnabled(panel._show_points)
        self._show_layout_name()
        self._update_escape()        # its own shaded time and maximised panel

    def _splash_status(self, message: str) -> None:
        """Forward a status message to the splash screen if still visible."""
        if self._splash is not None:
            self._splash.set_status(message)

    def _build_ui(self) -> None:
        self.signal_tree = SignalTreeWidget()
        # One plot panel per tab; plot_panel is the one on screen.
        self._plot_tag = load_plot_tag(self._user_settings_path)
        self.plot_tabs = PlotTabs(self._new_plot_panel, self)
        self.plot_tabs.add_tab()
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        # The oldest lines go once there are this many: a configuration naming
        # two million missing signals once grew the panel to 2.6 GB. The log
        # file keeps its own limit.
        self.log_box.document().setMaximumBlockCount(LOG_PANEL_MAX_LINES)
        self.diagnostics_box = QTextEdit()
        self.diagnostics_box.setReadOnly(True)
        self.diagnostics_box.document().setMaximumBlockCount(LOG_PANEL_MAX_LINES)
        self.measurement_box = QTextEdit()
        self.measurement_box.setReadOnly(True)

        self.signal_tree.signalActivated.connect(self.add_signals_to_plot)
        self.signal_tree.generatedRenameRequested.connect(self.rename_generated_signal)
        self.signal_tree.generatedEditRequested.connect(self.edit_generated_signal)
        self.signal_tree.generatedDeleteRequested.connect(self.delete_generated_signal)
        self.signal_tree.propertiesRequested.connect(self.show_signal_properties)

        self.plot_button_row = OverflowButtonRow()
        self.btn_fit = icon_button('fit_window', 'Fit to Window', 'Fit to Window (F)')
        self.btn_fit_v = icon_button('fit_vertical', 'Fit Vertical',
                                     'Fit Vertical (V): fit the height, keep the time range')
        self.btn_zoom_rect = icon_button('zoom_rect', 'Rectangle Zoom',
                                         'Rectangle Zoom (Z): drag a box on the plot to zoom into it,\n'
                                         'Shift+drag to zoom out, double-click to see the whole recording')
        self.btn_zoom_rect.setCheckable(True)
        self.btn_multi_axis = QPushButton('Multi-Axis')
        self.btn_multi_axis.setCheckable(True)
        self.btn_stacked = QPushButton('Stacked')
        self.btn_stacked.setCheckable(True)
        self.btn_stacked.setChecked(True)  # default plot mode on app startup
        self.btn_multistack = QPushButton('MultiStack')
        self.btn_multistack.setCheckable(True)
        # Not a plot mode: the plotted signals as a table, in place of the plot.
        self.btn_table = QPushButton('Table')
        self.btn_table.setCheckable(True)
        self.btn_table.setToolTip('Table: the plotted signals as a table, a row per sample time.\n'
                                  'Click a row to put Cursor 1 there. Click again for the plot.')
        self.btn_cursor1 = icon_button('cursor1', 'Cursor 1',
                                       'Cursor 1, or click the plot to place it')
        self.btn_cursor1.setCheckable(True)
        self.btn_cursor1.setChecked(False)  # OFF by default
        self.btn_cursor2 = icon_button('cursor2', 'Cursor 2',
                                       'Cursor 2, or Shift+click the plot to place it')
        self.btn_cursor2.setCheckable(True)
        # One button for the line mode, showing the mode the plot is in; its
        # icon, name and tooltip are set by _set_step_lines().
        self.btn_line_mode = icon_button('step_lines', '', '')
        self.btn_points = icon_button('points', 'Show Data Points', 'Show Data Points')
        self.btn_points.setCheckable(True)
        self.btn_hide_line = icon_button('hide_line', 'Hide Line',
                                         'Hide Line: the data points only, once they are shown')
        self.btn_hide_line.setCheckable(True)
        self.btn_hide_line.setEnabled(False)
        self.btn_delete_markers = icon_button(
            'delete_markers', 'Delete Markers',
            'Delete Markers: delete all the markers, or pick one to delete')
        self.btn_delete_markers.setEnabled(False)  # enabled while there are markers
        self.btn_clear_plot = icon_button('clear_plot', 'Clear Plot',
                                          'Clear Plot: remove every signal from the plot.\n'
                                          'Undo (Ctrl+Z) brings them back.')
        self.btn_clear_plot.setEnabled(False)  # enabled after decode
        # One kind of control in one place (see gui.plot_toolbar): the layout
        # in one picker, then the view, then measuring, then the display
        # choices in one menu. What is not used every minute is in a menu.
        self.btn_layout = MenuButton(self._fill_layout_menu)
        self.btn_layout.setToolTip('Plot layout: one plot, one plot with an axis per signal,\n'
                                   'a row per signal, or rows you group')
        self.btn_markers = MenuButton(self._fill_markers_menu, menu_type=BinMenu)
        self.btn_markers.setIcon(plot_icon('markers'))
        self.btn_markers.setIconSize(self.btn_fit.iconSize())
        self.btn_markers.setAccessibleName('Markers')
        self.btn_markers.setToolTip('Markers: add one at Cursor 1 (M), go to one, or delete them')
        self.btn_display = MenuButton(self._fill_display_menu)
        self.btn_display.setText('Display' + MENU_MARK)
        self.btn_display.setToolTip('Display: step or straight lines, data points, hide the lines')
        self.btn_more = MenuButton(self._fill_more_menu)
        self.btn_more.setText('⋯')
        self.btn_more.setAccessibleName('More')
        self.btn_more.setToolTip('More: Clear Plot')
        height = self.btn_stacked.sizeHint().height()
        for btn in (self.btn_layout, None,
                    self.btn_fit, self.btn_fit_v, self.btn_zoom_rect, None,
                    self.btn_cursor1, self.btn_cursor2, self.btn_markers, None,
                    self.btn_display):
            if btn is None:
                self.plot_button_row.add_gap(18)
                continue
            # As tall as the text buttons; the icon alone would make it taller.
            btn.setFixedHeight(height)
            self.plot_button_row.add_button(btn)
        # These still hold each tab's state and do the work, driven by the
        # menus above and by the keyboard; they are not on the row.
        for btn in (self.btn_multi_axis, self.btn_stacked, self.btn_multistack,
                    self.btn_line_mode, self.btn_points, self.btn_hide_line,
                    self.btn_delete_markers, self.btn_clear_plot):
            btn.setParent(self)
            btn.hide()
        # The views that open as panels beside the plot (gui.panel_area) are
        # in the Views menu; these buttons still hold their state.
        self.btn_trace = QPushButton('Trace')
        self.btn_trace.setEnabled(False)  # enabled after decode
        for btn in (self.btn_trace, self.btn_table):
            btn.setParent(self)
            btn.hide()
        # Each view in it has a bin that deletes it (gui.bin_menu).
        self.btn_views = MenuButton(self._fill_views_menu, menu_type=BinMenu)
        self.btn_views.setText('Views' + MENU_MARK)
        self.btn_views.setToolTip('Views: open the Table, XY plots, histograms, residency '
                                  'maps or the CAN Trace beside the plot, as panels')
        self.btn_views.setFixedHeight(height)
        self.plot_button_row.add_end_button(self.btn_views)
        # Apart from the plot's own buttons, at the right end of the row.
        self.btn_sync_tabs = icon_button(
            'sync_tabs', 'Synchronize Tabs',
            'Synchronize tabs: every tab shows the same time range and cursors')
        self.btn_sync_tabs.setCheckable(True)
        self.btn_sync_tabs.setChecked(self.plot_tabs.synchronized)
        self.btn_sync_tabs.setFixedHeight(height)
        self.btn_sync_tabs.toggled.connect(self.plot_tabs.set_synchronized)
        self.plot_button_row.add_end_button(self.btn_sync_tabs)
        self.btn_more.setFixedWidth(self.btn_sync_tabs.sizeHint().width())
        self.plot_button_row.add_end_button(self.btn_more)

        # Each acts on the tab on screen when clicked.
        self.btn_fit.clicked.connect(lambda: self.plot_panel.fit_to_window())
        self.btn_fit_v.clicked.connect(lambda: self.plot_panel.fit_vertical())
        self.btn_zoom_rect.toggled.connect(self._toggle_rect_zoom)
        self.btn_multi_axis.toggled.connect(self._toggle_multi_axis)
        self.btn_stacked.toggled.connect(self._toggle_stacked)
        self.btn_multistack.toggled.connect(self._toggle_multistack)
        self.btn_table.toggled.connect(lambda on: self.plot_panel.set_table_view(on))
        self.btn_cursor1.toggled.connect(self._toggle_cursor1)
        self.btn_cursor2.toggled.connect(self._toggle_cursor2)
        self.btn_line_mode.clicked.connect(self._toggle_line_mode)
        self.btn_points.toggled.connect(self._toggle_points)
        self.btn_hide_line.toggled.connect(self._toggle_line)
        self.btn_delete_markers.clicked.connect(self._show_delete_markers_menu)
        self.btn_clear_plot.clicked.connect(self.clear_plot)
        self.plot_panel.set_stacked(self.btn_stacked.isChecked())
        # The buttons were set before their toggled signals were connected.
        self.plot_panel.set_cursor1_enabled(self.btn_cursor1.isChecked())
        self._set_step_lines(True, announce=False)   # steps by default
        self._show_layout_name()
        # From here on, the buttons show each tab as it comes into view.
        self.plot_tabs.currentPanelChanged.connect(self._show_plot_tab)
        self.plot_tabs.signalsDropped.connect(self._add_signals_to_tab)
        self.plot_tabs.signalsMoved.connect(self._move_signals_to_tab)
        self.plot_tabs.tabClosing.connect(self._on_tab_closing)

        # The plot buttons sit above the plot only. The signal table beside
        # them starts lower, level with the time plot's card, and its header
        # is as tall as the plot's band, so its first row starts level with
        # the plot (gui.plot_widget). Buttons that do not fit the plot's
        # width move into a "»" menu.
        plot_column = QWidget()
        plot_column_layout = QVBoxLayout(plot_column)
        plot_column_layout.setContentsMargins(0, 0, 0, 0)
        plot_column_layout.setSpacing(0)
        plot_column_layout.addWidget(self.plot_button_row)
        plot_column_layout.addWidget(self.plot_tabs.plots, stretch=1)
        self.plot_button_row.setFixedHeight(self.plot_button_row.sizeHint().height())

        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(6, 6, 6, 6)
        self._center_layout = center_layout
        # The tabs, over the signal table and the plot they switch.
        center_layout.addWidget(self.plot_tabs.strip)

        # The gap between the table's card and the plot's is the panels'
        # gutter, as between the panels themselves.
        self.center_splitter = gutter_splitter(Qt.Orientation.Horizontal)
        self.center_splitter.setChildrenCollapsible(False)
        self.center_splitter.addWidget(self.plot_tabs.tables)
        self.center_splitter.addWidget(plot_column)
        self.center_splitter.setStretchFactor(0, 0)
        self.center_splitter.setStretchFactor(1, 1)
        self.center_splitter.setSizes([240, 1280])
        center_layout.addWidget(self.center_splitter, stretch=1)
        self.setCentralWidget(center_panel)

        self.left_dock = QDockWidget('Decoded Signals', self)
        self.left_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.left_dock.setWidget(self.signal_tree)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.left_dock)

        # The log panel folds away, leaving its name in the status bar, and
        # opens as the user last left it: folded at first. Its height while
        # open is kept for the next time it opens.
        self._log_open = bool(read_setting(self._user_settings_path, 'log_panel_open', False))
        self._log_height = self._LOG_HEIGHT
        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.addTab(self.log_box, 'Log')
        self.bottom_tabs.addTab(self.diagnostics_box, 'Diagnostics')
        self.bottom_tabs.addTab(self.measurement_box, 'Measurement')
        self.bottom_dock = QDockWidget('Log / Diagnostics / Measurement', self)
        self.bottom_dock.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea
        )
        self.bottom_dock.setWidget(self.bottom_tabs)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.bottom_dock)

        self.resizeDocks([self.bottom_dock], [self._LOG_HEIGHT], Qt.Orientation.Vertical)

        # Each panel's title row carries its name only: the handle on the
        # panel's edge (below) shows and hides it. The signal panel's is its
        # head, a card with its name over the search box, so the name still
        # drags the panel (gui.signal_tree).
        self.left_dock.setTitleBarWidget(self.signal_tree.head)

        bottom_title = QWidget()
        bottom_title_layout = QHBoxLayout(bottom_title)
        bottom_title_layout.setContentsMargins(4, 2, 4, 2)
        bottom_title_layout.addWidget(QLabel('Log / Diagnostics / Measurement'))
        bottom_title_layout.addStretch(1)
        self.bottom_dock.setTitleBarWidget(bottom_title)
        self._set_log_open(self._log_open, save=False)

        self.left_dock.visibilityChanged.connect(self._sync_panel_toggle_buttons)
        self.bottom_dock.visibilityChanged.connect(self._sync_panel_toggle_buttons)

        # Handles on the panels' edges, in the gap between each panel and the
        # plot area, so they cover nothing.
        self.left_edge_btn = EdgeTab(Qt.Orientation.Vertical, self)
        self.left_edge_btn.clicked.connect(self._toggle_left_panel)
        self.left_edge_btn.show()

        self.bottom_edge_btn = EdgeTab(Qt.Orientation.Horizontal, self)
        self.bottom_edge_btn.clicked.connect(self._toggle_bottom_panel)
        self.bottom_edge_btn.show()
        # The handles follow the plot area whenever a panel is shown, hidden,
        # moved or resized.
        center_panel.installEventFilter(self)
        # The signal panel's cards follow the plot area's cards, and each
        # tab's time plot band (_new_plot_panel): a tab coming into view shows
        # its band.
        for watched in (self.plot_tabs.plots, self.plot_tabs.strip, self.left_dock):
            watched.installEventFilter(self)
        self.left_dock.topLevelChanged.connect(lambda *_: self._line_up_signal_panel())
        self.left_dock.dockLocationChanged.connect(lambda *_: self._line_up_signal_panel())

        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        # The log panel's name while the panel is folded away, at the bar's
        # left end under the handle that opens it (_set_log_open).
        self.log_panel_label = QLabel(self.bottom_dock.windowTitle())
        self.log_panel_label.setVisible(not self._log_open)
        self.status_state_label = QLabel('State: Ready')
        self.status_next_step_label = QLabel('Next: Open Measurement, then Databases, then Decode')
        self.debug_mode_label = QLabel('DEBUG MODE: ON')
        self.debug_mode_label.setStyleSheet(
            'color: #ff6060; font-weight: bold; padding-right: 10px;'
        )
        self.debug_mode_label.hide()
        self.statusBar().addWidget(self.log_panel_label)
        self.statusBar().addWidget(self.status_state_label)
        self.statusBar().addPermanentWidget(self.debug_mode_label)
        self.statusBar().addPermanentWidget(self.status_next_step_label, 1)
        # A long message is cut short rather than holding the window wider
        # than the user made it, which moved the plot under the mouse.
        for label in (self.status_state_label, self.status_next_step_label):
            label.setMinimumWidth(1)
        # The brand at the right end: the top row shows no name since it took
        # the title bar's place. See gui.brand_logo.
        self.brand_logo = BrandLogo(BRAND_LOGO_HEIGHT)
        self.brand_logo.setToolTip(f'{self.app_name} {self.version}')
        self.statusBar().addPermanentWidget(self.brand_logo)
        leave_logo_unframed(self.statusBar())
        self._sync_panel_toggle_buttons()

    def _build_toolbar(self) -> None:
        toolbar = QToolBar('Main')
        # The toolbar's row is the top of the window, in place of a title bar.
        # It reads in the order of the work: see gui.top_row.
        self.title_row = TitleRow(toolbar)
        self.setMenuWidget(self.title_row)
        self._window_frame = CaptionlessWindow(self, self.title_row)
        # The row's actions by their text, those in its File menu included.
        self._toolbar_actions: dict[str, QAction] = {}

        self.file_menu = FileMenu(self)
        for act, slot in [
            (self.file_menu.open_configuration_action, self.load_configuration),
            (self.file_menu.save_configuration_action, self.save_configuration),
            (self.file_menu.export_action, self.export_selected),
            (self.file_menu.save_decoded_action, self.save_decoded_as_mf4),
            (self.file_menu.info_action, self.show_measurement_info),
        ]:
            act.triggered.connect(slot)
            # Also the window's, so that its shortcut works with the menu closed.
            self.addAction(act)
            self._toolbar_actions[act.text()] = act
        self._add_menu_button(toolbar, self.file_menu)
        toolbar.addSeparator()

        for text, slot, keys, tip in [
            ('Open Measurement', self.choose_blf, 'Ctrl+O',
             'Open a BLF, ASC, MF4, MDF or CSV measurement (Ctrl+O)'),
            ('Databases', self.choose_dbc, '',
             'Assign DBC, ARXML and LDF databases to the bus channels'),
            ('Decode', self.load_data, 'F9',
             'Read the measurement and decode it into signals (F9)'),
            ('Calculated Signal', self.new_generated_signal, '',
             'Create a signal calculated from others by a formula'),
        ]:
            act = QAction(text, self)
            act.triggered.connect(slot)
            if keys:
                act.setShortcut(QKeySequence(keys))
            act.setToolTip(tip)
            self._toolbar_actions[text] = act
            if text == 'Decode':
                # The main step: an icon, right beside its bold text.
                act.setIcon(plot_icon('decode'))
                self.decode_button = MainStepButton(act, beside=toolbar.widgetForAction(
                    self._toolbar_actions['Databases']))
                toolbar.addWidget(self.decode_button)
                toolbar.addSeparator()
            else:
                toolbar.addAction(act)
        self._act_can_trace = QAction('Trace', self)
        self._act_can_trace.triggered.connect(self.show_raw_frames)
        self._act_can_trace.setEnabled(False)  # enabled after decode
        # Not on this row: it is in the plot's Views menu, with the other
        # views of the plotted data.
        self.addAction(self._act_can_trace)
        self.btn_trace.clicked.connect(self._act_can_trace.trigger)
        self._act_can_trace.changed.connect(self._show_trace_state)
        # Jobs on files that need not be open.
        self.tools_menu = ToolsMenu(self)
        self.tools_menu.convert_action.triggered.connect(self.show_converter)
        self._add_menu_button(toolbar, self.tools_menu)
        toolbar.addSeparator()

        # Last, where a menu bar has its Help menu.
        self.help_menu = HelpMenu(self.app_name, self)
        self.help_menu.shortcutsRequested.connect(self.show_shortcuts)
        self.help_menu.surveyRequested.connect(self._take_survey)
        self.help_menu.aboutRequested.connect(self.show_about)
        # Also the window's, so that F1 and Ctrl+/ work with the menu closed.
        self.addAction(self.help_menu.guide_action)
        self.addAction(self.help_menu.shortcuts_action)
        self._add_menu_button(toolbar, self.help_menu)
        # Each button of the row shows that the mouse is on it.
        for button in toolbar.findChildren(QToolButton):
            add_hover_hint(button)
        # Shown once the user has answered the survey request "Remind me later".
        self.survey_link = survey_prompt.SurveyLink()
        self.survey_link.hide()
        self.survey_link.clicked.connect(self._take_survey)
        self.title_row.add_end_widget(self.survey_link)

    @staticmethod
    def _add_menu_button(toolbar: QToolBar, menu: QMenu) -> None:
        """A button in the top row that opens menu at a click."""
        toolbar.addAction(menu.menuAction())
        toolbar.widgetForAction(menu.menuAction()).setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup)

    def _build_shortcuts(self) -> None:
        # Ctrl+O, Ctrl+S, Ctrl+E and F9 belong to the top row's actions.
        # The plot shortcuts act on the tab on screen when pressed.
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=lambda: self.plot_panel.remove_selected_series())
        QShortcut(QKeySequence('F'), self, activated=lambda: self.plot_panel.fit_to_window())
        QShortcut(QKeySequence('V'), self, activated=lambda: self.plot_panel.fit_vertical())
        QShortcut(QKeySequence('Z'), self, activated=self.btn_zoom_rect.toggle)
        QShortcut(QKeySequence('S'), self, activated=self._toggle_line_mode)
        # Esc leaves Rectangle Zoom, else gives a maximised panel's room
        # back, else lets go of the shaded time; while none is on, Esc is
        # left to others, such as a table cell being edited.
        self._esc_rect_zoom = QShortcut(QKeySequence(Qt.Key.Key_Escape), self,
                                        activated=self._escape)
        self._update_escape()
        QShortcut(QKeySequence('C'), self, activated=self._shortcut_change_signal_color)
        QShortcut(QKeySequence('R'), self, activated=self._shortcut_toggle_cursors)
        QShortcut(QKeySequence('M'), self, activated=self._shortcut_add_marker)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=lambda: self.add_signals_to_plot(self.signal_tree.selected_signal_keys()))
        # Raw Frames hidden from GUI to prevent hang on large files — accessible via shortcut
        QShortcut(QKeySequence('Ctrl+Shift+R'), self, activated=self.show_raw_frames)
        QShortcut(QKeySequence('Ctrl+Alt+D'), self, activated=self.toggle_debug_mode)
        QShortcut(QKeySequence('Ctrl+Z'), self, activated=lambda: self.plot_panel.undo())
        QShortcut(QKeySequence('Ctrl+Tab'), self, activated=lambda: self.plot_tabs.show_neighbour(1))
        QShortcut(QKeySequence('Ctrl+Shift+Tab'), self, activated=lambda: self.plot_tabs.show_neighbour(-1))
        # The panels of the tab on screen: the one with the keyboard focus,
        # else the time plot.
        QShortcut(QKeySequence('Ctrl+Shift+Return'), self, activated=self._toggle_panel_maximised)
        QShortcut(QKeySequence('Ctrl+Shift+Enter'), self, activated=self._toggle_panel_maximised)
        QShortcut(QKeySequence('Ctrl+F4'), self, activated=self._close_focused_panel)
        QShortcut(QKeySequence('Ctrl+Shift+T'), self, activated=self._reopen_panel)

    def toggle_debug_mode(self) -> None:
        """Toggle the hidden, session-only CAN load forensic mode."""
        if self._debug_mode:
            self._exit_debug_mode()
        else:
            self._enter_debug_mode()

    def _enter_debug_mode(self, *, inspect_current: bool = True) -> None:
        """Turn the forensic mode on. Shared by Ctrl+Alt+D and auto-launch.

        ``inspect_current`` is off for auto-launch, which queues its own
        inspections after appending the failure banner.
        """
        self._debug_mode = True
        self.debug_mode_label.setVisible(True)
        if self._debug_window is None:
            self._debug_window = LoadDebugWindow(self)
            self._debug_window.openMeasurementRequested.connect(
                self.choose_blf
            )
            self._debug_window.openDatabaseRequested.connect(
                self.choose_dbc
            )
            self._debug_window.loadDecodeRequested.connect(
                lambda: self.load_data()
            )
        self._show_debug_window()
        self._log('CAN load debug mode enabled (session-only).')
        self._update_status(
            'Debug mode enabled',
            'Open the issue measurement and database; inspection starts automatically',
        )
        if inspect_current and self.measurement_path:
            self._queue_measurement_debug_inspection(
                self.measurement_path
            )
            if not self.channel_config.is_empty():
                self._queue_database_debug_inspection()

    def _exit_debug_mode(self) -> None:
        """Turn the forensic mode off, however it was turned on."""
        self._debug_mode = False
        self.debug_mode_label.setVisible(False)
        self._debug_auto_launched = False
        self._debug_generation += 1
        self._debug_pending_inspections.clear()
        self._shutdown_debug_worker()
        if self._debug_window is not None:
            self._debug_window.hide()
        self._log('CAN load debug mode disabled; normal mode restored.')
        self._update_status('Normal mode', self._next_step_message())

    def _show_debug_window(self) -> None:
        if self._debug_window is not None:
            self._debug_window.showMaximized()
            self._debug_window.raise_()
            self._debug_window.activateWindow()

    def _auto_launch_debug(self, reason: str, detail: str) -> None:
        """Open the forensic report by itself when a load or database fails.

        Debug mode is otherwise manual, so the report a failure needs is only
        collected if the user happened to press Ctrl+Alt+D beforehand.
        """
        # OSVANTA_AUTO_DEBUG is the current name; the pre-rename
        # CANSCOPE_AUTO_DEBUG is still honoured so existing developer
        # shells and CI keep working.
        if os.environ.get('OSVANTA_AUTO_DEBUG',
                          os.environ.get('CANSCOPE_AUTO_DEBUG', '1')) == '0':
            return
        if self._debug_auto_launching:
            # A failure raised by the inspector itself must not re-enter here.
            return
        self._debug_auto_launching = True
        try:
            if not self._debug_mode:
                self._enter_debug_mode(inspect_current=False)
                self._debug_auto_launched = True
                self._log(
                    f'CAN load debug mode opened automatically: {reason}'
                )
                # Collect only when we opened the window ourselves. With
                # debug mode already on the report holds an inspection and
                # the runtime log; re-queueing would clear both.
                if self.measurement_path:
                    self._queue_measurement_debug_inspection(
                        self.measurement_path
                    )
                if not self.channel_config.is_empty():
                    self._queue_database_debug_inspection()
            # After queueing: _queue_measurement_debug_inspection resets the
            # runtime lines, and _append_debug_runtime replays them once the
            # inspection lands, so the banner survives either ordering of the
            # two.
            self._append_debug_runtime(
                format_runtime_failure(
                    f'{reason}\n{detail}' if reason else detail,
                    self.measurement_path or self.blf_path or '',
                )
            )
            self._show_debug_window()
        finally:
            self._debug_auto_launching = False

    def _queue_measurement_debug_inspection(self, path: str) -> None:
        if not self._debug_mode or self._debug_window is None:
            return
        self._debug_generation += 1
        generation = self._debug_generation
        self._debug_pending_inspections.clear()
        self._debug_runtime_lines = []
        self._debug_measurement_summary = ''
        self._debug_window.clear_report()
        self._debug_window.set_busy(
            f'Inspecting measurement structure: {Path(path).name}'
        )
        self._debug_pending_inspections.append((
            'measurement',
            generation,
            lambda path=path, version=self.version: inspect_measurement(
                path, app_version=version
            ),
        ))
        self._start_next_debug_inspection()

    def _debug_observed_ids(self) -> dict[BusChannel, set[int]]:
        if (
            self._prescan_cache is not None
            and self._prescan_cache[0] == self.measurement_path
        ):
            return {
                channel: set(frame_ids)
                for channel, frame_ids in self._prescan_cache[2].items()
            }
        return {}

    def _queue_database_debug_inspection(self) -> None:
        if (
            not self._debug_mode
            or self._debug_window is None
            or self.channel_config.is_empty()
        ):
            return
        generation = self._debug_generation
        mappings = dict(self.channel_config.channels)
        observed_ids = self._debug_observed_ids()
        self._debug_pending_inspections.append((
            'database',
            generation,
            lambda mappings=mappings, observed_ids=observed_ids: inspect_databases(
                mappings, observed_ids
            ),
        ))
        self._debug_window.set_busy('Inspecting database structure and CAN-ID mapping...')
        self._start_next_debug_inspection()

    def _ensure_debug_worker(self) -> None:
        """Create the session-long inspection thread on first use."""
        if self._debug_thread is not None:
            return
        self._debug_thread = QThread(self)
        self._debug_worker = LoadDebugWorker()
        self._debug_worker.moveToThread(self._debug_thread)
        self._debug_worker.completed.connect(
            self._on_debug_inspection_completed
        )
        self._debug_worker.failed.connect(self._on_debug_inspection_failed)
        # Queued so the callable is handed over on the worker thread rather
        # than run inline on the GUI thread.
        self.debugInspectionRequested.connect(
            self._debug_worker.run_inspection,
            Qt.ConnectionType.QueuedConnection,
        )
        self._debug_thread.start()

    def _start_next_debug_inspection(self) -> None:
        if self._closing or self._debug_busy or not self._debug_pending_inspections:
            return
        kind, generation, inspector = self._debug_pending_inspections.pop(0)
        self._ensure_debug_worker()
        self._debug_busy = True
        self._debug_active_generation = generation
        self.debugInspectionRequested.emit((kind, generation, inspector))

    def _shutdown_debug_worker(self) -> None:
        """Stop the inspection thread. GUI thread only; safe to call twice.

        This is the one place ``wait()`` belongs: it runs on the GUI thread
        after ``quit()``, never from a slot the finishing thread is driving.
        """
        thread = self._debug_thread
        worker = self._debug_worker
        # Cleared first, so a second call is a no-op even if the wait blocks.
        self._debug_thread = None
        self._debug_worker = None
        self._debug_busy = False
        # Nothing is left to run this queue, and a result already in flight
        # must not be able to resurrect the thread on a closing window.
        self._debug_pending_inspections.clear()
        self._debug_active_generation = -1
        if thread is None:
            return
        if worker is not None:
            try:
                self.debugInspectionRequested.disconnect(
                    worker.run_inspection
                )
            except (RuntimeError, TypeError):
                pass
        thread.quit()
        if worker is not None:
            worker.deleteLater()
        if thread.wait(2000):
            thread.deleteLater()
        else:
            # Still inside an inspection, and deleting a running QThread
            # terminates the application: it goes once it has stopped.
            thread.finished.connect(thread.deleteLater)

    def _on_debug_inspection_completed(self, kind: str, report: str) -> None:
        self._debug_busy = False
        stale = (
            not self._debug_mode
            or self._debug_window is None
            or self._debug_active_generation != self._debug_generation
        )
        if not stale:
            if kind == 'measurement':
                self._debug_measurement_summary = '\n'.join(
                    report.splitlines()[:24]
                )
                self._debug_window.set_report(report)
                if self._debug_runtime_lines:
                    self._debug_window.append_report(
                        '\n'.join(self._debug_runtime_lines)
                    )
            else:
                self._debug_window.append_report(report)
                database_summary = [
                    line for line in report.splitlines()
                    if line.startswith((
                        'DATABASE:',
                        '  Assignment:',
                        '  LOAD ',
                        '  Messages:',
                        '  Observed IDs:',
                        '  Unmatched IDs:',
                        'DATABASE STATUS:',
                    ))
                ]
                self._debug_window.append_report(
                    '\n' + '=' * 100 + '\n'
                    'SCREENSHOT SUMMARY - MEASUREMENT + DATABASE\n'
                    + self._debug_measurement_summary
                    + '\n\nDATABASE SUMMARY\n'
                    + '\n'.join(database_summary[:32])
                )
                self._debug_window.set_busy('Database inspection complete.')
        # Pump even when the result was discarded, or the queue stalls here.
        self._start_next_debug_inspection()

    def _on_debug_inspection_failed(self, kind: str, error: str) -> None:
        self._debug_busy = False
        if (
            self._debug_mode
            and self._debug_window is not None
            and self._debug_active_generation == self._debug_generation
        ):
            self._debug_window.append_report(
                f'\nDEBUG INSPECTOR INTERNAL FAILURE ({kind})\n{error}'
            )
            self._debug_window.set_busy(
                'Inspector failed internally; the normal loader remains available.'
            )
        self._start_next_debug_inspection()

    def _append_debug_runtime(self, message: str) -> None:
        if not self._debug_mode or self._debug_window is None:
            return
        self._debug_runtime_lines.append(message)
        # If measurement inspection is still running this is visible now and
        # replayed once after the full report replaces the placeholder.
        self._debug_window.append_report(message)

    def choose_blf(self) -> None:
        """Open any supported measurement file (BLF, ASC, TRC, MF4, MDF, CSV)."""
        # Resetting for a new file under a running load would let the old
        # load's results arrive as the new file's, and start a second load.
        if self._refuse_while_loading('opening another measurement'):
            return
        all_ext = ' '.join(f'*{e}' for e in _MEASUREMENT_SUFFIXES)
        filt = (
            'Measurement Files (*.blf *.asc *.trc *.mf4 *.mdf *.csv);;'
            'Vector BLF (*.blf);;'
            'Vector ASC (*.asc);;'
            'PEAK TRC (*.trc);;'
            'ASAM MDF4 (*.mf4);;'
            'ASAM MDF (*.mdf);;'
            'CSV Signals (*.csv);;'
            f'All supported ({all_ext})'
        )
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open Measurement File', '', filt
        )
        if not path:
            return
        # Refused here rather than at Decode: a BLF with no CAN traffic
        # cannot be decoded by any database, so letting it through would send
        # the user through channel scanning and database assignment before
        # telling them the file was never usable. Nothing has been mutated yet,
        # so the currently loaded measurement survives.
        if not self._accept_measurement_content(path):
            return
        temporary_handoff = (
            self._capture_temporary_plot_configuration()
            or self._temporary_plot_handoff
        )
        self.measurement_path = path
        self.blf_path = path   # keep alias in sync for config
        self._reset_for_new_measurement()
        self._temporary_plot_handoff = temporary_handoff
        needs_dbc = dbc_required_for(path)
        mixed_mdf = has_mixed_mdf_content(path)
        self._log(f'Selected measurement file: {path}')
        if not needs_dbc:
            self._log('Database not required for this format.')
        self._show_mixed_mdf_notice(path, mixed_mdf=mixed_mdf)

        # Lightweight pre-scan: extract channel numbers + arb IDs
        # so the DBC Manager can show real channels before Decode
        self._prescan_cache = None
        self._channel_data_cache = None
        if needs_dbc or mixed_mdf:
            self._update_status('Scanning channels…', 'Reading measurement file header')
            QApplication.processEvents()
            try:
                scan = prescan_measurement(path, progress=self._log)
                if scan:
                    self._prescan_cache = (
                        path, scan.channels, scan.ids_per_channel,
                        scan.lengths_per_channel,
                    )
                    self._log(
                        f'Pre-scan: found {len(scan.channels)} channel(s): '
                        + ", ".join(channel_label(k) for k in scan.channels)
                    )
            except Exception as exc:
                self._log(f'Pre-scan warning: {exc}')

        self._update_measurement_tab()
        self._update_action_states()
        self._update_status(
            'Measurement file selected', self._next_step_message()
        )
        self._queue_measurement_debug_inspection(path)

    def _accept_measurement_content(self, path: str) -> bool:
        """Return whether *path* holds traffic this build can decode.

        Only BLF is checked, and only for the case that otherwise fails
        silently: python-can skips object types it does not model instead of
        rejecting them, so a Vector log made entirely of some other bus loads
        with zero frames and no error at all. CAN and LIN both decode now, so
        this refuses only a log that carries neither.
        """
        if Path(path).suffix.lower() != '.blf':
            return True

        measurement_support.ready()
        from core.readers.blf_content import blf_bus_content
        content = blf_bus_content(path)
        if content.has_can or content.has_lin or content.truncated:
            return True

        self._log(
            f'Refused {Path(path).name}: contains no CAN or LIN frames.'
        )
        QMessageBox.warning(
            self,
            'No decodable bus',
            f"'{Path(path).name}' contains no CAN or LIN frames.\n\n"
            "Vector logs can also carry FlexRay, Ethernet, MOST and other "
            "buses, which this application does not decode.",
        )
        return False

    def _show_mixed_mdf_notice(
        self,
        path: str,
        *,
        mixed_mdf: bool | None = None,
    ) -> None:
        """Explain decoded-first routing once for a mixed MDF measurement."""
        if not self.channel_config.is_empty() or path in self._mixed_mdf_notices_shown:
            return
        if mixed_mdf is None:
            mixed_mdf = has_mixed_mdf_content(path)
        if not mixed_mdf:
            return

        self._mixed_mdf_notices_shown.add(path)
        message = (
            'This MDF file contains both existing decoded signals and raw CAN frames.\n\n'
            'Osvanta Bus Log Analyzer will always list the existing decoded signals first.\n\n'
            'To additionally decode the embedded CAN frames, click Databases and assign '
            'a DBC, ARXML or LDF file. On the next Decode, the analyzer will list both the '
            'existing decoded signals and the database-decoded CAN signals, and the Trace '
            'will show the raw frames.'
        )
        self._log(
            'Mixed MDF detected: existing decoded signals have priority; configure a '
            'DBC/ARXML to append decoded raw-CAN signals and enable the Trace.'
        )
        QMessageBox.information(self, 'Mixed MDF content detected', message)

    @staticmethod
    def _settings_folder() -> Path:
        """The user's settings folder: see gui.app_data."""
        return app_data.folder()

    # ── What the open measurement is ──────────────────────────────────────

    def _measurement_file(self) -> str | None:
        return self.measurement_path or self.blf_path or None

    def _read_measurement_info(self):
        from core.measurement_info import read_file_info
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return read_file_info(self._measurement_file())
        finally:
            QApplication.restoreOverrideCursor()

    def show_measurement_info(self) -> None:
        """File ▸ Measurement info."""
        from gui.measurement_info import MeasurementInfoDialog
        if not self._measurement_file():
            QMessageBox.information(self, 'Measurement info', 'Open a measurement first.')
            return
        try:
            info = self._read_measurement_info()
        except OSError as exc:
            QMessageBox.warning(self, 'Measurement info', f'The file cannot be read: {exc}')
            return
        _let_go(getattr(self, '_info_dialog', None))
        self._info_dialog = MeasurementInfoDialog(info, self.store, self.channel_config, self)
        self._info_dialog.show()

    def show_signal_properties(self, key: str) -> None:
        """Right-click a signal ▸ Properties: its definition, read-only."""
        from core.signal_properties import describe_signal
        from gui.signal_properties_dialog import SignalPropertiesDialog
        calculated = self.calculated_signals.definition(key)
        if calculated is not None:
            series = self.calculated_signals.cached_series(key)
        else:
            series = self.store.get_series(key) if self.store is not None else None
        # A database not yet read for this measurement is read now.
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            properties = describe_signal(key, series, self.channel_config, calculated)
        finally:
            QApplication.restoreOverrideCursor()
        _let_go(getattr(self, '_properties_dialog', None))
        self._properties_dialog = SignalPropertiesDialog(properties, self)
        self._properties_dialog.show()

    def _raw_format_of(self, key: str, series):
        """The signal table's Hex column: how *key*'s raw value sits on the
        bus, from the database Properties reads; None for a calculated signal
        or one no database defines."""
        from core.signal_properties import raw_format
        if self.calculated_signals.definition(key) is not None:
            return None
        return raw_format(series, self.channel_config)

    def _toggle_measurement_events(self, on: bool) -> None:
        """Plot menu ▸ Show measurement events: read them from the file.
        They are the measurement's, so every tab shows them, or none does."""
        if not on:
            for panel in self.plot_tabs.panels():
                self._show_events_in(panel, False, panel.events())
            return
        path = self._measurement_file()
        events = []
        if path and Path(path).suffix.lower() in ('.mf4', '.mdf', '.dat'):
            try:
                events = self._read_measurement_info().events
            except OSError:
                events = []
        base = float(getattr(self.store, 'base_ts', 0.0) or 0.0) if self.store else 0.0
        for panel in self.plot_tabs.panels():
            self._show_events_in(panel, True, [(e.time_s - base, e.name) for e in events])
        if not events:
            QMessageBox.information(
                self, 'No measurement events',
                'This measurement holds no events. Events are stored in MF4 and MDF files.')

    @staticmethod
    def _show_events_in(panel: PlotPanel, on: bool, events: list) -> None:
        """Tick or untick a tab's "Show measurement events", without it asking
        for them again, and give it the events."""
        action = panel.events_action
        was_blocked = action.blockSignals(True)
        action.setChecked(bool(on))
        action.blockSignals(was_blocked)
        panel.set_events(events)

    def show_converter(self) -> None:
        """Tools ▸ Convert files."""
        from gui.converter_dialog import ConverterDialog
        dialog = getattr(self, '_converter_dialog', None)
        if dialog is None:
            dialog = self._converter_dialog = ConverterDialog(
                self, settings_path=self._user_settings_path)
            source = self._measurement_file()
            if source:
                dialog.set_inputs([Path(source)])
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _saved_column_choices(self) -> dict:
        """The signal table's columns as the user last chose them, less
        what an earlier release's defaults put there
        (gui.plot_widget.saved_column_choices)."""
        return saved_column_choices(
            read_setting(self._user_settings_path, 'signal_table_columns', {}))

    def _save_column_choices(self, choices: dict) -> None:
        # Every tab's signal table has the same columns. A tab that already
        # has them says nothing, so this ends with the last tab.
        for panel in self.plot_tabs.panels():
            panel.set_column_choices(choices)
        try:
            write_setting(self._user_settings_path, 'signal_table_columns',
                          {**choices, COLUMN_CHOICES_VERSION_KEY: COLUMN_CHOICES_VERSION})
        except OSError as exc:
            self._log(f'Settings save warning: {exc}')

    def _save_plot_tag(self, tag: PlotTag) -> None:
        # One tag, under every tab's table.
        self._plot_tag = tag
        for panel in self.plot_tabs.panels():
            panel.set_tag(tag)
        try:
            save_plot_tag(self._user_settings_path, tag)
        except OSError as exc:
            self._log(f'Tag save warning: {exc}')

    def _saved_tabs(self) -> list[dict]:
        """Every tab, as a configuration keeps it."""
        return [describe_tab(panel, name)
                for panel, name in zip(self.plot_tabs.panels(), self.plot_tabs.names())]

    def _capture_temporary_plot_configuration(self) -> dict | None:
        """Persist every tab's plot-only setup for the next measurement."""
        tabs = self._saved_tabs()
        if not any(tab['signals'] for tab in tabs):
            return None
        config = {
            'type': 'canscope_temporary_plot_config',
            # v2 added 'line_style', v3 the tabs, each a plot of v2's kind.
            # Readers take a v2 plot for the tab on screen.
            'version': 3,
            'tabs': tabs,
            'current_tab': self.plot_tabs.bar.currentIndex(),
        }
        try:
            self._temporary_plot_config_path.write_text(
                json.dumps(config, indent=2),
                encoding='utf-8',
            )
            self._log(
                f'Saved temporary plot configuration: '
                f'{self._temporary_plot_config_path}'
            )
        except Exception as exc:
            self._log(f'Temporary plot configuration save warning: {exc}')
        return config

    def _arm_temporary_plot_handoff(self) -> None:
        """Queue the tabs kept from the last measurement for post-decode restore."""
        data = self._temporary_plot_handoff
        if not data:
            return
        self._pending_tabs = SavedTabs.from_handoff(data)
        self._set_up_saved_tabs(self._pending_tabs)

    def _tab_positions(self, saved: SavedTabs) -> list[int]:
        """Which window tab each saved tab goes to: the same place, or the tab
        on screen for a plot saved before tabs."""
        if saved.single_plot:
            return [self.plot_tabs.bar.currentIndex()]
        return list(range(len(saved.tabs)))

    def _set_up_saved_tabs(self, saved: SavedTabs) -> None:
        """Give the window the saved tabs, before their signals: as many tabs,
        each with its name, plot mode, data points, cursors and line styles."""
        shown = self.plot_tabs.bar.currentIndex()
        with self._tabs_each_on_their_own():
            while self.plot_tabs.count() < len(saved.tabs):
                self.plot_tabs.add_tab()
            positions = self._tab_positions(saved)
            for index, tab in zip(positions, saved.tabs):
                self.plot_tabs.bar.setCurrentIndex(index)
                if not saved.single_plot and str(tab.get('name') or '').strip():
                    self.plot_tabs.bar.setTabText(
                        index, str(tab['name']).strip()[:MAX_NAME_LENGTH])
                self._apply_tab_settings(tab)
                # Held by the panel, which applies each as its series is added.
                self.plot_panel.set_pending_line_styles({
                    str(entry['key']): str(entry['line_style'])
                    for entry in signal_entries(tab) if entry.get('line_style')
                })
            self.plot_tabs.bar.setCurrentIndex(
                shown if saved.single_plot or saved.carried_over else saved.current)
        if saved.synchronized is not None:
            self.btn_sync_tabs.setChecked(saved.synchronized)

    def _plot_saved_tabs(self, saved: SavedTabs) -> None:
        """Plot each saved tab's signals in its tab, as they looked, and show
        the tab that was on screen. A configuration's tabs replace the window's:
        empty tabs past them are closed."""
        positions = self._tab_positions(saved)
        shown = (positions[0] if saved.single_plot
                 else self.plot_tabs.bar.currentIndex())
        with self._tabs_each_on_their_own():
            for index, tab in zip(positions, saved.tabs):
                self.plot_tabs.bar.setCurrentIndex(index)
                self._plot_saved_signals(tab)
            if not saved.single_plot and not saved.carried_over:
                for index in reversed(range(len(saved.tabs), self.plot_tabs.count())):
                    if not self.plot_tabs.panels()[index].plotted_keys():
                        self.plot_tabs.close_tab(index)
            self.plot_tabs.bar.setCurrentIndex(min(shown, self.plot_tabs.count() - 1))
        self._open_saved_trace(saved)

    @contextmanager
    def _tabs_each_on_their_own(self):
        """Tabs set up one after another keep their own time and cursors."""
        synchronized = self.plot_tabs.synchronized
        self.plot_tabs.set_synchronized(False)
        try:
            yield
        finally:
            self.plot_tabs.set_synchronized(synchronized)

    def _apply_tab_settings(self, tab: dict) -> None:
        """Set the tab on screen to a saved tab's plot mode, data points and
        cursors; settings the tab does not name stay as they are."""
        if tab.get('plot_type') is not None:
            self._set_plot_type(str(tab['plot_type']))
        if 'show_data_points' in tab:
            self.btn_points.setChecked(bool(tab['show_data_points']))
        if 'hide_plot_lines' in tab:
            self.btn_hide_line.setChecked(
                bool(tab['hide_plot_lines']) and self.btn_points.isChecked())
        if 'cursor1' in tab:
            self.btn_cursor1.setChecked(bool(tab['cursor1']))
        if 'cursor2' in tab:
            self.btn_cursor2.setChecked(bool(tab['cursor2']))
        # XY views: each its own since the panels; before them a tab had one.
        if isinstance(tab.get('xy_views'), list):
            self.plot_panel.set_xy_views_state(tab['xy_views'])
        elif isinstance(tab.get('xy'), dict):
            self.plot_panel.set_xy_state(tab['xy'])
        if isinstance(tab.get('plot_name'), str):
            self.plot_panel.set_plot_name(tab['plot_name'])
        if isinstance(tab.get('panels'), dict):
            self.plot_panel.restore_panels(tab['panels'])
            self._show_plot_tab(self.plot_panel)

    def _plot_saved_signals(self, tab: dict) -> None:
        """Plot a saved tab's signals in the tab on screen, with their look.

        A generated signal not calculated yet is plotted, in this tab and with
        that look, once it is.
        """
        entries = signal_entries(tab)
        panel = self.plot_panel
        for entry in entries:
            key = str(entry['key'])
            if self.calculated_signals.contains_key(key) and key not in panel._items:
                self._keep_generated_look(key, entry)
        # Coloured as they are added: one colour at a time afterwards
        # refreshed the table, the Table view and the markers once per signal,
        # 4 of the 8 s that ten saved tabs took to load.
        panel.set_pending_colors({
            str(entry['key']): str(entry['color'])
            for entry in entries if entry.get('color') and str(entry['key']) not in panel._items
        })
        self.add_signals_to_plot([str(entry['key']) for entry in entries])
        needs_rebuild = False
        for entry in entries:
            key = str(entry['key'])
            plotted = panel._items.get(key)
            if plotted is None:
                continue
            self._drop_generated_look(key)
            if entry.get('color') and plotted.color != str(entry['color']):
                panel.set_series_color(key, str(entry['color']))
            # Already plotted, so the panel's queue never saw it.
            if entry.get('line_style'):
                panel.set_series_line_style(key, str(entry['line_style']))
            # Only a change needs the tab rebuilt a second time.
            for name, value in (
                    ('visible', bool(entry['visible']) if 'visible' in entry else None),
                    ('group', str(entry['group']) if entry.get('group') else None),
                    ('axis_visible',
                     bool(entry['axis_visible']) if 'axis_visible' in entry else None),
                    ('own_axis', bool(entry['own_axis']) if 'own_axis' in entry else None),
                    ('multistack_id',
                     int(entry['multistack_id']) if 'multistack_id' in entry else None),
                    ('show_as', str(entry['show_as'])
                     if entry.get('show_as') in ('lane', 'line') else None)):
                if value is not None and getattr(plotted, name) != value:
                    setattr(plotted, name, value)
                    needs_rebuild = True
        if needs_rebuild:
            panel._rebuild_curves(preserve_selection=False)

    def _keep_generated_look(self, key: str, entry: dict) -> None:
        if entry.get('color'):
            self._pending_plot_colors[key] = str(entry['color'])
        if 'visible' in entry:
            self._pending_plot_visible[key] = bool(entry['visible'])
        if entry.get('group'):
            self._pending_plot_groups[key] = str(entry['group'])
        if 'axis_visible' in entry:
            self._pending_plot_axis_visible[key] = bool(entry['axis_visible'])
        if 'own_axis' in entry:
            self._pending_plot_own_axis[key] = bool(entry['own_axis'])
        if 'multistack_id' in entry:
            self._pending_plot_multistack[key] = int(entry['multistack_id'])

    def _pending_generated_looks(self) -> tuple[dict, ...]:
        return (self._pending_plot_colors, self._pending_plot_visible,
                self._pending_plot_groups, self._pending_plot_axis_visible,
                self._pending_plot_own_axis, self._pending_plot_multistack)

    def _drop_generated_look(self, key: str) -> None:
        for looks in self._pending_generated_looks():
            looks.pop(key, None)

    def _clear_pending_generated_looks(self) -> None:
        for looks in self._pending_generated_looks():
            looks.clear()

    def _set_plot_type(self, mode: str) -> None:
        """Switch the tab on screen to a plot mode a configuration names."""
        if mode not in PLOT_TYPES:
            mode = 'normal'
        if mode == 'multistack':
            self.btn_multi_axis.setChecked(False)
            self.btn_stacked.setChecked(False)
            self.btn_multistack.setChecked(True)
        elif mode == 'stacked':
            self.btn_multi_axis.setChecked(False)
            self.btn_multistack.setChecked(False)
            self.btn_stacked.setChecked(True)
        elif mode == 'multi_axis':
            self.btn_stacked.setChecked(False)
            self.btn_multistack.setChecked(False)
            self.btn_multi_axis.setChecked(True)
        else:
            self.btn_stacked.setChecked(False)
            self.btn_multistack.setChecked(False)
            self.btn_multi_axis.setChecked(False)

    def _clear_plot_tabs(self, measurement_path: str | None) -> None:
        """Empty every tab, for the measurement at measurement_path."""
        self._plotted_file = measurement_path
        self._calc_redraw_panels = []
        self._calc_plot_targets = {}
        for panel in self.plot_tabs.panels():
            panel.clear_all()
            panel.discard_undo_history()
            panel.set_measurement_file(measurement_path)
        # Another measurement's time means nothing for this one.
        self.plot_tabs.forget_shared_time()

    def _release_store(self) -> None:
        """Drop the decoded measurement and close its files: the measurement
        its signals read, and the temporary ones of its samples and of the
        CAN Trace."""
        self._close_trace_window()
        store, self.store = self.store, None
        for panel in self.plot_tabs.panels():
            panel.refresh_decoded()     # GPS tracks let go of its signals
        close = getattr(store, 'close', None)
        if close is not None:
            close()
        frames = getattr(store, 'raw_frame_store', None)
        if frames is not None:
            frames.close()
        # The repaired copy of a damaged MF4 whose Decode failed stayed in the
        # temp folder until the next start: a whole copy of the measurement
        # (break test, November 2026). Only on Windows, which refuses to
        # delete a copy another running window still reads.
        if sys.platform == 'win32':
            remove_leftover_recovery_copies()

    def _close_trace_window(self) -> None:
        """Close the Trace window and let it go. Closed, it is still this
        window's child, and the frames it shows kept the measurement's
        temporary files on disk until the application ended: 6 GB for a
        3 GB BLF."""
        dialog, self._raw_frame_dialog = self._raw_frame_dialog, None
        if dialog is None:
            return
        # Out of the tab it is a panel of.
        for panel in self.plot_tabs.panels():
            if panel.panels.panel('trace') is not None:
                panel.panels.remove('trace')
        try:
            self.plotCursor1Moved.disconnect(dialog.follow_time)
        except (RuntimeError, TypeError):
            pass
        dialog.close()
        dialog.deleteLater()

    def _reset_for_new_measurement(self) -> None:
        """Remove decoded and plotted state belonging to the previous file."""
        self._clear_plot_tabs(None)
        self._set_markers([])     # they mark times of the previous file
        self.signal_tree.set_payload({})
        self.signal_tree.set_generated_signals([])
        self.calculated_signals.invalidate_cache()
        self._calc_queue.clear()
        self._finding_plot_keys.clear()
        self._pending_tabs = None
        self._clear_pending_generated_looks()
        self._release_store()
        self.diagnostics_box.clear()
        self._update_measurement_tab(
            frames='0', decoded='0', samples='0', channels='0'
        )

    def _collect_channel_data(
        self,
        *,
        full_scan: bool = False,
    ) -> tuple[list[int], dict[int, set[int]]]:
        """
        Collect CAN channel numbers and per-channel arbitration ID sets
        for the Database Manager.

        Normal dialog opening reuses the lightweight pre-scan cache so a large
        decoded BLF/ASC is never walked merely to display the dialog. An
        explicit Refresh Match requests ``full_scan=True``; that full summary
        is computed in bounded NumPy chunks and cached for later refreshes.
        """
        cached_path = None
        cached_chs: list[BusChannel] = []
        cached_ids: dict[BusChannel, set[int]] = {}
        if self._prescan_cache is not None:
            cached_path, cached_chs, cached_ids, _lengths = self._prescan_cache

        rfs = getattr(self.store, 'raw_frame_store', None) if self.store else None
        raw_count = len(rfs) if rfs is not None else 0
        cache_key = None
        if raw_count > 0:
            cache_key = (
                self.measurement_path,
                id(self.store),
                id(rfs),
                raw_count,
            )
            if (
                self._channel_data_cache is not None
                and self._channel_data_cache[0] == cache_key
            ):
                _, channels_in_file, ids_per_channel = self._channel_data_cache
                return (
                    list(channels_in_file),
                    {ch: set(ids) for ch, ids in ids_per_channel.items()},
                )

        if cached_path == self.measurement_path and not full_scan:
            return (
                list(cached_chs),
                {ch: set(ids) for ch, ids in cached_ids.items()},
            )

        # Config-driven loads may not have a pre-scan cache. Opening the
        # dialog must still remain O(number of channels), never O(frames).
        # The user can request complete ID coverage with Refresh Match.
        if not full_scan:
            channels = (
                {ch for ch in self.store.channels if ch is not None}
                if self.store is not None else set()
            )
            return sorted(channels, key=sort_key), {}

        if raw_count > 0:
            import numpy as np
            from core.raw_frame_store import FLAG_LIN
            chs  = np.frombuffer(rfs.channels, dtype=np.uint8)
            aids = np.frombuffer(rfs.arb_ids,  dtype=np.uint32)
            flgs = np.frombuffer(rfs.flags,    dtype=np.uint8)
            ids_per_channel: dict[BusChannel, set[int]] = {}

            # Packing (bus, channel, frame ID) into uint64 lets np.unique do
            # the per-frame reduction in C. Chunking bounds temporary memory
            # even when the store contains tens of millions of frames. The bus
            # bit has to travel with the channel or CAN 1 and LIN 1 would be
            # reduced together and their frame IDs would merge.
            chunk_size = 500_000
            for start in range(0, len(chs), chunk_size):
                stop = min(start + chunk_size, len(chs))
                chunk_channels = chs[start:stop]
                chunk_is_lin = (flgs[start:stop] & np.uint8(FLAG_LIN)) != 0
                packed = aids[start:stop].astype(np.uint64, copy=True)
                packed |= chunk_channels.astype(np.uint64) << np.uint64(32)
                packed |= chunk_is_lin.astype(np.uint64) << np.uint64(40)
                for packed_value in np.unique(packed):
                    value = int(packed_value)
                    channel = (value >> 32) & 0xFF
                    if channel == 255:
                        continue
                    bus = BusType.LIN if (value >> 40) & 1 else BusType.CAN
                    ids_per_channel.setdefault((bus, channel), set()).add(
                        value & 0xFFFF_FFFF
                    )

            channels_in_file = sorted(ids_per_channel, key=sort_key)
            assert cache_key is not None
            self._channel_data_cache = (
                cache_key,
                list(channels_in_file),
                {ch: set(ids) for ch, ids in ids_per_channel.items()},
            )
            return channels_in_file, ids_per_channel

        # Native one-pass MDF has no RawFrameStore. Preserve the pre-scan IDs
        # and merge in any channels discovered from decoded signals.
        channels = set(cached_chs if cached_path == self.measurement_path else [])
        ids_per_channel = (
            {ch: set(ids) for ch, ids in cached_ids.items()}
            if cached_path == self.measurement_path else {}
        )
        if self.store is not None:
            channels.update(ch for ch in self.store.channels if ch is not None)
        return sorted(channels, key=sort_key), ids_per_channel

    def _prescan_lengths(self) -> dict[BusChannel, dict[int, int]]:
        """Observed frame lengths for the loaded measurement, if scanned.

        Only the pre-scan collects these; the RawFrameStore summary does
        not carry a length column. That is enough — LIN clusters cycle a
        handful of frames, so every length is seen long before the
        pre-scan limit, and an empty result simply falls back to matching
        on frame IDs alone.
        """
        if (
            self._prescan_cache is not None
            and self._prescan_cache[0] == self.measurement_path
        ):
            return self._prescan_cache[3]
        return {}

    def choose_dbc(self) -> None:
        """Open the DBC Manager dialog to assign DBCs to channels."""
        channels_in_file, ids_per_channel = self._collect_channel_data()

        dlg = DBCManagerDialog(
            channel_config   = self.channel_config,
            channels_in_file = channels_in_file,
            ids_per_channel  = ids_per_channel,
            parent           = self,
            data_provider    = lambda: self._collect_channel_data(full_scan=True),
            lengths_per_channel = self._prescan_lengths(),
        )
        if dlg.exec() != DBCManagerDialog.DialogCode.Accepted:
            return

        self.channel_config = dlg.result_config()
        paths = self.channel_config.all_dbc_paths()
        self.dbc_path = paths[0] if paths else None
        self._log(self.channel_config.summary())
        self._update_measurement_tab()
        self._update_action_states()
        self._update_status('Database configured', self._next_step_message())
        self._queue_database_debug_inspection()

        # The dialog already tried to read every database for its match bars
        # and degraded to "can't read database" on failure. Surface the ones
        # that actually ended up assigned.
        broken = {
            path: message
            for path, message in dlg.load_errors().items()
            if path in set(self.channel_config.all_dbc_paths())
        }
        # Advisory: an LDF on a CAN channel is almost certainly a
        # misassignment. It is reported, not blocked.
        for warning in dlg.compatibility_warnings():
            self._log(f'WARNING: {warning}')
            QMessageBox.warning(self, 'Database / bus mismatch', warning)

        if broken:
            names = ', '.join(Path(path).name for path in broken)
            self._log(f'ERROR: database could not be read: {names}')
            self._auto_launch_debug(
                f'Database failed to load: {names}',
                '\n'.join(
                    f'{Path(path).name}: {message}'
                    for path, message in broken.items()
                ),
            )

    def _toggle_multi_axis(self, checked: bool) -> None:
        if checked:
            self.btn_stacked.setChecked(False)   # mutually exclusive
            self.btn_multistack.setChecked(False)
        self.plot_panel.set_multi_axis(checked)
        self._show_layout_name()
        self._update_status('Plot mode updated', 'Continue plotting or fit the view')

    def _toggle_stacked(self, checked: bool) -> None:
        if checked:
            self.btn_multi_axis.setChecked(False)  # mutually exclusive
            self.btn_multistack.setChecked(False)
        self.plot_panel.set_stacked(checked)
        self._show_layout_name()
        self._update_status('Plot mode updated', 'Continue plotting or fit the view')

    def _toggle_multistack(self, checked: bool) -> None:
        if checked:
            self.btn_multi_axis.setChecked(False)
            self.btn_stacked.setChecked(False)
        self.plot_panel.set_multistack(checked)
        self._show_layout_name()
        self._update_status('Plot mode updated', 'Drag signals into a stack to overlay them')

    # ── The plot toolbar's menus ──────────────────────────────────────────

    def _show_layout_name(self) -> None:
        """The layout picker names the layout of the tab on screen."""
        self.btn_layout.setText(LAYOUT_NAMES[plot_type(self.plot_panel)] + MENU_MARK)

    def _fill_layout_menu(self, menu: QMenu) -> None:
        current = plot_type(self.plot_panel)
        for mode, name, tip in LAYOUTS:
            action = menu.addAction(name, lambda *_, mode=mode: self._set_plot_type(mode))
            action.setCheckable(True)
            action.setChecked(mode == current)
            action.setToolTip(tip)

    def _fill_markers_menu(self, menu: QMenu) -> None:
        # The key is named, not bound: M is the window's own shortcut.
        add = menu.addAction('Add marker at Cursor 1\tM', self._shortcut_add_marker)
        add.setEnabled(self.btn_cursor1.isChecked())
        add.setToolTip('' if add.isEnabled() else 'Switch Cursor 1 on first')
        menu.addSeparator()
        panel = self.plot_panel
        if not panel.markers():
            menu.addAction('Delete markers').setEnabled(False)
            return
        delete_all = menu.addAction(f'Delete all markers ({len(panel.markers())})',
                                    lambda *_: panel.remove_all_markers())
        menu.addSeparator()

        def delete(marker) -> None:
            panel.remove_marker(marker)
            left = len(panel.markers())
            delete_all.setText(f'Delete all markers ({left})' if left else 'Delete markers')
            delete_all.setEnabled(bool(left))

        # A row per marker goes to it, as Go to marker does; its bin deletes
        # it, and the menu stays open on the rest (gui.bin_menu).
        for marker in panel.markers():
            row = menu.addAction(f'{marker.name}  ·  {marker.time:.3f} s',
                                 lambda *_, m=marker: panel.go_to_marker(m))
            row.setToolTip(f'Go to {marker.name}')
            if isinstance(menu, BinMenu):
                menu.add_bin(row, lambda m=marker: delete(m), f'Delete {marker.name}')

    def _fill_display_menu(self, menu: QMenu) -> None:
        step = self.plot_panel.step_lines()
        for text, is_step, tip in (
                ('Step lines', True, 'Each value held until the next sample (S)'),
                ('Straight lines', False, 'Straight lines between the samples (S)')):
            action = menu.addAction(text, lambda *_, is_step=is_step:
                                    self._set_step_lines(is_step))
            action.setCheckable(True)
            action.setChecked(step == is_step)
            action.setToolTip(tip)
        menu.addSeparator()
        points = menu.addAction('Show data points', lambda *_: self.btn_points.toggle())
        points.setCheckable(True)
        points.setChecked(self.btn_points.isChecked())
        hide = menu.addAction('Hide lines', lambda *_: self.btn_hide_line.toggle())
        hide.setCheckable(True)
        hide.setChecked(self.btn_hide_line.isChecked())
        hide.setEnabled(self.btn_hide_line.isEnabled())
        hide.setToolTip('The data points only, once they are shown')

    def _fill_more_menu(self, menu: QMenu) -> None:
        clear = menu.addAction(plot_icon('clear_plot'), 'Clear Plot', self.clear_plot)
        clear.setEnabled(self.btn_clear_plot.isEnabled())
        clear.setToolTip('Remove every signal from the plot. Undo (Ctrl+Z) brings them back.')

    # ── Panels: the views beside the plot (gui.panel_area) ────────────────

    #: What Views ▾ offers to add, by kind: its text and tooltip.
    _ADD_VIEWS = (
        ('scatter', 'Add XY plot', 'One plotted signal against another, a point per sample, '
                                   'coloured by a third if you choose one'),
        ('histogram', 'Add histogram', 'How long one signal spent at each value'),
        ('residency', 'Add residency map', 'How long two signals spent together in each '
                                           'cell of a grid: a load collective'),
        ('track', 'Add GPS track', 'Where the vehicle was: the route from the GPS '
                                   'latitude and longitude, linked to the cursors'),
    )

    def _fill_views_menu(self, menu: QMenu) -> None:
        """The views a tab can show beside its plot, each ticked while it is
        open in the tab on screen; XY plots, histograms and residency maps,
        as many as wanted, each its own panel."""
        panel = self.plot_panel
        area = panel.panels
        table = menu.addAction('Table', lambda *_: self.btn_table.toggle())
        table.setCheckable(True)
        table.setChecked(self.btn_table.isChecked())
        table.setToolTip('The plotted signals as a table, a row per sample time')
        views = panel.xy_views()
        if views:
            menu.addSeparator()
        for key in views:
            action = menu.addAction(area.title(key),
                                    lambda *_, key=key: self._toggle_xy_view(key))
            action.setCheckable(True)
            action.setChecked(area.is_open(key))
            if isinstance(menu, BinMenu):
                menu.add_bin(action, lambda key=key: self._delete_xy_view(key),
                             f'Delete {area.title(key)}')
        menu.addSeparator()
        for kind, text, tip in self._ADD_VIEWS:
            action = menu.addAction(text, lambda *_, kind=kind: panel.add_xy_view(kind))
            action.setToolTip(tip)
        menu.addSeparator()
        trace_here = area.is_open('trace')
        trace = menu.addAction('CAN Trace	Ctrl+Shift+R', self._toggle_trace_panel)
        trace.setCheckable(True)
        trace.setChecked(trace_here)
        trace.setEnabled(self._act_can_trace.isEnabled() or trace_here)
        trace.setToolTip(self._act_can_trace.toolTip())
        menu.addSeparator()
        reopen = menu.addAction('', self._reopen_panel)
        self._name_reopen(reopen)
        self._views_reopen = reopen

    def _name_reopen(self, reopen: QAction) -> None:
        """Views ▾'s Reopen, named after the panel it reopens."""
        area = self.plot_panel.panels
        closed = [key for key in area.closed_keys() if area.panel(key) is not None]
        reopen.setText(f'Reopen {area.title(closed[-1])}	Ctrl+Shift+T' if closed
                       else 'Reopen closed panel')
        reopen.setEnabled(bool(closed))

    def _delete_xy_view(self, key: str) -> None:
        """A view deleted by its bin in Views ▾: the menu stays open, and its
        Reopen names a panel still there."""
        self.plot_panel.delete_xy_view(key)
        reopen = getattr(self, '_views_reopen', None)
        try:
            if reopen is not None:
                self._name_reopen(reopen)
        except RuntimeError:
            pass                      # its menu has gone

    def _toggle_xy_view(self, key: str) -> None:
        panel = self.plot_panel
        if panel.panels.is_open(key):
            panel.panels.close_panel(key)
        else:
            panel.open_xy_view(key)

    def _toggle_trace_panel(self) -> None:
        area = self.plot_panel.panels
        if area.is_open('trace'):
            area.close_panel('trace')
        else:
            self.show_raw_frames()

    def _focused_panel_key(self) -> str:
        return self.plot_panel.panels.focused_key() or 'plot'

    def _toggle_panel_maximised(self) -> None:
        self.plot_panel.panels.maximise(self._focused_panel_key())
        self._update_escape()

    def _close_focused_panel(self) -> None:
        self.plot_panel.panels.close_panel(self._focused_panel_key(), user=True)

    def _reopen_panel(self) -> None:
        """Open the panel of the tab on screen closed last, where it was."""
        area = self.plot_panel.panels
        closed = area.closed_keys()
        if not closed:
            return
        key = closed[-1]
        if key == 'table':
            self.btn_table.setChecked(True)
        elif key == 'trace':
            self.show_raw_frames()
        else:
            area.reopen_last()

    def _on_panel_closed(self, panel: PlotPanel, key: str) -> None:
        """A panel closed by its ✕, its menu or Ctrl+F4: the buttons that
        hold its state follow. A closed Trace stays, with its search and
        place, to open again; the next measurement lets it go."""
        if panel is self.plot_panel:
            self._show_plot_tab(panel)

    def _on_tab_closing(self, panel: PlotPanel) -> None:
        """The CAN Trace goes with the tab it is a panel of."""
        if panel.panels.panel('trace') is not None:
            self._close_trace_window()

    def _panels_changed(self) -> None:
        self._update_escape()

    def _escape(self) -> None:
        if self.btn_zoom_rect.isChecked():
            self.btn_zoom_rect.setChecked(False)
        elif self.plot_panel.panels.maximised() is not None:
            self.plot_panel.panels.restore()
        elif self.plot_panel.time_spans():
            self.plot_panel.clear_time_spans()
        self._update_escape()

    def _update_escape(self) -> None:
        if not hasattr(self, '_esc_rect_zoom'):
            return
        self._esc_rect_zoom.setEnabled(
            self.btn_zoom_rect.isChecked()
            or self.plot_panel.panels.maximised() is not None
            or bool(self.plot_panel.time_spans()))

    def _window_title_for(self, panel: PlotPanel, title: str) -> str:
        """A panel's own window names its plot tab too."""
        for each, name in zip(self.plot_tabs.panels(), self.plot_tabs.names()):
            if each is panel:
                return f'{name} · {title}'
        return title

    def _toggle_rect_zoom(self, checked: bool) -> None:
        for panel in self.plot_tabs.panels():     # it stays on from tab to tab
            panel.set_rect_zoom(checked)
        self._update_escape()
        if checked:
            # No longer than the other hints: the status bar widens the window
            # to show the whole text.
            self._update_status('Rectangle Zoom on',
                                'Drag to zoom in, Shift+drag to zoom out, double-click for all; '
                                'Esc to leave')
        else:
            self._update_status('Rectangle Zoom off',
                                'Drag the plot to pan; F fits the whole recording')

    def _toggle_cursor1(self, checked: bool) -> None:
        self.plot_panel.set_cursor1_enabled(checked)
        self._update_status('Cursor 1 updated',
                            'Click the plot or drag the C1 line to measure')

    def _place_cursor1(self, x: float) -> None:
        """A click on the plot puts Cursor 1 there, switching it on first."""
        if not self.btn_cursor1.isChecked():
            self.btn_cursor1.setChecked(True)
        self.plot_panel.move_cursor1(x)
        self._update_status(f'Cursor 1 at t={x:.4f} s',
                            'Click the plot or drag the C1 line to measure')

    def _toggle_cursor2(self, checked: bool) -> None:
        self.plot_panel.set_cursor2_enabled(checked)
        self._update_status('Cursor 2 updated',
                            'Shift+click the plot or drag the C2 line to measure')

    def _place_cursor2(self, x: float) -> None:
        """A Shift+click on the plot puts Cursor 2 there, switching it on first."""
        if not self.btn_cursor2.isChecked():
            self.btn_cursor2.setChecked(True)
        self.plot_panel.move_cursor2(x)
        self._update_status(f'Cursor 2 at t={x:.4f} s',
                            'Shift+click the plot or drag the C2 line to measure')

    def _shortcut_change_signal_color(self) -> None:
        key = self.plot_panel._current_key
        if not key or key not in self.plot_panel._items:
            keys = self.plot_panel.selected_keys()
            key = keys[0] if keys else None
        if key:
            self.plot_panel._choose_color_for_key(str(key))

    def _shortcut_add_marker(self) -> None:
        if self.plot_panel.add_marker_at_cursor1() is None:
            self._update_status('No marker added', 'Turn Cursor 1 on: M adds a marker where it is')

    def _shortcut_toggle_cursors(self) -> None:
        both_on = self.btn_cursor1.isChecked() and self.btn_cursor2.isChecked()
        target = not both_on
        self.btn_cursor1.setChecked(target)
        self.btn_cursor2.setChecked(target)

    def show_raw_frames(self) -> None:
        rfs = getattr(self.store, 'raw_frame_store', None) if self.store else None
        if not rfs or len(rfs) == 0:
            reason = getattr(
                self.store,
                'raw_trace_unavailable_reason',
                'This measurement does not contain raw CAN frame records.',
            ) if self.store else 'Load a measurement file first.'
            QMessageBox.information(self, 'Trace unavailable', reason)
            return
        self._open_trace(self.plot_panel, rfs)

    def _open_trace(self, tab: PlotPanel, rfs) -> None:
        """Show the CAN Trace as a panel of a tab: where it was in that tab,
        else along the tab's foot."""
        area = tab.panels
        dialog = self._raw_frame_dialog
        if dialog is not None and area.panel('trace') is not None:
            # Already in this tab: open it again if closed, and bring it up.
            area.open_panel('trace')
            if area.is_floating('trace'):
                dialog.window().raise_()
                dialog.window().activateWindow()
            return
        if dialog is not None:
            # One Trace for the window: it moves to the tab on screen, with
            # its search, filter and place in the frames.
            for panel in self.plot_tabs.panels():
                if panel.panels.panel('trace') is not None:
                    panel.panels.remove('trace')
        else:
            dialog = RawFrameDialog(rfs, None, settings_path=self._user_settings_path)
            # A panel of the tab, not a window of its own (gui.panel_area).
            dialog.setWindowFlags(Qt.WindowType.Widget)
            # Picking a frame places a cursor there; Cursor 1 brings its frame into view.
            dialog.timeClicked.connect(self._place_cursor1)
            dialog.cursor2Requested.connect(self._place_cursor2)
            self.plotCursor1Moved.connect(dialog.follow_time)
            self._raw_frame_dialog = dialog
        area.add('trace', dialog, 'CAN Trace', home={'edge': 'bottom', 'share': 0.38},
                 name_label=dialog.name_label, header=dialog.header)
        area.open_panel('trace')
        if tab._cursor1_enabled:
            dialog.follow_time(tab.v_line.value())
        dialog.search_edit.setFocus()

    def _open_saved_trace(self, saved: SavedTabs) -> None:
        """Open the CAN Trace where a configuration's tab had it, once the
        measurement is decoded: in the first tab whose panels name it."""
        rfs = getattr(self.store, 'raw_frame_store', None) if self.store else None
        if not rfs or len(rfs) == 0:
            return
        panels = self.plot_tabs.panels()
        for index, tab in zip(self._tab_positions(saved), saved.tabs):
            if 0 <= index < len(panels) and 'trace' in layout_keys(tab.get('panels')):
                self._open_trace(panels[index], rfs)
                return

    # The line mode: icon, name and tooltip of the button, by step or not.
    _LINE_MODES = {
        True: ('step_lines', 'Step Mode',
               'Step Mode (S): each value held until the next sample.\n'
               'Click for Interpolation Mode: straight lines between the samples.'),
        False: ('interpolated_lines', 'Interpolation Mode',
                'Interpolation Mode (S): straight lines between the samples.\n'
                'Click for Step Mode: each value held until the next sample.'),
    }

    def _toggle_line_mode(self) -> None:
        self._set_step_lines(not self.plot_panel.step_lines())

    def _set_step_lines(self, step: bool, announce: bool = True) -> None:
        """Draw every tab's plot in steps or straight lines; the button shows which."""
        step = bool(step)
        for panel in self.plot_tabs.panels():
            panel.set_step_lines(step)
        icon, name, tooltip = self._LINE_MODES[step]
        self.btn_line_mode.setIcon(plot_icon(icon))
        self.btn_line_mode.setAccessibleName(name)
        self.btn_line_mode.setToolTip(tooltip)
        if announce:
            self._update_status(f'Plot lines: {name}',
                                'Continue plotting, fit view, or save configuration')

    def _toggle_points(self, checked: bool) -> None:
        self.plot_panel.set_show_points(checked)
        if not checked:
            self.btn_hide_line.setChecked(False)
        self.btn_hide_line.setEnabled(checked)
        self._update_status('Plot markers updated', 'Continue plotting, fit view, or save configuration')

    def _show_delete_markers_menu(self) -> None:
        """Under the button, or at the pointer when it is in the "»" menu."""
        button = self.btn_delete_markers
        at = (button.mapToGlobal(QPoint(0, button.height())) if button.isVisible()
              else QCursor.pos())
        self.plot_panel.delete_markers_menu().exec(at)

    def _toggle_line(self, checked: bool) -> None:
        # The control is enabled only while data points are visible, ensuring
        # that hiding the line can never leave the plot without a data trace.
        if checked and not self.btn_points.isChecked():
            self.btn_hide_line.setChecked(False)
            return
        hide_line = bool(checked and self.btn_points.isChecked())
        self.plot_panel.set_hide_lines(hide_line)
        self._update_status('Plot line visibility updated', 'Continue plotting, fit view, or save configuration')

    def _refresh_generated_signal_tree(self) -> None:
        rows = []
        for definition in self.calculated_signals.definitions():
            unit_text = f" [{definition.unit}]" if definition.unit else ""
            rows.append((
                definition.key,
                definition.name,
                f"{definition.name}{unit_text} = {definition.formula}\n"
                "Double-click to plot; right-click to edit or delete.",
            ))
        self.signal_tree.set_generated_signals(rows)

    def _import_generated_signal_definitions(
        self,
        definitions: list[CalculatedSignalDefinition],
        overwrite: bool,
    ) -> ImportReport:
        report = self.calculated_signals.import_definitions(definitions, overwrite=overwrite)
        self._refresh_generated_signal_tree()
        return report

    def _apply_pending_generated_plot_state(self, key: str, panel: PlotPanel) -> None:
        """Restore a generated signal's saved look in panel; the caller rebuilds the plot."""
        plotted = panel._items.get(key)
        if plotted is None:
            return
        if key in self._pending_plot_colors:
            plotted.color = self._pending_plot_colors[key]
        if key in self._pending_plot_visible:
            plotted.visible = self._pending_plot_visible[key]
        if key in self._pending_plot_groups:
            plotted.group = self._pending_plot_groups[key]
        if key in self._pending_plot_axis_visible:
            plotted.axis_visible = self._pending_plot_axis_visible[key]
        if key in self._pending_plot_own_axis:
            plotted.own_axis = self._pending_plot_own_axis[key]
        if key in self._pending_plot_multistack:
            plotted.multistack_id = self._pending_plot_multistack[key]

    def _plot_calculated_signals(self) -> None:
        """Show what the queued calculations produced, with one rebuild per tab.

        A signal asked for is added to each tab that asked for it, in its saved
        look; a tab showing a recalculated signal is drawn again.
        """
        redraw = list(dict.fromkeys(self._calc_redraw_panels))
        self._calc_redraw_panels = []
        keys = [
            key for key in dict.fromkeys(self._calc_plot_keys)
            # Deleted, or dropped by a new Decode, while others ran.
            if self.calculated_signals.cached_series(key) is not None
        ]
        self._calc_plot_keys = []
        if self._closing:
            return
        open_tabs = self.plot_tabs.panels()
        wanted: dict[PlotPanel, list[str]] = {}
        for key in keys:
            for panel in self._calc_plot_targets.pop(key, []):
                if panel in open_tabs:      # unless closed meanwhile
                    wanted.setdefault(panel, []).append(key)
        for panel in open_tabs:
            new_keys = [key for key in wanted.get(panel, []) if key not in panel._items]
            if new_keys:
                panel.begin_batch_add()
                for key in new_keys:
                    panel.add_series(key, self.calculated_signals.cached_series(key))
                    self._apply_pending_generated_plot_state(key, panel)
                panel.end_batch_add()  # its one rebuild also draws replaced series
            elif panel in redraw:
                panel.redraw()
        for key in keys:
            self._drop_generated_look(key)

    def new_generated_signal(self) -> None:
        if self.store is None or self._calc_thread is not None:
            return
        dialog = CalculatedSignalDialog(
            self.store.all_keys(),
            name_validator=self.calculated_signals.assert_unique_name,
            generated_keys=self.calculated_signals.keys(),
            library_definitions=self.calculated_signals.definitions,
            import_definitions=self._import_generated_signal_definitions,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._queue_calculation(dialog.definition(), "create", plot_after=False)

    def edit_generated_signal(self, key: str) -> None:
        if self.store is None or self._calculation_is_pending(key):
            return
        existing = self.calculated_signals.definition(key)
        if existing is None:
            return
        dialog = CalculatedSignalDialog(
            self.store.all_keys(),
            existing=existing,
            name_validator=lambda name: self.calculated_signals.assert_unique_name(
                name, except_key=key
            ),
            generated_keys=self.calculated_signals.keys(),
            excluded_keys={key, *self.calculated_signals.dependents_of(key)},
            library_definitions=self.calculated_signals.definitions,
            import_definitions=self._import_generated_signal_definitions,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._queue_calculation(dialog.definition(), "edit", plot_after=False)

    def rename_generated_signal(self, key: str) -> None:
        definition = self.calculated_signals.definition(key)
        if definition is None:
            return
        if self._calc_thread is not None or self._calc_queue:
            QMessageBox.information(
                self,
                "Calculation in progress",
                "Wait for the signal calculations to finish before renaming.",
            )
            return
        new_name, accepted = QInputDialog.getText(
            self,
            "Rename calculated signal",
            "New signal name:",
            text=definition.name,
        )
        if not accepted:
            return
        try:
            new_key = self.calculated_signals.rename(key, new_name)
        except CalculatedSignalError as exc:
            QMessageBox.warning(self, "Cannot rename calculated signal", str(exc))
            return
        if new_key == key:
            return

        for panel in self.plot_tabs.panels():
            panel.rename_series_key(key, new_key)
        if self._pending_tabs is not None:
            self._pending_tabs.rename_signal(key, new_key)
        if key in self._calc_plot_targets:
            self._calc_plot_targets[new_key] = self._calc_plot_targets.pop(key)
        for state in (
            self._pending_plot_colors,
            self._pending_plot_visible,
            self._pending_plot_groups,
            self._pending_plot_axis_visible,
            self._pending_plot_own_axis,
            self._pending_plot_multistack,
        ):
            if key in state:
                state[new_key] = state.pop(key)

        self._refresh_generated_signal_tree()
        self._log(f"Renamed calculated signal: {definition.name} -> {new_name.strip()}")
        self._update_status(
            f"Renamed calculated signal to {new_name.strip()}",
            "Dependent formulas and saved configuration use the new name.",
        )

    def delete_generated_signal(self, key: str) -> None:
        definition = self.calculated_signals.definition(key)
        if definition is None:
            return
        if self._calculation_is_pending(key):
            QMessageBox.information(
                self,
                "Calculation in progress",
                "Wait for this signal's calculation to finish before deleting it.",
            )
            return
        dependents = self.calculated_signals.dependents_of(key)
        if dependents:
            names = ", ".join(sorted(self._generated_signal_name(k) for k in dependents))
            QMessageBox.information(
                self,
                "Calculated signal is in use",
                f"'{definition.name}' cannot be deleted because these calculated signals "
                f"depend on it: {names}.\n\nDelete or edit those first.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Delete calculated signal",
            f"Delete calculated signal '{definition.name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for panel in self.plot_tabs.panels():
            panel.forget_series(key)
        self._calc_plot_targets.pop(key, None)
        self._drop_generated_look(key)
        self.calculated_signals.delete(key)
        self._refresh_generated_signal_tree()
        self._log(f"Deleted calculated signal: {definition.name}")

    def _calculation_is_pending(self, key: str) -> bool:
        if self._calc_active_request and self._calc_active_request[0].key == key:
            return True
        return any(
            definition.key == key
            for definition, _operation, _plot, _sources in self._calc_queue
        )

    def _generated_signal_name(self, key: str) -> str:
        definition = self.calculated_signals.definition(key)
        return definition.name if definition is not None else key.rsplit("::", 1)[-1]

    def _resolve_source_series(self, references) -> dict:
        """Inputs come from the store for measurement keys and from the cache for
        generated ones, which SignalStore knows nothing about."""
        resolved = {}
        for key in references:
            if key == TIME_SIGNAL_KEY:
                continue
            if self.calculated_signals.contains_key(key):
                series = self.calculated_signals.cached_series(key)
            else:
                series = self.store.get_series(key) if self.store is not None else None
            if series is None:
                raise CalculatedSignalError(f"Signal not available: {key}")
            resolved[key] = series
        if TIME_SIGNAL_KEY in references:
            # When other inputs are referenced, their timestamps define the
            # useful time grid. A time-only formula spans the full measurement.
            time_bases = resolved.values()
            if not resolved and self.store is not None:
                # One array per distinct time axis; a signal not yet read
                # gives its group's time channel, not its samples.
                time_bases = self.store.time_axes()
            resolved[TIME_SIGNAL_KEY] = build_time_signal(time_bases)
        return resolved

    def _uncomputed_prerequisites(self, references) -> list[CalculatedSignalDefinition]:
        """Generated inputs that must be calculated first, dependencies before dependants."""
        ordered: list[str] = []
        for key in references:
            if not self.calculated_signals.contains_key(key):
                continue
            if self.calculated_signals.cached_series(key) is not None:
                continue
            for dependency in self.calculated_signals.resolution_order(key):
                if dependency in ordered:
                    continue
                if self.calculated_signals.cached_series(dependency) is not None:
                    continue
                if self._calculation_is_pending(dependency):
                    continue
                ordered.append(dependency)
        return [
            definition
            for definition in (self.calculated_signals.definition(key) for key in ordered)
            if definition is not None
        ]

    def _queue_calculation(
        self,
        definition: CalculatedSignalDefinition,
        operation: str,
        plot_after: bool,
    ) -> None:
        if self.store is None:
            return
        if self._calculation_is_pending(definition.key):
            return
        try:
            if operation == "create":
                self.calculated_signals.assert_unique_name(definition.name)
            available = [
                TIME_SIGNAL_KEY,
                *self.store.all_keys(),
                *self.calculated_signals.keys(),
            ]
            parsed = parse_formula(definition.formula, available)
            prerequisites = self._uncomputed_prerequisites(parsed.references)
            # Inputs that are not calculated yet contribute no known length; each of
            # them is queued in its own right and is not warned about separately.
            estimated_points = 0
            for key in parsed.references:
                if key == TIME_SIGNAL_KEY:
                    continue
                if self.calculated_signals.contains_key(key):
                    series = self.calculated_signals.cached_series(key)
                else:
                    series = self.store.get_series(key)
                if series is not None:
                    estimated_points += series.sample_count
            if parsed.references == (TIME_SIGNAL_KEY,):
                # A time-only formula uses the union of every decoded time
                # base. The sum is a conservative preflight estimate.
                estimated_points = sum(
                    series.sample_count
                    for key in self.store.all_keys()
                    if (series := self.store.get_series(key)) is not None
                )
        except CalculatedSignalError as exc:
            if operation == "lazy":
                # Asked for by a tab or a configuration, not by the user just
                # now: a measurement without the inputs of ten formulas gave
                # ten boxes to click.
                self._note_skipped_calculation(definition.name, str(exc))
            else:
                QMessageBox.warning(self, "Invalid calculated signal", str(exc))
            return

        # A formula on `Time` alone over a 5 GB log needed more memory than
        # the PC had free, and one Yes took it to its limit: refused instead.
        needed = estimate_peak_bytes(estimated_points,
                                     time_only=parsed.references == (TIME_SIGNAL_KEY,))
        free = available_memory()
        if free is not None and needed > free:
            reason = (f"it would need about {needed / 1e9:.1f} GB of memory and "
                      f"{free / 1e9:.1f} GB is free")
            if operation == "lazy":
                self._note_skipped_calculation(definition.name, reason)
            else:
                QMessageBox.warning(
                    self,
                    "Calculated signal too large",
                    f"{definition.name} cannot be calculated: {reason}.\n\n"
                    "Use fewer or shorter signals, or close other programs and try again.",
                )
            return

        if estimated_points > LARGE_OUTPUT_WARNING_POINTS:
            answer = QMessageBox.warning(
                self,
                "Large calculated signal",
                f"This calculation may produce up to {estimated_points:,} samples and "
                f"needs about {needed / 1e9:.1f} GB of memory"
                + (f" ({free / 1e9:.1f} GB is free)" if free is not None else "")
                + ".\n\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        for prerequisite in prerequisites:
            self._calc_queue.append((prerequisite, "lazy", False, None))
        self._calc_queue.append((definition, operation, plot_after, None))
        if self._calc_thread is None:
            self._dispatch_next_calculation()

    def _note_skipped_calculation(self, name: str, reason: str) -> None:
        """Log a calculated signal that could not be recalculated, and tell
        the user once, about all of them, when the event loop next runs."""
        self._log(f'Calculated signal not calculated: {name}: {reason}')
        if not self._skipped_calculations:
            QTimer.singleShot(0, self._report_skipped_calculations)
        self._skipped_calculations.append((name, reason))

    def _report_skipped_calculations(self) -> None:
        skipped, self._skipped_calculations = self._skipped_calculations, []
        if not skipped or self._closing:
            return
        shown = 12
        lines = '\n'.join(f'• {name}: {reason}' for name, reason in skipped[:shown])
        if len(skipped) > shown:
            lines += f'\n… and {len(skipped) - shown} more (see the Log)'
        QMessageBox.warning(
            self,
            'Calculated signals not calculated',
            f'{len(skipped)} calculated signal(s) could not be calculated for this '
            f'measurement:\n\n{lines}',
        )

    def _dispatch_next_calculation(self) -> None:
        if self._closing:
            self._calc_queue.clear()
            return
        while self._calc_queue:
            definition, operation, plot_after, source_series = self._calc_queue.pop(0)
            if source_series is None:
                try:
                    parsed = parse_formula(definition.formula)
                    source_series = self._resolve_source_series(parsed.references)
                except CalculatedSignalError as exc:
                    self._log(
                        f"Signal calculation skipped ({definition.name}): {exc}"
                    )
                    self._abandon_dependent_calculations(definition.key)
                    continue
            self._start_calculation((definition, operation, plot_after), source_series)
            return

    def _abandon_dependent_calculations(self, failed_key: str) -> list[str]:
        """Drop queued work that can no longer succeed, rather than failing it one by one."""
        blocked = {failed_key, *self.calculated_signals.dependents_of(failed_key)}
        remaining = []
        abandoned = []
        for entry in self._calc_queue:
            definition = entry[0]
            if any(key in blocked for key in formula_references(definition.formula)):
                abandoned.append(definition.name)
            else:
                remaining.append(entry)
        self._calc_queue = remaining
        if abandoned:
            self._log(f"Abandoned dependent calculated signals: {', '.join(abandoned)}")
        return abandoned

    def _start_calculation(
        self,
        request: tuple[CalculatedSignalDefinition, str, bool],
        source_series: dict,
    ) -> None:
        definition, _operation, _plot_after = request
        self._calc_active_request = request
        self._calc_source_store = self.store
        self._calc_thread = QThread(self)
        self._calc_worker = CalculationWorker(definition, source_series)
        self._calc_worker.moveToThread(self._calc_thread)
        self._calc_thread.started.connect(self._calc_worker.run)
        self._calc_worker.finished.connect(self._on_calculation_finished)
        self._calc_worker.failed.connect(self._on_calculation_failed)
        # No deleteLater here: _cleanup_calculation deletes the worker on the
        # GUI thread once this thread has stopped.
        self._calc_worker.finished.connect(self._calc_thread.quit)
        self._calc_worker.failed.connect(self._calc_thread.quit)
        self._calc_thread.finished.connect(self._cleanup_calculation)
        self._update_action_states()
        self._update_status(
            f"Calculating {definition.name}...",
            "The calculation runs in the background; existing plots remain usable.",
        )
        self._calc_thread.start()

    def _on_calculation_finished(self, series) -> None:
        request = self._calc_active_request
        if request is None or self._closing:
            return
        definition, operation, plot_after = request
        if self.store is not self._calc_source_store:
            self._log(f"Discarded stale calculated signal result: {definition.name}")
            return
        self.calculated_signals.commit(definition, series)
        self._refresh_generated_signal_tree()
        # Every tab showing it gets the new data, and is drawn again by
        # _plot_calculated_signals once the queue is empty; so are the tabs
        # that asked for it plotted.
        showing = [panel for panel in self.plot_tabs.panels()
                   if definition.key in panel._items]
        for panel in showing:
            panel.replace_series(definition.key, series, redraw=False)
        self._calc_redraw_panels.extend(showing)
        # A tab may ask while the calculation is queued for another reason.
        if plot_after or definition.key in self._calc_plot_targets:
            self._calc_plot_keys.append(definition.key)
        if operation == "edit":
            self._refresh_dependents_after_edit(definition.key)
        action = "Updated" if operation == "edit" else "Created"
        if operation == "lazy":
            action = "Calculated"
        self._log(f"{action} calculated signal: {definition.name}")
        self._update_status(
            f"{action} calculated signal {definition.name}",
            "Plot it from Calculated Signals or save the configuration.",
        )

    def _refresh_dependents_after_edit(self, key: str) -> None:
        """An edited formula makes every downstream cached series stale."""
        dependents = self.calculated_signals.dependents_of(key)
        if not dependents:
            return
        for dependent in dependents:
            self.calculated_signals.invalidate_series(dependent)
        names = ", ".join(self._generated_signal_name(k) for k in dependents)
        self._log(f"Invalidated dependent calculated signals: {names}")
        # Only curves in a tab are recalculated now; the rest wait until plotted.
        plotted = {key for panel in self.plot_tabs.panels() for key in panel.plotted_keys()}
        for dependent in dependents:
            if dependent not in plotted:
                continue
            definition = self.calculated_signals.definition(dependent)
            if definition is not None:
                self._queue_calculation(definition, "lazy", plot_after=False)

    def _on_calculation_failed(self, error_message: str) -> None:
        if self._closing:
            return
        definition = self._calc_active_request[0] if self._calc_active_request else None
        name = definition.name if definition else "signal"
        self._log(f"Signal calculation failed ({name}): {error_message}")
        message = error_message
        if definition is not None:
            abandoned = self._abandon_dependent_calculations(definition.key)
            if abandoned:
                message += (
                    "\n\nThese calculated signals depend on it and were not calculated: "
                    f"{', '.join(abandoned)}"
                )
        QMessageBox.warning(self, "Signal calculation failed", message)
        self._update_status("Calculated signal failed", "Correct the formula and try again.")

    def _cleanup_calculation(self) -> None:
        if self._calc_thread is not None:
            self._calc_thread.deleteLater()
        # The worker has no parent, so dropping this last reference deletes it
        # here, on the GUI thread, after its thread has stopped. Deleted on its
        # own thread instead, its destructor held a Qt signal-slot mutex while
        # waiting for the GIL, and the GUI thread could hold the GIL while
        # waiting for that same mutex: the app froze.
        self._calc_worker = None
        self._calc_thread = None
        self._calc_active_request = None
        self._calc_source_store = None
        self._update_action_states()
        self._dispatch_next_calculation()
        if self._calc_thread is None:
            self._plot_calculated_signals()

    def save_configuration(self) -> None:
        self._save_configuration_to(self._config_path or 'osvanta_config.json')

    def _configuration_dict(self) -> dict:
        """The session as File ▸ Save configuration writes it.

        The plot keys describe the first tab, which is what a version without
        tabs opens; 'tabs' then describes each in full. Markers, colours of
        groups and the line mode are the same in every tab.
        """
        first = self.plot_tabs.panels()[0]
        group_colors: dict = {}
        for panel in self.plot_tabs.panels():
            group_colors.update(panel.group_colors())
        return {
            'version': self.version,
            'measurement_path': self.measurement_path or self.blf_path,  # canonical key
            'blf_path': self.measurement_path or self.blf_path,  # legacy alias, read by older CANScope versions
            'dbc_path': self.dbc_path,  # legacy single-DBC
            'channel_config': {
                'name': self.channel_config.name,
                # Same "CAN:1" encoding the .osvanta_ch file uses. str() on a
                # (BusType, int) tuple would write an unparseable repr.
                'channels': {
                    encode_key(k): v
                    for k, v in self.channel_config.channels.items()
                },
            },
            'signals': [
                {
                    'key':          k,
                    'visible':      first._items[k].visible,
                    'group':        first._items[k].group,
                    'axis_visible': first._items[k].axis_visible,
                    'own_axis':     first._items[k].own_axis,
                    'multistack_id': first._items[k].multistack_id,
                    'line_style':   first._items[k].line_style,
                    'show_as':      first._items[k].show_as,
                }
                for k in first.plotted_keys()
            ],
            'generated_signals': self.calculated_signals.to_config(),
            'step_lines': self.plot_panel.step_lines(),
            'show_data_points': first._show_points,
            'hide_plot_lines': first._hide_lines,
            'plot_background_color': self.plot_panel.background_color(),
            'signal_colors': first.series_colors(),
            'group_colors': group_colors,
            'multi_axis': plot_type(first) == 'multi_axis',
            'stacked': plot_type(first) == 'stacked',
            'multistack': plot_type(first) == 'multistack',
            'cursor1': first._cursor1_enabled,
            'cursor2': first._cursor2_enabled,
            'name_show_channel': self.plot_panel._name_show_channel,
            'name_show_message': self.plot_panel._name_show_message,           # Fix 4
            'table_column_widths': self.plot_panel.table_column_widths(),  # Fix 2
            'markers': self.plot_panel.markers_config(),
            'tabs': self._saved_tabs(),
            'current_tab': self.plot_tabs.bar.currentIndex(),
            'synchronize_tabs': self.plot_tabs.synchronized,
        }

    def _save_configuration_to(self, start: str) -> bool:
        """Save the configuration where the user chooses, starting at *start*.
        False when the user cancels or the file cannot be written."""
        config = self._configuration_dict()
        path, _ = QFileDialog.getSaveFileName(self, 'Save configuration', start, 'JSON Files (*.json)')
        if not path:
            return False
        try:
            write_json(Path(path), config)
            self._log(f'Saved configuration: {path}')
            self._update_status('Configuration saved', 'Load it later to reopen the measurement file, database, and plotted signals')
        except Exception as exc:
            QMessageBox.critical(self, 'Save configuration failed', str(exc))
            self._update_status('Save failed', 'Check path permissions and try again')
            return False
        self._config_path = path
        self._config_snapshot = session_restore.as_saved(config)
        return True

    def load_configuration(self) -> None:
        if self._refuse_while_loading('loading a configuration'):
            return
        if self._calc_thread is not None:
            QMessageBox.information(
                self,
                'Calculation in progress',
                'Wait for the signal calculation to finish before loading a configuration.',
            )
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Load configuration', '', 'JSON Files (*.json)')
        if not path:
            return
        # Refused here, before any of it is applied, when it is no
        # configuration; a wrong value inside one is left out instead.
        notes: list[str] = []
        try:
            data = configuration.read_file(path, notes)
        except OSError as exc:
            QMessageBox.critical(
                self, 'Load configuration failed',
                f'The file could not be read:\n\n{path}\n\n{exc.strerror or exc}')
            return
        except Exception as exc:
            QMessageBox.critical(self, 'Load configuration failed', str(exc))
            return
        self._config_path = path
        self._config_snapshot = data
        for note in notes:
            self._log(f'Configuration cut: {note}')
        if notes:
            QMessageBox.information(
                self, 'Configuration cut',
                'This configuration asks for more than the window opens:\n\n'
                + '\n'.join(notes))
        self._apply_configuration(data, path)

    def _apply_configuration(self, data: dict, path: str) -> None:
        """Apply the configuration *data*, read from *path*: reload its
        measurement, or plot from the data already decoded."""
        # Whoever read it: nothing below meets a value of the wrong kind.
        try:
            data = configuration.normalised(data)
        except configuration.ConfigurationError as exc:
            QMessageBox.critical(self, 'Load configuration failed', str(exc))
            return
        # An explicitly loaded configuration takes precedence over the
        # session-only measurement handoff.
        self._temporary_plot_handoff = None

        # measurement_path is the canonical key; blf_path is read as a fallback
        # for configs saved by older CANScope versions.
        cfg_mpath = data.get('measurement_path') or data.get('blf_path')
        cfg_dbc = data.get('dbc_path')
        # Restore channel_config (new format) or fall back to single-DBC compat
        cfg_ch = data.get('channel_config')
        if cfg_ch and isinstance(cfg_ch, dict):
            self.channel_config = ChannelConfig(
                name=cfg_ch.get('name', 'Unnamed'),
                # decode_key also reads the bare integer keys written by
                # versions that predate LIN support, as CAN.
                channels={
                    decode_key(k): v
                    for k, v in cfg_ch.get('channels', {}).items()
                },
            )
        elif cfg_dbc:
            self.channel_config = ChannelConfig.from_single_dbc(cfg_dbc)
        saved = SavedTabs.from_config(data)
        generated_errors = self.calculated_signals.replace_definitions(
            data.get('generated_signals') or []
        )
        for error in generated_errors:
            self._log(f'Calculated signal configuration skipped: {error}')
        self._refresh_generated_signal_tree()
        self._clear_pending_generated_looks()

        # Fix 6: if data is already decoded, ask the user what to do
        use_current_data = False
        if self.store is not None:
            reply = QMessageBox.question(
                self,
                'Data already loaded',
                'A measurement file is already decoded in memory.\n\n'
                'What would you like to do?\n\n'
                '  Yes — keep current data, plot signals from config\n'
                '  No  — reload the measurement file (and database) from the configuration file',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            use_current_data = (reply == QMessageBox.StandardButton.Yes)

        # Apply visual settings regardless of data source: each tab's, then
        # those every tab shares.
        self._set_up_saved_tabs(saved)
        self._set_step_lines(bool(data.get('step_lines', True)), announce=False)
        bg = data.get('plot_background_color')
        if bg:
            self.plot_panel.set_background_color(str(bg))   # every tab follows
        group_colors = dict(data.get('group_colors') or {})
        for panel in self.plot_tabs.panels():
            panel.set_group_colors(group_colors)
        markers = data.get('markers')
        self._set_markers(markers if isinstance(markers, list) else [])
        col_widths = data.get('table_column_widths')
        for panel in self.plot_tabs.panels():
            panel._name_show_channel = bool(data.get('name_show_channel', False))
            panel._name_show_message = bool(data.get('name_show_message', False))
            if col_widths:
                panel.set_table_column_widths([int(w) for w in col_widths])

        if use_current_data:
            # Reuse already-decoded store — plot signals and restore all visual state
            self._log(f'Configuration loaded (using current data): {path}')
            self._update_status('Config applied', 'Plotting signals from configuration')
            self._plot_saved_tabs(saved)
            return

        # Reload from config measurement path (+ database, if the format needs one)
        self.measurement_path = cfg_mpath
        self.blf_path = cfg_mpath   # alias
        self.dbc_path = cfg_dbc
        self._pending_tabs = saved
        self._update_measurement_tab()

        problem = None
        if not cfg_mpath:
            problem = ('Incomplete configuration',
                       'The configuration file contains no measurement file path.')
        else:
            found = path_answers(cfg_mpath)
            if found is None:
                problem = (
                    'Measurement file not reachable',
                    f'The folder of the measurement file referenced by this configuration '
                    f'did not answer:\n\n{cfg_mpath}\n\n'
                    'A network share may be offline. Check the connection, or use '
                    '"Open Measurement" to locate the file, then try again.')
            elif not found:
                problem = (
                    'Measurement file not found',
                    f'The measurement file referenced by this configuration could not be found:\n\n'
                    f'{cfg_mpath}\n\n'
                    'Use "Open Measurement" to locate it, then try again.')
            elif dbc_required_for(cfg_mpath) and self.channel_config.is_empty():
                problem = (
                    'Incomplete configuration',
                    'This measurement file requires a database (DBC, ARXML or LDF), '
                    'but the configuration file does not contain one.')
        if problem is not None:
            # The layout keeps waiting for its decode, on purpose: until the
            # next one, neither the minute's refresh nor the close replaces
            # the last session with half of it.
            QMessageBox.warning(self, *problem)
            return

        self._log(f'Configuration loaded: {path}')
        self.load_data(pending_tabs=self._pending_tabs)

    def load_data(self, pending_tabs: SavedTabs | None = None) -> None:
        # QAction.triggered emits its checked state.  A normal toolbar click
        # therefore arrives as ``False`` rather than ``None``; normalize it so
        # the session handoff is armed.  Explicit configuration loads pass
        # their tabs and remain unchanged.
        if isinstance(pending_tabs, bool):
            pending_tabs = None
        # A second load would replace _thread while the first still runs. The
        # first thread's _cleanup_worker then deletes the second's running
        # QThread, and Qt terminates the application.
        if self._refuse_while_loading('loading another measurement'):
            return
        if self._calc_thread is not None:
            QMessageBox.information(
                self,
                'Calculation in progress',
                'Wait for the signal calculation to finish before loading another measurement.',
            )
            return
        mpath = self.measurement_path or self.blf_path
        if not mpath:
            QMessageBox.warning(self, 'Missing file', 'Please select a measurement file first.')
            self._update_status('Waiting for input', self._next_step_message())
            return
        self._show_mixed_mdf_notice(mpath)
        # Database required only for CAN-raw formats
        if dbc_required_for(mpath) and self.channel_config.is_empty():
            reply = QMessageBox.question(
                self, 'No database configured',
                'This format requires a database (DBC or ARXML) for signal decoding.\n'
                'No database is configured yet.\n\n'
                'Open Database Manager now?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.choose_dbc()
            # Only refuse to load when the reader genuinely cannot open the
            # file. A raw-LIN MDF still opens without a database and shows its
            # LIN_Frame columns, so declining here must not block it.
            if self.channel_config.is_empty() and database_mandatory_for(mpath):
                self._update_status('Waiting for input', self._next_step_message())
                return
        # Signals plotted from here on, while decoding and after, are this file's.
        self._clear_plot_tabs(mpath)
        # Every tab gets its signals back once decoded: the configuration's,
        # or the last measurement's, set up on the tabs just emptied.
        if pending_tabs is None and self._temporary_plot_handoff:
            self._arm_temporary_plot_handoff()
        else:
            self._pending_tabs = pending_tabs
        self.calculated_signals.invalidate_cache()
        self._calc_queue.clear()
        self._finding_plot_keys = set()
        self.signal_tree.set_payload({})
        self.diagnostics_box.clear()
        self._release_store()
        self._update_measurement_tab(frames='0', decoded='0', samples='0', channels='0')
        self._log(f'Loading: {mpath}')
        databases = ', '.join(
            Path(path).name for path in self.channel_config.all_dbc_paths()
        ) or '(not required)'
        self._append_debug_runtime(
            '\n' + '=' * 100 + '\n'
            'LOAD + DECODE START\n'
            f'Measurement: {Path(mpath).name}\n'
            f'Database(s): {databases}'
        )
        self._update_status('Loading and decoding...', 'Wait for decode to finish, then inspect Diagnostics and plot signals')
        self._thread = QThread(self)
        self._worker = LoadWorker(mpath, self.channel_config if not self.channel_config.is_empty() else None)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._worker.cancelled.connect(self._thread.quit)
        # Streaming: update tree and plots while decoding
        self._worker.tree_update.connect(self._on_tree_update)
        self._worker.partial_ready.connect(self._on_partial_ready)
        self._thread.finished.connect(self._cleanup_worker)
        self._thread.start()
        # After _thread is set, so the load actions grey out with the rest.
        self._update_action_states()

    def _refuse_while_loading(self, action: str) -> bool:
        """Tell the user a load is still running; return True when one is.

        The toolbar greys these actions out during a load. This covers the
        debug window's buttons and a configuration load, which reach the same
        methods without going through the toolbar.
        """
        if self._thread is None:
            return False
        QMessageBox.information(
            self,
            'Load in progress',
            f'Wait for Decode to finish before {action}.',
        )
        return True

    def add_signals_to_plot(self, keys) -> None:
        if isinstance(keys, str):
            keys = [keys]
        keys = [k for k in (keys or []) if k]
        if not keys:
            return

        # Only fit when the plot was empty before this add — preserves user's
        # zoom when adding signals to an already-populated plot.
        was_empty = not self.plot_panel.plotted_keys()
        batch = len(keys) > 1
        if batch:
            self.plot_panel.begin_batch_add()

        plotted = 0
        outer_missing, self._missing_keys = self._missing_keys, []
        try:
            for key in keys:
                if self.add_signal_to_plot(key, fit=False):
                    plotted += 1
        finally:
            missing, self._missing_keys = self._missing_keys, outer_missing
        self._log_missing_signals(missing)

        if batch:
            self.plot_panel.end_batch_add()
        elif plotted and was_empty:
            self.plot_panel.fit_to_window()
        if plotted and was_empty:
            # A synchronized tab shows the time the other tabs show.
            self.plot_tabs.show_shared_time(self.plot_panel)

        if plotted:
            self._update_status(f'Plotted {plotted} signal(s)', 'Use Fit to Window, reorder, or export selected CSV')

    def _add_signals_to_multistack(self, keys, target_stack: int) -> None:
        """Handle a signal-tree drop onto a specific MultiStack row."""
        if isinstance(keys, str):
            keys = [keys]
        keys = [key for key in (keys or []) if key]
        if not keys or not self.plot_panel._multistack_mode:
            return

        existing = [key for key in keys if key in self.plot_panel._items]
        extra_units: list[str] = []
        deferred_generated: list[str] = []
        active_store = self.store
        if active_store is None and self._worker is not None:
            active_store = getattr(self._worker, '_live_store', None)
        for key in keys:
            if key in self.plot_panel._items:
                continue
            if self.calculated_signals.contains_key(key):
                series = self.calculated_signals.cached_series(key)
                if series is None:
                    definition = self.calculated_signals.definition(key)
                    if definition is not None:
                        extra_units.append(definition.unit)
                    deferred_generated.append(key)
                    continue
            else:
                series = active_store.get_series(key) if active_store is not None else None
            if series is not None:
                extra_units.append(series.unit)

        if not self.plot_panel.confirm_multistack_units(
            existing, target_stack, extra_units
        ):
            return

        for key in deferred_generated:
            self._pending_plot_multistack[key] = target_stack
        self.add_signals_to_plot(keys)
        plotted_keys = [key for key in keys if key in self.plot_panel._items]
        if plotted_keys:
            self.plot_panel.move_signals_to_stack(
                plotted_keys, target_stack, confirm_units=False
            )

    def _add_signals_to_tab(self, keys, index: int) -> None:
        """Show the tab signals were dropped on, or a new tab (index -1), and
        plot them in it."""
        if index < 0:
            self.plot_tabs.add_tab()
        elif 0 <= index < self.plot_tabs.count():
            self.plot_tabs.bar.setCurrentIndex(index)
        else:
            return
        self.add_signals_to_plot(keys)

    def _move_signals_to_tab(self, source: PlotPanel, keys, index: int) -> None:
        """Move signals out of a tab into the tab at index, or into a new tab
        (index -1), as they looked, in the order the tab showed them. The tab
        on screen stays, unless they go to a new tab, which takes the plot
        mode of the tab they came from."""
        wanted = set(keys)
        moving = [source._items[key] for key in source.plotted_keys() if key in wanted]
        panels = self.plot_tabs.panels()
        if not moving or source not in panels:
            return
        if index < 0:
            target = self.plot_tabs.add_tab()
            self._set_plot_type(plot_type(source))
        elif 0 <= index < len(panels) and panels[index] is not source:
            target = panels[index]
        else:
            return
        was_empty = not target.plotted_keys()
        target.take_series(moving)
        moved = [signal.key for signal in moving if signal.key in target._items]
        source.remove_series_many(moved)
        if was_empty and target is self.plot_panel:
            # A synchronized new tab shows the time the tab it came from shows.
            self.plot_tabs.show_shared_time(target)
        name = self.plot_tabs.names()[self.plot_tabs.panels().index(target)]
        self._update_status(
            f'Moved {len(moved)} signal(s) to {name}',
            'Double-click the tab to rename it' if index < 0 else f'Click {name} to see them')

    def add_signal_to_plot(self, key: str, fit: bool = True) -> bool:
        # Generated signals are calculated only from a completed measurement;
        # ordinary measurement signals may still use the existing live store.
        if self.calculated_signals.contains_key(key) and self.store is None:
            return False
        # Allow plotting from partial store while decoding is in progress
        active_store = self.store
        if active_store is None and self._worker is not None:
            active_store = getattr(self._worker, '_live_store', None)
        if not active_store:
            return False
        if self.calculated_signals.contains_key(key):
            series = self.calculated_signals.cached_series(key)
            if series is None:
                definition = self.calculated_signals.definition(key)
                if definition is not None:
                    # Plotted in this tab once calculated, whichever tab is
                    # on screen by then.
                    targets = self._calc_plot_targets.setdefault(key, [])
                    if self.plot_panel not in targets:
                        targets.append(self.plot_panel)
                    self._queue_calculation(definition, "lazy", plot_after=True)
                    if not self._calculation_is_pending(key):
                        targets.remove(self.plot_panel)    # refused, or invalid
                return False
        else:
            series = active_store.get_series(key)
        if not series:
            if self._missing_keys is not None:
                self._missing_keys.append(key)
            else:
                self._log(f'Signal not found: {key}')
            return False
        # Only fit when the plot was empty before this add — preserves user's
        # zoom when adding signals to an already-populated plot.
        was_empty = not self.plot_panel.plotted_keys()
        self.plot_panel.add_series(key, series)
        if fit and was_empty:
            self.plot_panel.fit_to_window()
        return True

    def _store_time_bounds(self) -> tuple[float | None, float | None]:
        """Full measurement time span across every decoded signal (not just
        what's currently plotted) — used to clamp plot_finding's centered
        zoom window."""
        if not self.store:
            return None, None
        return self.store.time_bounds()

    def clear_plot(self) -> None:
        self.plot_panel.clear_all()
        self._finding_plot_keys.clear()

    def plot_finding(self, finding) -> None:
        """Plot a diagnostic finding's signals and zoom to its time window."""
        if not self.store:
            return

        # Replace, don't accumulate: drop the previous finding's auto-plotted
        # signals before adding the new ones. Manually-added signals (outside
        # the tracked set) are untouched.
        if self._finding_plot_keys:
            self.plot_panel.remove_series_many(self._finding_plot_keys)
            self._finding_plot_keys.clear()

        keys = finding.plot_signals or finding.signals
        if keys:
            self.add_signals_to_plot(keys)
            self._finding_plot_keys.update(keys)

        t0, t1 = finding.time_window
        if t0 or t1:
            half = finding.context_window_s
            if not half:
                diag = getattr(self, '_diagnostics_window', None)
                engine = getattr(diag, 'engine', None)
                half = getattr(getattr(engine, 'domain_profile', None), 'context_window_s_default', None)
            if not half:
                half = 1.0
            dmin, dmax = self._store_time_bounds()
            self.plot_panel.center_on_time(t0, half, data_min=dmin, data_max=dmax)

    # Export formats, in the order shown in the picker. Add a new format by
    # appending one (label, file_filter, default_ext, handler) entry — the
    # handler returns True if a file was written, False if the user backed out.
    def _export_formats(self) -> list[tuple[str, str, str, object]]:
        return [
            ('CAN CSV',      'CSV Files (*.csv)',   '.csv',  self._write_export_csv),
            ('Excel (.xlsx)', 'Excel Files (*.xlsx)', '.xlsx', self._write_export_xlsx),
            # Each signal keeps its own timestamps: the timestamp source below
            # applies to CSV and Excel only.
            ('MF4 (each signal keeps its timestamps)', 'MF4 Files (*.mf4)', '.mf4',
             self._write_export_mf4),
        ]

    @staticmethod
    def _format_recurrence(seconds: float | None) -> str:
        if seconds is None:
            return 'recurrence unavailable'
        if seconds < 1e-3:
            return f'~{seconds * 1e6:g} us'
        if seconds < 1.0:
            return f'~{seconds * 1e3:g} ms'
        return f'~{seconds:g} s'

    def export_selected(self) -> None:
        series_items = self.plot_panel.plotted_series()
        if not series_items:
            QMessageBox.information(self, 'No plots', 'Plot one or more signals before exporting.')
            return

        formats = self._export_formats()
        options = self._ask_export_options(formats, series_items)
        if options is None:
            return
        choice, timebase = options
        label, file_filter, default_ext, handler = choice

        path, _ = QFileDialog.getSaveFileName(
            self, 'Export selected signals', f'selected_signals{default_ext}', file_filter,
        )
        if not path:
            return
        if not path.lower().endswith(default_ext):
            path += default_ext

        try:
            wrote = handler(series_items, path, timebase)
        except Exception as exc:
            QMessageBox.critical(self, 'Export failed', str(exc))
            return
        if wrote:
            self._log(f'Exported {label}: {path}')

    def _ask_export_options(self, formats, series_items):
        """Ask for output format and an explicit shared timestamp source."""
        dlg = QDialog(self)
        dlg.setWindowTitle('Export')
        layout = QVBoxLayout(dlg)

        layout.addWidget(QLabel('Choose an export format:'))
        format_group = QButtonGroup(dlg)
        for i, (label, *_rest) in enumerate(formats):
            rb = QRadioButton(label, dlg)
            if i == 0:
                rb.setChecked(True)
            format_group.addButton(rb, i)
            layout.addWidget(rb)

        layout.addSpacing(8)
        layout.addWidget(QLabel('Choose the exported timestamp source:'))
        timebase_group = QButtonGroup(dlg)

        reference_radio = QRadioButton(
            'Use the exact timestamps of a reference signal', dlg
        )
        reference_radio.setChecked(True)
        timebase_group.addButton(reference_radio, 0)
        layout.addWidget(reference_radio)

        reference_row = QHBoxLayout()
        reference_row.addSpacing(22)
        reference_row.addWidget(QLabel('Reference signal:'))
        reference_combo = QComboBox(dlg)
        reference_combo.setMinimumContentsLength(50)
        reference_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        for series in series_items:
            recurrence = self._format_recurrence(
                ExportService.typical_recurrence_seconds(series)
            )
            reference_combo.addItem(
                f'{series.key} — {series.sample_count:,} samples, {recurrence}',
                series.key,
            )
        reference_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        reference_row.addWidget(reference_combo, 1)
        layout.addLayout(reference_row)

        manual_radio = QRadioButton('Use a manual recurrence time', dlg)
        timebase_group.addButton(manual_radio, 1)
        layout.addWidget(manual_radio)

        manual_row = QHBoxLayout()
        manual_row.addSpacing(22)
        manual_row.addWidget(QLabel('Recurrence time:'))
        recurrence_value = QDoubleSpinBox(dlg)
        recurrence_value.setDecimals(6)
        recurrence_value.setRange(0.001, 1_000_000_000.0)
        recurrence_value.setValue(10.0)
        recurrence_value.setKeyboardTracking(False)
        recurrence_unit = QComboBox(dlg)
        recurrence_unit.addItem('seconds', 1.0)
        recurrence_unit.addItem('milliseconds', 1e-3)
        recurrence_unit.addItem('microseconds', 1e-6)
        recurrence_unit.setCurrentIndex(1)
        manual_row.addWidget(recurrence_value)
        manual_row.addWidget(recurrence_unit)
        manual_row.addStretch(1)
        layout.addLayout(manual_row)

        help_text = QLabel(
            'Other signal values are held at their latest sample on the '
            'selected timestamp axis.'
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)

        def update_timebase_controls() -> None:
            use_reference = reference_radio.isChecked()
            reference_combo.setEnabled(use_reference)
            recurrence_value.setEnabled(not use_reference)
            recurrence_unit.setEnabled(not use_reference)

        reference_radio.toggled.connect(update_timebase_controls)
        update_timebase_controls()

        buttons = QHBoxLayout()
        export_btn = QPushButton('Export')
        cancel_btn = QPushButton('Cancel')
        export_btn.clicked.connect(dlg.accept)
        cancel_btn.clicked.connect(dlg.reject)
        buttons.addStretch(1)
        buttons.addWidget(export_btn)
        buttons.addWidget(cancel_btn)
        layout.addLayout(buttons)
        dlg.resize(760, dlg.sizeHint().height())
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        if reference_radio.isChecked():
            timebase = ExportTimebase.from_reference_signal(
                str(reference_combo.currentData())
            )
        else:
            seconds_per_unit = float(recurrence_unit.currentData())
            timebase = ExportTimebase.from_recurrence(
                recurrence_value.value() * seconds_per_unit
            )
        return formats[format_group.checkedId()], timebase

    def _write_export_mf4(self, series_items, path, timebase=None) -> bool:
        return self._write_mf4(series_items, path, 'Exporting to MF4')

    def _write_mf4(self, series_items, path, title: str) -> bool:
        """Write *series_items* to MF4 at *path*, with a progress dialog
        that can cancel. False when cancelled."""
        from core.mf4_writer import Cancelled, write_mf4

        series_items = list(series_items)
        dialog = QProgressDialog(title + '...', 'Cancel', 0, 100, self)
        dialog.setWindowTitle(title)
        dialog.setMinimumDuration(400)
        dialog.setValue(0)

        def progress(done: int, total: int) -> None:
            dialog.setValue(int(100 * done / total) if total else 100)
            QApplication.processEvents()
            if dialog.wasCanceled():
                raise Cancelled

        base = float(getattr(self.store, 'base_ts', 0.0) or 0.0) if self.store else 0.0
        try:
            markers = [(m.time, m.name) for m in self.plot_panel.markers()]
            count = write_mf4(series_items, path, base_ts=base, events=markers,
                              progress=progress)
        except Cancelled:
            self._log(f'{title}: cancelled; nothing was written.')
            return False
        finally:
            dialog.close()
        self._log(f'{title}: {count:,} signals written to {path}')
        return True

    def save_decoded_as_mf4(self) -> None:
        """File ▸ Save decoded measurement as MF4: every decoded signal."""
        if self.store is None or not self.store.all_keys():
            QMessageBox.information(self, 'Nothing decoded',
                                    'Decode a measurement first.')
            return
        source = self._measurement_file()
        stem = Path(source).stem if source else 'measurement'
        folder = str(Path(source).parent) if source else ''
        path, _ = QFileDialog.getSaveFileName(
            self, 'Save decoded measurement as MF4',
            str(Path(folder) / f'{stem}_decoded.mf4'), 'MF4 Files (*.mf4)')
        if not path:
            return
        if not path.lower().endswith('.mf4'):
            path += '.mf4'
        if source and Path(path).resolve() == Path(source).resolve():
            QMessageBox.warning(self, 'Not saved',
                                'Choose another name: this is the measurement that is open.')
            return
        series = [self.store.get_series(key) for key in self.store.all_keys()]
        try:
            self._write_mf4([s for s in series if s is not None], path,
                            'Saving decoded measurement')
        except Exception as exc:
            QMessageBox.critical(self, 'Save failed', str(exc))

    def _write_export_csv(self, series_items, path, timebase=None) -> bool:
        # Counted first, as for Excel: a 1 µs recurrence over an hour asked
        # for a table of 3,600 million rows, built whole before any was
        # written, on the window's thread.
        data_rows = ExportService.count_data_rows(series_items, timebase=timebase)
        if data_rows > CSV_MOST_ROWS:
            QMessageBox.warning(
                self, 'Too many rows',
                f'The export would have {data_rows:,} rows, more than the '
                f'{CSV_MOST_ROWS:,} one CSV file is written with.\n\n'
                'Choose a longer recurrence time, a reference signal, or fewer '
                'signals.')
            return False
        if data_rows > CSV_ASK_ROWS:
            answer = QMessageBox.question(
                self, 'Large export',
                f'The export will have {data_rows:,} rows and '
                f'{len(series_items) + 1:,} columns. Writing it can take '
                'minutes, and the window waits until it is done.\n\nContinue?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        ExportService.export_series_to_csv(
            series_items, path, timebase=timebase
        )
        return True

    def _write_export_xlsx(self, series_items, path, timebase=None) -> bool:
        data_rows = ExportService.count_data_rows(
            series_items, timebase=timebase
        )
        max_data_rows = None
        if data_rows + 1 > ExportService.EXCEL_MAX_ROWS:
            cap = ExportService.EXCEL_MAX_ROWS - 1
            answer = QMessageBox.warning(
                self, 'Row limit exceeded',
                f'The data has {data_rows:,} rows, but Excel supports at most '
                f'{ExportService.EXCEL_MAX_ROWS:,} rows per sheet (including the '
                f'header).\n\nContinue and keep only the first {cap:,} rows, or cancel?',
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Ok:
                return False
            max_data_rows = cap
        ExportService.export_series_to_excel(
            series_items,
            path,
            max_data_rows=max_data_rows,
            timebase=timebase,
        )
        return True

    # ── Shortcuts dialog ──────────────────────────────────────────────────

    # Single source-of-truth for all keyboard shortcuts
    _SHORTCUTS: list[tuple[str, str]] = [
        ('F1',              'Getting started — the user guide, in your web browser'),
        ('Ctrl + /',        'Keyboard shortcuts — this list'),
        ('Ctrl + O',        'Open Measurement'),
        ('F9',              'Decode — read the measurement and decode it into signals'),
        ('Ctrl + S',        'Save configuration'),
        ('Ctrl + E',        'Export plotted signals'),
        ('Ctrl + I',        'Measurement info'),
        ('F',               'Fit to Window — rescale X and Y to all data'),
        ('V',               'Fit Vertical — rescale Y only (keep current X)'),
        ('Z',               'Rectangle Zoom on/off — drag a box on the plot to zoom into it'),
        ('Shift + drag on plot', 'In Rectangle Zoom: zoom out around the box; a smaller box zooms out further'),
        ('Double-click on plot', 'In Rectangle Zoom: fit to window, the whole recording'),
        ('Esc',             'Leave Rectangle Zoom, give a maximised panel its room back, or clear the shaded time'),
        ('S',               'Step Mode or Interpolation Mode — each value held until the next sample, or straight lines'),
        ('Space',           'Plot selected signal(s) from the signal tree'),
        ('C',               'Change color of the selected signal'),
        ('R',               'Toggle Cursor 1 and Cursor 2 on/off together'),
        ('M',               'Add a marker at Cursor 1; right-click the plot for more'),
        ('Click on plot',   'Place Cursor 1 there, switching it on if it is off; clears the shaded time'),
        ('Shift + click on plot', 'Place Cursor 2 there, switching it on if it is off'),
        ('Delete',          'Remove selected signal from plot'),
        ('Ctrl + Z',        'Undo last plot action (up to 3 levels)'),
        ('Ctrl + Tab',      'Show the next plot tab (Ctrl + Shift + Tab: the previous one)'),
        ('Double-click on a tab', 'Rename the tab'),
        ('Ctrl + Shift + R','Open the Trace — the raw CAN and LIN frames, as a panel of the tab'),
        ('Ctrl + Shift + Enter', 'Maximise the panel you are in to fill the tab, or give the room back'),
        ('Ctrl + F4',       'Close the panel you are in (Table, XY plot, Trace, ...)'),
        ('Ctrl + Shift + T','Open the panel closed last, where it was'),
        ('Shift + F3',      'In Calculated Signal: Insert function — every function, with how to use each'),
    ]

    def show_shortcuts(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle('Keyboard Shortcuts')
        dlg.resize(560, 420)
        tbl = QTableWidget(len(self._SHORTCUTS), 2, dlg)
        tbl.setHorizontalHeaderLabels(['Shortcut', 'Action'])
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        tbl.verticalHeader().setVisible(False)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        tbl.setAlternatingRowColors(True)
        for row, (key, desc) in enumerate(self._SHORTCUTS):
            tbl.setItem(row, 0, QTableWidgetItem(key))
            tbl.setItem(row, 1, QTableWidgetItem(desc))
        layout = QVBoxLayout(dlg)
        layout.addWidget(tbl)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(dlg.accept)
        layout.addWidget(close_btn)
        dlg.exec()
        dlg.deleteLater()

    def show_about(self) -> None:
        """Show application details and the bundled third-party licence texts.

        Imported lazily so the dialog's licence-file reads stay off the
        startup path.
        """
        from gui.about_dialog import AboutDialog
        dialog = AboutDialog(self.app_name, self.version, self)
        dialog.surveyRequested.connect(self._take_survey)
        dialog.exec()
        dialog.deleteLater()     # it holds every licence text

    def _on_worker_progress(self, message: str) -> None:
        self._log(message)
        self._append_debug_runtime(f'RUNTIME  {message}')
        self._update_status(message, 'Wait for decode to finish')

    def _on_tree_update(self, payload: dict) -> None:
        """Show available signals in tree while decoding is still running."""
        if self._closing:
            return
        self.signal_tree.set_payload(payload)

    def _on_partial_ready(self) -> None:
        """Refresh any live-plotted curves with new samples decoded so far."""
        if self._closing:
            return
        if self.store is None and self._worker is not None:
            # Store is being built by the worker — get reference via worker
            pass   # curves hold direct series references — just redraw
        for panel in self.plot_tabs.panels():
            panel.refresh_plotted_curves()

    def _on_worker_finished(self, store: SignalStore) -> None:
        if self._closing:
            # Finished just before the close's cancel reached it: nothing is
            # left to show it in, and its files go with it.
            frames = getattr(store, 'raw_frame_store', None)
            if frames is not None:
                frames.close()
            store.close()
            return
        self.store = store
        self._update_action_states()
        # Expose store immediately so pending plots and post-decode plots work
        self.signal_tree.set_payload(store.build_tree_payload())
        for panel in self.plot_tabs.panels():
            panel.refresh_decoded()     # a GPS track finds its position here
        self._refresh_generated_signal_tree()
        self.diagnostics_box.setPlainText(store.diagnostics_text)
        self._update_measurement_tab(
            channels=store.channel_summary_text(),
            frames=f'{store.total_frames:,}',
            decoded=f'{store.decoded_frames:,}',
            samples=f'{store.total_samples:,}',
        )
        load_warnings = list(getattr(store, 'load_warnings', ()) or ())
        if load_warnings:
            self._log(
                f'Decode finished with {len(load_warnings)} skipped item(s).'
            )
        else:
            self._log('Decode finished successfully.')
        self._append_debug_runtime(
            '\nLOAD + DECODE RESULT: PASS\n'
            f'Frames: {store.total_frames:,} | '
            f'Decoded: {store.decoded_frames:,} | '
            f'Signals: {len(store.all_keys()):,} | '
            f'Samples: {store.total_samples:,}'
        )
        saved = self._pending_tabs
        self._pending_tabs = None
        if saved is not None:
            self._plot_saved_tabs(saved)
            if saved.carried_over:
                self._temporary_plot_handoff = None
        if load_warnings:
            shown = load_warnings[:20]
            details = '\n'.join(f'• {warning}' for warning in shown)
            if len(load_warnings) > len(shown):
                details += (
                    f'\n• …and {len(load_warnings) - len(shown)} more. '
                    'See Diagnostics for the complete list.'
                )
            QMessageBox.warning(
                self,
                'Measurement partially loaded',
                'Osvanta Bus Log Analyzer loaded all readable channels. The following items '
                f'could not be loaded:\n\n{details}\n\n'
                'The original measurement was not modified.',
            )
            self._update_status(
                'Decode complete with warnings',
                'Readable channels are available; see Diagnostics for skipped items.',
            )
        else:
            self._update_status('Decode complete', 'Select signal(s) and plot them by double-click, right-click, drag, or Space.')

    def _on_worker_cancelled(self) -> None:
        """The load stopped at the close's request: the one line it leaves."""
        self._log('Decode cancelled: the window was closed while the measurement was loading.')
        self._append_debug_runtime('\nLOAD + DECODE RESULT: CANCELLED (window closed)')

    def _on_worker_failed(self, error_message: str) -> None:
        self._log(f'ERROR: {error_message}')
        if self._closing:
            return  # no dialog, and no debug report to keep the app alive
        # Before the modal, so collection is already running behind it.
        self._auto_launch_debug('Decode failed', error_message)
        QMessageBox.critical(
            self,
            'Load failed',
            f'{error_message}\n\n'
            'A forensic report is being collected in the debug window.',
        )
        self._update_status('Load failed', 'Review the log, verify BLF/DBC paths, and try again')

    def _cleanup_worker(self) -> None:
        # No deleteLater on the worker: it lives on the thread that has just
        # stopped, so the deferred delete was never delivered and every
        # finished worker survived with its _live_store — the whole decoded
        # measurement, kept once per Decode until memory ran out.
        # The worker has no parent, so dropping this last reference deletes
        # it here, on the GUI thread, after its thread has stopped.
        self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None
        self._update_action_states()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._measurement_support_preloaded:
            self._measurement_support_preloaded = True
            # Queued, so the window has painted before the import competes
            # with it for the interpreter.
            QTimer.singleShot(0, _preload_measurement_support)
        if not self._survey_start_counted:
            self._survey_start_counted = True
            if survey_prompt.enabled(sys.argv):
                self._survey_timer.start()
        if not self._session_offered:
            self._session_offered = True
            if self._session_restore:
                self._session_timer.start()
                QTimer.singleShot(session_restore.OFFER_DELAY_MS, self._offer_last_session)

    def _session_in_flux(self) -> bool:
        """Whether the session is only part-way to what the user set up: a
        load or calculation running, or a layout waiting for its decode. Kept
        or asked about now, it would replace a whole session with half of one."""
        return (self._thread is not None or self._calc_thread is not None
                or self._pending_tabs is not None)

    def _offer_last_session(self) -> None:
        """Offer to reopen the last session, once the window is up."""
        # Never over work already begun: a file opened, a dialog showing.
        if (self._closing or not self.isVisible() or self.store is not None
                or self.measurement_path or self._session_in_flux()
                or QApplication.activeModalWidget() is not None):
            return
        try:
            data = session_restore.read(self._session_path)
        except (OSError, ValueError) as exc:
            self._log(f'Last session not offered, it cannot be read: {exc}')
            return
        if data is None:
            return
        if session_restore.offered(data):
            self._log('Last session not offered again: it was offered at an earlier start.')
            return
        answer = session_restore.ask_to_reopen(self, session_restore.summary(data))
        # Answered either way, it is not offered again. Marked before it is
        # reopened: a reopening that freezes and is killed never gets to
        # keep the session anew, and would be offered at every start.
        try:
            session_restore.mark_offered(self._session_path, data)
        except OSError as exc:
            self._log(f'Last session is offered again at the next start: {exc}')
        if answer is not session_restore.OfferAnswer.REOPEN:
            return
        self._log(f'Reopening the last session: {self._session_path}')
        # A session saved as a file is that file's configuration again;
        # one never saved still has to be.
        saved_to = session_restore.saved_to(data)
        self._config_path = saved_to
        self._config_snapshot = data if saved_to else None
        self._apply_configuration(data, str(self._session_path))

    def _refresh_last_session(self) -> None:
        """Keep the last session up to date while the user works."""
        if self._closing or self._session_in_flux():
            return
        config = self._configuration_dict()
        if session_restore.holds_something(config):
            self._keep_last_session(config)

    def _keep_last_session(self, config: dict) -> None:
        """Write *config* as the last session, unless it is already."""
        saved_to = (None if session_restore.differs(config, self._config_snapshot)
                    else self._config_path)
        written = (session_restore.as_saved(config), saved_to)
        if written == self._session_written:
            return
        try:
            session_restore.write(self._session_path, config, saved_to)
        except OSError as exc:
            self._log(f'Last session not kept: {exc}')
            return
        self._session_written = written

    def _settle_last_session(self) -> bool:
        """On close: ask about a changed configuration and keep the session.
        False when the user cancels the close."""
        if not self._session_restore or self._session_settled:
            return True
        if not self._session_in_flux():
            config = self._configuration_dict()
            if session_restore.holds_something(config):
                if session_restore.differs(config, self._config_snapshot):
                    answer = session_restore.ask_to_save(self)
                    if answer is session_restore.CloseAnswer.CANCEL:
                        return False
                    if (answer is session_restore.CloseAnswer.SAVE
                            and not self._save_configuration_to(
                                self._config_path or 'osvanta_config.json')):
                        return False
                self._keep_last_session(config)
        self._session_settled = True
        self._session_timer.stop()
        return True

    def _count_start_and_ask_for_survey(self) -> None:
        try:
            state = survey_prompt.count_start(self._user_settings_path)
        except OSError as exc:
            self._log(f'Survey count warning: {exc}')
            return
        self.survey_link.setVisible(state.link_shown)
        # Never over work in progress: with a dialog open or a load running,
        # the request waits for the next start.
        busy = (QApplication.activeModalWidget() is not None
                or bool(self._running_threads()))
        if not state.due or busy or self._closing or not self.isVisible():
            return
        self._answer_survey(state, survey_prompt.SurveyRequestDialog(self).ask())

    def _take_survey(self) -> None:
        """Open the survey from the top row's link, the Help menu or About."""
        self._answer_survey(survey_prompt.load_survey_state(self._user_settings_path),
                            survey_prompt.Answer.TAKE)

    def _answer_survey(self, state: survey_prompt.SurveyState,
                       answer: survey_prompt.Answer) -> None:
        if answer is survey_prompt.Answer.TAKE:
            QDesktopServices.openUrl(QUrl(survey_prompt.SURVEY_URL))
        state = survey_prompt.answered(state, answer)
        self.survey_link.setVisible(state.link_shown)
        try:
            survey_prompt.save_survey_state(self._user_settings_path, state)
        except OSError as exc:
            self._log(f'Survey answer warning: {exc}')

    def closeEvent(self, event) -> None:
        # Asked first: Cancel must find the window as the user left it.
        if not self._closing and not self._settle_last_session():
            event.ignore()
            return
        # Every worker thread is a child of this window, and Qt terminates the
        # application when one is destroyed while it runs. None can be
        # stopped from outside, so a close during Decode, a calculation or
        # an inspection hides the window at once, drops what the work still
        # produces, and completes once the last thread has stopped. A load is
        # asked to stop as well: it ends at its next check, within seconds
        # on the largest file, instead of running on behind a closed window.
        if self._running_threads():
            self._closing = True
            self._calc_queue.clear()
            worker = self._worker
            if worker is not None:
                worker.cancel()
            for widget in (self, *self.findChildren(QWidget)):
                if widget.isWindow() and widget.isVisible():
                    widget.hide()
        self._shutdown_debug_worker()
        if self._running_threads():
            event.ignore()
            self._close_retry.start()
            return
        self._close_retry.stop()
        # Panels in windows of their own come back first: a window left open
        # would keep the application running behind a closed main window.
        for panel in self.plot_tabs.panels():
            panel.panels.dock_all()
        self._release_store()
        super().closeEvent(event)
        if self._closing and QApplication.quitOnLastWindowClosed():
            # Qt quits when the last visible window closes, and this one was
            # hidden first. Does nothing outside a running event loop.
            QApplication.exit(0)

    def _running_threads(self) -> list[QThread]:
        return [thread for thread in self.findChildren(QThread) if thread.isRunning()]

    def _on_plot_selection_changed(self, key: str) -> None:
        self._update_status(f'Selected plot: {key}', 'Delete removes selected plot rows; drag rows to reorder them')

    def _toggle_left_panel(self) -> None:
        self.left_dock.setVisible(not self.left_dock.isVisible())
        self._sync_panel_toggle_buttons()

    #: The log panel's height when it first opens, and the least it keeps.
    _LOG_HEIGHT = 180
    _LOG_LEAST_HEIGHT = 80

    def _toggle_bottom_panel(self) -> None:
        """The log panel's handle: open the panel, or fold it away."""
        self._set_log_open(not self.log_panel_open())
        self._sync_panel_toggle_buttons()

    def log_panel_open(self) -> bool:
        """The log panel is open, not folded away."""
        return self._log_open and self.bottom_dock.isVisible()

    def _set_log_open(self, open_: bool, save: bool = True) -> None:
        """Open the log panel, or fold it away; remembered for the next
        start. Folded, it takes no room at the foot of the window: the plots
        reach down to the status bar, and the panel's name stands at the
        bar's left end, under the handle that opens it."""
        dock = self.bottom_dock
        if self._log_open and not open_ and dock.isVisible() and not dock.isFloating():
            self._log_height = max(dock.height(), self._LOG_LEAST_HEIGHT)
        self._log_open = bool(open_)
        if self._log_open:
            dock.show()
            self.resizeDocks([dock], [self._log_height], Qt.Orientation.Vertical)
        else:
            dock.hide()
        # Not yet while the window is built: the status bar comes after the panels.
        label = getattr(self, 'log_panel_label', None)
        if label is not None:
            label.setVisible(not self._log_open)
        if save:
            try:
                write_setting(self._user_settings_path, 'log_panel_open', self._log_open)
            except OSError:
                pass

    def _sync_panel_toggle_buttons(self) -> None:
        left_visible = self.left_dock.isVisible()
        bottom_visible = self.log_panel_open()
        self.left_edge_btn.setToolTip(
            'Hide the signal panel' if left_visible else 'Show the signal panel')
        self.bottom_edge_btn.setToolTip(
            'Hide the log panel' if bottom_visible else 'Show the log panel')
        self.left_edge_btn.setAccessibleName(self.left_edge_btn.toolTip())
        self.bottom_edge_btn.setAccessibleName(self.bottom_edge_btn.toolTip())
        self._position_panel_toggle_buttons()
        # A panel shown or hidden changes the room the plot area has and the
        # gap kept beside it. Laid out now, the plots take their final size
        # before anything is painted; left to the queued layout passes, they
        # were painted at a size in between first, and then again.
        layout = self.layout()
        if layout is not None:
            layout.activate()
        self._center_layout.activate()

    def _position_panel_toggle_buttons(self) -> None:
        # Each handle lies in the gap between its panel and the plot area,
        # centred along the panel's edge. With the panel hidden or floating
        # it lies on the plot area's edge where the panel docks, and the plot
        # area keeps a gap that wide on that side. Its chevron points the way
        # the panel moves on a click.
        tab = EdgeTab.THICKNESS
        margins = [6, 6, 6, 6]   # left, top, right, bottom
        Arrow = Qt.ArrowType

        side = self.left_edge_btn
        on_right = self.dockWidgetArea(self.left_dock) == Qt.DockWidgetArea.RightDockWidgetArea
        docked = self.left_dock.isVisible() and not self.left_dock.isFloating()
        if not docked:
            margins[2 if on_right else 0] = max(6, tab)
        bottom = self.bottom_edge_btn
        on_top = self.dockWidgetArea(self.bottom_dock) == Qt.DockWidgetArea.TopDockWidgetArea
        bottom_docked = self.bottom_dock.isVisible() and not self.bottom_dock.isFloating()
        if not bottom_docked:
            margins[1 if on_top else 3] = max(6, tab)
        self._center_layout.setContentsMargins(*margins)

        central = self.centralWidget().geometry()
        if docked:
            dock = self.left_dock.geometry()
            x = dock.left() - tab if on_right else dock.right() + 1
            middle = dock.center().y()
        else:
            x = central.right() + 1 - tab if on_right else central.left()
            middle = central.center().y()
        side.move(x, middle - side.height() // 2)
        hide, show = (Arrow.RightArrow, Arrow.LeftArrow) if on_right else (Arrow.LeftArrow, Arrow.RightArrow)
        side.set_arrow(hide if self.left_dock.isVisible() else show)
        side.raise_()

        if bottom_docked:
            dock = self.bottom_dock.geometry()
            y = dock.bottom() + 1 if on_top else dock.top() - tab
            middle = dock.center().x()
        else:
            y = central.top() if on_top else central.bottom() + 1 - tab
            middle = self.rect().center().x()
        bottom.move(middle - bottom.width() // 2, y)
        hide, show = (Arrow.UpArrow, Arrow.DownArrow) if on_top else (Arrow.DownArrow, Arrow.UpArrow)
        bottom.set_arrow(hide if self.log_panel_open() else show)
        bottom.raise_()

    def eventFilter(self, watched, event) -> bool:
        if (watched is self.centralWidget()
                and event.type() in (QEvent.Type.Resize, QEvent.Type.Move)):
            self._position_panel_toggle_buttons()
        if (event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show,
                             QEvent.Type.Hide)
                and hasattr(self, 'left_dock')      # not while the window is built
                and (watched in (self.plot_tabs.plots, self.plot_tabs.strip, self.left_dock)
                     or watched is getattr(self.plot_tabs.current(), 'plot_header', None))):
            self._line_up_signal_panel()
        return super().eventFilter(watched, event)

    def _line_up_signal_panel(self) -> None:
        """Line the signal panel's two cards up with the plot area's
        (gui.signal_tree). The head's card starts level with the plot tabs
        and ends a gutter above the table's and plot's cards; the tree's card
        is level with those cards, top and bottom, and its band is as high as
        the time plot's. Floating, the panel keeps its own even margin."""
        tree, dock = self.signal_tree, self.left_dock
        panel = self.plot_tabs.current()
        cards = panel.panels if panel is not None else None
        if (not self.isVisible() or not dock.isVisible() or dock.isFloating()
                or cards is None or not cards.isVisible()):
            tree.place_cards()
            return

        def top(widget) -> int:
            return widget.mapTo(self, QPoint(0, 0)).y()

        # Its outer side keeps the window's margin; the side toward the plot
        # area has none, as the gap there holds the panel's handle.
        on_right = self.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea
        left, right = (0, SIGNAL_PANEL_MARGIN) if on_right else (SIGNAL_PANEL_MARGIN, 0)
        strip_top, cards_top = top(self.plot_tabs.strip), top(cards)
        # Too little room for its name and the search box: the head's card
        # starts higher, still a gutter above the tree's.
        head_height = max(cards_top - GUTTER - strip_top,
                          tree.search_card.minimumSizeHint().height())
        body = tree.body
        tree.place_cards(left, right,
                         head_top=max(0, cards_top - GUTTER - head_height - top(dock)),
                         head_height=head_height,
                         below=max(0, top(body) + body.height() - cards_top - cards.height()),
                         band_height=panel.plot_header.height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_panel_toggle_buttons()

    def _on_background_color_changed(self, color: str) -> None:
        if self._spreading_background:
            return
        self._log(f'Plot background color changed: {color}')
        # Every tab has the one background.
        self._spreading_background = True
        try:
            for panel in self.plot_tabs.panels():
                if panel.background_color() != color:
                    panel.set_background_color(color)
        finally:
            self._spreading_background = False

    def _on_signal_color_changed(self, key: str, color: str) -> None:
        self._log(f'Signal color changed: {key} -> {color}')

    def _on_signal_line_style_changed(self, key: str, style: str) -> None:
        self._log(f'Signal line style changed: {key} -> {style}')

    def _set_ready_status(self) -> None:
        self._update_status('Ready', self._OPEN_MEASUREMENT_STEP)

    # Shown while the window waits for the background import of the file
    # readers: a first start after an install or update reads them from disk.
    READER_WAIT_STATUS = ('Preparing the file readers…',
                          'One moment: the first start after an install or update takes longer')

    def _show_reader_wait(self, waiting: bool) -> None:
        """Say why the window waits for the file readers, and put the status
        back once it no longer does (measurement_support.ready())."""
        if waiting:
            self._status_before_reader_wait = self._status_args
            self._update_status(*self.READER_WAIT_STATUS)
            return
        before, self._status_before_reader_wait = self._status_before_reader_wait, None
        if before is not None and self._status_args == self.READER_WAIT_STATUS:
            self._update_status(*before)

    def _update_status(self, state: str, next_step: str) -> None:
        self._status_args = (state, next_step)
        self.status_state_label.setText(f'State: {state}')
        self.status_next_step_label.setText(f'Next: {next_step}')
        self._status_overlay = (f'State: {state}', f'Next: {next_step}')
        for panel in self.plot_tabs.panels():
            panel.set_status_overlay(*self._status_overlay)

    # Actions enabled/disabled per app state
    # needs_file  = requires measurement file to be selected
    # needs_store = requires decode to have completed
    _ACTS_ALWAYS_ENABLED = {'Open Measurement', 'Open configuration'}
    _ACTS_NEEDS_FILE  = {'Decode'}
    _ACTS_NEEDS_STORE = {'Save configuration', 'Calculated Signal', 'Export plotted signals',
                         'Save decoded measurement as MF4', 'Measurement info'}

    def _update_action_states(self) -> None:
        """Grey out toolbar actions that are not yet usable."""
        has_file  = bool(self.measurement_path or self.blf_path)
        has_store = self.store is not None
        for name, act in self._toolbar_actions.items():
            if name in self._ACTS_ALWAYS_ENABLED:
                act.setEnabled(True)
            elif name in self._ACTS_NEEDS_STORE:
                act.setEnabled(has_store)
            elif name in self._ACTS_NEEDS_FILE:
                act.setEnabled(has_file)
        if hasattr(self, 'btn_clear_plot'):
            self.btn_clear_plot.setEnabled(has_store and self._calc_thread is None)
        if self._calc_thread is not None and 'Calculated Signal' in self._toolbar_actions:
            for name in (
                'Calculated Signal', 'Decode',
                'Save configuration', 'Export plotted signals',
            ):
                self._toolbar_actions[name].setEnabled(False)
            # Open Measurement and Open configuration remain available while calculating.
        if self._thread is not None:
            # Refused anyway while loading (see load_data); greyed out so a
            # click made while the window looks stuck does nothing at all.
            for name in ('Open Measurement', 'Decode', 'Open configuration'):
                self._toolbar_actions[name].setEnabled(False)
        # Keep the Trace discoverable after every load. For decoded-only MDF or
        # CSV data the action explains why an authentic raw trace is unavailable.
        _rfs = getattr(self.store, 'raw_frame_store', None) if self.store else None
        has_trace = has_store and _rfs is not None and len(_rfs) > 0
        if hasattr(self, '_act_can_trace'):
            self._act_can_trace.setEnabled(has_store)
            self._act_can_trace.setToolTip(
                'Open the Trace: the raw CAN and LIN frames (Ctrl+Shift+R)'
                if has_trace
                else 'Show why this measurement has no Trace'
            )

    def _show_trace_state(self) -> None:
        """The Trace's button is enabled, and explained, as its action is."""
        self.btn_trace.setEnabled(self._act_can_trace.isEnabled())
        self.btn_trace.setToolTip(self._act_can_trace.toolTip())

    _OPEN_MEASUREMENT_STEP = "Click 'Open Measurement' to open a BLF, ASC, MF4, MDF or CSV file."

    def _next_step_message(self) -> str:
        mpath = self.measurement_path or self.blf_path
        if not mpath:
            return self._OPEN_MEASUREMENT_STEP
        if dbc_required_for(mpath) and self.channel_config.is_empty():
            suffix = Path(mpath).suffix.lower()
            if suffix in ('.mf4', '.mdf'):
                return "MDF bus log detected — database required. Click 'Databases' to configure."
            return "Database required — click 'Databases' to configure channel mapping."
        if has_mixed_mdf_content(mpath) and self.channel_config.is_empty():
            return (
                "Decoded MDF signals are ready; add a database and decode again to use "
                "embedded CAN frames."
            )
        return "Click 'Decode', then select signal(s) to plot."

    def _update_measurement_tab(self, channels: str = '', frames: str = '', decoded: str = '', samples: str = '') -> None:
        mpath = self.measurement_path or self.blf_path
        lines = [
            f'File: {mpath or ""}',
            f'Database:  {self.dbc_path or "(not required)"}',
            f'Channels: {channels}',
            f'Frames: {frames}',
            f'Decoded Frames: {decoded}',
            f'Samples: {samples}',
        ]
        self.measurement_box.setPlainText('\n'.join(lines))

    def _log(self, message: str) -> None:
        self.log_box.append(message)
        app_log.record(message)

    def _log_missing_signals(self, keys: list[str]) -> None:
        """Say which signals a batch of adds did not find: the first ones by
        name, one per line as before, the rest counted in one line. A
        configuration naming 20,000 missing signals wrote 20,000 lines and
        held the window 6 s."""
        for key in keys[:MISSING_SIGNALS_NAMED]:
            self._log(f'Signal not found: {key}')
        if len(keys) > MISSING_SIGNALS_NAMED:
            self._log(f'Signal not found: {len(keys) - MISSING_SIGNALS_NAMED:,} more')
