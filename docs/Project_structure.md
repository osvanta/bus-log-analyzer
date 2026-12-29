bus-log-analyzer/
├── app.py                        # Entry point, APP_NAME="Osvanta Bus Log Analyzer", APP_VERSION
├── core/
│   ├── models.py                 # RawFrame, DecodedSignalSample dataclasses
│   ├── bus_types.py              # BusType (CAN/LIN), (bus, channel) identity, label/sort/encode helpers
│   ├── channel_config.py         # ChannelConfig: {(bus, channel) → DBC/ARXML/LDF}, decoder cache, save/load .osvanta_ch (v3)
│   ├── signal_store.py           # SignalStore, SignalSeries (array.array storage)
│   ├── sample_file.py            # Decoded samples kept in a temporary file instead of the heap, so memory does not grow with the measurement
│   ├── raw_frame_store.py        # Batched CAN+LIN Trace store: compact metadata + 64 B/frame mmap payload; error/remote/BRS flags, BusStatus records
│   ├── dbc_decoder.py            # DBCDecoder with 3-level cache — .dbc, .arxml, .ldf (via DBC conversion)
│   ├── vectorized_decoder.py     # NumPy DBC decode, sparse multiplex filtering, short frames decode only what fits, cantools fallback
│   ├── blf_reader.py             # BLF decompression into packed column batches; CAN + LIN objects
│   ├── blf_bulk_reader.py        # BLF read into packed frame columns with NumPy and threads instead of a Python loop
│   ├── can_errors.py             # Which error a CAN error frame reports: the kinds, their Trace text, and the codes of BLF, ASC, MF4 and TRC read into them
│   ├── export.py                 # CSV export
│   ├── mf4_writer.py             # Decoded signals → MF4 (asammdf); marks each group's bus channel so the file reopens with the same keys; plot markers become MF4 marker events
│   ├── converter.py              # Tools ▸ Convert files: join / cut / keep signals / resample; MF4·MDF via asammdf, BLF·ASC frames via python-can, TRC via its reader
│   ├── asammdf_fixes.py          # asammdf's bus-logging decode made to match the decoder: signed 8-bit off a byte boundary, J1939 "not available" kept, no −0.0; a window of records read from its own blocks
│   ├── asammdf_guard.py          # Stops asammdf writing past the end of a channel's sample buffer (upstream overrun)
│   ├── measurement_info.py       # A file's own information: MF4 header, events, attachments; BLF start/stop; ASC date line; TRC version, start, connections, events
│   ├── signal_statistics.py      # Min / max / mean / std dev / RMS / samples of a signal over a time range
│   ├── xy_data.py                # The points of an XY plot: Y and a colour signal held onto the X signal's sample times, cut to a time range, thinned evenly
│   ├── histogram.py              # How long a signal spent at each value: time-weighted bars, gap limit, automatic/width/typed bins, the stretches a bar covers
│   ├── residency.py              # How long two signals spent together in each grid cell (load collective): time cut at both signals' samples, gap limits, a third signal's mean per cell, cell stretches, table text
│   ├── gps_track.py              # GPS track: the latitude and longitude found among the decoded signals by name, unit and values; fixes cleaned (missing, out of range, "not available", 0/0); breaks at a lost fix or a jump; laid flat in metres north up; distance with standing wander left out; the passes near a point, the times inside a box
│   ├── map_tiles.py              # Map files for the GPS track: a raster MBTiles file kept on the PC, opened read only (never fetched over the network); Web Mercator tile arithmetic, the zoom whose tile pixels match the screen's, the tiles over an area, rows turned round from MBTiles' south-up count; vector tiles and other files refused with the reason; the credit to show
│   ├── state_lane.py             # State lanes: which signals become one (a value table and up to 16 values, or a 0/1 bit), their stretches, colour per value (fault words red), what to draw at a zoom (narrow neighbours as one busy block)
│   ├── debug_inspector.py        # Read-only forensic probes of a measurement that failed to load; the readers stay untouched
│   ├── signal_properties.py      # Right-click ▸ Properties: a signal's definition, looked up again in its channel's database; file-decoded and calculated signals; why none was found; the raw value on the bus for the signal table's Hex column
│   ├── trace_differences.py      # Trace Δt and changed bytes: each frame's previous frame of the same ID, channel and kind, indexed in chunks (4 B/frame)
│   ├── signal_selection.py       # Convert files' saved signal selections: match by name or pattern, read/write .txt lists
│   ├── formula_catalog.py        # Insert Function's list: every formula function, operator and constant, by category, with argument help and examples
│   ├── calculated_signals.py     # Calculated signals: formula parsing and checking (never eval), NumPy evaluation, the diagnostic counter
│   ├── formula_library.py        # Formula libraries: calculated-signal definitions saved and loaded as a file of their own
│   ├── readers/
│   │   ├── __init__.py           # reader_factory(), dbc_required_for(), bus-tagged prescan_measurement()
│   │   ├── db_format.py          # SUPPORTED_DB_SUFFIXES (.dbc/.arxml/.ldf), LDF→DBC conversion, message lengths
│   │   ├── base.py               # MeasurementReader protocol
│   │   ├── blf_can_reader.py     # BLF packed-batch + DBC/ARXML vectorized pipeline
│   │   ├── blf_content.py        # Which buses a BLF holds; catches logs that read as empty
│   │   ├── asc_can_reader.py     # Direct classic CAN/CAN-FD/LIN ASC column-array parser
│   │   ├── trc_can_reader.py     # PEAK trace (.trc) 1.0–3.0 column-array parser, written from PEAK's published format
│   │   ├── mdf_reader.py         # Pre-decoded MDF batched arrays + CAN/LIN bus-logging probe
│   │   ├── mdf_can_reader.py     # Bus-logging MF4: raw frames in bulk through the BLF decode path; asammdf extraction for mixed files
│   │   ├── mdf_recovery.py       # Bounded, non-destructive recovery of a partially corrupt MF4, in a temporary copy
│   │   └── csv_reader.py         # Wide and narrow CSV
├── gui/
│   ├── main_window.py            # MainWindow, top row, config save/load, plot_finding()
│   ├── load_worker.py            # LoadWorker (QThread): native MDF arrays + batched CAN-raw vectorized decode paths
│   ├── plot_widget.py            # PlotPanel: normal / multi-axis / stacked, dual cursors, zoom_to_time(), signal table columns chosen from its header (Hex, Δ C2−C1, statistics), its name column headed "Signal name", Table view, measurement events; its tab's panels in a PanelArea, the time plot's card headed by a band with the cursor readout, the signal table a card level with it
│   ├── plot_tabs.py              # PlotTabs: tabs of plots, each with its own PlotPanel; drop and move signals between tabs, synchronized time and cursors, tabs (and their panels) in configurations
│   ├── panel_area.py             # PanelArea: a tab's panels (time plot, Table, XY views, CAN Trace) tiled by splitters or tabbed together, each drawn as a card with even gaps between (Card draws one for a widget beside them, gutter_splitter splits two cards with the same gap), a panel's header row a HeaderBand; titles drawn as plot tabs where panels share a place, elsewhere a panel's maximise, undock and close at its own header's right end (PanelButtons); maximise, close and reopen where it was, undock to an own window and dock back (✕ closes), rename in place; layouts in configurations
│   ├── tab_drawing.py            # The plot tabs' drawing (outlined tab, curving feet, small raised "x"), shared by the plot tabs and the panels' titles
│   ├── stack_sections.py         # MultiStack: the signal table split into one section per stack, level with it (filtered views of the table's model), a line between stacks
│   ├── state_lane.py             # Drawing a state lane: labelled coloured stretches, hatched busy blocks, a click on a stretch; the name axis of a lane row
│   ├── plot_tag.py               # The user's tag under the signal table: their text, user name and date, kept beside the application
│   ├── tabular_view.py           # Table view: plotted signals on the union of their sample times, a virtual model
│   ├── plot_toolbar.py           # Plot toolbar parts: a button that opens a menu, the plot layouts by name
│   ├── xy_view.py                # XY views, each a panel of one kind, as many per tab as wanted: XY plot (one signal against another, coloured by a third; a click places Cursor 1), histogram (one signal's time at each value), residency map (two signals' time per grid cell); follow the time shown, mark the cursors, a clicked bar or cell is shaded on the plot; settings behind a gear, applied by Update; colour scale and pointed-at reading drawn over the plot
│   ├── gps_view.py               # GPS track view, a panel like the XY views (Views ▸ Add GPS track): the route on an equal-scale grid with scale bar and north arrow, coloured by a chosen signal, dimmed outside the time shown, dashed where there was no fix; cursor marks; a click places Cursor 1 (again for the next pass), Shift+drag shades the times inside a box; settings behind a gear
│   ├── map_background.py         # The map under the GPS track: the tiles the view shows, at the zoom that suits it, each placed by its corners' latitude and longitude so the streets lie under the route; a missing tile cut from a coarser one; decoded tiles kept up to a limit; none when zoomed out far beyond what the file holds
│   ├── measurement_info.py       # File ▸ Measurement info dialog
│   ├── load_debug_window.py      # Session-only plain-text window for measurement load forensics (Debug mode)
│   ├── signal_properties_dialog.py # Right-click a signal ▸ Properties window: Signal and Value table tabs, Copy
│   ├── converter_dialog.py       # Tools ▸ Convert files dialog (runs core.converter off the GUI thread)
│   ├── user_settings.py          # One setting at a time in the user's settings file
│   ├── overflow_row.py           # OverflowButtonRow: plot buttons that do not fit move into a "»" menu
│   ├── edge_tab.py               # EdgeTab: the small flat handle on a panel edge that shows or hides it
│   ├── plot_icons.py             # Monochrome plot button icons, drawn from SVG in the palette's text colour
│   ├── bin_menu.py               # BinMenu: a menu whose rows carry a waste bin, in one column at its right clear of the longest text, that deletes what the row stands for (Go to marker, the markers button's menu, the views in Views ▾); stays open on the rest, Delete deletes the highlighted row
│   ├── brand_logo.py             # BrandLogo: the Osvanta logo at the status bar's right end, in the light or dark theme's colours
│   ├── signal_tree.py            # SignalTreeWidget with live search, in two cards drawn as the panels are: its name over the search box (the dock's title row), and the tree under a band with Collapse and Expand; the window lines them up with the plot area (place_cards)
│   ├── raw_frame_dialog.py       # Sliding-window CAN/LIN Trace (RawFrameStore, no cap), a panel of a plot tab; Δt, changed-byte highlight, follows plot Cursor 1
│   ├── dbc_manager.py            # Database Manager dialog: per-bus-channel DBC/ARXML/LDF, match quality bars
│   ├── splash.py                 # SplashScreen — minimisable, taskbar-visible splash screen
│   ├── gc_guard.py               # Runs Python's cyclic garbage collector on the GUI thread only
│   ├── app_data.py               # Where logs and settings live: %LOCALAPPDATA%\Osvanta\BusLogAnalyzer when packaged (~/.local/share/Osvanta/BusLogAnalyzer on Linux), next to app.py from source
│   ├── fonts.py                  # The monospace and interface typefaces: Consolas and Segoe UI on Windows, the desktop's own elsewhere
│   ├── crash_log.py              # BLA_crash.log: Qt fatal errors, native crashes, freezes, uncaught exceptions
│   ├── app_log.py                # busloganalyzer_applog.log: every Log line and the warnings behind them, rotated at 1 MB
│   ├── session_restore.py        # Last session: asks Save / Don't save / Cancel on close, keeps osvanta_last_session.json (refreshed each minute), offers it at start
│   ├── survey_prompt.py          # User survey request on the 10th start, and the top row's link after "Remind me later"; state in osvanta_user_settings.json
│   ├── top_row.py                # The top row's File and Tools menus and its Decode button: bold, its icon beside the word
│   ├── window_frame.py           # TitleRow: the top row in place of the title bar, with the window buttons drawn as Windows 11 draws them
│   ├── insert_function_dialog.py # Calculated Signal ▸ Insert function (Shift+F3): categories, functions, how to use each
│   ├── calculated_signal_dialog.py # Calculated Signal dialog: formula editor, help, formula-library picker, calculation off the GUI thread
│   ├── help_menu.py              # The top row's Help menu: Getting started (F1), keyboard shortcuts, GitHub Discussions and issues, the log folder, the survey, About
│   ├── about_dialog.py           # About: version, licence, the bundled third-party licence texts, the survey link
│   ├── release_test/             # Hidden --release-test: drives the built app through real measurements; --known-good adds timing against fixed limits (timing.py)
│   │   ├── plan.py               # Folder layout → measurements, databases, scenarios
│   │   ├── driver.py             # Works one scenario's toolbar steps inside the running app
│   │   ├── runner.py             # Restarts the app once per scenario, progress window
│   │   └── report.py             # Verdicts from exit codes and crash-log sessions; anonymised report
├── resources/
│   ├── splashscreen.png          # 1635 × 962 splash image
│   ├── app_icon.png              # 1024 × 1024 app icon source
│   ├── app_icon.ico              # Multi-resolution ICO (256/128/64/48/32/16 px)
│   └── release_readme.txt        # README.txt beside the built executables
├── requirements.txt              # What the application needs; LGPL libraries pinned
├── requirements-dev.txt          # What the tests and the lint need on top of the application
├── requirements-release.in       # requirements.txt + PyInstaller: the input of the release lock
├── requirements-release.txt      # The release lock: every package, version and hash CI installs
├── BusLogAnalyzer.spec           # PyInstaller spec, bundles resources/, config/ and ldfparser grammars;
│                                 #   builds BusLogAnalyzer.exe and appdebugger.exe (-X dev); on Linux and
│                                 #   macOS the same two without the suffix
├── run_dev.bat, run_dev.sh       # Start from source: Windows, and Linux or macOS
├── build.bat, build_portable.bat # Build the portable folder on Windows
├── build.sh                      # Build the folder on Linux or macOS
├── .github/workflows/build.yml  # On a v*.*.* tag: test, build, SBOM and SHA-256 sums; a separate job publishes
├── .github/workflows/pr.yml     # On a PR: protected paths, dependency audit, lint, tests, portable build
├── .github/workflows/guide.yml  # Retired and disabled: it built the former user guide, now part of the website
└── .github/dependabot.yml       # Monthly updates of the commit-pinned GitHub Actions


## Validated loading and decoding architecture — protected

The BLF, ASC, MF4, and MDF loading/decoding implementation described below is
fully tested and accepted. It must not be changed without explicit permission
from the project owner. See `PR_Policy.md` for the complete protected-file list.

### Entry and format selection

1. `gui/main_window.py` owns file selection, lightweight channel/ID pre-scan,
   database configuration, and the **Decode** worker lifecycle.
2. `core/readers/__init__.py` detects the measurement format, distinguishes
   pre-decoded MDF from MDF bus logging, enforces DBC/ARXML requirements, and
   constructs the correct reader.
3. `core/channel_config.py` maps physical bus channels to DBC/ARXML/LDF files
   and caches decoders. Channels are identified by `(bus, number)` rather than a
   bare integer, because `CAN 1` and `LIN 1` can both exist in one MF4 and would
   otherwise collide. Channel `0` is the all-channels fallback **per bus**, so an
   All-LIN database is never handed to CAN extraction.

### LoadWorker dispatch

`gui/load_worker.py` is the central background pipeline and selects exactly
one accepted path. It sits in `gui/` because it is a Qt worker (a `QObject`
whose signals cross to the GUI thread); `core/` imports no Qt at all, which
`tests/test_core_imports_no_gui.py` enforces.

- **MF4/MDF bus logging:** `MDFCANReader.iter_decoded_channel_arrays()` calls
  `asammdf.MDF.extract_bus_logging()` once and bulk-imports decoded NumPy
  arrays. It preserves channel/message metadata and value-to-text conversion.
  The older raw-frame vectorized path remains a compatibility fallback.
- **Pre-decoded MF4/MDF:** `MDFReader.iter_channel_arrays()` batches channels
  by MDF channel group and imports arrays directly without a DBC.
- **ASC + database:** `ASCCANReader.iter_raw_batches()` parses classic CAN,
  CAN-FD and LIN ASC text directly into packed column batches without
  allocating a `can.Message` or `RawFrame` per record.
- **TRC + database:** `TRCCANReader.iter_raw_batches()` does the same for PEAK
  trace files, every version from 1.0 to 3.0, choosing the line layout from the
  `$FILEVERSION` (and, from 2.0, the `$COLUMNS`) header line. python-can's
  `TRCReader` is not used: it fails on 1.2, 3.0 and 1.0 files with error frames.
  Times are absolute (`$STARTTIME`, local wall clock, as BLF's start) from 1.1
  on. What the store cannot hold — CAN XL frames, CAN XL protocol exceptions,
  J1939 messages over 64 bytes, unreadable lines — is counted in
  `load_warnings`. Other programs save `.trc` files too (text logs starting
  `@ TEXT @`, for one): a file none of whose first 20 lines of data reads as a PEAK trace
  line is refused when its header is read, so Load, Measurement info and
  Convert files say why instead of loading nothing.
- **BLF + database:** `BLFReaderService.iter_raw_batches()` uses python-can for
  BLF container decompression and emits packed column batches without
  per-frame tuples at the LoadWorker boundary. LIN objects, which python-can
  skips, are parsed by `_PackedBLFReader` itself.

The bulk vectorised decode reads the bus back out of the raw-frame flags and
keys decoders by `(bus, channel)` through `ChannelConfig.bus_decoder_map()`.
The remaining per-frame loops still match against `RawFrame.channel`, a bare
integer, and keep using `ChannelConfig.can_decoder_map()`: handing them the
bus-tagged mapping would fill the lookup with tuple keys no integer can match,
and decoding would silently yield nothing instead of raising.

### LIN bus logging (MF4/MDF, BLF and ASC)

MF4/MDF decodes LIN through the same `extract_bus_logging()` call as CAN, with
both databases passed in one `database_files={"CAN": [...], "LIN": [...]}`
argument. BLF and ASC take a different route to the same result — see
**LIN from BLF and ASC** below.

- Bus type is **discovered from the file, never chosen by the user**: CAN groups
  appear as `CAN_DataFrame`, LIN groups as `LIN_Frame`, each with its own
  `BusChannel` numbering. `MDFCANReader._decoded_group_metadata()` recovers the
  bus from asammdf's acquisition source (`LIN{n}.LIN_Frame.ID=0x{id}`), so a
  database's file extension is never used to infer the bus — a `.dbc` legitimately
  describes a LIN cluster.
- `.ldf` support requires `ldfparser`, which is what makes `canmatrix.formats.ldf`
  importable. `db_format.ldf_support_available()` checks this up front because a
  missing ldfparser otherwise surfaces as a bare `KeyError` from inside asammdf.
- LIN frames share the CAN Trace store rather than a separate one: a 6-bit LIN ID
  fits the uint32 ID column, a LIN payload is at most 8 of 64 bytes, and the bus
  is carried in a previously unused flag bit. The 64-byte record layout is
  unchanged.
### LIN from BLF and ASC

python-can models CAN only: its BLF reader *skips* LIN objects and its ASC
reader has no LIN handling at all, so a LIN-only Vector log used to load as an
empty measurement with no error and nothing to point at.

- **The LDF becomes DBC text, and the existing pipeline does the rest.**
  `db_format.ldf_to_dbc_string()` reads the LDF with canmatrix/ldfparser and
  dumps DBC into memory; `load_database_file()` hands that to cantools. A LIN
  signal is laid out inside its frame exactly as a CAN signal is, so past that
  point there is no LIN-specific decoding — `DBCDecoder`, `VectorizedDBC`, the
  match bar and the debug inspector all apply unchanged. The conversion
  preserves frame IDs, bit layouts, scaling and value tables, and produces the
  same names and values as asammdf's own LDF handling, which is what keeps a
  signal key such as `LIN1::DoorCmd::WindowPos` stable across containers.
- **The bus rides in the flags byte.** `_PackedBLFReader` and the ASC batch
  parser already emit the byte that *is* the `RawFrameStore` flags column, so
  setting `FLAG_LIN` carries the bus end to end without widening a batch tuple
  or changing a dtype.
- **`_PackedBLFReader` parses `LIN_MESSAGE2` (57) and `LIN_MESSAGE` (11).**
  Type 57's field offsets are verified against a real 7,275-object CANoe log;
  type 11 is the pre-2005 layout, implemented from the documented struct and
  unverified. Other LIN objects — errors, sleep, wakeup, schedule changes — are
  counted and skipped: they are bus events, not frames.
- **LIN channel numbers are used as stored.** BLF holds them 1-indexed; the CAN
  path adds one only to undo python-can's own `channel - 1`, which the packed
  reader bypasses.
- **The bulk decode groups on `(bus, channel, arb_id)`**, with the bus in bit 40.
  LIN IDs are 6-bit and overlap the low CAN range, so CAN 1 and LIN 1 can carry
  the same frame ID; grouping without the bus merges them and lets one
  database decode both. `ChannelConfig.bus_decoder_map()` is the bus-tagged
  counterpart to `can_decoder_map()` for this one loop.
- **Match scoring uses frame length as well as frame ID for LIN.** Every LIN
  cluster numbers from 0, so unrelated LDFs routinely declare the same IDs — in
  the CANoe sample, `Door.ldf` scores a perfect ID match against *both* LIN
  channels and belongs to one. `PrescanResult.lengths_per_channel` carries the
  observed lengths; it is empty for CAN, so CAN scoring is unchanged.
- **A short frame yields only the signals that fit in its bytes.**
  `LoadWorker` hands `MessageVectorDecoder.decode` each frame's length, so a
  signal past the end of a frame gets no sample from it, as cantools
  (`allow_truncated`) and the CAN Trace decode it, instead of a value read from
  the padding of the fixed 64-byte record. `LoadWorker` counts frames shorter
  than the message they matched and reports the total — the visible symptom of
  a database on the wrong channel. A bus-logging MF4 is decoded by asammdf,
  which reads the padding; `MDFCANReader` finds the frames shorter than their
  message from `DataLength` (keeping only those, so memory follows their
  number), matches them to asammdf's samples by time stamp, and leaves out
  the same samples in the lazy and the eager read, reporting the count among
  the load warnings. LIN too: asammdf gathers a LIN frame ID's frames from
  every LIN bus into each bus's group, so `MDFCANReader` also leaves out the
  samples from another bus's frames, and reads the LIN bus channels from the
  frames themselves (asammdf's LIN keys are frame IDs, not channels).
- **A value table names raw values; a signal plots its physical values.**
  Each sample's label is the table's text for its raw value, or the physical
  value where the table has none, as cantools gives it with
  `decode_choices=True`. The decoder's labels (`ChoiceLabels`,
  `DBCDecoder.decode_frame`) turn the physical value back into its raw one
  with the signal's scale and offset before the lookup. asammdf writes a
  bus-logging MF4's table as a range-to-text conversion whose default is the
  scaling; `MDFReader` reads such a channel raw, takes the default's result as
  its values and the conversion's text as its labels (`TableLabels`, worked
  out when shown). A table with a text default, as this application's own
  MF4 export writes, keeps the stored value.
- **asammdf decodes a bus-logging MF4 as the decoder decodes the same frames.**
  `core/asammdf_fixes.py`, installed with the overrun guard by
  `core/readers/__init__.py`, corrects asammdf 8.8.27 where it differs: a
  signed 8-bit signal off a byte boundary is sign-extended (0xFC is −4, not
  252); a J1939 signal "not available" in every sample is kept, as BLF and ASC
  show it, since the application never applies asammdf's J1939 invalidation
  marks; and a linear conversion with a negative factor and no offset gives
  0.0 for raw 0, not −0.0 (MDF3 too). It also reads a window of records
  (`record_offset`, `record_count`) from the blocks that hold it: asammdf's
  own `get` and `select` read and decompress the whole group for a window of
  a group of 200 MB or more, which made a 5 GB bus log take hours. Rerun
  `tests/test_asammdf_fixes.py` and `tests/test_asammdf_windowed_reads.py`
  after any asammdf upgrade.
- **A bus-logging MF4 of raw frames alone loads as a BLF does.**
  `MDFCANReader.iter_raw_batches` hands the `CAN_DataFrame` and `LIN_Frame`
  groups to the loader in the BLF reader's column layout, a chunk of records
  at a time, and `LoadWorker._run_can_raw_vectorized` decodes them in bulk
  (`decodes_from_raw_frames`); the store is sorted by time, since the groups
  arrive one after another. asammdf's `extract_bus_logging` read the file once
  per database, once more for the frame lengths and once for the CAN Trace, in
  asammdf's per-fragment Python. A mixed file -- raw frames beside channels the
  recorder decoded -- keeps asammdf's extraction and its lazy reads. The
  pre-scan behind "Scanning channels" reads the first 50,000 records of each
  CAN group through asammdf with `process_bus_logging=False`: python-can's
  `MF4Reader` let asammdf build its bus-logging map on open, which reads every
  frame in the file. `tests/test_mf4_raw_frame_route.py`.
- `blf_content.py` scans object types — stopping at the first CAN object, so a
  normal CAN log costs one container — and `reader_factory` refuses a BLF
  holding *neither* CAN nor LIN. That check runs **before** the database check:
  no database can help a file with no decodable frames.
- An `.ldf` is still refused for raw CAN CSV, which has no bus dimension.

### CAN-raw storage and decode

1. `RawFrameStore.append_raw_batch()` bulk-appends compact metadata and writes
   packed 64-byte payload records. After sealing, the payload file is memory
   mapped for CAN Trace access and vectorized decoding.
2. `VectorizedDBC` groups frames by `(channel, arbitration_id)` and performs
   NumPy signal extraction. Simple little-endian multiplexing is vectorized;
   inactive multiplex branches and failed rows are not inserted as samples.
   A frame whose multiplexer value the database does not define keeps its
   multiplexer and non-multiplexed signals, as asammdf does; only that
   branch's signals get no value (`dbc_decoder.decode_known_branches` where
   cantools would reject the frame, in the CAN Trace too).
   Unsupported layouts use the verified cantools fallback.
3. `SignalStore.add_series_bulk()` receives complete timestamp/value arrays.
   Do not alter `core/signal_store.py` as part of loading/decoding work without
   separate explicit permission.
4. The final tree payload and partial/completion signals are delivered to the
   GUI only through the existing LoadWorker signal wiring.
5. Frames that are not messages are kept, flagged, and never decoded:
   `FLAG_ERROR` (error frame) and `FLAG_REMOTE` (remote frame; its DLC is the
   length it asked for) group apart from the data frames of their ID
   (`_frame_keys()` bit 42) and are skipped by the decode. `FLAG_BRS` marks a
   CAN FD frame sent with bit rate switch. Readers set them where the file
   records them: BLF (RTR bit, BRS bit, `CAN_ERROR`, `CAN_ERROR_EXT`,
   `CAN_FD_ERROR_64`), ASC (`ErrorFrame`, `r` frames, the CAN FD BRS column),
   TRC (`ER`/`Error` lines, `RR`/`RTR` frames, the `FB`/`BI` types),
   MF4 bus logging (`CAN_ErrorFrame`, `CAN_RemoteFrame`, `CAN_DataFrame.BRS`)
   and raw CAN CSV (`BRS`, `RTR` columns).
   Which error an error frame reports does not fit the stored row (its flag
   byte is full), so it travels beside the frames: a reader adds one
   `(time, kind)` entry per error frame to its `error_kinds`
   (`core.can_errors.ErrorKinds`), in the order it yields them, and
   `RawFrameStore.name_error_frames()` writes the kind as the row's name once
   the store is sorted and sealed ("Error frame: stuff error"). Entries and
   error rows are matched one to one, in the reader's order or in time order;
   if their count or their times do not agree, no row is named and the load
   log says so, since a wrong kind is worse than none. The error row's
   direction is the node's (receiving or sending) where the code says it,
   else unknown. `tests/test_error_frame_kinds.py`.
6. What a logger records about the bus rather than a frame becomes a
   `BusStatus` record on `RawFrameStore.bus_status`, on the frames' time base:
   BLF driver statistics, driver errors (TEC/REC) and overload frames; ASC
   `Statistic:` and controller status lines; TRC hardware status (`ST`,
   `Warng`), error counters (`EC`, and the counters of an error frame) and
   overload frames (`OF`). Rare, so a plain list.
7. An MF4 written by this application (`core.mf4_writer`) names each channel
   group's bus channel in its acquisition source ("CAN1"), with the application
   as the source's name. `MDFSampleSource.group_channels` reads it back and the
   load worker gives those signals their channel, so the keys
   (`CH1::Message::Signal`) are the original ones. MDF files from any other
   tool keep the `CH?` keys they always had.

### Accepted behavioral invariants

- Physical channel numbering remains consistent across BLF, ASC, and MDF, and is
  now qualified by bus so `CAN 1` and `LIN 1` stay distinct.
- Signal keys keep their historical `CH<n>::Message::Signal` form for CAN. They are
  persisted in saved session configs, so changing them would break every stored
  plot; LIN uses `LIN<n>::` and the friendlier `CAN 1` / `LIN 1` labels are display
  only.
- Channel configs written before version 3 have bare integer keys, predate LIN
  support, and load as CAN.
- All decoded timestamps share one recording-wide zero origin.
- DBC/ARXML channel-specific mappings and all-channel fallback semantics remain
  unchanged.
- MF4/MDF native extraction, ASC direct-array parsing, BLF packed batches,
  sparse multiplex handling, fallback behavior, and progress logging remain
  unchanged.
- BLF/ASC continue to populate CAN Trace through `RawFrameStore`, now including
  LIN frames, tagged by flag bit rather than by a widened record.
- LIN channel numbers in BLF are used as stored (1-indexed); only the CAN path
  compensates for python-can's `channel - 1`.
- An LDF decodes to the same message names, signal names and values whether the
  measurement is an MF4 (asammdf) or a BLF/ASC (LDF→DBC conversion). A saved
  plot configuration must keep working when the same cluster is recorded in a
  different container.
- MF4/MDF native fast loading builds CAN Trace from whole bus-logging channel
  groups in bulk. The groups arrive one bus channel at a time, so the rows are
  then put in timestamp order (`RawFrameStore.sort_by_time()`, stable) — the
  trace dialog's jump-to-time is a binary search that relies on it. BLF, ASC
  and CSV traces keep file order and are never sorted. The compatibility
  fallback (python-can's `MF4Reader`, which already merges groups by time)
  remains unchanged.
- Signal names, message names/IDs, units, enum display values, decoded sample
  counts, and tree hierarchy must remain stable for the validated fixtures.
