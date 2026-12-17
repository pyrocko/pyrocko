# Changelog

All notable changes to Pyrocko are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## Unreleased

### Added
- Snuffler: events in the Squirrel are shown in a catalog layer, queried for
  the visible time span. At most the 200 largest events are shown, so the
  display adapts to the zoom level. Clicking an event turns it into an event
  marker, which can then be made the active event. Event files given with
  `--events` are still loaded as markers. Can be switched off in the View
  menu.
- `Squirrel.add_volatile_stationxml()`: add in-memory StationXML metadata,
  like `add_volatile_waveforms()` for traces.
- Snuffler, Sparrow and Drum now run with PyQt6 as well as PyQt5. PyQt6 is
  preferred when both are installed. Conda and pip packages now use PyQt6,
  which makes the conda packages available for Python 3.15.
- Squirrel: support for the waveform formats `segy`, `seisan`, `kan`,
  `gse1`, `gse2`, `gcf`, `suds`, `css` and `hdf5_idas`, through the readers
  of `pyrocko.io`. Only `gse1`, `gse2`, `gcf` and `suds` are detected
  automatically, the others must be given with `--format`.
- `squirrel coverage --plot`: graphical overview of data and metadata
  coverage, in a window or saved to a file with `--save`.
- `squirrel cascade`: new reduction method `linmean`, the mean on the linear
  scale (`log(mean(exp(x)))`). For spectrograms, it gives the arithmetic
  mean of the PSD, e.g. for band-limited RMS, whereas `mean` gives the
  geometric mean. Also selectable in `squirrel service`.
- New operator `SpectrogramBandRMS`: RMS traces in a frequency band,
  computed by integrating the PSD of spectrograms, e.g. from
  `MultiSpectrogramOperator` or stored with `squirrel spectrogram`
  (experimental, `pyrocko.squirrel.operators.spectrogram`).
- `pyrocko.io.save`: YAFF files support appending, with overlap checks and
  merging (`append`, `check_append`, `check_append_merge`,
  `check_append_hook`), like Mini-SEED.
- New storage scheme `yaff-store`: like `default`, but with YAFF files, which
  can hold the extra code. Selectable e.g. in `squirrel jackseis
  --out-storage-scheme`. New `snap` argument to `StorageScheme.save_traces`.
- `squirrel mantra process` now also stores waveforms, when the mantra's
  last operator provides them, e.g. `SpectrogramBandRMS`. They are stored in
  the `yaff-store` scheme, keeping the extra code, with the same `--force`,
  `--append` and `--merge` handling as carpets.
- Built-in mantras `preparator_hh`, `preparator_bh`, `preparator_lh`,
  `spectrogram`, `spectrogram_network`, `hv`, `rms_microseism` and
  `rms_anthropogenic`, selected with `--mantra :PATTERN,...` (empty path). The
  RMS mantras compute RMS traces from stored spectrograms. New subcommand
  `squirrel mantra list` lists them, `squirrel mantra show` prints their
  configurations as a starting point for custom mantras. Mantras get an
  optional `comment` field.

### Changed
- **Breaking:** Snuffler always accesses the waveforms through Squirrel, also
  when started as `snuffler` or with `pyrocko.snuffle()`,
  `pyrocko.trace.snuffle()` or `pyrocko.pile.Pile.snuffle()`. The contents
  of classic piles given are added to a new Squirrel. File indexing uses
  Squirrel's index database instead of the pile cache: `snuffler --cache`
  and `--force-cache` are obsolete and ignored. Codes can no longer be set
  from file names with named groups in `snuffler --pattern`.
  `pyrocko.snuffle()` without a pile no longer loads the files given on the
  command line.
- Snuffler: instrument responses for restitution ("Remove instrument
  response") are taken from Squirrel. `squirrel snuffler` now uses the
  responses in its selection. The extra code of trace and response must
  match, so that derived traces, e.g. with extra code `RMS`, are not
  restituted. As before, stages after the sensor, e.g. digital anti-alias
  filters, count only with their gain. StationXML given with
  `--stationxml`, the "Open station files (StationXML)" menu or
  `snuffle(station_xmls=...)` is added to the Squirrel; the viewer attribute
  `station_xmls` is removed.
- Snuffler: stations are taken from Squirrel. `squirrel snuffler` now uses
  the stations in its selection, e.g. for sorting by distance. Station files
  given with `--stations`, `--stationxml` or the "Open station files" menus
  are added to the Squirrel. Where stations have several epochs, the epoch at
  the time of the active event is used, without active event the latest
  epoch overlapping with the waveforms. Stations added with
  `add_stations()`, e.g. by snufflings, take precedence. `set_stations()`
  replaces only these, not the stations from the Squirrel.
- Snuffler: traces differing only in the extra code are shown in separate
  tracks, labeled with the extra code in brackets. The coverage boxes are
  matched to the tracks including the extra code. Markers, which have no
  extra code, are shown on all tracks of their channel. Patterns for `hide`
  and the quick filter may have five parts, `N.S.L.C.E`, to match the extra
  code, and the new `e` shorthand matches the extra code alone, e.g.
  `hide e MS`. Four-part patterns match whatever the extra code is.
- **Breaking:** `squirrel mantra show` now prints the configurations of
  built-in mantras, consistent with `squirrel dataset show`. The operator
  mappings of mantras applied to data, formerly printed by `squirrel mantra
  show`, are now printed by `squirrel mantra mappings`. The obsolete
  `squirrel operators` command, which no longer worked, is removed.
- **Breaking:** `squirrel mantra process` no longer replaces the extra code
  of the output with the mantra name. Results are stored with the codes given
  by the operators' codes templates, e.g. `GR.GRA1..BHZ.MS` instead of
  `GR.GRA1..BHZ.spec`, the same as seen with `squirrel mantra mappings` and
  `squirrel service --mantra`. To keep the results of different mantras
  apart, include `{o.mantra}` in the template of the last operator.
- `squirrel dataset list`, `squirrel mantra list`: the descriptions are
  wrapped to the terminal width, when writing to a terminal.
- `MultiSpectrogramOperator`, `squirrel spectrogram`: the merging of the
  levels, and the interpolation between time windows, is bias corrected.
  Averaging the logarithms biased the PSD low where levels overlap (by about
  15 to 25 % for white noise). The correction is calibrated once for each
  windowing setup by merging simulated white noise, which takes a few
  seconds. The values are now unbiased PSD estimates. New options
  `merge_scale` (`--merge-scale`) to merge on linear scale instead, which is
  unbiased without correction but smears strong transients over the long
  windows of the coarse levels, and `bias_correction`
  (`--no-bias-correction`). Levels
  no longer contribute below their third frequency bin, and the merged
  spectrogram is NaN at zero frequency (experimental,
  `pyrocko.squirrel.operators.spectrogram`).
- `squirrel cascade`: methods `min` and `max` give NaN for blocks containing
  both `inf` and `-inf`, like `mean`. Fully masked blocks hold NaN instead of
  numpy's fill value under the mask.
- **Breaking:** `MultiSpectrogramOperator` and `squirrel spectrogram` now
  give the log of the one-sided power spectral density, normalized like with
  Welch's method (e.g. `(m/s)**2/Hz`), instead of the log of the raw,
  unnormalized power spectrum. Values are shifted by a constant per level;
  plots with fixed color limits and stored spectrograms need to be adapted
  (experimental, `pyrocko.squirrel.operators.spectrogram`).
- **Breaking for user snufflings:** with PyQt6, Qt enum values must be given
  with their full names, e.g. `qc.Qt.AlignmentFlag.AlignLeft` instead of
  `qc.Qt.AlignLeft` (the full names also work with PyQt5). `exec_()` must be
  written `exec()`. `pyrocko.gui.qt_compat` no longer provides `Qt`, the
  combined PyQt5 module. To keep using PyQt5, set `gui_toolkit: qt5` in
  `~/.pyrocko/config.pf` or the environment variable
  `PYROCKO_GUI_TOOLKIT=qt5`.
- Squirrel service and `squirrel snuffler`: calmer colours for data
  coverage, graded by how complete the metadata is, with inconsistencies
  worth checking shown in red (experimental,
  `pyrocko.squirrel.coverage_style`). Snuffler now also shows metadata and
  carpet coverage.
- New Pyrocko color palette (`pyrocko.color.g_pyrocko_colors`): calmer
  colors, used by plots, Cake, Snuffler and the Squirrel service. The color
  families are now named after animals: `ape`, `chipmunk`, `lion`, `frog`,
  `turtle`, `peacock`, `whale` and `hog`, each with `-dark` and `-light`
  shades, plus the grays `gray-1` to `gray-6`. **Breaking:** the old names
  (`brick`, `sienna`, `ochre`, `foliage`, `pine`, `ocean`, `sky`, `plum`)
  are removed; replace them in this order with the new names. The Tango
  names (e.g. `skyblue2`) are unchanged.

### Fixed
- Squirrel: with more than one dead database listener, the next change
  failed and left the transaction open, blocking all further transactions.
- Squirrel: closing a selection could fail with a transaction error when
  the garbage collector finalized the database at the same time.
- `squirrel snuffler`: `:hide empty` failed with an error.
- Snuffling `get_stations()` returned each station twice.
- Squirrel: `Response.get_effective()` returned a cached result for a
  different `mode` or `gain_frequency`.
- `Squirrel.get_counts(kind)` raised `KeyError` when there was no content of
  the given kind, instead of returning an empty dict.
- `squirrel snuffler`: the built-in min/max snuffling failed with an error.
  The Squirrel-based pile now has `get_deltats()`, and its `nslc_ids` counts
  traces like the classic pile.
- `pyrocko.io.suds`: codes of the traces were `bytes` instead of `str`.
- `pyrocko.io.hdf5_idas`: loading data failed.
- `MultiSpectrogramOperator`: carpets requested for consecutive time windows
  now join without gaps or overlaps. Spectrogram samples are selected by
  their block centers, to which their times refer, instead of by the block
  starts. `SpectrogramBandRMS` chops its output to the half-open interval
  `[tmin, tmax)`, independent of the alignment of the sample times.
- `MultiSpectrogramOperator`, `squirrel spectrogram`: only half of the mean
  was removed from each block before the FFT, so that offsets, e.g. in raw
  counts, leaked into the lowest frequency bins. Now the taper-weighted mean
  is removed, which removes a constant offset completely.
- `MultiSpectrogramOperator`: `get_time_span` and `get_coverage` for carpets
  now give the time span and coverage of the input waveforms, instead of
  querying the input for carpets.
- `MultiSpectrogramOperator`, `squirrel spectrogram`: blocks ending with the
  last sample of a trace, i.e. at the end of the data or before a gap, were
  left out. After a gap, a block could be computed from data shifted by up to
  25 samples instead of being left out.
- Sparrow: fix error with recent VTK versions when showing on-screen text.
- Merging new data into existing files (`squirrel cascade --merge`,
  `squirrel merge`) could delete the stored data following the newly added
  part.
- `Trace.full_id` and `degapper` now take the extra code into account.
  Traces differing only in their extra code were joined, and traces with the
  same extra code could fail to be joined, e.g. when loading YAFF files
  through Squirrel.
- `squirrel mantra process`: did not finish when the input provided no data
  for a mantra, e.g. no carpets for a mantra starting with
  `SpectrogramBandRMS`, but processed empty time windows over the whole
  working time range.
- `--mantra PATH[:PATTERN,...]`: Windows paths with a drive letter, e.g.
  `C:\mantras.yaml`, were split at the drive letter's colon.

## v2026.11.20

### Added
- Snuffler: Support newer Lego seismometer RP2040 ADC.
### Fixed
- `squirrel jackseis` failed with an error on every run in v2026.11.05
  (regression).
- Corrected the documented meaning of the satellite line-of-sight angles
  `theta` and `phi` (they were swapped in the help text).
- Spectrograms near gaps and at the edges of the data are no longer shown
  with wrong, too bright values in some frequency bands (Squirrel service,
  carpet resampling).
- `squirrel spectrogram`: spectrograms now reach much closer to gaps and to
  the edges of the data at low frequencies, and a small error in the values
  at high frequencies is fixed.
- No more false warning about a size mismatch when downloading example
  data.

## v2026.11.05

### Added
- New experimental features. Their interfaces may still change, and a
  warning is shown when they are used:
    - Processing pipelines ("mantras") on top of Squirrel: chain operators
      like instrument response removal, rotation (ENZ, TRZ, LQT) or
      spectrogram computation, configured in YAML files. Run them with the
      new `squirrel mantra` command.
    - Carpets: a new data type for multi-component data on a common time
      axis, e.g. spectrograms, with its own file format (`.rug`) and
      support in Squirrel.
    - `squirrel spectrogram`: compute multi-resolution spectrograms of
      large datasets and store them as carpets.
    - `squirrel cascade`: pre-compute overviews of carpets, for fast
      browsing of long datasets.
    - Event databases: `squirrel catalog --out` collects events from
      catalogs into a local database file, keeping track of revised
      solutions. Such files can be added to Squirrel like other data.
    - `squirrel service`: explore waveforms, spectrograms, metadata and
      events of a dataset in the web browser, on a timeline and a map.
- Squirrel: rotating sensors to transverse, radial and vertical components
  (`Sensor.project_to_trz`) now also accepts the backazimuth directly.
- YAFF files now also store the extra code of traces.

### Changed
- Saving traces with an extra code to Mini-SEED now fails with an error,
  instead of silently dropping the extra code, which Mini-SEED cannot store.
  Use `squirrel jackseis --rename-extra ''` to remove it, or another format.

### Fixed
- Squirrel: waveforms read from SAC files had an end time one sample too late.
- `squirrel jackseis`: `--rename-extra` had no effect.

## v2026.11.03

### Added
- Packages for Debian 12 and 13 and Ubuntu 22.04, 24.04 and 26.04, from our
  new apt repository at https://deb.pyrocko.org/.
- More FDSN data centers can be selected by name: BGS, EarthScope, EPOS-France,
  the EIDA federator, GeoNet near real-time, GEOSHAKE, IGN, OSDC and RSBR.
  Most data centers are now accessed via https.
- Quick installation for trying out Pyrocko, with the new `pvc` installer:
  `source <(curl -fsSL https://pyrocko.org/pvc_init) && pvc install`.
- Squirrel:
    - New subcommand `squirrel mseed` to inspect and work with
      MiniSEED-specific details of waveform data.
    - New subcommand `squirrel mseed clockdrift` to analyse and fix GPS
      drift related issues by high quality resampling.
    - `squirrel merge` and `squirrel summon` now accept human-friendly
      durations for `--tinc` (e.g. `1h`, `30min`).
    - `squirrel check` can now also flag waveforms whose response input
      quantity (e.g. velocity vs. acceleration) looks inconsistent with
      their channel code.
    - `get_waveforms` gained `downloads_enabled` for finer control over
      automatic data downloads.
    - `get_waveforms` now offers `tscale_min`. This can be used to speed up
      queries by skipping very short snippets of gappy waveforms.
    - Added a YAFF input backend, so YAFF files can be read like any other
      waveform data source.
    - Added combined ("rich") coverage reporting, merging availability of
      several data kinds (e.g. waveforms and metadata) into one signal.
    - Added `merge_codes` to combine several sets of channel codes into
      one, using wildcards where they differ.
    - Content objects (waveforms, channels, ...) gained an `overlaps`
      method to test whether two selections overlap in time.
- New GlobalCMT catalog client `GlobalCMTNDK` (catalog name `gcmt_ndk`,
  datasets `:events-gcmt_ndk-m...`). It downloads and caches the
  official catalog files instead of querying the web search, which is
  much faster, and reports when each solution was computed.
- Live data streaming: added waveform input from ESP32-based recorders
  and from PulseAudio (e.g. a laptop's built-in microphone), for quick
  experiments in Snuffler.
- Snuffler:
    - Batch picking: place markers on many traces at once, now also
      with uncertainty ranges; picks remember the last-used marker
      kind and type.
    - SeisBench ML pickers: phase markers now carry the picker's
      certainty, and the `obs` model is supported for PhaseNet and
      EQ-Transformer.
    - Pile viewer: added a trace deconvolution (instrument response
      removal) option, usable together with rotation and filtering.
- Sparrow: added a zoom slider to the Navigation panel.
- Sparrow: the Catalog element can load a second catalog with alternative
  solutions for the same events and blend between the two with a slider.
- Pyrocko-GF: `fomosto qseis` can now build scalar stores of volume
  change and pressure.
- Pyrocko-GF: new Fomosto backend `gemini` for global Green's functions with
  the GEMINI program system, supporting transversely isotropic earth models.
- Fomosto: `fomosto init` without arguments now lists all backend variants
  and tells whether the programs they need are installed.
- Trace: `lowpass`/`highpass`/`bandpass`/`bandstop` gained a `type`
  option to select between the default `'ba'` and the numerically more
  stable `'sos'` filter representation.
- Datasets: added the `EPcrust` 0.2°x0.2° crustal model, an alternative
  to CRUST2.0/CRUST1.0 for Europe; `CrustDB` gained a
  `getLayeredModel()` method.
- `Location` objects gained `summary` and `location` convenience
  properties.
- `CodesNSLCE` gained `channel_component` and `channel_no_component`
  properties.
- Guts: added an `equal()` function to compare two Guts objects, and a
  `TimeFloat` type to optionally support higher-precision time interval values,
  following the logic of the Timestamp type.
- `fomosto server`: added `--help-port-forwarding` for guidance on
  remote/forwarded access.
- New dataset module `pyrocko.dataset.slab2` giving access to the USGS Slab2
  subduction zone geometries, and a matching *Slabs* element in Sparrow.
- Squirrel tools now hint when a `--codes` pattern matches nothing only
  because it lacks the extra code, e.g. `GR.GRA1..BHZ` instead of
  `GR.GRA1..BHZ.*`.

### Changed
- Windows support is no longer experimental. Known limitations are listed in
  the installation instructions for Windows.
- Distances, azimuths and offsets between stations, events and other
  locations are now computed exactly on the WGS84 ellipsoid, instead of with
  approximations accurate to tens of meters. Results change slightly.
- Fomosto: **breaking change** the variant of the backend must now always be
  given when creating a GF store, e.g. `fomosto init qssp.2017 my_store`
  instead of `fomosto init qssp my_store`, and in Python
  `qssp.init(store_dir, '2017')` instead of `qssp.init(store_dir, None)`.
  Previously, a default variant was chosen silently, which could be a version
  of the modelling code which is not even installed. Run `fomosto init`
  without arguments to see the available variants. Backends without
  variants, like `ahfullgreen`, are not affected.
- Pyrocko-GF: Green's functions computed with the `qssp` (versions 2017 and
  2020), `qseis` and `ahfullgreen` backends no longer have a timing error of
  half a sample. QSSP and QSEIS stores were half a sample late, `ahfullgreen`
  was half a sample early, and all three were too large near the Nyquist
  frequency (by up to 57%). `qseis2d` stores were one sample late. Stores
  built before this change keep the old behaviour; rebuild them to get the
  corrected Green's functions. Stores from different backends now agree in
  timing, e.g. with the new `gemini` backend.
- Fomosto: temporary files of the modelling codes are now written to a `tmp`
  directory within the store being built, instead of the system's temporary
  directory, which is often small.
- Fomosto: revised command line interface, with clearer help texts and
  messages, in the style of the `squirrel` tool.
- Fomosto: the intermediate Green's function files of QSSP and QSeis2d are
  removed after the store has been built, and files left over from an
  earlier, possibly differently configured build are no longer reused.
  Experts can set `keep_greens_functions: true` in `extra/qssp` or
  `extra/qseis2d` to keep and reuse them. QSeis2d's files are now kept
  within the store, instead of the directory `fomosto` was run from.
- `squirrel jackseis`: chopped output traces are now clipped exactly to
  the requested time span, instead of being extended to the full
  processing block.
- `squirrel stationxml`: default of `--on-error` changed from `raise`
  to `warn`, so one problematic station no longer aborts the whole
  export.
- Guts: short durations (under 10 minutes) are now stored as plain
  numbers instead of formatted duration strings.
- Command-line tools based on Squirrel: cleaned up help texts and
  colored terminal output.
- Live data read with Snuffler is now stored in YAFF format to better
  support higher sampling rates, e.g. when viewing acoustic data from
  microphones.
- `Trace.deltat` now supports the optional high precision time mode,
  matching the `Trace.tmin` and `Trace.tmax` data types.
- Cake ray-path plots: improved automatic determination of axes limits.
- Pyrocko-GF: composite source models (`CombiSource` and friends) now
  check that their sub-sources are compatible with each other.
- USGS catalog client: events are now named by their USGS event ID
  (e.g. `us7000abcd`) instead of a name made from network and origin
  time, and also report magnitude type and last update time. Event names
  stored from earlier versions no longer match.
- GEOFON catalog client: now uses GEOFON's FDSN event service. Results
  are more precise, include moment tensors directly and report the time
  of the latest revision. Magnitudes and the `geofon_status` tag are as
  in GEOFON's own event lists, but magnitudes and locations are no longer
  rounded. The `geofon_category` tag is gone; new tags give the evaluation
  mode and status of the origin.
- QuakeML: events read from QuakeML are now named by the ID of the event
  instead of the ID of its origin, so the name stays the same when the
  event's location is revised.
- The list of leap seconds is now built in and no longer downloaded, as
  leap seconds are being phased out. The `leapseconds_path` and
  `leapseconds_url` config settings are ignored.

### Fixed
- FDSN queries no longer fail with a misleading "Unsupported parameter" error
  when a data center is temporarily unreachable.
- Squirrel tools: `--codes` patterns of the forms `STA` and `NET.STA` now
  work as documented. Before, `STA` matched everything and `NET.STA` failed.
- Events now have zero elevation by default, like other locations. Before,
  some location computations failed for events, e.g. when used as grid nodes.
- Fomosto: the `qseis2d` backend was missing from the list of backends shown
  by `fomosto init`.
- Fomosto `qseis2d` backend: fixed a crash when the slowness window is
  determined automatically (the default), and the window is now based on the
  distances of the store. Fixed wrong timing when the time window does not
  start at zero, and a too long source pulse at high sampling rates.
- Fomosto `qseis` backend: the default source pulse is now short. The old
  default of a QSEIS configuration created without `fomosto init` delayed the
  Green's functions by one sample.
- Squirrel: fixed a crash in `join_coverages` when given no or
  non-overlapping coverages.
- Squirrel: fixed loading of associated event data in the SAC backend.
- Squirrel: online event catalogs no longer return most events several
  times. Clear the Squirrel catalog cache to get rid of the duplicates
  stored by earlier versions.
- Response plots: fixed a plotting bug and added a `format` option to
  control the output file type.
- Snuffler: fixed instrument-response removal being applied in the
  wrong order relative to rotation and filtering, and being skipped
  for some traces.
- Fixed compatibility with newer versions of NumPy and Matplotlib.
- ISC catalog client: looking up a single event by its name works again.
- Sparrow: QuakeML files loaded into the Catalog element are no longer
  additionally read as Pyrocko event files.

### Security
- `mseed`: fixed a crash (segfault) that could be triggered by reading
  a corrupted or truncated MiniSEED record whose declared sample count
  didn't match its data. Such a record is now rejected with a regular
  error instead.
- Pyrocko-GF store reader: fixed a bounds check that relied on
  unsigned-integer wraparound and could, depending on the compiler and
  platform (observed with Clang on macOS), silently accept an
  out-of-bounds lookup instead of raising an error.

## v2026.06.02

### Added
- Sparrow:
- global colorbar handling added to CPTHandler
    - added Elements: Rivers, Borders, Geonames
- datasets:
    - gshhg: added classes Coastlines, Rivers, Borders
    - geonames: added Countries
- Squirrel:
    - New subcommand `squirrel dataset create` to create dataset config from
      command line arguments.
    - New subcommand `squirrel merge`: May help when merging two partially
      incomplete datasets, like one version from a stream dump and another one
      downloaded from the recorder.
    - Experimental support to read waveforms from live streams.
- Add converter from IMS to StationXML
- Improved `Trace.deoverlap`, precedence can now be tuned and time snapping may improve
  robustness in certain cases.
- Pyrocko-GF:
    - Multi-triangular STF (piecewise linear function).
    - Simple landslide source model
    - Support separate STFs for different single-force components; horizontal
      vs vertical or all.
    - Regularized Yoffe STF.

### Fixed
- Fix failing meta-data downloads from IRIS.
- Sparrow:
    - GeometryElement: aware to global and focal time windows for animations
- Fixed an error, where offset coordinates on location objects (`east_shift`,
  `north_shift`) were ignored in azimuth and distance computations `azimuth()`,
  `azibazi()` and `distance_accurate50m()`.
- View angle was ignored in fuzzy beachball plots.
- Various small fixes.
- Improved NumPy/Matplotlib compatibility.

### Changed
- `Trace.get_julianday()` now uses mid of trace.
- Use native dialogs in Sparrow and Snuffler which may help in some cases to
  access files from network volumes.
- Rewritten `fomosto server`. New version is now based on tornado.
- When converting `CodesNSLCE` to strings, the trailing dot before the *extra*
  code is now always shown, even when the *extra* code is empty.

## v2025.12.04

### Added
- `squirrel summon`: Add possibility to download event data windows.
- Squirrel and `str_to_time_fillup`: add "yesterday" shortcut
- `orthodrome`: Crosstrack distance calculations.
- `squirrel database`: New subcommands: `vacuum`, `optimize`, `wal`
- `squirrel`: New subcommand `benchmark` to investigate data loading
  performance
- Squirrel: Async waveform loading option
- Squirrel: add possibility to maintain downloaded waveforms (SDS or default
  layout) in user specified directory, outside of `.squirrel`.
- Squirrel waveform downloads: support `anxious` time period, to retry waveform
  downloads when fresh data is arriving at the data-center with some delay.
- Limited support for LOG and some other non-waveform type data channels.
- Squirrel selections in CLI tools: add `--exclude-codes` option.
- `squirrel summon`: New option `--tinc` to adjust the logical processing
  window size, and `--samples-block` to fine-tune the download block sizes -
  beneficial e.g. for efficient downloading of teleseismic phase waveforms.
- Support loading of time windows from Mini-SEED files.

### Fixed
- Squirrel: Fix some issues with relative paths in dataset configurations.
- Squirrel: Improved multithreading support
- `squirrel jackseis`: Fix an error causing data corruption when merging data
  into existing files.
- `squirrel jackseis`: Fix broken `--out-path`
- Spectrogram snuffling: Fix handling of mixed sampling rates.
- Improved merging of downloaded data into local archives.
- Various bug and compatibility fixes.
- Squirrel FDSN: Fix broken user/password authentication.

### Changed
- Squirrel CLI tools now warn and exit with explanation on how to add data when
  started with empty data selection.
- `squirrel summon`: improved heuristics for automatic time selection.
- Enable persistent connections in FDSN and some catolog clients.
- Improved SeisBench snuffling.
- Cake plots: Improved global ray plots
- Rewritten Fomosto server based on `tornado`.
- Dropped Python 3.8 and 3.9 support.
- Added Python 3.13 support.

## v2025.01.21

### Added
- GF: new sources: `CombiSFSource`, `SimpleLandslideSource`
- Single force "beachball" plot.
- `squirrel jackseis`: new options: `--rotate-to-enz` and
  `--instrument-correction-mode`, `--append`
- Snuffler: add SeisBench/PhaseNet autopicker Snuffling
- `squirrel`: new subcommands: `squirrel dataset sources`, `squirrel catalog`.
- Squirrel: new builtin datasets
- Squirrel: improved waveform storage layouts
- Squirrel: improved continuous waveform download behaviour (appending,
  updating, merging). Loosened dependency on processing time increment.
- NumPy 2 compatibility

### Fixed
- Fix error in `sta_lta_right`
- Various small fixes and performance improvements
- Improved compatibility

### Removed
- Dropped python 3.7 support

## v2024.01.10

### Added
- Support for rotational GFs.
- Seismosizer snuffling: add MT source type
- Date/time parsing now accepts 'today' and 'tomorrow' where
  `str_to_time_fillup` is used.
- Squirrel FDSNSource now supports restriction to concrete list of NSLC codes.
- Squirrel catalog client: add ISC catalog support
- Squirrel: add support for named datasets

### Changed
- Improved progress indicators.
- Release GIL in a few more computation functions.
- Squirrel FDSN clients now store metadata in pickle format rather than
  StationXML for speedup.

### Fixed
- Improved extraction of station information in Pyrocko format from StationXML,
  for situations where the channels of a sensor are split into multiple station
  objects.
- Fixed broken timeout handling in FDSN clients.
- Fixed inconsistencies in StationXML / squirrel unit definitions.
- Various small bug fixes.

## v2023.10.11

### Added
- Pseudo dynamic rupture:
    - Coulomb failure stress modelling.
    - New method to get slip- or moment-scaled tractions.
- GF:
    - New source time function: TremorSTF
- Squirrel:
    - `squirrel jackseis`: support restitution
    - `squirerl jackseis`: new `--dump-config` option

### Removed
- Removed `squirrel jackseis-classic` subcommand. All features are now
  available in `squirrel jackseis`.

### Changed
- Cake: new implementation for LayeredModel.perturb
- Improved library reference manual.

### Fixed
- Fixed various compatibility issues.
- Fixed various bugs.

## v2023.06.29

### Added
- Beachball example: explain syntetic polarity calulation.
- Squirrel: support `now` in command line time arguments.

### Changed
- Disallow automatic downloads in `squirrel snuffler`.
- Allow ignoring some errors when getting pyrocko stations.
- Squirrel: improve behaviour when downloading close to real time data.

### Fixed
- Snuffler: improve robustness against broken snufflings.
- Fix broken beachball.amplitudes which used incorrect units rad instead of
  deg.
- Snufflings rms, spectrogram, stalta: filter ranges now adapt to data sampling
  rates.
- `squirrel snuffler`: fix crash due to incorrect pile emulation.
- Squirrel: Fix crash when chopping over sequence without any waveforms.
- Smartplot: fix tick label placement issues.


## v2023.06.07

### Added
- The Sparrow.
- Squirrel:
    - `squirrel jackseis`: add `--rename-*` options to change nslc codes.
    - `squirrel jackseis`: support more downsamling ratios.
      travel-time.
    - Can now avoid getting redundant waveforms (LH, BH, HH) with channel
      priorities and sample rate ranges. Supported in `squirrel summon` and
      `Squirrel.get_waveforms`, etc.
- `gf.Store.t`: allow getting stored attributes like takeoff-angle along with
- Automap: support custom grd files.
- Reader for Silixa's HDF5 iDAS files.

### Changed
- Squirrel:
    - allow threads
    - more consistent format of outputs from `squirrel nuts`,
      `squirrel response`, etc.
    - `squirrel stationxml`: improved robustness against duplicate entries,
      allow ignoring some errors.

### Fixed
- Squirrel:
    - fixed error leading to overlaps in FDSN waveform downloads.
    - add protection against huge downloads when remote FDSN reports
      incorrect sample rate in meta-data.

## v2023.03.27

### Added
- Squirrel: new subcommand `check` to detect common data/metadata problems.
  Also available as a method on the Squirrel object.
- Squirrel: new subcommand `response` to plot and investigate instrument
  responses
- Improved response plotting and added the ability to combine common responses.
- Added a script `pyrocko` which can print some information about the Pyrocko
  installation and about the availability of its required and optional deps.
- Jackseis: added option to scale seismograms with a common factor.

### Changed
- Squirrel: format of object summary outputs are now more consistent and more
  shell-pipe-friendly.
- Fomosto: `view` now autoconfigures Snuffler after startup in a useful way.

### Fixed
- Corrected implementation of `Squirrel.get_sensors`.
- Corrected handling of the `view` argument in beachball plotting functions.

## v2023.01.20

### Fixed
- Fix compatibility with newer versions of NumPy and SciPy.
- Fix broken function pyrocko.client.fdsn.event.
- Fix broken YAML-serialization of `Trace` objects.
- Squirrel: fix problems in `get_stations` with `model='pyrocko'`
- Various minor bugs and typos fixed.

## v2022.11.29

### Added
- Squirrel:
  - `squirrel jackseis`: new command line options: `--traversal`, `--tinc`
- Fomosto QSEIS backend: added support for qseis_2006b with adjustable source
  disk radius. Setting this to zero allows calculating of seismograms which are
  correct for low frequencies down to static displacement.
- Snufflings:
  - Seismosizer: add single-force source model.
  - Smartplot integration for improved MPL plot/figure layouting.
  - New built-in Snuffling: Spectrogram
- Docs: add mini-tutorial on how to set up and use remote Snuffler through VNC.
- New function to get a Snuffler-like time axis in MPL plots
  `pyrocko.plot.mpl_time_axis`
- Convenience script for Windows users to download and install MSVC build tools
  15 from the command line.
- Pseudo-dynamic rupture model: add method to get centroid location.

### Changed
- Squirrel: refactored Channel and Sensor classes, improved channel-to-sensor
  logic.
- Snuffler: enlarged default filter ranges.
- Reimplemented TypeC (3D) GF store. To my knowledge this store type has not
  yet been used in the wild, so felt free to improve the design.
- Default antialising FIR filter ``fir-remez`` now uses 45 x q taps instead of
  40 x q.

### Fixed
- *Important:* fixed buffer overflow error in `pyrocko.util.time_to_str`. This
  one-byte buffer overflow occurred for time formats, when the format string
  did *not* request fractional seconds to be appended, e.g. `'%Y-%m-%d
  %H:%M:%S'`. It caused random crashes on macOS and, for longer format strings,
  also on Linux. The error did not occur with the default `format` parameter of
  `time_to_str`.
- Squirrel: various bug fixes and minor improvements.
- Automap: improved GMT6 support.
- Fix crash in `pyrocko.trace.degapper` with `fillmethod='zeros'`.
- Fix output channel naming in `pyrocko.trace.rotate_to_rt`.
- Snuffler:
  - Now always uses locale-independent dates in time axis.
  - Various appearance fixes.
  - Prevent a confusing warning at startup on macOS.
- Snufflings:
  - STA/LTA: fix error where markers were being inserted multiple times.
  - Fix Snuffler crashes when exception is raised in trigger button calls.
- Much improved `pyrocko.plot.smartplot` module.
- Corrected conversion between volume-change and moment for VLVD and explosion
  sources. Before, the approximation for a Poisson solid was used.

## v2022.06.10

### Added
- `squirrel jackseis`: new option: `--codes`
- `squirrel codes`: new options: `--codes`, `--kind`
- Squirrel pile emulation: support `chopper_grouped` method.
- Squirrel: support grouping in `chopper_waveforms` method.
- Running `python -m rdseed` now converts dataless to stationxml.
- Squirrel: new subcommands `remove promises`, `stationxml`.
- New Squirrel CLI tutorial.
- Support GMT6 in gmtpy and automap.

### Fixed
- Fixed installation issues
  - `install.py` called incorrect pip version,
  - Improved platform detection.
  - `install.py` now works on some older linuxes.
- Squirrel: various bugfixes and docs improvements
- Improved robustness of StationXML response handling.

### Changed
- Snuffler: allow confirmation of ctrl-c on command line.
- Drop support for auto-persistent datasets (had confusing consequences).

## v2022.04.28

### Added
- New framework for seismological data access: `pyrocko.squirrel`
- New module `modelling.cracksol` containing different analytical crack
  solutions for displacement and dislocation modelling.
- New extension `modelling.ext.okada_ext` following `Okada, 1992` to calculate
  displacements and spatial derivatives.
- New module `modelling.okada` with `OkadaSource` object as wrapper of C
  extension and inverter to estimate dislocation based on stress drop on a
  rectangular rupture plane.
- New `gf.seismosizer.PseudoDynamicRupture` wrapping boundary element method
  based on `modelling.okada.OkadaSource` combined with the Eikonal solver to
  perform quasi-dynamic slip modelling.
- New plotting module for the `PseudoDynamicRupture` in `plot.dynamic_rupture`.
- New scenario `scenario.sources.pseudodynrupture` for usage of the
  `PseudoDynamicRupture` as `colosseo` input.
- New `aggressive_oversampling` attribute for both `gf.RectangularSource` and
  `gf.PseudoDynamicRupture` allowing for hard oversampling of the basesources.
- RMS Snuffling: Option to show log RMS.
- New example on how to create QuakeML files from scratch.
- automap: add flags to customize plate plotting and axes ticks
- Snuffler: live seismograms from DataCube.
- Improved responses module, more supported transfer functions, converters.
- Improved error handling and diagnostics when extracting responses from
  StationXML.
- Functions to instantiate moment tensor from P and T axes.
- Examples for eikonal solver.
- Support for take-off angle and other precomputed tables in GF stores.
- Snuffler: add waterfall style for dense recordings like DAS.
- Snuffler: `goto today`, `goto yesterday` commands.
- Support reading of TDMS IDAS files.

### Fixed
- Fix Snuffler crashes on reading invalid files and other IO related errors.
- Fixed `Trace.envelope`.
- Fixed `evalresp` platform detection.
- Fixed `MomentTensor.both_slip_vectors`, this function was broken completely.

### Changed
- Drop support for Python < 3.5.
- Drop support for Qt4.
- Improvements to directivity plot.
- Renamed Snuffling "Block RMS" to "RMS".
- Fomosto QSEIS backend can now handle non-zero (negative) top layer depth,
  e.g. for models including the atmosphere.
- Removed support for initial marker file format from before August 2011.
- New installation recommendations.
- Snuffler: two more marker kinds/colors (6, 7).
- Snuffler: migrated from right-click menu to regular menubar.

## v2021.09.14

### Changed
- Improved RMS and STA/LTA Snufflings (keep responsive while processing, abort
  button, more options).

### Added
- Reading of GNSS location information from datacube files.
- Jackseis: added possibility to restitute data to displacement, velocity, or
  acceleration.

### Fixed
- Fix problems with Station-XML files containing 1900-01-01 dummy dates
  (macOS).
- Correct 'pyrocko-python' symlink on Linux which was broken in v2021.06.29
  (affects grondown scripts).

## v2021.06.29

### Added
- Windows support (experimental).
- Jackseis: can now use 3-digit Julian day in output filename templates.

### Changed
- Snuffler: improved fidelity when working with many markers. It should now be
  possible to smoothly handle 100.000 markers. The option
  `--disable-marker-sorting` can be supplied to disable sorting in the marker
  side-panel for an additional speedup.
- Improved high precision (HP) time handling. Pyrocko now has two distinct
  modes for time handling. Timestamps are now handled either as 64-bit floats
  or as 96/128-bit floats. The mode can be selected by environment variable,
  config setting or by a call to `util.use_high_precicion_time` at program
  startup. HP time mode is only available on platforms where NumPy's HP floats
  are available. HP time mode is necessary when handling data with sampling
  rates above 100 kHz.
- Dropping support for Python 2 binary distribution packages (Anaconda and
  PIP).
- Python 2 support will be removed from Pyrocko in the near future in order to
  reduce our maintenance and testing workload. Sorry.

### Fixed
- Fixed an error in Double-DC source which caused incorrect placement of the
  sub-sources.

## v2021.04.02

### Added
- RectangularSource: added opening_fraction to model tensile dislocations
- New command line option for jackseis: `--record-length`
- Timing definition offsets can now take `%` as suffix to scale phase
  traveltimes relatively.
- New plot function to show radiation pattern / azimuthal distribution of
  directivity effects for synthetics.
- Snuffler: load StationXML via menu.
- `io.mseed`: Adding option for STEIM2 compression.
- Jackseis: Adding `--output-steim` option to control compression. Default
  compression changed to STEIM2.
- YAML files can now include other YAML files, when loaded through guts.
- Moment tensor objects can now also be initialized from east-north-up
  coordinates.

### Fixed
- Fix plotting issues in cake.
- Update Geofon catalog to handle MTs correctly after Geofon web page update.
- Fix typos in STA/LTA documentation.
- Fomosto PSGRN/PSCMP backend: improved control of modelling parameters,
  fixes some accuracy issues, regarding the spacial sampling interval.
- Fomosto PSGRN/PSCMP backend: fixed scaling of isotropic GF components
- Improved handling of differing sampling rates and interpolation settings
  when modelling multiple targets in `gf.Engine.process`.
- PyQt compat issues with MacOS Big Sur.
- Fix of `gf.SFSource.discretize_basesource`.

### Changed
- GmtPy now forces PDF version 1.5 when producing PDFs (newer PDFs caused
  problems when included in XeLaTeX).
- QuakeML: Not strictly requiring preferred origin to be set anymore when
  extracting Pyrocko event objects.
- Snuffler now asks for confirmation when the user attempts to close the
  window.

## v2020.10.26

### Fixed
- Fix errors with corrupt WADL returned by GEONET FDSN web service.
- Fix cake crashes related to the `--distances` argument on newer
  NumPy/Python3.8.

### Changed
- Changed default of `demean` argument to `Trace.transfer` from `False` to
  `True`, to be consistent with the behaviour before the introduction of that
  flag.

## v2020.10.08

### Added
- Support for rotational seismograms in GF stores and Fomosto QSSP2017 backend.
- Trace objects now support serialization to YAML and inclusion into Guts based
  objects.

### Fixed
- Fix incorrect conversion from displacement to velocity and acceleration in
  seismogram synthesis in `pyrocko.gf`. The problem occured when
  `quantity='velocity'` was selected in a `pyrocko.gf.Target` with a GF store
  with `stored_quantity='displacement'`. The returned amplitudes were incorrect
  except for the case of 1 Hz GFs.

### Changed
- Installation of prerequisites is now possible with a separate script
  `install_prerequisites.py` rather than through `setup.py
  install_prerequisites`.

## v2020.08.18

### Added
- Respect sensor azimuth and dip when converting RESP to StationXML.
- Scenario-generator (Colosseo) now supports user-specified lists of stations.

### Changed
- FDSN client now checks arguments against service description (WADL) by
  default.
- Improved FDSN client and documentation.

### Fixed
- Fix Py2/Py3 related crashes of `fomosto server`.
- Fix installation dependency issues.
- Fix error in EPS export of GmtPy (GMT5).
- Fix broken CSV export in CrustDB.
- Fix broken help panel in some snufflings.
- Fix buggy marker removal in Snuffler
- Various small bug fixes and documentation improvements.

## v2020.03.30

### Fixed
- Fix Python 2 issue affecting `fomosto server`

## v2020.03.13

### Added
- Event objects now have an `extras` dict to hold user defined attributes.

### Changed
- Removed dependency on 'future' package.
- On installation with pip we now allow automatic dependency resolution.
- We now additionally provide binary 'manylinux1' pip wheels for Python 2.7,
  3.5, 3.6, 3.7, and 3.8.
- Improved testing, CI, deployment.

### Fixed
- Fix a bug in static modelling time handling.

## v2020.03.03

### Added
- `fomosto`:
  - Support QSSP 2017
  - Support QSSP PPEG variant
  - Add subcommand `tttlsd` to fill holes in travel time tables. Uses eikonal
    solver to fill the holes.
  - Allow setting receiver depth for `tttview`.
- `gf`:
  - Support ``velocity`` and ``acceleration`` as stored GF quantities.
  - Support squared half-sinusoid source time function.
- Allow specifying record length when saving MiniSEED files.
- New command line options to save cake plots.

### Changed
- In `trace.transfer`, bypass FFTs for flat responses.
- `fdsn` adding event query
- `snuffling.catalog` adding FDSN event query
- Snuffler adding `trace_scale` to configuration
- Added Burger elasticity parameters to cake and `gf.psgrn_pscmp`
- Added Smithsonian Volcano database to `pyrocko.dataset`
- Added Tile export to 3D printable formats

### Fixed
- Fix problems with corrupt channel info text tables from FDSN.
- Correct reading of SEGY files with IEEE floating point values.
- Correct query parameters for ISC catalog, previous versions where querying
  for HH:HH:SS instead of HH:MM:SS.
- Fix scenario generator crashes.
- Fix incorrect error handling in GF waveform synthesis
  (`store_calc_timeseries`).
- Fix failing maps snuffling when running multiple Snuffler instances.

## v2020.02.10

### Added
- Support querying all stations with `GLOBAL` from ISC.
- Support event queries in `client.fdsn`.
- Catalog snuffling: support FDSN event queries.
- Add `trace_scale` setting in Snuffler configuration file.
- Support 1-2-3 as a valid channel triplet.
- Support `elastic2` component scheme in Fomosto QSEIS backend (pure explosion
  sources).
- Support Burger's elasticity parameters in `cake` and `gf.psgrn_pscmp`.
- Include updated old GmtPy tutorial it documentation.
- Snuffler: can now use `<tab>` and `<shift>-<tab>` to iterate through phase
  markers of active event.
- New dataset: Pleistocene and Holocene volcano database from Smithsonian
  Institution.

### Changed
- All location-based objects like events and stations should now fully support
  Cartesian offset coordinates.
- Scenario: interface, behaviour and defaults improved.
- Snuffler: trace to station lookup now supports both: `(net, sta)` and `(net,
  sta, loc)`. The latter more specific one has precedence.
- Automap: changed appearance of GNSS velocities.

### Fixed
- Fix a bug affecting origin time and STF of `gf.RectangularSource`.
- Fix conversion of QuakeML phase lacking phase hint to Pyrocko marker.
- Fix ignored `timeout` argument in `client.fdsn.dataselect`.
- Fix error in polygon-on-sphere cutting (`beachball` module).
- Fix errors in point in polygon-on-sphere checks.
- Fix various errors in GSHHG data dry/wet area masking.
- Fix crashes with bad StationXML files, improve robustness.
- Fix problems with crazy GPS infos in Datacube recordings. Time interpolation
  is now much more robust.
- Fix crashes in recursive STA/LTA.
- Fix a numerical bug in recursive STA/LTA.
- Improved SeedLink acquisition.

## v2019.06.06

### Added
- Shortcut to get Kite `Scene` from `SatelliteResult` and direct
  `KiteSceneTarget`.
- Improve documentation of `pyrocko.gf` with a special topic chapter.
- Combined volume change plus CLVD parameterized source: `gf.VLVDSource`.
- Method to perturb `cake` earth models.
- Support cross-section views in beachball plotting.

### Changed
- Automap now defaults to not show any scale.

## v2019.05.03

### Fixed
- Improved compatibility with Anaconda.

## v2019.05.02

### Added
- `gf`:
  - CombiSource, which can handle a set of different sources as a single source
    object
  - resonator stf
- `guts`:
  - Function to get Guts attributes.
  - `ypath` functions to set Guts attributes via pattern.
- Snuffler: `clip_traces` configurable in configuration file.
- New client: ISC catalog interface.
- Add a function to create phase markers from QuakeML.
- Can now use Gutenberg Richter magnitude distribution when creating synthetic
  scenario events.
- Support for handling of sparse gnss components.

### Changed
- gf:
  - Now the discretised point sources have their true time set, time shifting
    is done only before and after c function calls.
  - Source times are handled in double precision.
  - Static store requests fallback to zero time to handle absolute source
    times.
  - Store ext gives individual index for out of bounds error for targets.
- Geofon catalog web format changed, now parsing GeoJSON instead of HTML.
- Instrument response deconvolution gives more explicit warnings about
  inconsistencies.
- Changed default of `model.gnss` correlation factor to 0.0.
- Add flag to dump progressbar instead of showing the progressbar.
- Can now handle and plot GNSS stations lacking complete set of component
  orientations.
- Event depth is now optional (model).

### Fixed
- gf:
  - low level errors in time handling
  - ExplosionSource for non-volume sources
- `obspy_compat` event conversion
- Problem with numpy scalars in source and target objects
- Conversion of quakeml piks to pyrocko phasepiks use phase polarities strings
- snuffling broken load dialogs (QT5)
- trace: deltat rounding error function
- segy functions
- model.gnss covar
- scenario: perfomance improvement
- geofon catalog: problem with multiple solutions for some events
- setup: UnicodeDecodeError
- fuzzy beachball plotting bugs

## v2019.05.02

### Added

- Anaconda builds for python 3.6 and 3.7
- Green's Mill
- gf: rectangular source check for point source discretisation
- stationxml: using a flat response function is enabled
- guts: support for time stamps in local time
- datasets/geonames: get city by name
- gf: Eikonal solver
- plot: fuzzy beachballs
- trace: has a function to fix rounding errord

### Changed
- gf: improved summation of static gf components
- FDSN: configurable time out for requests

### Fixed
- rdseed get_station fix
- gf: quantity velocity from displacement through `num.diff`


## v2018.09.13

### Added
- Snuffler map added
  - Bing aerial images
  - Distance and area measure
  - Toggle lines and cities
- GF: Server added JSON API
- Snuffler: and Jackseis now accept YAML event files
- Snuffler: polarity picking in
- fomosto: ttt now checks for holes in travel-time tables
- Guts:
  - can now specify output yaml style for strings
  - improved XML namespace support
  - add utility module to help with guts structure updaters
- model: GNSS displacement components can have covariances


### Changed
- gf:
  - improved handling of derived magnitude sources
  - slip-driven rectangular source, explosion

### Fixed
- Fixed Bug in `ExplosionSource` (incorrect moment conversion)
- Fixed bug in polygon coordinates
- Fixed SSL issues
- Fixed SRTM tile download
- Fixed `fomosto tttextract --output`
- Various minor bugfixes
- Various compatibility fixes
- Updated web service URLs and online catalog parsers


## v2018.01.29

### Added
- `pyrocko.obspy_compat` compatibility with basic ObsPy classes (see https://pyrocko.org/docs/)
- Added examples for ObsPy compatability, StationXML and QuakeML
- Added `Source.outline`

### Changed


### Fixed
- `geofon` updated page parser
- old `requests` compatibility
- various bugfixes

## v2018.01.16

### Added
- improvements to `colosseo` / `scenario`
- `model.load_events()` now accepts `yaml` based event files

### Changed
- changes on geofon event web pages require an update in `catalog.geofon`
- better handling of defaults in `guts`, guts-derived default objects are now automatically cloned
- follow changed SRTM url

### Fixed
- error in string/time conversion (affecting date formats with more than one '.')
- py2/3 related bugs in `cake` and `guts`
- incorrect handling of moment/magnitude in `moment_tensor.MomentTensor.randam_mt()`

## v2017.12.13

### Added
- new `pyrocko.model`: `GNSSCampaign` model
- new `pyrocko.gf`:  `GNSSCampaignTarget`
- New module `pyrocko.scenario`: Create earthquake data scenarios on the fly, outputs are
  - Waveforms model
  - InSAR deformation model (with `kite`)
  - GNSS data
 Use `colosseo` CLI tool to initialize and calculate your earthquake scenarios.

### Changed
- `pyrocko.pile`: caching
- `snuffler`: improved OpenStreetmap visual appearance and logging
- `snuffler`: marker table print menu
- `snuffler.maps`: upgrade to OpenLayers4

## v2017.11.22

### Added
- QuakeML - Include moment tensor to `pyrocko.model.event`

### Changed
- deployment polishing to `pip` and Anaconda
- documentation

### Fixed
- `pyrocko.pile` caching
- automap SRTM download authentication

## v2017.11.16

### Added
- Python 2/3 support
- Community support chat
- new deployment for Anaconda and `pip`
- Installation through python pip and Anaconda
- Built-in Snufflings added: Maps, Seismosizer and Cake

### Changed
- Version naming has changed to rolling release style  (e.g. v2017.11.16)
- Reorganized module hierarchy (backwards-compatible)
- documentation and examples
