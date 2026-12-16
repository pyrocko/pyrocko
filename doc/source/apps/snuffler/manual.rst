
Snuffler manual
===============

Snuffler is a seismogram browser and workbench.

* read waveforms in Mini-SEED, SAC and other file formats
* visually browse through seismic waveform archives
* display real-time data streams
* snappy interface for zooming, panning, scrolling, filtering, rotating and scaling
* changes to controls give instantaneous visual feedback
* transparent handling of traces split into many files
* integrated manual picker
* extendable with user plugins (snufflings)
* gap-aware continuous waveform processing framework


Invocation
----------

::

    snuffler [options] waveforms ...

Input ``waveforms`` can be any combination of the following data sources:

* waveform files of supported formats
* directories, which are recursively searched for waveform files
* pseudo URLs, which are used to open real-time data streams from different
  sources

To read real-time streams, the following pseudo URLs are supported:

.. describe:: seedlink://<host>[:<port>]/<pattern>

    Acquire data through SeedLink from given ``<host>``. The specified
    ``<pattern>`` is matched against strings of the form
    ``<network>.<station>.<location>.<channel>``, where the placeholders stand
    for the corresponding IDs of each SeedLink data stream. To use this
    feature, ``slinktool`` must be installed.

.. describe:: school://<device>?rate=<rate>[&gain=<gain>][&station=<station>]

    Acquire data through serial line from "school seismometer" or Lego
    Mindsets seismometer. Older variants have a chip labeled LPC1343F
    (`datasheet <https://www.mindsetsonline.co.uk/Downloads/SEP_064.pdf>`__),
    newer have a RP2040 (`datasheet
    <https://mindsetsonline.co.uk/Downloads/SeismicStreamTechnical_V1.pdf>`__).

    ======== ======================== ==============================
    Variant  ``rate``                 ``gain``
    ======== ======================== ==============================
    LPC1343F ``lego1_20`` (20.032 Hz) ``lego1_1``, ``lego1_2``,
             ``lego1_40`` (39.860 Hz) ``lego1_4``
             ``lego1_80`` (79.719 Hz)
    RP2040   ``lego2_25`` (25 Hz)     ``lego2_1``, ``lego2_2``,
             ``lego2_50`` (50 Hz)     ``lego2_4``, ``lego2_8``,
             ``lego2_100`` (100 Hz)   ``lego2_16``
    ======== ======================== ==============================

    The rate must be given, the gain defaults to 4. The station code defaults
    to ``TEST``. The code does not check which variant is attached, using an
    invalid setting leads to undefined behaviour. For example to select
    39.860 Hz and a gain of 2 with the older variant appearing on device
    ``/dev/ttyACM0``, use
    ``snuffler 'school:///dev/ttyACM0?rate=lego1_40&gain=lego1_2'``.

.. describe:: hb628://<device>[?rate=<rate>[&channels=<channels>]]

    Acquire data from eight-channel USB-HB628 module. Example: to read channels
    0, 3 and 5 from serial device ``/dev/ttyS0`` at default rate (50Hz), use
    ``snuffler 'hb628:///dev/ttyS0?channels=035'``. By default all channels are
    shown.

.. describe:: cam://<device>

    Acquire data from Hamburg University Wiechert camera module.

.. describe:: cube://<device>

    Acquire data from DiGOS DATA-CUBE recorder connected via serial interface.
    Example: ``snuffler 'cube:///dev/ttyUSB0'``

.. describe:: pulse://

    Acquire data from the system's default microphone using PulseAudio.


Options
-------

.. program:: snuffler

.. option:: -h, --help

    show help message and exit

.. option:: --format=FORMAT

    assume input files are of given ``FORMAT`` [default: ``detect``]. Run
    ``snuffler --help`` to see the available choices.

.. option:: --pattern=REGEX

    only include files whose paths match ``REGEX``

.. option:: --stations=STATIONS

    read station information from file ``STATIONS``, this option can be given
    more than once.  The format of the stations file is a simple five-column
    ASCII table where each line has the form

    ::

       <net>.<sta>.<loc>  <latitude>  <longitude>  <altitude>  <sensor-depth>

    ``<net>``, ``<sta>``, and ``<loc>`` are the network, station and location
    codes, respectively. ``<altitude>`` and ``<sensor-depth>`` are given in
    [m]. If network and location code are empty, use ``.<sta>.``, i.e. the dots
    should not be omitted.

.. option:: --stationxml=STATIONSXML

    read station information from XML file ``STATIONSXML``, this option can
    be given more than once

.. option:: --event=EVENT, --events=EVENT

    read event information from file ``EVENT``, this option can be given more than once

.. option:: --markers=MARKERS

    read marker information from file ``MARKERS``, this option can be given more than once

.. option:: --follow=N

    follow real time with a window of N seconds

.. option:: --cache=DIR

    obsolete, ignored. Snuffler uses Squirrel to access the waveforms, which
    maintains its own index of the files' contents.

.. option:: --force-cache

    obsolete, ignored

.. option:: --store-path=PATH_TEMPLATE

    store data received through streams to ``PATH_TEMPLATE``. If
    ``PATH_TEMPLATE`` is a directory, filenames are automatically chosen. If
    more control over the filenames is needed, ``PATH_TEMPLATE`` can be a
    filename template containing placeholders like ``%(KEY)s``, where ``KEY``
    is any of ``network``, ``station``, ``location``, ``channel``, ``tmin``
    (time of first sample), ``tmax`` (time of last sample).

.. option:: --store-interval=N

    dump stream data to file every N seconds [default: ``600``]

.. option:: --ntracks=N

    initially use ``N`` waveform tracks in viewer [default: ``24``]

.. option:: --disable-marker-sorting

    disable sorting in marker table for improved performance with 100000+
    markers

.. option:: --hptime=on|off|config

    set high precision time mode [default: ``config``]

.. option:: --opengl

    use OpenGL for drawing

.. option:: --no-opengl

    do not use OpenGL for drawing

.. option:: --debug

    print debugging information to stderr


Keystrokes
----------

=========================== ===============================================================
Key                         Effect
=========================== ===============================================================
:kbd:`q`                    Quit
:kbd:`r`                    Reload modified files
:kbd:`R`                    Reload snufflings
:kbd:`f`                    Toggle full screen mode
:kbd:`m`                    Toggle marker sidebar
:kbd:`c`                    Toggle main controls
:kbd:`:`                    Enter command
:kbd:`<space>`              Forward one page in time
:kbd:`b`                    Backward one page in time
:kbd:`<pagedown>`           Scroll tracks one page down
:kbd:`<pageup>`             Scroll tracks one page up
:kbd:`+`                    Show one track more
:kbd:`-`                    Show one track less
:kbd:`=`                    Show initial number of tracks
:kbd:`g`                    Go to selection / show all
:kbd:`G`                    Zoom to selection / zoom to trace visibility
:kbd:`n`                    Go to next marker
:kbd:`p`                    Go to previous marker
:kbd:`N`                    Go to next event marker
:kbd:`P`                    Go to previous event marker
:kbd:`<tab>`                Go to next marker of active event
:kbd:`<shift> + <tab>`      Go to previous marker of active event
:kbd:`a`                    Select all markers currently visible
:kbd:`A`                    Select all markers
:kbd:`d`                    Deselect all markers
:kbd:`0` ... :kbd:`5`       Change color of marker
:kbd:`<f1>` ... :kbd:`<f5>` Convert to phase marker
:kbd:`e`                    Convert to event marker / set active event / associate to event
:kbd:`<f10>`                Convert phase marker to normal marker
:kbd:`<backspace>`          Delete marker
:kbd:`<up>`, :kbd:`<down>`  Set first motion polarity on selected marker
:kbd:`<shift> + <up>`       Unset first motion polarity on selected marker
:kbd:`<escape>`             Enter batch-picking / Abort picking
:kbd:`?`                    Help
=========================== ===============================================================

Mouse
-----

================================ =========================================
Mouse                            Effect
================================ =========================================
Click and drag                   Zoom and pan
Click and drag on time axis      Pan only
Click on marker                  Select marker
:kbd:`<shift>` + click on marker Select additional marker
Click on Squirrel event          Add as event marker
Wheel                            Scroll tracks vertically
:kbd:`<ctrl>` + wheel            Change number of tracks shown
Double-click                     Enter picking mode
:kbd:`<shift>` + left-click      Enter uncertainty selection for current phase marker,
                                 then click and drag up/down to define uncertainty.
                                 Requires first converting marker to phase marker.
================================ =========================================

Squirrel events
---------------

Events available in the Squirrel, e.g. from catalog files added with
``squirrel snuffler --add``, are shown as gray triangles at the top and bottom
of the trace area. The events are queried for the visible time span and at
most the 200 largest are shown; zoom in to see smaller ones. They are not
markers: clicking one turns it into an event marker, which is selected and can
then be made the active event with :kbd:`e`. Event files given with
``--events`` are loaded as event markers directly. The display can be switched
off with *View* → *Show Squirrel Events*.

Commands
--------

After pressing '*:*' in the trace viewer, a command can be entered. To leave command mode press '*<return>*'.

Some of snuffler's commands take a ``<pattern>`` argument. These may contain the following shell-style wildcards:

============ ===================================
``*``        matches everything
``?``        matches any single character
``[seq]``    matches any character in seq
``[!seq]``   matches any character not in seq
============ ===================================

The pattern matching is done case-insensitive.

Quick-search traces
^^^^^^^^^^^^^^^^^^^

Reduce traces shown in viewer to those matching a given pattern.

``n|s|l|c|e [ <pattern> ]``

``<pattern>`` is matched against network, station, location, channel, or extra code of the traces depending on whether the ``n``, ``s``, ``l``, ``c``, or ``e`` command is used, respectively. Only one quick-search pattern is active at any time. The currently active pattern is cleared by calling any of these commands without an argument.

Hide
^^^^

Hide traces whose network, station, location, and channel IDs match a given pattern.

::

  hide <pattern>
  hide n|s|l|c|e <pattern>

Using the first form, ``<pattern>`` is matched against strings of the form ``<network>.<station>.<location>.<channel>``, where the placeholders stand for the corresponding IDs of each trace, whatever the extra code of the trace is. Patterns with five parts are matched against strings of the form ``<network>.<station>.<location>.<channel>.<extra>``, including the extra code.

Using the second form, ``<pattern>`` is matched against network, station, location, channel, or extra code of the trace depending on whether ``n``, ``s``, ``l``, ``c``, or ``e`` is given as first argument, respectively. For example, ``hide s <pattern>`` is short for ``hide *.<pattern>.*.*`` and ``hide e <pattern>`` for ``hide *.*.*.*.<pattern>``.

The patterns given to successive invocations of ``hide`` are accumulated in a blacklist. To remove patterns from that blacklist, use the ``unhide`` command.

**Examples:**

* To hide any ``BHZ`` channels of stations with ID ``HAM3``, use ``hide *.ham3.*.bhz``.
* To hide all ``LHZ`` channels use ``hide c lhz``.
* To hide all traces with extra code ``MS`` use ``hide e ms``, to hide all traces with an extra code use ``hide e ?*``.
* To hide any ``LHE`` and ``LHN`` channels use ``hide c lh[en]``
* Assuming stations are named ``S01`` ... ``S15``, to remove all but ``S02`` and ``S04``, type ``hide s S0[!24]`` followed by ``hide s S1?``.

Unhide
^^^^^^

Unhide traces previously hidden with the ``hide`` command.

::

  unhide [ <pattern> ]
  unhide n|s|l|c|e <pattern>

The ``<pattern>`` argument must exactly correspond to a pattern previously given to the ``hide`` command. When ``unhide`` is called without any arguments, all currently active hide patterns are cleared.

Markers
^^^^^^^

Toggle marker visibility.

::

  markers [0][1][2][3][4][5]
  markers all
  markers

The visibility of the markers can be set selectively with regard to their kind
(color). Each number given in the argument to this command turns on visibility
of the corresponding marker kind, all other markers are hidden. If no arguments
are given, all markers are hidden. If the argument is ``all``, all markers are shown.

Scaling
^^^^^^^

Set scaling rules.

::

  scaling <vmin> <vmax>
  scaling <pattern> <vmin> <vmax>
  scaling

Traces are scaled according to the range [``<vmin>``, ``<vmax>``]. Either of
``<vmin>`` or ``<vmax>`` may be set to the string 'nan', to maintain automatic
scaling for the corresponding limit.  If three arguments are given, the first
argument should be a pattern, restricting application of the given scaling rule
to matching traces.  If no arguments are given, any previously set scaling
rules are cleared.

Goto
^^^^

Jump to given time or event.

::

  goto YYYY-MM[-DD[ HH[:MM[:SS[.XXX]]]]]
  goto HH:MM[:SS[.XXX]]
  goto <eventname>

The first form causes the viewer to jump to the given date and time. With the
second form (when no date is given), the date is taken from the center of the
currently visible time range. Using the third form, it jumps to the time of an
event with the given ``<eventname>``. The event marker is neither selected nor
made active through this command.

