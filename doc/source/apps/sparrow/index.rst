
.. image:: /static/sparrow.svg
   :align: left


Sparrow :subtitle:`Geospatial data visualization`
=================================================

.. raw:: html

   <div style="clear:both"></div>

The :program:`Sparrow` application provides a virtual globe to visualize
earthquake hypocenters, earthquake source models, fault traces, topography
datasets and other geophysical datasets in 3D and over time. Its primary focus
is on simplicity, allowing for interactive dataset exploration and export of
short animations.

.. image:: /static/sparrow/okataina.jpg
   :align: left

Requirements
------------

* Make sure your graphics card driver setup allows for hardware-accelerated
  OpenGL (e.g. check with ``glxinfo -B``, look for ``OpenGL renderer``).
* For visualization of InSAR scenes, `Kite <https://pyrocko.org/kite/>`_ is
  needed.

Invocation
----------

Run ``sparrow`` from the command line to launch into Sparrow's graphical user
interface (GUI). To get a list of its options, run ``sparrow --help``.

.. figure :: /static/sparrow/intro1.png
    :align: center
    :alt: Sparrow initial screen
    :figwidth: 100%

    Figure 1: Startup state of the Sparrow GUI, with Icosphere, Grid and
    Coastline elements. Tipps are shown in the status bar at the bottom.

First flaps
-----------

**Online help**

Instructions and help are shown in the status bar at the bottom of the window.

**Tutorial**

On first startup, a tutorial is shown. The tutorial can also be activated
from the *Help* menu.

**Navigation**

There are two navigation modes, *normal* and *fixed*. In *normal* mode the
location of the focal point is changed when you click and drag the mouse, in
*fixed* mode, the location is fixed and the view angles are changed when
you click and drag. Navigate to a point of interest in *normal* mode and then
click *Fix* in the *Navigation* panel to investigate your target. You can also
hold down the control key to toggle between the navigation modes.

The focal point is visually shown when *Crosshair* in the *Navigation* panel is
checked.

The depth of the focal point can be set by modifying the third value in the
*Location* field. Enter a depth [km] below sea-level. Use negative values to
lift the focal point above sea-level.

**Elements**

The scene shown in the view is composed of a variable number of elements. By
default the *Icosphere*, *Grid* and *Coastline* elements are shown. More
elements can be added through the *Elements* menu. The elements can be
configured with their associated control panels. Their title bar controls do as
follows:

* ✖ Remove the element from the scene.
* ⭓/⭔ Toggle the visibility of an element.
* ━ Hide the control panel. It can be regained via the *Panels* menu. The
  element will still be shown in the scene.

Two useful elements are:

- **Catalog:** Display earthquake catalogs. Click *File* and select a catalog
  in Pyrocko format (basic or YAML) to get started.

- **Topography:** Display ETOPO and SRTMGL3 topography/bathymetry with
  adjustable transparency and variable vertical exaggeration. Pre-download the
  datasets using the Pyrocko commands ``automap --download-etopo`` and
  ``automap --download-srtmgl3`` (about 36 GB).

Further elements allow display of

* subtitles
* time counters
* station locations
* InSAR displacements
* source models
* faults
* subduction zone slabs (Slab2)
* volcanoes
* and more...

If you would like to implement a new element and need some pointers to get
started, have a chat with us in the `Sparrow channel
<https://hive.pyrocko.org/pyrocko-support/channels/sparrow>`_ on the Pyrocko
Hive.

**Snapshots and animations**

To capture the state of the current scene with all its settings, use the
*Snapshot* tool which is available from the *Panels* menu. You can go back to any
snapshot by double-clicking its thumbnail. The snapshot tool also allows you to
transition between snapshots.  This is done by interpolating the numerical
state values (where possible) between the two snapshot states. Double-click the
transition indicator between the snapshot thumbnails to preview the transition.

Simple animations can be made by arranging multiple snapshots and transitions
into a timeline. The animations can be exported as MP4 movies to show-off your
research findings in a feasible and convenient way. By default the movies are
exported in Full HD size (1920 x 1080 pixels). Other formats can be chosen by
setting the size of the visualization canvas via the *View* menu. For movie
export to work, the `FFmpeg <https://www.ffmpeg.org/>`_ tool must be installed.
To export a still image, use *Export Image...* from the *File* menu.

Snapshot sequences can be saved as YAML text files. You may edit these files
with a text editor, or create or manipulate them from a script. YAML files can
be read/written in Python using `pyyaml <https://pyyaml.org/>`_ in an agnostic
way or by using the dedicated loaders in Pyrocko for full featured access.

**Textual manipulation of the Sparrow's state**

The internal state of the currently visible scene can be represented as a YAML
document. If you detach the 3D view into a separate window (using *Detach* from
the *View* menu), this YAML document becomes available in the main window.
Manipulating the state in this textual representation can sometimes be more
efficient or more precise than through the GUI.
