macOS :subtitle:`Installation on macOS`
=======================================

On the Mac, several different package managers are available to ease the
installation of popular open source software tools and libraries. `Anaconda
<https://www.anaconda.com/>`_, `MacPorts <https://www.macports.org/>`_, `Fink
<http://www.finkproject.org/>`_, and `HomeBrew <https://brew.sh/>`_ are among
the most popular choices. To prevent trouble, pick one and stay with one.

Installation with pip
---------------------

Prebuilt pip packages of Pyrocko are available for macOS, for both Apple
Silicon and Intel Macs. They need a Python 3 installation, e.g. from
`python.org <https://www.python.org/downloads/macos/>`_ or Homebrew. Install
Pyrocko with pip into a virtual environment, in a terminal:

.. code-block:: bash

    python3 -m venv ~/venv/pyrocko
    source ~/venv/pyrocko/bin/activate
    pip install "pyrocko[gui]"

The ``[gui]`` part also installs the prerequisites of the GUI applications
(PyQt5 and VTK); leave it out if you don't need them. Run ``source
~/venv/pyrocko/bin/activate`` in every new terminal in which you want to use
Pyrocko. For details, see :doc:`Installation with pip </install/packages/pip>`.

macOS with Anaconda
-------------------

If you are using Anaconda on macOS, see
:doc:`Installation with conda </install/packages/anaconda>`.

For instructions on how to install Pyrocko on other systems or if the
installation with the above procedure fails, see :doc:`index` or
:doc:`/install/details`.
