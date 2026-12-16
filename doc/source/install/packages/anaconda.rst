conda :subtitle:`Installation with conda`
=========================================

`Anaconda <https://www.anaconda.com/>`_, is a cross-platform Python
distribution with its own package manager ``conda``. For a more lightweight
installation, consider installing `Miniconda
<https://docs.conda.io/en/latest/miniconda.html>`_. Only the Python 3 version,
Anaconda3/Miniconda3 is supported for Pyrocko versions above v2021.04.02.

.. _conda_install:

From binary packages using ``conda``
------------------------------------

Pre-built packages are available for 64-bit Linux, MacOS and Windows. You can
use can use the ``conda`` package manager to install the Pyrocko framework:

.. code-block:: bash
    :caption: Pre-built Pyrocko conda packages are available for Linux, MacOS and Windows.

    conda install -c pyrocko pyrocko

More information available at https://anaconda.org/pyrocko/pyrocko


From source
-----------

Here's how to download, compile and install the latest Pyrocko version under
Anaconda on Linux or MacOS. For Windows source installs, please refer to
:ref:`Installation on Windows: From source <windows-install-from-source>`.

.. code-block:: bash
    :caption: Build and install from source

    cd ~/src/   # or wherever you keep your source packages
    git clone https://git.pyrocko.org/pyrocko/pyrocko.git pyrocko
    cd pyrocko
    conda create -n pyrocko python=3.14 pip  # see note on Python 3.15 below
    conda activate pyrocko
    python3 install.py deps conda  # install prerequisites with conda
    python3 install.py user        # build and install Pyrocko with pip

**Note:** The native ``conda`` and ``pip`` commands to be run are printed
before execution and must be confirmed.

**Note on Python 3.15 (as of 2026-12-16):** Not all of Pyrocko's
prerequisites are available as conda packages for Python 3.15 yet (PyQt on
conda-forge, VTK on the defaults channel). Until they are, create the conda
environment with Python 3.14, as shown above.

This is the one case where pip is used in a conda environment: conda has no
direct way to install a package from a source directory. ``install.py user``
runs pip with ``--no-deps --no-build-isolation``, so that pip only builds and
installs Pyrocko itself, while all prerequisites come from conda. Don't use pip
in the conda environment for anything else (see :ref:`install-mixing`).

For instructions on how to install Pyrocko on other systems or if the
installation with the above procedure fails, see :doc:`index` or
:doc:`/install/details`.
