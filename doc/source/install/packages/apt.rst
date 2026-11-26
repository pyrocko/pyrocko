apt :subtitle:`Installation with apt (Debian, Ubuntu)`
======================================================

For Debian 12 (bookworm), Debian 13 (trixie), Ubuntu 22.04 (jammy), Ubuntu
24.04 (noble) and Ubuntu 26.04 (resolute), prebuilt packages are available from
our apt repository at https://deb.pyrocko.org/. To set it up and install
Pyrocko, run:

.. code-block:: bash

    sudo curl -fsSL https://deb.pyrocko.org/pyrocko-archive-keyring.gpg \
        -o /usr/share/keyrings/pyrocko-archive-keyring.gpg

    sudo tee /etc/apt/sources.list.d/pyrocko.sources <<EOF
    Types: deb
    URIs: https://deb.pyrocko.org
    Suites: $(. /etc/os-release && echo $VERSION_CODENAME)
    Components: main
    Signed-By: /usr/share/keyrings/pyrocko-archive-keyring.gpg
    EOF

    sudo apt update
    sudo apt install pyrocko

New releases of Pyrocko then come with the regular system updates. The
package uses the system's Python and its packages for all prerequisites,
including those of the GUI applications.
