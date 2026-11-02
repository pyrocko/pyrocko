#!/bin/bash

# Fetch and install the latest python.org release of a Python version on
# macOS, from the command line (for the CI hosts).
#
# The python.org installer is a universal2 framework build, as needed for the
# universal2 wheels, and it links /usr/local/bin/pythonX.Y, as used in
# .drone.yml.
#
# Usage: maintenance/osx-install-python.sh [X.Y]   (default: 3.15)

set -euo pipefail

minor="${1:-3.15}"
ftp="https://www.python.org/ftp/python"

if [ "$(uname)" != "Darwin" ] ; then
    echo "This script is for macOS only." >&2
    exit 1
fi

if ! [[ "$minor" =~ ^3\.[0-9]+$ ]] ; then
    echo "Invalid Python version: $minor (expected e.g. 3.15)" >&2
    exit 1
fi

# Final releases (X.Y.Z) of the requested version, newest first.
versions=$(curl -fsSL "$ftp/" \
    | grep -oE "href=\"${minor//./\\.}\.[0-9]+/\"" \
    | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' \
    | sort -t. -k1,1nr -k2,2nr -k3,3nr)

version=""
for v in $versions ; do
    if curl -fsSL "$ftp/$v/" | grep -q "python-$v-macos11.pkg\"" ; then
        version="$v"
        break
    fi
done

if [ -z "$version" ] ; then
    echo "No macOS installer found for Python $minor." >&2
    exit 1
fi

python="/usr/local/bin/python$minor"
if [ -x "$python" ] && \
        [ "$("$python" -c 'import platform; print(platform.python_version())')" \
            = "$version" ] ; then
    echo "Python $version is already installed at $python."
    exit 0
fi

pkg="python-$version-macos11.pkg"
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

echo "Downloading $pkg ..."
curl -fL --progress-bar -o "$tmpdir/$pkg" "$ftp/$version/$pkg"

echo "Checking installer signature ..."
if ! pkgutil --check-signature "$tmpdir/$pkg" \
        | grep -q "Developer ID Installer: Python Software Foundation" ; then
    pkgutil --check-signature "$tmpdir/$pkg" >&2 || true
    echo "Installer is not signed by the Python Software Foundation." >&2
    exit 1
fi

echo "Installing Python $version (needs sudo) ..."
sudo installer -pkg "$tmpdir/$pkg" -target /

"$python" -c 'import sys, ssl; print(sys.version); print(ssl.OPENSSL_VERSION)'
"$python" -m venv "$tmpdir/venv"
"$tmpdir/venv/bin/python" -m pip --version

echo "Python $version installed at $python."
