#!/bin/bash

# Install the built package into a clean system (pyrocko-test-deb-* image) and
# check that the library and the main applications start. This verifies the
# package dependencies, unlike test.sh, which runs in the fat nest images.

set -e

debianversion=$1

if [ -z "$debianversion" ]; then
    echo "usage: install_test.sh <debianversion>"
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive
export QT_QPA_PLATFORM=offscreen

apt-get update -q
apt-get install -q -y ./deb-packages-${debianversion}/pyrocko_*.deb

cd /tmp
python3 -c 'import pyrocko, pyrocko.gf, pyrocko.squirrel; print(pyrocko.__version__)'
for app in snuffler squirrel fomosto jackseis ; do
    echo "checking $app"
    $app --help > /dev/null
done
