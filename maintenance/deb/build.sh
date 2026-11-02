#!/bin/bash

set -e

revision=$1
debianversion=$2

if [ -z "$revision" ] || [ -z "$debianversion" ]; then
    echo "usage: build.sh <revision> <debianversion>"
    exit 1
fi

rm -rf  dist
python3 setup.py sdist
archive=`find dist -name 'pyrocko-*.tar.gz'`
version=${archive/dist\/pyrocko-/}
version=${version/.tar.gz/}
echo "Archive: $archive"
echo "Version: $version"

targetdir=deb-packages-$debianversion
rm -rf $targetdir

rm -rf build-deb-${debianversion}
mkdir build-deb-${debianversion}
cd build-deb-${debianversion}

cp -r ../dist .

if debmake --version 2>&1 | grep -q 'version: [0-4]\.' ; then
    debmake -r $revision -z tar.gz -a $archive -b":python3" -i debuild
else
    # debmake >= 5 has no --archive option, it takes the tarball as argument
    # and expects it in the current directory.
    cp $archive .
    debmake -r $revision -z tar.gz -b":python3" -i debuild pyrocko-$version.tar.gz
fi
mkdir -p $targetdir
mv pyrocko_$version* $targetdir
mv pyrocko-dbgsym_$version* $targetdir
mv pyrocko-$version.tar.gz $targetdir
mv $targetdir ..
