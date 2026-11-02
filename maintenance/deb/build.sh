#!/bin/bash

set -e

revision=$1
debianversion=$2

if [ -z "$revision" ] || [ -z "$debianversion" ]; then
    echo "usage: build.sh <revision> <debianversion>"
    exit 1
fi

# Distribution-specific revision, so that packages for different distributions
# can be told apart, e.g. 1~deb13 or 1~ubuntu24.04.
distsuffix=${debianversion/debian-/deb}
distsuffix=${distsuffix/ubuntu-/ubuntu}
revision=${revision}~${distsuffix}

# Changelog entry for this build, written into the source tarball. Without it,
# debmake would generate a template entry.
maintainer=$(sed -n 's/^Maintainer: //p' debian/control)
export DEBFULLNAME=${maintainer% <*}
export DEBEMAIL=${maintainer#*<}
export DEBEMAIL=${DEBEMAIL%>}
. /etc/os-release
changelog="$PWD/debian/changelog"
trap 'rm -f "$changelog"' EXIT

rm -rf dist
python3 setup.py sdist
archive=`find dist -name 'pyrocko-*.tar.gz'`
version=${archive/dist\/pyrocko-/}
version=${version/.tar.gz/}

rm -f debian/changelog
dch --create --package pyrocko --newversion "$version-$revision" \
    --distribution "$VERSION_CODENAME" --force-distribution \
    "New upstream release."

rm -rf dist
python3 setup.py sdist
echo "Archive: $archive"
echo "Version: $version"

targetdir=deb-packages-$debianversion
rm -rf $targetdir

rm -rf build-deb-${debianversion}
mkdir build-deb-${debianversion}
cd build-deb-${debianversion}

cp -r ../dist .

if debmake --version 2>&1 | grep -q 'version: [0-4]\.' ; then
    debmake -r $revision -z tar.gz -a $archive -b":python3" -i "debuild -us -uc"
else
    # debmake >= 5 has no --archive option, it takes the tarball as argument
    # and expects it in the current directory.
    cp $archive .
    debmake -r $revision -z tar.gz -b":python3" -i "debuild -us -uc" pyrocko-$version.tar.gz
fi
mkdir -p $targetdir
mv pyrocko_$version* $targetdir
mv pyrocko-dbgsym_$version* $targetdir
mv pyrocko-$version.tar.gz $targetdir
mv $targetdir ..
