#!/bin/bash

set -e

if [ ! -f "build_packages_windows.sh" ] ; then
    echo 'must be run from inside maintenance/conda'
    exit 1
fi

if [ ! -z "$(git status --untracked-files=no --porcelain)" ]; then
    echo "repos not clean"
    exit 1
fi


ACTION="$1"

if [ -z "$ACTION" ] ; then
    echo "usage: build_packages.sh (dryrun|upload)"
    exit 1
fi

if [ "$ACTION" == "upload" ] ; then
    if [ -z "$ANACONDA_API_TOKEN" ] ; then
        echo "need anaconda api token as env variable"
        exit 1
    fi
fi

# Recent conda-build depends on msys2-patch, which conflicts with the old
# m2-patch package. Fails harmlessly if m2-patch is not installed.
conda remove -n base -q -y m2-patch || true

conda install -q -y conda-build anaconda-client numpy

# Upload explicitly instead of via conda-build's anaconda_upload setting:
# conda-build only logs failed uploads, so they would go unnoticed.
conda config --set anaconda_upload no

build() {
    conda-build --python "$1" "$2"
    if [ "$ACTION" == "upload" ] ; then
        local pkgs pkg
        pkgs=$(conda-build --output --python "$1" "$2")
        while IFS= read -r pkg ; do
            if [ ! -f "$pkg" ] ; then
                echo "built package not found: $pkg"
                exit 1
            fi
            anaconda upload --force "$pkg"
        done <<< "$pkgs"
    fi
}

build 3.10 build_windows
build 3.11 build_windows
build 3.12 build_windows
build 3.13 build_windows
build 3.14 build_windows
# Python 3.15: enable when its dependencies are available.
# build 3.15 build_windows
