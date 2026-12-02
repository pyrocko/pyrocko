#!/bin/bash

sudo apt-get update -y

# Qt6 if the distribution's VTK supports it (>= 9.2), Qt5 otherwise (Debian
# 12, Ubuntu 22.04, 24.04).
vtk_version=$(apt-cache policy python3-vtk9 | awk '/Candidate:/ {print $2}')
if [ -n "$vtk_version" ] && [ "$vtk_version" != "(none)" ] \
        && dpkg --compare-versions "$vtk_version" lt 9.2 ; then
    qt_packages="python3-pyqt5 python3-pyqt5.qtopengl python3-pyqt5.qtsvg \
        python3-pyqt5.qtwebengine"
else
    qt_packages="python3-pyqt6 python3-pyqt6.qtsvg python3-pyqt6.qtwebengine"
fi

sudo apt-get install -y make git python3-dev python3-setuptools python3-pip \
    python3-wheel python3-numpy python3-numpy-dev python3-scipy \
    python3-matplotlib $qt_packages python3-yaml \
    python3-jinja2 python3-requests python3-coverage \
    python3-pytest python3-tornado
sudo apt-get install -y python3-vtk9
