#!/bin/bash

set -e

destination=$1

if [ -z "$destination" ] ; then
    echo "usage: upload_wheels.sh (testing|live)"
    exit 1
fi

if [ -z "$PYPI_TOKEN" ] ; then
    echo "PYPI_TOKEN is not set (API token for (test.)pypi.org)"
    exit 1
fi

if [ -z "$TWINE" ] ; then
    TWINE=twine
fi

# Pass the API token via environment, not on the command line.
export TWINE_USERNAME=__token__
export TWINE_PASSWORD="$PYPI_TOKEN"

if [ "$destination" == 'live' ] ; then
    $TWINE upload dist/pyrocko-* \
        --skip-existing --disable-progress-bar
else
    $TWINE upload --repository-url https://test.pypi.org/legacy/ dist/pyrocko-* \
        --skip-existing --disable-progress-bar
fi
