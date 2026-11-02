#!/bin/bash

# Add the deb packages built and staged by the current build to the apt
# repository at deb.pyrocko.org (CI only).
#
# The repository is synced from the server, updated with update_repo.sh and
# synced back. Needs read and write access via rsync:
#
#     DEB_RSYNC_HOST, DEB_RSYNC_USER, DEB_RSYNC_KEY
#
# and the signing key, see update_repo.sh:
#
#     DEB_REPO_KEY, DEB_REPO_KEY_ID, DEB_REPO_KEY_PASSPHRASE (optional)

set -e

[ ! -z "$DRONE" ] || exit 1

declare -A codenames=(
    [debian-12]=bookworm
    [debian-13]=trixie
    [ubuntu-22.04]=jammy
    [ubuntu-24.04]=noble
    [ubuntu-26.04]=resolute
)

here=$(dirname "$(readlink -f "$0")")
staging="https://data.pyrocko.org/builds/${DRONE_BUILD_NUMBER}/deb"
work="/tmp/deb-deploy-$$"
keypath="$work/rsync-key"
repo="$work/repo"

mkdir -p "$work" "$repo"

umask 0077
echo "$DEB_RSYNC_KEY" > "$keypath"
umask 0022

export GNUPGHOME="$work/gnupg"
mkdir -m 0700 "$GNUPGHOME"

ssh="ssh -o StrictHostKeyChecking=no -i $keypath"
remote="${DEB_RSYNC_USER}@${DEB_RSYNC_HOST}:"

rsync -a -e "$ssh" "$remote" "$repo/"

for dist in "${!codenames[@]}" ; do
    mkdir -p "$work/debs/$dist"
    wget -q -r -nd --no-parent -A 'pyrocko_*.deb' -P "$work/debs/$dist" \
        "$staging/$dist/"

    debs=("$work/debs/$dist"/pyrocko_*.deb)
    if [ ! -e "${debs[0]}" ] ; then
        echo "no packages found for $dist at $staging/$dist/"
        exit 1
    fi

    "$here/update_repo.sh" "$repo" "${codenames[$dist]}" "${debs[@]}"
done

rsync -a -e "$ssh" "$repo/" "$remote"

rm -rf "$work"
