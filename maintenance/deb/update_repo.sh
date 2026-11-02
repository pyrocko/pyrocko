#!/bin/bash

# Add packages to the Pyrocko apt repository and regenerate its signed indexes.
#
# The repository is a plain directory tree, served as static files:
#
#     <repodir>/pool/<codename>/<source package>/*.deb
#     <repodir>/dists/<codename>/{Release,InRelease,Release.gpg}
#     <repodir>/dists/<codename>/main/binary-amd64/Packages{,.gz}
#     <repodir>/pyrocko-archive-keyring.gpg
#
# The indexes are regenerated from the pool, so any project (pyrocko, grond,
# fomosto backends, ...) can add its packages to the same repository.
#
# Usage: update_repo.sh <repodir> <codename> [<package.deb> ...]
#
# The packages are signed with the key given in $DEB_REPO_KEY_ID, which must be
# available in the GnuPG keyring. If $DEB_REPO_KEY is set, it is imported first
# (ASCII armored secret key, e.g. from a CI secret). If the key is protected
# with a passphrase, give it in $DEB_REPO_KEY_PASSPHRASE.

set -e

repodir="$1"
codename="$2"

if [ -z "$repodir" ] || [ -z "$codename" ] ; then
    echo "usage: update_repo.sh <repodir> <codename> [<package.deb> ...]"
    exit 1
fi

shift 2

if [ -n "$DEB_REPO_KEY" ] ; then
    if ! echo "$DEB_REPO_KEY" | gpg --batch --quiet --import ; then
        # Describe the format without showing any key material.
        header='-----BEGIN PGP PRIVATE KEY BLOCK-----'
        if [ "$(echo "$DEB_REPO_KEY" | head -1)" == "$header" ] ; then
            hasheader=yes
        else
            hasheader=no
        fi
        echo "Importing DEB_REPO_KEY failed. Expected an ASCII armored secret" \
             "key (gpg --armor --export-secret-keys). Got" \
             "$(echo "$DEB_REPO_KEY" | wc -l) lines, first line is" \
             "armor header: $hasheader."
        exit 1
    fi
fi

if [ -z "$DEB_REPO_KEY_ID" ] ; then
    echo "DEB_REPO_KEY_ID is not set"
    exit 1
fi

for deb in "$@" ; do
    source=$(dpkg-deb -f "$deb" Source)
    source=${source%% *}
    if [ -z "$source" ] ; then
        source=$(dpkg-deb -f "$deb" Package)
    fi
    mkdir -p "$repodir/pool/$codename/$source"
    cp "$deb" "$repodir/pool/$codename/$source/"
done

cd "$repodir"

for arch in amd64 ; do
    dir="dists/$codename/main/binary-$arch"
    mkdir -p "$dir"
    apt-ftparchive --arch "$arch" packages "pool/$codename" > "$dir/Packages"
    gzip -9 -n -k -f "$dir/Packages"
done

apt-ftparchive \
    -o APT::FTPArchive::Release::Origin=Pyrocko \
    -o APT::FTPArchive::Release::Label=Pyrocko \
    -o APT::FTPArchive::Release::Suite="$codename" \
    -o APT::FTPArchive::Release::Codename="$codename" \
    -o APT::FTPArchive::Release::Architectures="amd64" \
    -o APT::FTPArchive::Release::Components=main \
    release "dists/$codename" > "dists/$codename/Release.new"

mv "dists/$codename/Release.new" "dists/$codename/Release"

sign() {
    if [ -n "$DEB_REPO_KEY_PASSPHRASE" ] ; then
        gpg --batch --yes --local-user "$DEB_REPO_KEY_ID" \
            --pinentry-mode loopback --passphrase-fd 3 "$@" \
            3<<<"$DEB_REPO_KEY_PASSPHRASE"
    else
        gpg --batch --yes --local-user "$DEB_REPO_KEY_ID" "$@"
    fi
}

rm -f "dists/$codename/InRelease" "dists/$codename/Release.gpg"
sign --clearsign -o "dists/$codename/InRelease" "dists/$codename/Release"
sign --armor --detach-sign -o "dists/$codename/Release.gpg" \
    "dists/$codename/Release"

gpg --batch --yes --export "$DEB_REPO_KEY_ID" > pyrocko-archive-keyring.gpg
