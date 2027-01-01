#!/bin/sh
# Update the Splash formula in a Homebrew tap from a packaged release.
#
# Build and package first:
#   make build/splash
#   make package RELEASE_VERSION=VERSION
#   make package-bottle RELEASE_VERSION=VERSION
#
# Then run:
#   dev/tools/update_brew_tap.sh [VERSION] [TAP]
#
# The script creates and audits a branch in the tap, but does not push it or
# create a pull request. It never replaces an existing tap working tree.
set -eu

usage() {
  echo "usage: $0 [VERSION] [TAP]" >&2
  echo "  VERSION  release version (default: 1.9.4b)" >&2
  echo "  TAP      tap name (default: incoai/tap)" >&2
  exit 2
}

[ "$#" -le 2 ] || usage
version=${1:-1.9.4b}
tap=${2:-incoai/tap}
case $version in
  '' | *[!A-Za-z0-9._-]*)
    echo "invalid release version: $version" >&2
    exit 2
    ;;
esac

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"

# Keep the native binary current, but require the release artifacts to have been
# packaged from this checkout rather than silently packaging a different one.
make build/splash
macos_min=$(sed -n 's/^MACOS_MIN_VERSION := //p' Makefile | head -1)
[ -n "$macos_min" ] || {
  echo "could not determine MACOS_MIN_VERSION from Makefile" >&2
  exit 1
}
formula=dist/splash.rb
archive="dist/splash-$version-arm64-macos${macos_min%%.*}.tar.gz"
[ -f "$formula" ] || {
  echo "missing $formula; run make package RELEASE_VERSION=$version first" >&2
  exit 1
}
[ -f "$archive" ] || {
  echo "missing $archive; run make package RELEASE_VERSION=$version first" >&2
  exit 1
}
if ! grep -F "releases/download/$version/" "$formula" >/dev/null; then
  echo "$formula does not reference release $version; regenerate it with make package" >&2
  exit 1
fi

tap_repo=$(brew --repository "$tap")
[ -d "$tap_repo/.git" ] || {
  echo "$tap is not a Git tap at $tap_repo" >&2
  exit 1
}
[ -z "$(git -C "$tap_repo" status --porcelain)" ] || {
  echo "$tap_repo has uncommitted changes; commit or stash them first" >&2
  exit 1
}
branch="splash-$version"
if git -C "$tap_repo" show-ref --verify --quiet "refs/heads/$branch"; then
  echo "tap branch already exists: $branch" >&2
  exit 1
fi

# Do not silently remove the bottle block from a formula that currently has one.
if grep -q '^  bottle do' "$tap_repo/Formula/splash.rb" &&
    ! grep -q '^  bottle do' "$formula"; then
  echo "$formula has no bottle block; run make package-bottle RELEASE_VERSION=$version first" >&2
  exit 1
fi

git -C "$tap_repo" checkout -b "$branch"
cp "$formula" "$tap_repo/Formula/splash.rb"
brew audit --strict --online "$tap/splash"
git -C "$tap_repo" add Formula/splash.rb
git -C "$tap_repo" commit -m "splash $version"

cat <<EOF
Created and committed $branch in $tap_repo.

To publish it, run:
  git -C "$tap_repo" push -u origin "$branch"
  cd "$tap_repo" && gh pr create --fill

After the pull request merges:
  brew update
  brew upgrade splash
EOF
