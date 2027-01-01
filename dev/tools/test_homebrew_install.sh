#!/bin/bash
# Sync this checkout into an existing Homebrew Splash installation for testing.
# This does not update the tap, package a release, or replace Homebrew's Python.
set -euo pipefail

usage() {
  echo "usage: $0 [VERSION]" >&2
  echo "  VERSION  development version reported by splash --version (default: 1.9.4b)" >&2
  exit 2
}

[ "$#" -le 1 ] || usage
version=${1:-1.9.4b}
case $version in
  '' | *[!A-Za-z0-9._-]*)
    echo "invalid development version: $version" >&2
    exit 2
    ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
make build/splash

prefix=$(brew --prefix splash 2>/dev/null) || {
  echo "Splash is not installed; install incoai/tap/splash first" >&2
  exit 1
}
libexec="$prefix/libexec"
for path in engine/splash engine/splash.metallib install/launcher.py python/bin/python3; do
  [ -e "$libexec/$path" ] || {
    echo "Homebrew installation is incomplete: missing $libexec/$path" >&2
    exit 1
  }
done
for file in splash splash.metallib; do
  [ -f "build/$file" ] || {
    echo "missing build/$file; run make build/splash first" >&2
    exit 1
  }
done

backup=$(mktemp -d "${TMPDIR:-/tmp}/splash-homebrew-sync.XXXXXX")
mkdir -p "$backup/engine"
cp -R "$libexec/install" "$backup/install"
cp -R "$libexec/server" "$backup/server"
for file in splash splash.metallib host-step.metallib; do
  [ ! -e "$libexec/engine/$file" ] || cp -p "$libexec/engine/$file" "$backup/engine/$file"
done
[ ! -e "$libexec/release.json" ] || cp -p "$libexec/release.json" "$backup/release.json"

restore() {
  status=$?
  trap - EXIT
  if [ "$status" -ne 0 ]; then
    echo "Sync failed; restoring the previous installation from $backup" >&2
    rm -rf "$libexec/install" "$libexec/server" "$libexec/engine"
    cp -R "$backup/install" "$libexec/install"
    cp -R "$backup/server" "$libexec/server"
    cp -R "$backup/engine" "$libexec/engine"
    if [ -e "$backup/release.json" ]; then
      cp -p "$backup/release.json" "$libexec/release.json"
    else
      rm -f "$libexec/release.json"
    fi
  fi
  exit "$status"
}
trap restore EXIT

# Replace only repo runtime files. Include tracked and non-ignored untracked
# files so new source files are tested too; ignored models and credentials stay out.
rm -rf "$libexec/install" "$libexec/server"
while IFS= read -r -d '' file; do
  target="$libexec/$file"
  mkdir -p "$(dirname "$target")"
  cp -p "$file" "$target"
done < <(git ls-files -z --cached --others --exclude-standard -- \
  install server LICENSE THIRD_PARTY_NOTICES)

# Copy the locally compiled engine and its Metal libraries.
rm -f "$libexec/engine/splash" "$libexec/engine/splash.metallib" \
  "$libexec/engine/host-step.metallib"
cp -p build/splash "$libexec/engine/splash"
cp -p build/splash.metallib "$libexec/engine/splash.metallib"
if [ -f build/host-step.metallib ]; then
  cp -p build/host-step.metallib "$libexec/engine/host-step.metallib"
fi

# The launcher reads this file for --version. Record a development build rather
# than leaving the Homebrew release's version in place.
commit=$(git rev-parse HEAD)
if [ -z "$(git status --porcelain)" ]; then clean=true; else clean=false; fi
printf '{\n  "version": "%s",\n  "commit": "%s",\n  "clean": %s\n}\n' \
  "$version" "$commit" "$clean" >"$libexec/release.json"

actual=$("$prefix/bin/splash" --version)
[ "$actual" = "Splash $version" ] || {
  echo "expected 'Splash $version', got '$actual'" >&2
  exit 1
}
"$prefix/bin/splash" --help | grep -q 'serve'

trap - EXIT
echo "Homebrew development sync complete: $prefix"
echo "Previous installation backed up at: $backup"
