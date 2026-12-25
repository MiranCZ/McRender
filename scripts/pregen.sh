#!/usr/bin/env bash
#
# Pregenerate a Minecraft world headlessly for McRender to bake.
#
# The work is done by `mcrender pregen`, which is the same on every platform and
# takes the same arguments; this only keeps the old way of calling it.
#
#   usage: scripts/pregen.sh [options] <seed> <radius-in-blocks> [outdir]
#   e.g.:  scripts/pregen.sh 12345 512 worlds/alpha
exec cargo run --release --manifest-path "$(dirname "$0")/../Cargo.toml" \
    -p mcrender -- pregen "$@"
