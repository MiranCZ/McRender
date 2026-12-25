#!/usr/bin/env bash
#
# Pregenerate a Minecraft world headlessly for McRender to bake.
#
# Wrapping this in Rust would mean manifest parsing, Fabric installer invocation,
# four-mod resolution against a moving version, and log-scraping to detect
# completion -- days of maintaining a Java stack we do not control. That is still
# true, so the launcher drives this script rather than replacing it; what it
# needed was parameters and a way to say the EULA was accepted, not a rewrite.
#
#   usage: scripts/pregen.sh [options] <seed> <radius-in-blocks> [outdir]
#   e.g.:  scripts/pregen.sh 12345 512 worlds/alpha
#          scripts/pregen.sh --center 3600,-2100 --shape circle 12345 1024 worlds/gamma
#
# bash rather than fish: the server needs a FIFO on stdin so commands can be sent
# and a clean "stop" issued at the end, and fish has no `exec 3<>` fd handling.
# Downloads are idempotent; rerunning reuses whatever is already present.
set -uo pipefail

MC_VERSION=26.2
FABRIC_INSTALLER=1.1.2

# Options are parsed before the arity check, so every existing invocation --
# three positionals, no flags -- still means exactly what it did.
center=""
shape="square"
pattern="region"
accept_eula=0
xmx="8G"

usage() {
    cat >&2 <<'USAGE'
usage: pregen.sh [options] <seed> <radius-in-blocks> [outdir]

  --center X,Z     centre of the generated area, in blocks (default: 0,0)
  --shape S        square|circle|diamond|ellipse|hexagon|pentagon|rectangle|star|triangle
  --pattern P      concentric|loop|spiral|csv|region
  --accept-eula    assert that the user has accepted Minecraft's EULA
  --xmx N          server heap, e.g. 8G
USAGE
    exit 1
}

while [[ $# -gt 0 && $1 == --* ]]; do
    case $1 in
        --center)  center=$2; shift 2 ;;
        --shape)   shape=$2; shift 2 ;;
        --pattern) pattern=$2; shift 2 ;;
        --xmx)     xmx=$2; shift 2 ;;
        --accept-eula) accept_eula=1; shift ;;
        --help|-h) usage ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done

if [[ $# -lt 2 ]]; then
    usage
fi
seed=$1
radius=$2
outdir=${3:-worlds/w$seed}

if [[ -n "$center" ]]; then
    if [[ ! "$center" =~ ^-?[0-9]+,-?[0-9]+$ ]]; then
        echo "error: --center must look like X,Z (got '$center')" >&2
        exit 1
    fi
    center_x=${center%,*}
    center_z=${center#*,}
fi

die() { echo "error: $*" >&2; exit 1; }

# --- java -------------------------------------------------------------------
# MC 26.2 declares javaVersion.majorVersion 25. Java 21 launches and then dies on
# a class-file version error deep inside worldgen -- not an obvious failure mode,
# so check up front.
java=""
for c in /usr/lib/jvm/java-25-openjdk/bin/java \
         /usr/lib/jvm/java-26-openjdk/bin/java \
         /usr/lib/jvm/default/bin/java \
         "$(command -v java 2>/dev/null || true)"; do
    [[ -x "$c" ]] || continue
    v=$("$c" -version 2>&1 | sed -n '1s/.*version "\([0-9]*\).*/\1/p')
    if [[ -n "$v" && "$v" -ge 25 ]]; then java=$c; break; fi
done
[[ -n "$java" ]] || die "need JDK 25+ for Minecraft $MC_VERSION (sudo pacman -S jdk25-openjdk)"
echo ":: java $java"

mkdir -p "$outdir" || exit 1
cd "$outdir" || exit 1

# --- jars -------------------------------------------------------------------
# Never vendored: fetched from Mojang's own CDN onto this machine only.
fetch_verified() {  # url sha1 dest label
    echo ":: downloading $4"
    curl -sSL --progress-bar -o "$3" "$1" || die "download of $4 failed"
    got=$(sha1sum "$3" | cut -d' ' -f1)
    if [[ "$got" != "$2" ]]; then
        rm -f "$3"
        die "$4 sha1 mismatch (want $2, got $got)"
    fi
    echo ":: $4 verified"
}

if [[ ! -f version.json ]]; then
    echo ":: resolving Minecraft $MC_VERSION"
    meta_url=$(curl -sSL https://piston-meta.mojang.com/mc/game/version_manifest_v2.json \
        | jq -r --arg v "$MC_VERSION" '.versions[] | select(.id==$v) | .url')
    [[ -n "$meta_url" && "$meta_url" != null ]] || die "version $MC_VERSION not in the manifest"
    curl -sSL "$meta_url" -o version.json || die "could not fetch version metadata"
fi

[[ -f server.jar ]] || fetch_verified \
    "$(jq -r .downloads.server.url version.json)" \
    "$(jq -r .downloads.server.sha1 version.json)" server.jar "server jar"

# --- fabric + mods ----------------------------------------------------------
if [[ ! -f fabric-server-launch.jar ]]; then
    # Fabric's meta API serves a prebuilt server launcher, which avoids running
    # the installer JVM and its unattended-install.properties requirement.
    loader=$(curl -sSL "https://meta.fabricmc.net/v2/versions/loader/$MC_VERSION" \
        | jq -r '.[0].loader.version // empty')
    [[ -n "$loader" ]] || die "Fabric has no loader for $MC_VERSION yet"
    echo ":: installing Fabric loader $loader"
    curl -sSL --progress-bar -o fabric-server-launch.jar \
        "https://meta.fabricmc.net/v2/versions/loader/$MC_VERSION/$loader/$FABRIC_INSTALLER/server/jar" \
        || die "fabric server jar download failed"
fi

# The launcher expects the vanilla jar under this exact path.
if [[ ! -f .fabric/server/versions/$MC_VERSION/server.jar ]]; then
    mkdir -p ".fabric/server/versions/$MC_VERSION"
    cp server.jar ".fabric/server/versions/$MC_VERSION/server.jar"
fi

# Chunky drives the pregen; C2ME and Lithium are throughput only. Resolved from
# Modrinth by slug so a version bump needs no hardcoded file id.
mkdir -p mods
for slug in fabric-api chunky c2me-fabric lithium; do
    [[ -f "mods/$slug.jar" ]] && continue
    echo ":: fetching $slug"
    url=$(curl -sSL "https://api.modrinth.com/v2/project/$slug/version?game_versions=%5B%22$MC_VERSION%22%5D&loaders=%5B%22fabric%22%5D" \
        | jq -r '.[0].files[] | select(.primary==true) | .url')
    [[ -n "$url" && "$url" != null ]] || die "no $slug build for $MC_VERSION -- check Modrinth"
    curl -sSL -o "mods/$slug.jar" "$url" || die "download of $slug failed"
done

# --- eula -------------------------------------------------------------------
# Accepting Minecraft's EULA is the user's act, not the tool's. A tty prompt and
# `--accept-eula` are two ways of establishing the same thing: that a human was
# asked. The flag asserts it -- a caller that passes it without asking is lying
# to the user, not to us. Without either, a non-interactive run still stops here
# with everything downloaded.
if [[ ! -f eula.txt ]]; then
    echo
    echo "Minecraft's EULA must be accepted to run a server:"
    echo "  https://aka.ms/MinecraftEULA"
    if [[ $accept_eula -eq 1 ]]; then
        echo ":: accepted by the caller (--accept-eula)"
        echo "eula=true" >eula.txt
    elif [[ ! -t 0 ]]; then
        echo "error: not a terminal -- rerun interactively, or pass --accept-eula" >&2
        echo "       once the user has accepted. (all downloads are done, so the" >&2
        echo "       rerun is quick)" >&2
        exit 2
    else
        read -r -p "Accept? [y/N] " ok
        [[ "$ok" == y || "$ok" == Y ]] || die "declined; not writing eula.txt"
        echo "eula=true" >eula.txt
    fi
fi

# --- server config ----------------------------------------------------------
cat >server.properties <<EOF
level-seed=$seed
level-name=world
view-distance=2
simulation-distance=2
spawn-monsters=false
spawn-animals=false
spawn-npcs=false
generate-structures=true
online-mode=false
max-players=0
sync-chunk-writes=false
region-file-compression=lz4
EOF

# --- run --------------------------------------------------------------------
fifo=$(mktemp -u /tmp/mcrender-pregen.XXXXXX)
mkfifo "$fifo" || die "could not create fifo"
# Hold the FIFO open for writing for the server's lifetime, so the server does
# not see EOF on stdin and shut down immediately.
exec 3<>"$fifo"
# Announced so a supervising process can send `chunky cancel` and `stop` for a
# clean shutdown. Killing the server mid-write can leave a torn region file --
# which is exactly why `sync-chunk-writes` is off.
echo ":: fifo $fifo"

cleanup() {
    [[ -n "${server_pid:-}" ]] && kill "$server_pid" 2>/dev/null
    exec 3>&- 2>/dev/null
    rm -f "$fifo"
}
trap cleanup EXIT

echo ":: pregenerating $shape radius $radius blocks around ${center:-the world border} (seed $seed)"
: >pregen.log
"$java" -Xmx"$xmx" -jar fabric-server-launch.jar --nogui <"$fifo" >pregen.log 2>&1 &
server_pid=$!

wait_for() {  # pattern timeout-seconds label
    for ((i = 0; i < $2; i++)); do
        grep -qE "$1" pregen.log 2>/dev/null && return 0
        kill -0 "$server_pid" 2>/dev/null || { echo "server exited during $3" >&2; return 2; }
        sleep 1
    done
    return 1
}

if ! wait_for 'Done \(|For help, type' 300 startup; then
    tail -25 pregen.log >&2
    die "server never reported ready"
fi
echo ":: server up, starting Chunky"

{
    # `worldborder default` sets centre *and* radius; an explicit centre replaces
    # it, and the radius is set afterwards either way so it always wins.
    if [[ -n "$center" ]]; then
        echo "chunky center $center_x $center_z"
    else
        echo "chunky worldborder default"
    fi
    echo "chunky shape $shape"
    echo "chunky pattern $pattern"
    echo "chunky radius $radius"
    echo "chunky start"
} >&3

done_ok=0
for ((i = 0; i < 3600; i++)); do
    if grep -q 'Task finished for' pregen.log 2>/dev/null; then done_ok=1; break; fi
    kill -0 "$server_pid" 2>/dev/null || { echo "server died during pregen" >&2; break; }
    if ((i % 8 == 0 && i > 0)); then
        last=$(grep -oE '[0-9]+\.[0-9]+%' pregen.log | tail -1)
        [[ -n "$last" ]] && echo "   $last"
    fi
    sleep 2
done

# Echo the final progress figure: a short job can finish between polls and
# otherwise the last line printed is a misleading partial percentage.
if [[ $done_ok -eq 1 ]]; then
    grep -oE 'Processed: [0-9]+ chunks \(100\.00%\), Total time: [0-9:]+' pregen.log | tail -1
fi

echo ":: stopping server"
echo "stop" >&3
for ((i = 0; i < 60; i++)); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done

if [[ $done_ok -eq 0 ]]; then
    echo "warning: completion marker not seen; world may be partial" >&2
    tail -15 pregen.log >&2
fi

echo ":: world at $outdir/world"
