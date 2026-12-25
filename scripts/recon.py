#!/usr/bin/env python3
"""Take docs/FORMAT-26.2.md's measurements from the real jars.

Nothing here is guesswork about the format: it reads the server jar
`mcrender pregen` downloaded and your own client jar, and reports what is actually in them. Run after a Minecraft version
bump to see what moved.

    scripts/recon.py worlds/alpha ~/.minecraft/versions/26.4.1/26.4.1.jar
"""
import collections
import io
import json
import os
import struct
import sys
import zipfile

COLOR_TYPES = {0: "gray", 2: "rgb", 3: "palette", 4: "gray+alpha", 6: "rgba"}


def png_header(blob):
    """(width, height, bit_depth, colour_type, has_tRNS) without decoding pixels."""
    w, h, depth, ctype = struct.unpack(">IIBB", blob[16:26])
    off, trns = 8, False
    while off < len(blob) - 8:
        length, kind = struct.unpack(">I4s", blob[off : off + 8])
        if kind == b"tRNS":
            trns = True
            break
        if kind == b"IDAT":  # tRNS must precede IDAT, so we can stop here
            break
        off += 12 + length
    return w, h, depth, ctype, trns


def inner_server_jar(server_path):
    """26.x server.jar is a bundler; the real jar is nested inside it."""
    outer = zipfile.ZipFile(server_path)
    nested = [
        n
        for n in outer.namelist()
        if n.startswith("META-INF/versions/") and n.endswith(".jar")
    ]
    if not nested:
        return outer  # pre-bundler layout
    return zipfile.ZipFile(io.BytesIO(outer.read(nested[0])))


def report_client(path):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    print(f"client.jar: {len(names)} entries")

    for prefix, suffix, label in [
        ("assets/minecraft/textures/block/", ".png", "block sprites"),
        ("assets/minecraft/textures/block/", ".mcmeta", "block .mcmeta"),
        ("assets/minecraft/models/block/", ".json", "block models"),
        ("assets/minecraft/blockstates/", ".json", "blockstates"),
        ("assets/minecraft/textures/colormap/", ".png", "colormaps"),
    ]:
        n = sum(1 for x in names if x.startswith(prefix) and x.endswith(suffix))
        print(f"  {label:18s} {n}")

    sprites = [
        n
        for n in names
        if n.startswith("assets/minecraft/textures/block/") and n.endswith(".png")
    ]
    kinds, widths, trns_count, animated = collections.Counter(), collections.Counter(), 0, []
    for n in sprites:
        w, h, depth, ctype, trns = png_header(z.read(n))
        kinds[(COLOR_TYPES.get(ctype, ctype), depth)] += 1
        widths[w] += 1
        trns_count += trns
        if h > w and h % w == 0:
            animated.append(n.rsplit("/", 1)[-1])

    rgba8 = kinds[("rgba", 8)]
    print("\ncolour types:")
    for (name, depth), count in kinds.most_common():
        print(f"  {name:12s} {depth:2d}-bit  {count:5d}")
    print(f"  tRNS chunk: {trns_count}")
    print(f"  RGBA8: {rgba8}   NEEDS EXPAND: {len(sprites) - rgba8}")
    print(f"  native widths: {dict(sorted(widths.items()))}")
    print(f"  animated frame strips: {len(animated)}")

    # The two sprites that between them cover the whole silent-failure class.
    for probe in ("spruce_leaves.png", "grass_block_top.png"):
        p = f"assets/minecraft/textures/block/{probe}"
        if p in names:
            w, h, depth, ctype, _ = png_header(z.read(p))
            note = "  <-- grayscale, tint-driven" if ctype == 0 else ""
            print(f"  {probe}: colortype={ctype} ({COLOR_TYPES.get(ctype)}){note}")


def report_server(path):
    z = inner_server_jar(path)
    biomes = [
        n
        for n in z.namelist()
        if n.startswith("data/minecraft/worldgen/biome/") and n.endswith(".json")
    ]
    print(f"\nserver.jar inner: {len(z.namelist())} entries, {len(biomes)} biomes")

    effects, attrs, tempdown = collections.Counter(), collections.Counter(), 0
    for n in biomes:
        d = json.loads(z.read(n))
        effects.update(d.get("effects", {}).keys())
        attrs.update(d.get("attributes", {}).keys())
        tempdown += "temperature" in d and "downfall" in d
    print(f"  with temperature+downfall: {tempdown}/{len(biomes)}")
    print("  effects.*:")
    for k, v in effects.most_common():
        print(f"    {k:24s} {v}")
    print("  attributes.*:")
    for k, v in attrs.most_common():
        print(f"    {k:42s} {v}")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "worlds/alpha"
    default = os.path.expanduser("~/.minecraft/versions/26.4.1/26.4.1.jar")
    client = sys.argv[2] if len(sys.argv) > 2 else default
    try:
        report_client(client)
        report_server(f"{root}/server.jar")
    except FileNotFoundError as e:
        sys.exit(f"missing {e.filename} -- see the usage at the top of this file")


if __name__ == "__main__":
    main()
