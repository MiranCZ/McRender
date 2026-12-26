#!/usr/bin/env python3
"""Rebuild crates/mcanvil/src/defaults.txt for a new Minecraft version.

Run the server's own report tool in an empty folder, then give this its output:

    java -DbundlerMainClass=net.minecraft.data.Main -jar server.jar --reports --output out
    scripts/defaults.py out/reports/blocks.json > crates/mcanvil/src/defaults.txt
"""
import json
import sys

with open(sys.argv[1]) as f:
    blocks = json.load(f)
for name, block in sorted(blocks.items()):
    (default,) = [s for s in block["states"] if s.get("default")]
    props = default.get("properties", {})
    if props:
        print(name.removeprefix("minecraft:"), ",".join(f"{k}={v}" for k, v in sorted(props.items())))
