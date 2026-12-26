# Minecraft 26.2 asset/format recon

Measured directly against the real `client.jar` (39,193,383 B) and `server.jar`
(60,894,273 B, sha1 `823e2250d24b3ddac457a60c92a6a941943fcd6a`) for 26.2, not
taken from documentation. Regenerate any of this with `scripts/recon.py`.

The asset compiler and the region reader are written against these numbers rather
than against the community wiki, which is wrong about parts of the chunk format.

## What moved by 26.4.1

The numbers below are 26.2's. Comparing its client jar with 26.4.1's (DataVersion
5141):

- 115 blockstates are new, none is gone, and none of the old ones changed. A 26.2
  world therefore reads against 26.4.1's tables as it is.
- A blockstate variant may carry `z` beside `x` and `y`, applied last. Only
  `icicle` uses it, always at 180.
- Model elements may carry `shade_direction_override`, which only steers the game's
  own flat shading and is ignored here.
- Biomes gained `dappled_forest` and `ice_caves`; the colour fields are where they
  were. Mob spawns moved under `attributes`.

Chunks changed more, all of it measured on a world the 26.4.1 server made. The
reader takes either form, since an updated world holds both:

- `Status` is now `status`. Everything else at the top level kept its name.
- A block palette entry used to be `{Name, Properties?}`. Now it is a plain string
  when no state in the palette has properties, and otherwise `{id, properties}`, with
  the ones that have none boxed as `{"": name}`, because an NBT list holds one type.
- A block in its **default state** is written as its name alone, with nothing to say
  that properties were left out: an upright log is just `minecraft:oak_log`. No file
  in the client jar lists the defaults. `crates/mcanvil/src/defaults.txt` does, made
  from the server's own report by `scripts/defaults.py`, which has to be run again
  for a new version.
- **`biomes` holds one entry per block, 4096 to a section, under the same key** that
  held 64, one per 4x4x4 cell. Only the length of `data` tells them apart. Unpacked
  at the old size every index is still valid, so nothing fails: 12% of the cells just
  come out as some other biome. The 64 are now `noise_biomes`, in unfinished chunks only.
- `level.dat` is as it was, plus `version_history`.

## Jar layout

`server.jar` is a **bundler**, not the server. The real jar is nested at
`META-INF/versions/26.2/server-26.2.jar` (16,804 entries) and everything below
lives inside *that*. Reading the outer jar for `data/minecraft/...` silently
finds nothing — the outer jar has only 165 entries.

`client.jar` is flat (31,709 entries):

| Path | Count |
| --- | --- |
| `assets/minecraft/textures/block/*.png` | 1269 |
| `assets/minecraft/textures/block/*.mcmeta` | 102 |
| `assets/minecraft/models/block/*.json` | 2657 |
| `assets/minecraft/blockstates/*.json` | 1198 |
| `assets/minecraft/textures/colormap/*.png` | 3 |
| `assets/minecraft/textures/entity/*.png` | 725 |

Colormaps are exactly `grass.png`, `foliage.png`, `dry_foliage.png`.

## PNG colour types — the silent-failure trap

Only **116 of 1269** block sprites are straight RGBA8. A loader that assumes
RGBA8 misreads **1153 sprites (91%)** with no error at all, and every downstream
alpha decision (render pass, cutout threshold, mipmap strategy) inherits the bug.

| Colour type | Depth | Count |
| --- | --- | --- |
| palette | 8-bit | 677 |
| palette | 4-bit | 339 |
| **rgba** | **8-bit** | **116** |
| palette | 2-bit | 60 |
| rgb | 8-bit | 37 |
| gray+alpha | 8-bit | 21 |
| gray | 8-bit | 18 |
| gray | 1-bit | 1 |

439 sprites carry transparency via a `tRNS` chunk rather than an alpha channel.

**Decode with the `png` crate's EXPAND transform**, and assert on these two
specific sprites, which between them cover the whole failure class:
`spruce_leaves.png` (colortype 0, grayscale) and any `tRNS` palette sprite.

Native tile sizes are only two: **1227 at 16px, 42 at 32px** — which is what
makes an array of atlas pages beat a uniform-layer texture array.

## Tint-driven grayscale art

Confirmed: `grass_block_top.png` and `spruce_leaves.png` are both **colortype 0
(grayscale, 8-bit)**. They are multiplied by a per-biome tint at runtime.

Two consequences:

- **Biome tint is mandatory.** Skipping it renders grass and foliage grey, not
  merely slightly-off.
- **PBR auto-synthesis from albedo is operating on the wrong image.** Luminance
  from a grayscale tint mask is not a height field or a roughness map.

Note `oak_leaves.png` is a **4-bit palette** image, so it is in the 91% too.

## Animated textures

54 sprites under `textures/block/` are vertical frame strips (`h > w`, `h % w == 0`)
with an `animation` block in their `.mcmeta`, e.g. `water_still.png.mcmeta` is
`{"animation": {"frametime": 2}}`. A naive `*.png` glob packs a 16x512 strip as
one tall sprite and water renders as a vertical smear.

11 leaf sprites carry `{"texture": {"mipmap_strategy": "dark_cutout"}}` — the
cheapest single foliage-quality win at distance.

## Blockstate and model schema — mostly unchanged, three exceptions

`blockstates/*.json` still uses `variants` keyed on property strings
(`"snowy=false"`), with values that may be a single object or a weighted list,
carrying `model` plus optional `x`/`y` rotation. 1198 files, 102 of them
`multipart`, 15396 states in total once multipart is enumerated.

`models/block/*.json` still uses a `parent` chain plus a `textures` variable map
(`oak_log` → `parent: block/cube_column`, `textures: {end, side}`), resolved by
the usual recursive parent walk with `#var` indirection.

Three shapes here are **not** what a pre-26 reader expects, and all were found by
writing the reader rather than by reading about it:

- **A `textures` value is not always a string.** Glass and glass panes give an
  object: `{"force_translucent": true, "sprite": "minecraft:block/glass"}`.
  41 models use it. Typing the map as `HashMap<String, String>` fails to
  deserialize every one of them, and the symptom is "glass has no geometry"
  rather than a parse error pointing at the cause. It is also load-bearing
  information: `glass.png` contains no partially transparent texel anywhere, so
  texel content alone classifies it as a cut-out and it renders opaque.
- **Element `rotation` has two spellings.** 301 elements use the long-standing
  `{angle, axis, origin}`; 2 (the hanging signs) use a Euler
  `{x, y, z, origin}`. Requiring `axis` drops those models.
- **A face's `texture` is a variable reference with or without the `#`.**
  `block/heavy_core.json` writes `"texture": "all"` on all six of its faces, and
  Mojang's face deserializer prepends the marker before anything else sees the
  value. Read literally it is the resource location `minecraft:all`, which
  resolves to no sprite and paints the block magenta. One model, six faces, and
  the only bare form in the jar — but the rule is Mojang's, so a resource pack
  may use it anywhere. Only *faces* work this way: a value in the `textures` map
  really is a location unless it is marked.

**Rotation composition order is X then Y**, and the jar settles it rather than
convention: `cube_column_horizontal` puts `#end` on up/down, and `oak_log`
selects `axis=x` with `{x: 90, y: 90}`. Applying Y first leaves the end grain on
the Z faces; applying X first lands it on X, which is what the block looks like
in game.

Rotations in use, by variant count: `x` and `y` are always multiples of 90, and
`(90, 90)` appears 132 times — enough that getting the order wrong is visible in
any forest.

## Multipart has no state list, so it has to be reconstructed

102 of the 1198 blockstates use `multipart` instead of `variants`: a list of
cases, each an optional `when` predicate and an `apply` placement, where the
block is the **union of every case that holds**. There is no enumeration of
states anywhere in the assets, which is why a renderer that wants a flat material
table has to rebuild one.

The predicate grammar, measured across all 102 files: values are always strings
(never JSON booleans), `|` inside a value is alternation (`"segment_amount":
"2|3"`), and `OR`/`AND` nest arbitrarily. 1906 property comparisons in total.

Enumerating "every property any `when` reads × every value it is compared
against" gives 2397 states, but that misses one thing badly: **84 properties are
tested for only one of their values.** A fence blockstate only ever asks
`north=true`, and a wall only asks `north=low|tall` — so `north=false` and
`north=none` are invisible to every predicate and an unconnected fence post ends
up with no state at all. Adding one extra value per property to stand for "any
value no case names" fixes that; skipping it where the tested set is already
`{false, true}` keeps the total at 15396 rather than 18767 for the whole jar.

The largest single block is `chiseled_bookshelf` at 320 states (`facing` × six
occupancy booleans). Nothing else exceeds 162.

## Biome colours are hex strings, not integers

Every colour in `effects` is a **string** of the form `"#3f76e4"`. Older versions
and the community wiki use a decimal integer (`4159204`). Deserializing as an
integer fails on all 66 biomes at once, so this one is loud rather than silent —
but it is worth stating because the fix is not obvious from the error.

`minecraft:visual/sky_color` in `attributes` is a hex string too.

## Biome data

**66 biomes** at `data/minecraft/worldgen/biome/*.json`. All 66 carry
`temperature` and `downfall`, which are the colormap UV.

They are present in the **client jar** as well as the inner server jar: the
client bundles the vanilla datapack. `mcassets` reads the client jar only, which
means the whole asset pipeline never has to unwrap the server bundler.

26.2 has **two coexisting blocks**, and the tint compiler must read both:

`effects` (legacy, still present):

| Key | Biomes |
| --- | --- |
| `water_color` | 66 |
| `foliage_color` | 7 |
| `grass_color` | 6 |
| `dry_foliage_color` | 4 |
| `grass_color_modifier` | 3 |

`attributes` (new, namespaced; present on 61 biomes):

| Key | Biomes |
| --- | --- |
| `minecraft:visual/sky_color` | 56 |
| `minecraft:visual/fog_color` | 8 |
| `minecraft:visual/water_fog_color` | 8 |
| `minecraft:visual/water_fog_end_distance` | 2 |

It is sometimes said that biome `fog_color` no longer exists in biome JSON at
all. **That is wrong**: `fog_color` and `sky_color` still exist,
they moved into `attributes` under `minecraft:visual/` keys, while the colour
fields the tint pipeline actually needs (`water_color`, `foliage_color`,
`grass_color`, `grass_color_modifier`) stayed in `effects`.

So the tint path is: `temperature`/`downfall` → colormap UV → per-biome
override from `effects` if present → `grass_color_modifier` special cases
(3 biomes) applied last.

## Java requirement

`version.json` declares `javaVersion.majorVersion: 25`. Java 21 launches and then
fails deep inside worldgen on a class-file version error rather than at startup,
so `pregen` checks the version up front.
