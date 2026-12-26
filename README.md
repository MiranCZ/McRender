**This whole project is fully vibecoded as a side-project with no warranty**

# McRender

A path tracer for Minecraft landscapes. It turns a world into the kind of
screenshot the game itself cannot take: kilometres of view distance, soft
shadows, bounced light, real reflections and fog that the sun shines through.

It can make up a world of its own or open one of your saves, and it works both as
a live viewer with a slider for everything and from the command line.

![A spruce forest by a lake in low sun, with a woodland mansion in the haze and a pumpkin patch in front](docs/images/mansion.jpg)

![A forest of red, orange and yellow poplars above a lake, with green hills and snowy peaks behind](docs/images/autumn.jpg)
*`scenic --seed 3 --cam autumn --extent 3072 --sun 9.4,208.2`*

![Kelp and seagrass around a sunken stone ruin, seen from under water](docs/images/underwater.jpg)

## Quick start

You need:

- Minecraft: Java Edition, with version **26.4.1** installed. In the launcher, make
  an installation for 26.4.1 and start it once.
- Rust 1.97 or newer, a discrete GPU and about 2 GB of disk for the build.

From a clone of this repository:

```
cargo run --release -p mcrender -- scenic
```

This invents a random world, looks for a good view in it and writes
`scenic-<seed>.png`. The first run compiles for a few minutes; after that a 1080p
image takes about 20 seconds on an RTX 4060.

The textures and block models are read from your own copy of the game, and never
downloaded. The official launcher, Prism and the Modrinth app are found by
themselves; for any other, add `--client-jar path/to/26.4.1.jar` the first time.

```
cargo run --release -p mcrender -- scenic --seed 12345 --preset golden-hour
```

The same seed always gives the same image, so if you don't like what you got, run
it again without one.

## Your own worlds

```
cargo run --release -p mcrender
```

This opens a launcher that lists the saves it can find. You can also drop a world
folder or `.zip` on the window. It only ever reads a save, never writes to it.
Pick one, choose an area, and you are in the viewer:

| | |
|---|---|
| right-drag, `WASD`, space, ctrl | look and fly; shift goes faster |
| `M` | map of the loaded area; click to go there |
| `F12` | render mode: freeze the camera and refine until the image is done |
| `L` | back to the launcher |

The image keeps improving for as long as you hold still.

## Features

- **Light.** Path-traced sun, sky and block lights with bounces, soft shadows,
  sun shafts through terrain, and fog that caves and mountains can shade.
- **Water, glass and leaves.** Traced reflections and refraction, sunlight
  rippling over the bed, stained glass that casts coloured light, canopies that
  let some light through. The camera can go under water.
- **Denoiser.** Optional, for a clean image from far fewer samples.
- **Real models.** Every block uses its actual model, texture and biome tint,
  read from the game's own files.
- **Distance.** Full detail for a kilometre or more, then a simplified horizon
  out to about four kilometres in every direction.
- **Reproducible images.** Each PNG records the settings, camera and world that
  made it; `mcrender read image.png` prints them.

## Limits

- Developed and tested on Linux with an NVIDIA GPU. Windows should work
  too, and CI runs the tests there, but it has had far less use. macOS and AMD may
  work; nobody has checked.
- Built for Minecraft 26.4.1. Worlds from 26.2 open too. Blocks it does not know
  are left out, and it tells you which.
- Landscapes only: no mobs, players or items. Banners have no patterns, signs no
  writing, and every player head is Steve's.
- It is an exterior renderer. Caves work, but a camera inside solid rock does not.

## Documentation

- [Using McRender](docs/USAGE.md): every command, the viewer, presets, generating
  worlds
- [How it renders](docs/RENDERING.md): the techniques, what they cost and what
  they approximate
- [Minecraft 26.2 formats](docs/FORMAT-26.2.md): what is in the game's files

## Layout

```
crates/mcanvil/   region reader and writer: bit packing, save layout probing
crates/mcassets/  client jar lookup, PNG decode, atlas pages, material compiler
crates/mcbake/    .mca + materials -> sparse shell volume + biome tint grid
crates/mcpumpkin/ worldgen via Pumpkin: in memory for `scenic`, to disk for `pregen --pumpkin`
crates/mcrender/  wgpu app: launcher, renderer, knobs, presets, export; owns the CLI
shaders/          *.wgsl, composed by naga_oil; built in, but reloaded live from here
scripts/          recon.py, defaults.py: run after a Minecraft update; pregen.sh, a shortcut for `mcrender pregen`
assets/looks/     shipped presets
assets/cams/      camera bookmarks
docs/             usage, rendering notes, file formats
```

`cargo test --workspace` runs the tests. The ones that need game files or a
generated world skip themselves when there is none.

## Licence

GPL-3.0-only; see [LICENSE](LICENSE). World generation in `scenic`
and `pregen --pumpkin` comes from [Pumpkin](https://github.com/Pumpkin-MC/Pumpkin), which is GPL-3.0 too.

**Not an official Minecraft product. Not approved by or associated with Mojang or
Microsoft.** No game files are part of this repository, and it does not
download the game's textures: they come from your own copy. Using them, and
images made with them, is subject to the [Minecraft EULA](https://www.minecraft.net/eula) and
[usage guidelines](https://www.minecraft.net/usage-guidelines).
