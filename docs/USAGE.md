# Using McRender

The commands here are meant for the repository root, but the built program
(`target/release/mcrender`) carries its shaders, looks and cameras inside it and
runs from any folder. It keeps `worlds/`, `renders/` and the unpacked game files
in `assets/generated/` in the folder it is started from, so give a copy of it a
folder of its own. Files on disk win over the built-in ones: `shaders/`,
`assets/looks/` and `assets/cams/` are used whenever they are there.

A software GPU is refused, because
`llvmpipe` reports a 128 MiB storage-buffer cap that would silently constrain
the voxel volume; `MCRENDER_ALLOW_SOFTWARE=1` overrides that if you really want
it. How the renderer works, and what it costs, is in
[RENDERING.md](RENDERING.md).

- [Random scenery](#random-scenery) — a picture with no save and no Java server
- [Assets](#assets) — where the textures come from
- [The launcher](#the-launcher) and [the viewer](#running-the-viewer)
- [Render mode](#render-mode) — letting it decide when the image is done
- [Generating a world](#generating-a-world) with the real Minecraft server
- [Headless capture](#headless-capture), and what an exported PNG records
- [Contact sheet](#contact-sheet) and [development tools](#development-tools)

## Random scenery

```
cargo run --release -p mcrender -- scenic
cargo run --release -p mcrender -- scenic --seed 12345 --preset golden-hour --out hero.png
```

`scenic` makes up a world and picks a view of it, with no save and no Java: the
only file it writes is the PNG. The world comes from
[Pumpkin](https://github.com/Pumpkin-MC/Pumpkin)'s generator used as a library
(`crates/mcpumpkin`). The voxel window is generated chunk by chunk straight into
the bake. Features run over 3x3 neighbourhoods in nine interleaved phases, so
trees cross chunk borders. The 8 km horizon never generates a chunk at all: it
comes from Pumpkin's surface-height estimator. On a 20-thread desktop the whole
world takes ~5 s and peaks at ~1.2 GB of RAM, and a default 1080p image is done
in under 20 s. The same scene through `pregen` would be ~262k chunks,
~8 minutes and ~3.7 GB on disk, almost all of it for the horizon.

Past `--extent` (1024 blocks) the land is that estimate, smooth and without trees,
which shows on hills not far behind the edge. A larger extent moves it away, for
more time and memory: 3072 takes about a minute. It also changes which view is
chosen. To keep one, put its camera in a file and pass that as `--cam`; `read`
prints the camera and the sun of a finished PNG.

Choosing the view runs in three stages, each more expensive per candidate and
each judging fewer of them. First, 48 random windows within 16 km are compared
on the height estimate alone, rewarding relief, some high ground and a little
water. Next, 400 viewpoints in the baked window are scored by marching rays
across its heightmap. That stage rewards a skyline that moves, ridges behind
ridges, water in frame but not filling it, and sky or distant terrain over most
of the frame, and it rejects a slope in front of the lens. The pitch puts the
skyline on the upper third. Finally, the best 12 are path-traced as 320-pixel
thumbnails and ranked on exposure, contrast, colourfulness and detail. The
heightmap ranking and the image ranking are combined by rank sum. The sun is
placed 55-125 degrees off the view direction, 7-28 degrees up, so shadows
cross the terrain, unless `--sun` says otherwise. `--thumbs DIR` keeps the
finalists for inspection.

Everything is a function of the seed, so `--seed` and `--center` reproduce an
image byte for byte. Both are embedded in the PNG's provenance under `generated`,
with the generator's revision: a different Pumpkin revision is a different world,
and revisions before `386020ef` were not reproducible at all, because vegetation
patches were laid out in hash-map order.

Known approximations, all measured:

- **The horizon is an estimate.** The estimator returns heights in whole 8-block
  noise cells, about 15 blocks under the real surface (median over 1600
  columns). It is calibrated against the window's real surface each run, and
  blurred over one step's width, because unblurred the cells read as terraces
  with flat-topped walls. Within 160 blocks of the window it is then bent to
  meet the real terrain along the border, in height and in colour, which takes
  the gap there from 2-5 blocks to about one. Farther out its colour is a
  per-biome stand-in block, such as leaves over forest or sand over desert. About 2.5% of coastal columns come
  back near y=0 and render as water instead of beach.
- **Not vanilla.** Pumpkin aims for parity but is a separate implementation,
  targeting MC 26.4.1 like the assets here. How close it comes is measured
  [below](#without-the-server). Its block-survival rules are
  replaced by a reduced set in `crates/mcpumpkin/src/portal.rs`; the real ones
  live in Pumpkin's server crate.

## Assets

The renderer needs Minecraft's own textures, models and biome definitions.

```
cargo run --release -p mcrender -- assets
```

This finds the Minecraft 26.4.1 client jar that your launcher installed, unpacks the
~5,800 files that matter into `assets/generated/`, and compiles them into one flat
material table. Every other command does this automatically and reuses the unpacked
files, so the jar is only read once. Nothing is downloaded, and
`assets/generated/` is gitignored.

The jar is looked for where the official launcher, Prism Launcher, MultiMC and the
Modrinth app keep it. If yours is elsewhere, name it once with `--client-jar`, set
`MCRENDER_CLIENT_JAR`, or drop the jar on the launcher window. It is checked by the
version written inside it, so another version or a server jar is refused.

Roughly what comes out for 26.4.1: 1322 sprites (717 solid / 534 cutout / 71
translucent, 54 animated strips), one 4096x4096 atlas page with 7 mip levels,
68 biomes, and 1313 blockstates resolving through 18126 states to 14707 distinct
materials. 109 of those blockstates are `multipart`, which ships no state list at
all; the states are rebuilt from the `when` predicates and each one is the union
of every case that holds. See `docs/FORMAT-26.2.md`.

## The launcher

Run with no subcommand and the window opens on a world picker instead of a
render:

```
cargo run --release -p mcrender
```

From there: pick a save, choose a window, bake, and land in the viewer — then
press `L` to come back and load a different one without restarting. The bake runs
on a worker thread with a progress bar over the regions it is reading (the only
count known before a file is opened) and a cancel that stops it mid-way.

**Worlds it can read.** Anything with an overworld region directory: a
`pregen` output, or a save folder straight out of `.minecraft/saves`. Drop a
folder or a `.zip` anywhere on the window, paste a path, or let it scan the usual
locations. A folder is registered where it lies and never copied — nothing here
writes into your save. A zip is unpacked under `worlds/`.

**What it tells you before you commit.** Each save shows its `level.dat` name and
DataVersion beside the version the asset tables were compiled from, its generated
extent, what Chunky recorded about the run that made it, and whether Minecraft
looks to have it open right now. The extent slider says exactly how large the
dense grid will be, because that number is the memory ceiling of the whole tool
and it is knowable in advance. Afterwards the bake reports what it had to drop:
ragged chunks, unreadable ones, and — the one that used to be silent — how many
blocks the asset table did not recognise and baked as air, with a sample of their
names. That last one is what a save from a different Minecraft looks like.

**Choosing where to look.** *Survey this world* reads the heightmaps of every
generated chunk and draws the whole save at one pixel per chunk: a hypsometric
ramp, hillshaded, with water flooded over it. Drag to pan, scroll to zoom, click
to place the bake window. It is cached on disk keyed on the region files, so it is
slow only the first time — 1.05 M chunks over a 15 GB save takes about 18 s.
`cargo run --release -p mcbake --example scout -- worlds/alpha` prints the same
ranking as a table.

**Generating a new world** is in there too, driving the command below. For a seed
that has never been generated there is nothing to preview — worldgen *is* the
expensive step — so the area is chosen as centre, shape and radius rather than on
a map. Once it exists, the survey map is how you pick within it.

The CLI is unchanged and remains the verification harness; `mcrender --help`
still lists every subcommand.

## Running the viewer

```
cargo run --release -p mcrender -- view worlds/alpha
cargo run --release -p mcrender -- view worlds/alpha --center 264,-120 --extent 512
cargo run --release -p mcrender -- view worlds/alpha --preset golden-hour --cam alpha-ridge
```

Right-drag to look, `WASD` to move, space/ctrl for up/down, shift to boost, `M`
for the map, `L` for the launcher, `F12` for render mode, escape to close
whatever is on top — inside a render it leaves the render, with the launcher up
it closes the launcher, and only with nothing over the image does it quit. Edit
any file in `shaders/` (or the folder given with `--shaders`) and the image
updates on save; a syntax error prints a
diagnostic into the panel and keeps the last working pipeline rather than taking
the window down.

Stand still and the image keeps improving: every frame is one more light path —
a different subpixel position, a different point on the sun's disc at every
bounce, a different scattering direction — so shadows soften into real
penumbrae, bounce light and skylight resolve, and edges antialias. The panel
shows the count; [render mode](#render-mode) turns it into an answer.

Depth of field rides the same mechanism. The Camera group has a toggle plus an
aperture radius (in blocks — around 1.0 the world starts reading as a
miniature) and a focus distance; each frame samples one point on the thin
lens, and the accumulation averages the sheaf into the circle of confusion.
The toggle off is a true pinhole: the lens code is skipped, not run at radius
zero, so the default look is bit-identical to before the knob existed.

`M` opens the top-down map: the whole baked window, coloured by each column's
surface material and biome tint and hillshaded from the height grid, with the
camera drawn as an arrow. Click anywhere to stand there. For a fixed-bubble tool
choosing the location *is* the workflow, so the map is how you move; flying is
for framing. Plants are not the surface it shows -- a meadow coloured by every
blade of tall grass is noise -- so like Minecraft's own maps it reads the ground
under them.

The knobs are split on one rule — **can this be applied to an image that has
already converged?** Sun, sky, fog, clouds, water, materials and the camera
cannot, so moving them starts the accumulation over. Exposure, bloom, vignette and the AgX
grade can, so they re-grade 400 accumulated samples in a fraction of a
millisecond and cost nothing. That split is why the tool is usable: the settings
you fiddle with most are the free ones.

**Presets and bookmarks.** A preset is the look, a bookmark is where the camera
stands; either swaps without disturbing the other, which is the only way to
compare two looks on identical framing. They save to `assets/looks/*.json` and
`assets/cams/*.json` from the panel, and both are plain JSON with every field
optional — a preset written before a knob existed still loads, with that knob at
its default. `golden-hour`, `high-noon` and `overcast` are the ones to start from.
A bookmark is a position in one particular world, so the ones that ship are only
useful as examples.

## Render mode

The viewer has two speeds and a switch between them. `F12` (or the button
beside the sample counter) enters **render mode**: the preset exactly as
written, the camera frozen, and a panel that measures its own convergence and
stops when more samples can no longer change the picture. Escape or `F12` again
leaves it. Camera input is swallowed while it runs rather than dropping back to
preview, so a stray keypress cannot discard twenty minutes of accumulation.

Outside it, the `preview` selector picks how much a frame is worth spending:

| | what it renders | 1080p |
|---|---|---|
| `fast` | no bounces, shafts, block lights, leaf light or lens | 320-460 fps |
| `auto` | `fast` while the camera moves, the preset 150 ms after it stops | both |
| `full` | the preset, always | 40-80 fps |

Every override is a value the shader already branches on — zero bounces takes
the analytic ambient, zero shaft samples the unshadowed lobe, zero aperture the
pinhole — so the cheap path is knobs, not a second code path that
could drift from the first. `auto`'s moving/still signal is a wall clock, never
the knob comparison: dropping quality *changes* the knobs, so a knob-derived
"something moved" would see its own downgrade as movement and stay cheap for
ever.

Render mode is always `full`, which is what makes what is on screen the same
image `shoot` writes from the same preset and camera. Entering it deliberately
does not discard accumulation: if the camera was already still at `full` the
knobs are bit-identical, and those samples are already samples of this image.

### Knowing when to stop

`accum` holds a sum and a count and has no room for a second moment, so the
trace pass keeps **one extra f32 per pixel**: Welford's M2 of pixel luminance.
Welford also wants a running mean, but both means it needs are already in
`accum` — before and after this frame's add — and luminance is linear, so the
mean of the luminances is the luminance of the mean. `M2/(n-1)/n` is then the
squared standard error of that pixel's mean, the error actually left in it.

That error is measured **after the tonemap**, and that is the whole design
rather than a refinement. A Minecraft sun disc carries a radiance around 43000
against an image mean near 1, so on raw scene radiance a single pixel that
stochastically catches one moves an unbounded average by more than the rest of
the frame together — measured that way a downward framing at 512 samples
reported 368% error and 1024 samples scored *worse* than 512. Pushed through
exposure, AgX and the sRGB transfer function instead, the same pixel is pinned
to the top of the curve and can contribute at most one code value, while a deep
shadow pixel — noisy in relative terms, invisible in practice — correctly reads
as nearly converged. The panel's number is therefore an RMS in sRGB units,
directly comparable to `magick compare -metric RMSE` between two renders.

Two dispatches do the reduction, because WGSL has no float atomic: 256
workgroups grid-stride the image into one partial each, then one workgroup
collapses those. It runs every 4th sample and only in render mode, and the
readback is non-blocking for the same reason `timing.rs`'s is.

Time remaining comes from Monte Carlo's `1/sqrt(N)`: reaching `target` from
`error` at `N` samples needs `N·((error/target)² − 1)` more, times measured
frame time. Nothing is reported under 16 samples — the variance estimate is
itself too noisy to extrapolate from before then, and an ETA reading four days
for the first second is worse than none.

Checked against ground truth rather than believed, on `alpha-ridge` at 720p
against a 4096-sample reference:

| samples | predicted | `magick` RMSE |
|---|---|---|
| 64 | 0.0151 | 0.0141 |
| 256 | 0.0082 | 0.0071 |
| 512 | 0.0059 | 0.0049 |
| 1024 | 0.0042 | 0.0034 |

It over-predicts, by 8% at 64 samples growing to ~30% at 1024, and never
under-predicts — so a render stops later than it strictly had to, never early.
Two known causes, both measured: the estimator skips bloom and the vignette,
which between them suppress about 10% of the displayed noise (rendering with
both at zero raised the measured error 10-11% while leaving the prediction
untouched); and it assumes independent samples, while the sampler is
low-discrepancy and beats `1/sqrt(N)` — measured error falls 2.12x per 4x
samples where independence would give exactly 2x. The ETA inherits that as a
square, so it can read up to twice as long as it takes at high sample counts.

`shoot --stats` prints the same estimate headlessly, which is how the table
above was produced and how to re-check it after touching the sampler.

The cost is one f32 per pixel — 7.9 MiB at 1080p, taking framebuffers from 74.8
to 82.7 MiB — plus one read-modify-write per pixel per frame, kept on in preview
too so that samples taken before `F12` are not counted against an M2 that never
saw them. That write is below the measurement floor: across the three `bench`
framings at 1080p the trace moved 17.34/20.30/10.36 ms to 17.21/20.13/10.28,
all three on the faster side, which can only be run-to-run variation. The
reduce pass is not separately measurable and is quoted rather than measured: it
reads `accum` and the M2 buffer once, 41 MB at 1080p, ~0.15 ms against the
4060's 272 GB/s, once every four samples.

Once converged the trace stops being issued at all — no clouds, no trace, no
bloom, no post — while the swapchain and the UI keep running. Exposure and the
rest of the grade still re-apply, since those were never part of accumulation.
Anything that abandons the accumulation — a knob, a shader edit, a resize —
un-finishes the render through the same single flag.

## Generating a world

The launcher does this under *Generate a new world*. From the command line, on
any platform:

```
cargo run --release -p mcrender -- pregen 12345 512 worlds/alpha
```

```
mcrender pregen [options] <seed> <radius-in-blocks> [outdir]

  --center X,Z     centre of the generated area, in blocks (default: 0,0)
  --shape S        square|circle|diamond|ellipse|hexagon|pentagon|rectangle|star|triangle
  --pattern P      concentric|loop|spiral|csv|region
  --pumpkin        use Pumpkin instead of Minecraft's server; see below
  --accept-eula    assert that the user has accepted Minecraft's EULA
  --xmx N          server heap, e.g. 8G
```

The world goes to `worlds/w<seed>` unless you name a directory.
`scripts/pregen.sh` still works and takes the same arguments; it only calls this.

This needs **Java 25 or newer**, because Minecraft 26.4.1 declares
`javaVersion.majorVersion: 25`, and `curl`, which Windows 10 and later include.
Nothing else in McRender needs either. Java is looked for in `JAVA_HOME`, on the
`PATH`, in the usual install folders, and among the runtimes the Minecraft launcher,
Prism and the Modrinth app download for the game itself, so having played 26.4.1 is
normally enough.

It asks you to accept the Minecraft EULA, downloads the pinned Minecraft server jar,
which Mojang offers to everyone, from Mojang's CDN (verifying its SHA-1), installs
Fabric plus Chunky/C2ME/Lithium from Modrinth, pregenerates, and stops the server.
Nothing is redistributed; every artifact is fetched onto this machine only.
Downloads are idempotent, so running it again in the same directory is quick.

Accepting the EULA is deliberately a distinct act: a non-interactive run with no
`--accept-eula` exits 2, before downloading anything, rather than accepting a licence
on your behalf. The launcher passes that flag only after you have ticked a box next to
the licence link — the tty check and the checkbox are two ways of establishing the
same thing, that a human was asked.

The launcher runs this same command as a separate process, and leaves its output in
`pregen.out` and the server's in `pregen.log`, both in the world's directory. Closing
McRender does not interrupt it; closing the terminal it was started from does.
*Stop generating* has the server save and shut down,
which can take a minute: killing it could tear a region file.

### Without the server

```
cargo run --release -p mcrender -- pregen --pumpkin 12345 512 worlds/quick
```

`--pumpkin`, or *use Pumpkin instead of the Minecraft server* in the launcher, makes
the world with the generator `scenic` uses. It needs no Java, no download and no EULA.
It generates squares only, holds about 1 GB at most, and refuses a directory that already has a
world in it. The real server in turn refuses a world made this way.

**It is not quite the same world.** Against the real 26.4.1 server, for seed 12345 and
radius 1100 (19,321 chunks):

| | |
|---|---|
| blocks that are the same | 98.3% |
| biomes that are the same | 99.97% |
| columns whose top solid block is at the same height | 83% |
| the same, ignoring trees and plants | 97.8% |
| amethyst geodes | none, where the server made 280,000 blocks of them |
| time on a 20-thread desktop | 19 s, against 34 s plus the server's start and downloads |

So the ground is nearly the same, and trees and plants stand elsewhere. The save has blocks, biomes and heightmaps and nothing else: no light, no
contents of chests and no generator settings. It is for rendering, and whether Minecraft
opens it has not been tried.

To re-measure the asset formats after a Minecraft version bump:

```
# measures what docs/FORMAT-26.2.md records
scripts/recon.py worlds/alpha ~/.minecraft/versions/26.4.1/26.4.1.jar
```

On Windows that is `py scripts\recon.py worlds\alpha %APPDATA%\.minecraft\versions\26.4.1\26.4.1.jar`
in a Command Prompt. Where an example here ends a line with `\`, write it as one line.

## Headless capture

`--out` is relative to where you run it, and a folder that is not there is made.

```
cargo run --release -p mcrender -- shoot worlds/alpha \
    --center 264,-120 --look 215,-10 --sun 22,140 --res 1920x1080 --out shot.png

cargo run --release -p mcrender -- shoot worlds/alpha --cam alpha-ridge \
    --preset golden-hour --extent 2048 --spp 512 --out hero.png
```

`--spp` is how many samples to accumulate: 1 is what one interactive frame looks
like, a few hundred is a finished still. `--sun` overrides the preset rather than
the reverse, because a sun sweep is the archetypal batch and it must not need the
preset rewritten per frame.

`--denoise` smooths out the noise that is left, so far fewer samples look
finished: a dark cave at 16 is closer to the truth than at 64 without. It is off
unless asked for, because it can soften fine detail and darken dim corners
slightly. It hands over to the plain image as samples pile up, half and half at
300, so a long render loses nothing to it.
The viewer has the same switch under *Post*, and a saved look remembers it.

`--stats` adds the same convergence figure the viewer's render mode stops on, so
a sample count can be chosen from a measurement rather than a habit:

```
$ cargo run --release -p mcrender -- shoot worlds/alpha --cam alpha-ridge \
      --res 1280x720 --spp 512 --stats --out shot.png
convergence: 512 samples   display RMSE 0.00592 (0.592%)   still moving 42.21% of pixels
```

Two of these at different `--spp` also say whether the noise is falling the way
the estimator assumes; that check is in [Knowing when to stop](#knowing-when-to-stop).

`bench` takes the same `--preset` and `--cam` for the same reason. Fog, shafts
and bounce depth all cost, so a look is part of what is being timed, and a
bookmark measures one specific framing instead of the three-angle sweep — the
way to time a view that yaw and pitch cannot reach, such as one underground:

```
cargo run --release -p mcrender -- bench worlds/alpha --cam alpha-ridge \
    --extent 1024 --preset golden-hour --res 1920x1080
```

Every export embeds the whole state that produced it — knobs, camera, resolution,
sample count, Minecraft version, and a content hash of the region files the bake
read — as a compressed `zTXt` chunk. Read it back with:

```
cargo run --release -p mcrender -- read hero.png
```

The world hash matters more than it looks: **vanilla worldgen is not reproducible
from `(seed, version)`**, so it is the only thing in the file that actually
identifies which world an image came from.

`--debug N` renders an inspection view instead of the shaded image: `1` normals,
`2` albedo, `3` DDA step count, `4` sun visibility, `5` model complexity (grey
one box, green two, blue three or four, yellow past that), `6` biome tint, `7`
mip level, `8` indirect light only. The ring is excluded from view 8, so its sky
stays black; in the others it reports the albedo it was baked with, a step count
folded into the voxel march's, and no normal or element count of its own. Views
1-7 skip exposure and the tonemap — they are structure, not light. Sun
visibility is how the shadow term is verified -- coherent voxel-aligned
occlusion is obvious there and impossible to judge from a shaded render.
Indirect-only *is* light, so it takes the full pipeline; it is how the GI is
verified — the sky must be black in it, colour must bleed off sunlit cliffs, and
dense canopy must not glow from inside. Water pixels are the one exception to
the black-sky rule: every water contribution is depth >= 1 by construction, so
water appears in full there. On water, sun visibility shows the reflect/refract
branch mixture rather than one shadow ray.

## Contact sheet

```
cargo run --release -p mcrender -- sheet --out renders/sheet.png
cargo run --release -p mcrender -- sheet --filter stairs --plinth grass_block
```

Renders every block in the game on its own plinth, viewed down the cube diagonal
so the top and two sides are visible at once. It needs no save -- the scene is
synthesised straight from the material table -- and it is the only practical way
to check model resolution, face assignment, element geometry and tinting
across ~1200 blocks. `--plinth <block>` paves the floor with one block, which
isolates shading and shadowing from terrain shape.

## Development tools

These read the generated world and answer questions that would otherwise be
guesswork:

```
cargo run -p mcanvil --example dump_chunk              # real NBT shape of a chunk
cargo run --release -p mcanvil --example block_census  # what blocks a shot sees
cargo run --release -p mcassets --example compile      # asset tables, with spot checks
cargo run --release -p mcbake  --example scout         # find a scenic camera spot
cargo run --release -p mcpumpkin --example determinism # generate a window twice and diff it
cargo run --release -p mcbake  --example brickbuild    # what the volume costs
cargo run --release -p mcrender -- blitcheck           # window agrees with `shoot`
```

`blitcheck` exists because the window and the file diverge after the post pass —
one goes through a fullscreen triangle, the other reads the texture straight back
— and nothing else can catch them disagreeing. A vertical flip in the blit
survived a long time on exactly that gap: every image anyone looked at
outside the viewer was correct.

`scout` scores 512-block windows on land coverage and terrain relief using the
heightmaps the save provides for free. A mediocre location under a good renderer
loses to a good location under a mediocre one, so it earns its keep early.

Worth knowing: **vanilla worldgen is not deterministic run-to-run even at a fixed
seed and version** (chunk population order, MC-55596). A `(seed, version)` pair
does not identify a world — the generated save is the artifact, so keep it. The
bake hashes the region files it read for exactly this reason, and every exported
PNG carries that hash.
