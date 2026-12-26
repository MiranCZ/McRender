# How it renders

The reasoning behind the renderer: what each piece does, what it was measured to
cost, and which approximations are deliberate. For how to run it, see
[USAGE.md](USAGE.md).

Chunks are read from a save or generated in memory, baked to a sparse shell
volume, and path-traced on the GPU with the official block textures, per-biome
tinting and the block models themselves, under a Preetham daylight sky with
height fog, a marched cloud slab, AgX and bloom. Every path vertex samples the
sun's disc directly and continues cosine-weighted, so shadows are penumbrae,
skylight is blocked by the terrain that blocks it, sunlit cliffs bounce warm
light into shade, and caves are actually dark. Water is a specular interface
with procedural wave normals: reflections are traced rays that see actual
terrain and the actual sun (glitter is the disc, found by perturbed mirrors),
refracted rays continue to a real river bed, and the water between absorbs by
Beer-Lambert toward the biome's own water colour — shallow shorelines show the
bottom, depth fades it out. Past the baked window the world continues as a
coarse heightfield eight kilometres across, so the horizon is drawn by distant
terrain rather than by the edge of a box. The haze is lit by a sun that the
terrain can stand in front of, so a low sun through a treeline throws beams.
Samples accumulate while nothing moves, so the same code path is both the live
preview and the finished still.

## Cost

A 2048x264x2048 window costs 207 MiB on the GPU plus ~75 MiB of framebuffers at
1080p. At the default two indirect bounces a full sample of everything, fog
shafts and block lights included, takes 10-24 ms of trace time at 1080p on the
three default framings of a 512-block window — 40-80 fps live. The hard cases
are a view from inside a forest canopy (52 ms) and a lava cave (82 ms). Water is dear for its size: a refracted path costs four traces (camera ray,
a sun ray at the surface, the underwater leg, a sun ray at the bed), which is
still cheaper than a forest pixel's six. The horizon ring adds 0.8 ms to a
framing that is mostly sky and nothing at all to one pointed at the ground. The
`GI bounces` knob is the throttle: 0 switches to the analytic ambient — with the
cheap Fresnel water — at 130-170 fps for scrubbing. Indirect rays are
incoherent, so each bounce costs ~3x what its ray count suggests; that is the
price of the effect, not a bug to fix later. The `preview` selector and `F12` in
the viewer drive that throttle for you; see [Render mode](USAGE.md#render-mode).

Those are *minimum* frame times, and deliberately so: this is a desktop machine
where the compositor shares the GPU, and on a busy desktop the median runs two to
three times the minimum while the minimum barely moves. `bench` prints both, and
the gap between them is how contended the run was. All figures are from an RTX
4060.

Milliseconds are half of it; the other half is how many samples a clean picture
takes. Every decision a path makes once per frame draws from its own scrambled
Sobol sequence rather than from white noise, which costs nothing and reaches the
same error in about a fifth fewer samples in a landscape. And after its first
four frames a pixel traces the sun and sky haze one frame in four at four times
the weight: it was a third of a forest's time and next to none of its noise.

Three things keep the march cheap, and all were found by measuring rather than by
reading the shader. An empty brick stores the distance to the nearest occupied
one, so a ray crosses open air in a few jumps instead of one 8-block step at a
time: 21-28% off the default framings, no extra memory, and the image unchanged.
Bricks and voxels are marched in one loop rather than two nested ones, so no lane
of a warp waits for another to leave a brick: 23% off a lava cave.
And a block light's shadow ray is only sometimes cast where it is unlikely to
matter; see [Block lights & translucency](#block-lights--translucency).

## Known approximations

Known approximations the path tracer ships with, all deliberate: bounce rays
and reflections see the clear-sky dome rather than the cloud slab (it is
screen-space), fog applies to the camera segment only and scatters once (no
ground bounce back into the medium), glass transmits without bending (thin-pane,
no refraction), block lights are sampled as points at their voxel centres, and
diffuse bounces reflect off leaves without passing through them.
[Block lights & translucency](#block-lights--translucency) has the details on the
last three.

## The frame

The frame is five compute passes and a blit:

```
clouds  quarter res, marches the FBM slab           -> scattered rgb + transmittance
trace   one full light path per pixel: jittered     -> accumulated radiance
        primary ray, sun-disc and block-light        + per-pixel Welford M2
        samples at every vertex, cosine-weighted
        bounces, Russian roulette from the third
        bounce; at water and glass, a Fresnel-
        weighted coin picks mirror or transmission
        and the path carries on
denoise optional: 5 widening edge-aware passes      -> over the mean radiance
bloom   6-level 13-tap down / 3x3 tent up chain     -> thresholdless glow
post    exposure, bloom mix, vignette, AgX          -> display-linear
blit    passthrough; the sRGB swapchain encodes
```

`converge` joins them every 4th sample in render mode only, reducing the
accumulation and its M2 to the four numbers the meter reads back.

The transport bookkeeping is deliberately knob-shaped rather than textbook: the
Lambertian 1/pi is folded into `sun intensity`, uniformly at every path depth.
Cosine sampling's pdf then cancels the BRDF and the cosine exactly, the sun
term cancels its own solid angle, and nothing anywhere divides by a small pdf —
which is why the image converges without a firefly clamp. The dome excludes the
disc, direct sampling covers the disc, and the two partitions never overlap, so
no MIS is needed — with one carve-out: a mirror's delta lobe gives sun sampling
nothing to hit, so a specular segment's escape adds the disc itself, and that
is the entire glitter mechanism. Water's reflect-or-refract choice is made with
probability equal to each branch's weight, so the throughput never changes at
the split and the no-small-pdf property survives; the underwater leg then
multiplies per-channel Beer-Lambert transmittance, which only ever shrinks it.
A ray that runs out of steps is *absorbed*, not credited with sky:
`material == 0` alone cannot tell escape from exhaustion, and getting that
wrong makes dense canopy glow from inside and leak sun. An underwater segment
that runs out instead resolves to the water-body colour — the correct limit of
the absorption integral, where for once exhaustion and escape agree.

`post` is a compute pass rather than part of the blit fragment shader
specifically so `shoot` can read back its output: the CPU is then left with only
the sRGB transfer function, and there is one implementation of the tonemap
instead of two that drift.

Three constants in `shaders/` are the kind that are wrong in half the code on the
internet, so they were checked against primary sources and the reasoning is in
the comments: AgX's output needs `pow(2.2)` to get back to linear (skip it and an
sRGB swapchain encodes twice), Henyey-Greenstein's `g` sign depends on which
cosine you feed it, and Preetham's `Yz` goes negative at sunset above turbidity
11.2.

## Geometry

Geometry is the model, not a class it was sorted into. Each blockstate resolves
to the element list its model file actually contains — every box, its rotation
and rescale, and only the faces the model declares — and the shader intersects
that list. The three rules that follow from it are what make the shapes right:

- **An undeclared direction is not a surface.** A ray goes through it to
  whatever is behind. A rail and a lily pad declare `up` and `down` only, so
  they vanish edge-on; a cactus's outer cube declares only its cap and floor, so
  a side ray passes through it and lands on the inset box at 1/16, which is
  where its waist comes from.
- **Only the face crossed on entry is drawn**, which is vanilla's back-face
  culling stated once for every model.
- **A model is a list, so a rejected surface is not the end of the block.** A
  ray through a clear texel of an iron bar's post still finds the arm behind it.

Nothing is thresholded, merged or thickened, so a plant needs no definition: two
quads turned 45 degrees with `rescale` is what a flower *is*, and mangrove roots
are a shell of face decals around a cross without anything having to choose
between them. Elements are allowed outside their own block — 424 of them are,
coral fans by nearly half a block — with the one bounded consequence that such a
piece is found when the ray reaches the block that owns it, so a grazing ray can
take a nearer surface in a neighbour first.

Chests, banners, heads, shulker boxes, decorated pots, conduits and copper golem
statues have no elements in their model files, because the game draws them with
code. Their boxes are written down in `mcassets/src/entity.rs`, in the game's own
numbers, and come out as elements like any other. A banner is nearly two blocks
tall and a dragon's head longer than one, and for those a grazing ray is not good
enough: the bake puts the rest of the shape into the neighbouring cells, where
there is air or water, and each cell draws only its own part. What a save keeps
beside the block is not read, so banners are plain and player heads are Steve's.

Two things vanilla does with textures come along with it. A rotated variant
carries its texture round with the model unless the blockstate sets `uvlock`
(143 of them do: every stair, wall, fence and button, and the mushroom blocks),
which is the difference between a sideways log's bark running along the trunk
and around it. And where a blockstate ships a weighted list of rotations —
stone, dirt, grass, sand, podzol, deepslate and 28 others — the choice is made
from the block's own coordinates, so a floor of stone does not read as one tile
repeated. The ten lists that swap the model rather than turning it still take
the first, because a state has one material id to put geometry in.

## Volumetric lighting

Fog is a medium, and a medium needs two things right: how much of it is there,
and what is lighting it. Both were wrong in ways that only showed up off the
beaten path.

**How much of it is there.** The density profile was `density · e^(−(y − base) /
height)`, an exponential in absolute height with nothing underneath it — so it
kept growing downward forever. At the shipped look's 34-block scale height a
camera at y = −19 sits in air **13x thicker than the surface**, at the world
floor 41x, and an underground frame comes out as a wall of haze with the cave
behind it: 83% of the light in that image was fog. The profile is now uniform
below `fog_base` and exponential above it — a well-mixed boundary layer under an
inversion, which is the shape the atmosphere actually has. `fog_base` means the
top of the mixed layer; nothing above it changes, and a surface frame renders
within 3e-6 RMSE of what it did before.

The closed form survives the change, which is the part that had to be checked:
the camera segment is cut at the inversion and each piece is integrated with its
own rate (zero inside the layer), through the *same* two helpers the importance
sampler inverts. A sampler that disagrees with its integral is a bias with no
symptom, so it is tested where it would show — a converged frame at 1 shaft
sample and at 8 agree to 6e-5 RMSE.

**What is lighting it.** Three sources, each shadowed by the terrain between the
medium and the source. The sun's share used to be a Henyey-Greenstein lobe
scaled by a hand-picked constant, which put a glow around the sun and knew
nothing about what stood between the haze and the sun; a backlit forest
scattered exactly as much light as an open field.

The missing term is visibility, and the estimator for it is unusually cheap.
In-scattered sun radiance along the camera ray is

```
L = ∫ e^(−τ(t)) · σ(t) · phase · E_sun · V(t) dt
```

Sample `t` from the transmittance-weighted density — which the height-fog model
allows *exactly*, because its optical depth is closed form and inverts in two
logarithms — and the whole thing collapses to `(1 − e^(−τ)) · phase · E_sun ·
V(t)`. Nothing divides by a pdf, no term is unbounded, and `1 − e^(−τ)` is the
same factor that already weights the ambient half, so the two compose by
construction. One traced visibility ray per sample, averaged by the accumulation
buffer: the same mechanism that turns one sun sample into a penumbra and one
lens sample into a circle of confusion. A shaft edge *is* a penumbra.

The exact sampler is load-bearing rather than an optimisation. A ray that hits
nothing integrates out to a million blocks, and no uniform stepping of that
interval would ever find the first few hundred where all the density lives.

Enabling shafts makes the sun's aureole about 8x brighter, and that is the fix
rather than a side effect: the old constant was 0.03 against a physical `π`, and
it was small because an *unshadowed* lobe at full strength reads as a smear.
A shadowed one at full strength reads as light. `sun shaft strength` is the
artistic override if the physical value is too much for a look.

**The sky's half** gets the same treatment, and it is the term that decides what
an enclosed space looks like. It is the dome radiance the haze sits under times
the fraction of sky the medium can actually see, traced with one cosine-weighted
ray about straight up. An open field measures one and renders exactly as it did;
a canyon, a canopy, a room and a cave measure what they are. Factorising it that
way — brightness times openness — is deliberate. The honest integral weights the
dome by the phase function, but at g = 0.8 nearly all the phase mass sits in a
narrow forward cone, so a phase-sampled estimator would black out the haze
standing *in front of* a mountain, which is the opposite of what aerial
perspective does. Real aerosol phase functions carry a broad diffuse component
and multiple scattering fills the rest.

**Block lights** light the medium too, through the same list the surfaces use, with the
cosine dropped (a point in a medium has no normal) and the phase function in its
place — `dot(rd, ldir)` is exactly its cosine, since the photon arrives along
`−ldir` and leaves along `−rd`. That forward peak is the halo around a torch and
the warm bloom in the air over lava, and underground it is the *only* term with
anything in it. The phase goes in the RIS weight rather than only in the
estimator, because it swings by 500x across the sphere: with it in, `f/w` is
`V · P / luma` with no phase left in the ratio, which measured 23% less noise at
a fixed sample count.

```
cargo run --release -p mcrender -- view worlds/alpha
```

The `shadowed fog lighting` checkbox is in the Fog group with `sun shaft
strength` (1.0 is physical) and `shaft samples/frame`. Off is the analytic
in-scatter — cheap, noiseless, and wrong in exactly one way: haze that terrain
cannot darken.

**Ray budget.** Only the sun spends `shaft samples/frame` rays; the sky and the
block lights get one ray per pixel per frame however many samples are asked for.
A shaft edge is a penumbra and worth resolving, while the other two are smooth
fields — giving them the sun's budget measured 10% more frame time for 5% less
noise at four samples, the wrong side of that trade. The block light's ray is
the expensive one: an emitter sits *in* the terrain, so its ray runs along
geometry where a sun or sky ray leaves it, and every lane in a warp picks a
different light, so those rays are incoherent where the sun's are parallel.
Underground it measured twenty times the cost of a sun ray. It is also the one
that can mostly be skipped: the whole term scales with `1 − e^(−τ)`, so the
estimator knows how bright its answer is likely to be before spending the ray,
and plays Russian roulette with the dim ones.

Costs when this landed, back-to-back `bench` A/B at 1080p against a build with
the old fog, on an idle GPU: **+35%, +32%, +45%** on the three default framings
(17.90/20.83/10.74 → 24.14/27.53/15.61 ms) and **+22%** on the underground
framing that started all this (94.0 → 115.0 ms), where the extra rays hit rock
in a few steps. Noise at a fixed sample count rises about 11% on a surface frame
and converges at the same 1/√N: 0.864% display RMSE at 128 samples to 0.443% at
512.

What it gives up: the fog runs over the camera segment only, so a reflection or
a bounce ray still crosses clear air. Ground bounce into the medium is not
modelled — a point that can only see rock sees no skylight at all, which is
single scattering being honest, and it means deep canyon haze errs dark. The
sunbeam is not attenuated by the fog it crosses on the way in, deliberately,
because surface direct lighting is not either. Sun visibility rays reach 512
blocks, matching the surface shadow rays; sky rays stop at 192, where the cost
curve flattens and the cosine weighting has already sent them clear of every
local ridge — erring long there means erring bright, the direction the analytic
term errs in anyway. The horizon ring takes the sun off haze in
the window, but not the sky.

How big the waves are depends on the water. Wind raises waves in proportion to
how far it has blown over water, so the bake measures that distance, the fetch,
for every four-block cell, averaged over 16 directions and with the horizon
ring's water counted in: a few blocks on a pond, tens on a river or a lake, 256
at sea. A pond gets faint ripples and stays close to a mirror, a lake gets chop,
and only open water gets the `wave amplitude` and `wave length` the panel asks
for. The surface itself is 24 waves from that length down to 16 cm, spread
around the wind. Each drifts out of step with itself under its own noise, so no
stretch repeats another, and slow gusts leave patches rough and patches slick.

Waves too small for a pixel become roughness instead of being dropped, which is
what makes the far side of a lake a stretched, darker mirror rather than a flat
one. The sun is then looked for in two ways, by reflecting a ray and by aiming
one, and each is weighted by how likely it was to succeed. That is what keeps
the glitter path free of white dots: at 64 samples, a low view over a lake has
a tenth of the noise it has when only reflected rays may find the sun. The
ring's water uses the same waves and the same colours, over a floor assumed as
deep as water that open tends to be, so the sea does not change at the edge of
the window. Views full of water cost 10-15% more than they did with six fixed
waves.

Fluids have the game's own shapes. A block of water or lava is as high as there
is fluid in it, its corners are averaged with the blocks around it, and only
under more of the same fluid is it full. So still water lies a ninth of a block
below its shore, and a stream slopes. The bake works the corners out and keeps
them in a table beside the bricks, one entry per distinct shape, so the depths
of a lake cost nothing. Lava under a ceiling leaves the same gap, but is left out
of the light list, since it lights nothing.

A waterlogged block shares its cell with the water around it: a ray out of the
air meets the water's surface first and the block only from inside, except where
the block reaches that surface itself. The top of an upper slab stands dry, the
step below it does not. Kelp and seagrass carry water whatever their save says,
as they do in the game.

The water carries its own set of limits, equally deliberate. Waves perturb only the
shading normal — the geometry stays flat between its corners, so silhouettes
and the shoreline are still blocks. A body of water is taken to end at the level
the path went in at, or at the surface over the camera, so where it really ends
through a side face it is billed as water for the rest of the way.

Light goes on below the surface as it does above it: the bed is lit by the sun,
by block lights and by bounces, all absorbed over the water they cross. A ray
that comes up against the surface from below leaves through it or, past the
critical angle, is mirrored back down. The sun reaches the bed bent: steeper,
spread over the area that takes, and gathered by the waves into caustics. Those
come from the same waves the surface shows, each taken as a lens over the bed;
one that would focus long before it gets there is left out, so shallow water has
a net of ripples on its floor and deep water only slow bands. Only the shadow of
the bed's sun ray goes straight. A second ray from the surface on cost half as
much again as everything else on a shore, and shadows now run on across the
waterline. The bounce below the surface is taken by whole tiles in turns, one
frame in three, the way the haze is: that is most of its cost for 4% more noise.
A view full of shallow water takes about 18% longer for all of it, a dry one
nothing that can be measured.

A camera may be under water. It then sees no haze and no distant ring, and the
water around it is lit evenly, without shafts. Water seen from inside a cave
with air under it counts as reaching down to the floor of that air.
At low sample counts water speckles — reflect/refract is a stochastic choice
per sample and glitter is genuinely the sun disc found by perturbed mirror
rays — and both converge with accumulation. The sun
disc a mirror sees is radiometrically consistent with its lighting effect (the
old factor-pi gap is fixed), but the fp16 output ceiling caps disc radiance at
60000: below ~0.9 degrees of angular diameter the visible disc saturates while
its lighting keeps scaling, so glitter for a small hot sun reads a shade dimmer
than physics says. Debug view 8 ("indirect only") shows
water at full radiance — every water contribution arrives at depth >= 1 — so
its "sky must be black" invariant excepts water pixels.

### The sun a mirror is allowed to find

A delta lobe gives sun sampling nothing to aim at, so a mirror has to catch the
disc with the ray itself. At half a degree that is one hit in 10^5 carrying
60000 radiance against an image mean near 1, and averaging those does not
converge at any sample count anyone renders at: it converges to pixels that
have caught it once and pixels that have not, which is a field of white dots.
More samples recruit more of them. A 10,811-sample frame measured 0.87% of its
pixels carrying one, with the implied single-sample energy topping out at
exactly `SUN_RADIANCE_CAP`.

Three rules replace the single "is this a mirror segment" test:

- **A cosine bounce owes the disc nothing.** The shadow ray at its vertex
  already took the sun in that direction. This is also why a pane the ray
  passes *straight through* no longer counts as a lobe at all — it changes what
  is behind the ray without changing where the ray is going, and treating it as
  a mirror was double-counting the sun through every window.
- **A flat mirror gets the real disc.** A pane, or the camera ray through one,
  reflects the same way on every sample of the pixel, so the sun in it is a
  stable image with no variance to spend.
- **A stochastic mirror gets a widened one.** A wave normal, or any mirror
  reached after a bounce, is delta in form but moves between samples.
  `sun_specular_deg` (default 12) spreads the same irradiance over a cone the
  estimator can find, dimming it in exact proportion: the light a surface
  receives is unchanged and only the sharpness of the sun's reflected *image*
  is traded away — which a wind-rippled surface does not have anyway. It only
  ever widens; a preset that already asked for a soft sun keeps it.

What remains is ordinary noise that halves with each doubling of samples, where
the dot did not fall at all: in a deep-shadow patch the grain went 0.052 to
0.018 between 1,024 and 8,192 samples, a factor of 2.85 against the 2.83 that
1/sqrt(N) predicts, while the same patch on the old estimator went 0.022 to
0.043 — *up*.

Shaded surfaces also come out 1-2% brighter, and the reason is the fp16 ceiling
above: a half-degree sun at intensity 3 computes 140241 radiance and is capped
at 60000, so a mirror was collecting 43% of the sun's specular contribution.
Widened, the disc sits far under the cap and all of it arrives. Rendering with
`sun_specular_deg` set back to `sun_angular_deg` reproduces the old image to
within 0.06%, which is what isolates this to the width and not to the rule
change.

## Block lights & translucency

Three block classes used to render wrong or not at all, and they fell together
because they share one mechanism: light passing through matter.

**Translucent blocks.** Glass, stained and tinted glass, ice, honey, slime and
the nether portal carry fractional alpha, and the old pipeline binarised it at
the cut-out threshold — stained glass rendered as a lattice, ice as opaque
stone. Worse, the bake counted translucent cubes as ray-stoppers while the
shader marched through their alpha-0 texels, so anything sealed behind a glass
block was dropped as buried and read as a hole in the world. Now `occludes()`
excludes translucency (the burial bug is gone), and a translucent surface is a
thin pane: with Fresnel probability (F0 = 0.04) the path mirrors off it — glass
gets the same glitter path water has — otherwise it continues straight through
with its throughput tinted by `mix(1, rgb, a)`. Texels at alpha >= 0.95 (the
frame lines of the art) shade as opaque matter. Pass-throughs do not spend GI
bounces; a separate cap of eight filter events bounds the path, and ending
there is absorption, not sky. Shadow rays ignore the Fresnel half and filter
multiplicatively — which is how stained glass throws coloured light on a floor,
and since the shafts use the same shadow trace, beams through a cathedral
window come out coloured for free. The fast preview (`gi 0`) shades glass with
the cheap water gloss instead of a second trace: glossy, not see-through, and
stated as such.

**Foliage transmission.** A leaf is thin organic matter (`FLAG_THIN`: crosses,
plus cutout cubes named for leaves and vines — not lily pads, whose backlit
side is underwater, and never anything emissive). Two halves, one knob
(`leaf transmission`, default 0.3, 0 restores opaque foliage exactly): a sun
behind a leaf lights its front through `albedo * t * max(-n.l, 0)`, reusing
the same shadow ray the reflection half casts — the two lobes split the sphere,
so exactly one cosine is nonzero and nothing counts the sun twice — and shadow
rays filter through leaf texels by `t * albedo * biome_tint` instead of
stopping, so a forest floor's shadow is green and dappled rather than black.
The per-leaf transmittance is ~0.1, so the filter early-outs after about two
leaves and the extra cost stays bounded. Diffuse *bounces* still reflect only —
a two-sided bounce lobe would push throughput above one, which the no-firefly
contract forbids — and canopies are already porous to GI through their cut-out
holes.

**Block lights.** Emissive blocks used to glow only where directly seen; a
torch lit nothing. The emission table is also now state-aware — unlit furnaces,
lamps, campfires and candles are dark, `crying_obsidian` glows (a rule-ordering
bug hid it behind plain obsidian), the fire corals and torchflower no longer
glow (`fire`/`torch` substring overmatches), and the missing vanilla emitters
(end rod, amethyst clusters, glow lichen, sculk, sea pickles, copper bulbs,
cave-vine berries by state, and more) are in. The bake collects every emissive
*shell* voxel — a glowstone walled inside a build lights nothing — into a light
list (world position + RGB power from the sprite's mean colour; the alpha-ridge
window carries 22k, almost all cave lava), and every diffuse path vertex
samples it the way it samples the sun: one shadow ray. The emitter is picked by
one-sample RIS — a few candidates weighted by `luma * cos / (d² + 0.75)`, one
survivor — and the estimator cancels so that nothing divides by an unbounded
per-sample quantity; the distance-squared floor and the constants below are
the whole no-firefly story.

**What glows.** Vanilla lights a whole block evenly and nothing in the assets says
which part of it is the lamp, so for a while every texel was: a lantern was a
white cut-out, iron and all, and a cave vine shone leaves first. The art does say
it, in colour — flames, glass and berries are by far the brightest things on
their sprites, and sculk glows in a hue nothing else on it has. `glow.rs` holds
one rule per family and writes each such sprite a second one with only the light
it gives off, which the face carries where another would carry an overlay. The
rest of a lamp keeps a five-hundredth, standing in for its own light on its
frame, since the list has it as a point inside the block. That is little, but a
lamp is bright: at 4% the iron was white again. Lava, fire, glowstone and the like have
no rule and glow all over. The light thrown on the surroundings takes the hue of
the glowing part and is exactly as bright as before, so presets still hold.

Nearly all of those 22k lights are lava in sealed caves, and for a while every
bounce in the landscape spent an incoherent ray confirming it could not see one:
46% of the frame from a forest ridge. So the bake now sends a few dozen rays out
of each light and stores how far it can be seen, which joins the candidate
weight (floored at 5%, since a few dozen rays miss narrow openings), and where
the expected contribution is dim the shadow ray is cast with proportionate odds
and divided by them. Neither step can bias the image.

What counts as dim is relative: a tenth of what the pixel has averaged so far, and
0.02 at most. It was a flat 0.02 at first, which cannot be seen on a sunlit hill
and is most of the picture in a cave, where it cost six times the samples.

**Which lights.** An ancient city window holds 257,000 lights and one wall is lit
by a few dozen. Drawing candidates at random, even from the nearby ones, mostly
finds lights behind rock, and the picture stays grainy at any sample count
anyone waits for. So `lights.rs` works out which ones each 8-block brick can see:
it tests the 800 most promising against 16 points of the brick and lists up to
255, with the share of the points each one reached. Lights that share a brick are
one entry from more than a brick away.

That would take minutes for a whole window, so it is done for what the camera
sees, found by tracing a coarse grid of its rays and two bounces on from there: a
few thousand bricks, about half a second. An export waits for it. The viewer does
it in the background and starts the accumulation over when it lands.

The shader draws six entries from a long list at odds the bake worked out, and
two more from every light in the window and from a grid of what is near, in case
the bake missed something: sixteen points see past few narrow gaps. A light that
turns out to be on the list is skipped there, so each is counted once and the
lists change the noise and not the answer. Checked against the same shader with
the lists off and 32 random candidates, the average brightness is 0.2% apart at
3,000 samples and closing.

That ancient city at 1080p, against the random draws it replaced:

| | before | with lists |
|---|---|---|
| noise at 32 samples | 5.3% | 1.9% |
| noise at 128 samples | 4.3% | 0.88% |
| time per sample | 56 ms | 66 ms |

It reaches the same noise in 8 times fewer samples at 32 and 24 times fewer at
128. A lava cave, whose lights were already mostly found, needs 1.5 times fewer.
Landscapes are neither slower nor cleaner.

Tracing from the light end instead was tried and rejected; `emitter_vis` says why.

Power is calibrated so a glowstone face seen directly and the light it throws
on a wall are the same radiance in the same folded-pi currency as the sun.
Double counting is handled by suppression: a cosine bounce from a vertex that
sampled the list does not add emission when it lands on an emitter. The stated
approximations: lights are points at voxel centres (their shadow rays stop 0.6
blocks short, so a paper-thin occluder touching an emitter can leak), and the
suppression errs dim rather than bright for a wall of glowstone at contact
range. Convergence under emitter light was measured, not assumed: a dusk
framing lit almost entirely by the list reads 0.394% display RMSE at 192
samples and 0.223% at 768 — falling as 1/sqrt(N), no firefly tail. The
`emissive blocks cast light` toggle and strength slider live under *Block
lights*; off skips the sampling entirely, and a window with no emitters costs
nothing.

## The horizon

The voxel window is bounded by RAM — a dense grid costs `extent² × height` block
slots — so it stops within a couple of kilometres, and terrain used to stop with
it: a hard silhouette cut, a flat featureless band below it, and a ruler-straight
horizon where that band met the sky. At a 4096-block window the cut sits 1717
blocks out and default fog leaves it 67% visible; hiding it with fog alone needs
7.6x the density, which halves the contrast of everything at 500 blocks too.

So the bake also surveys a much wider area into one surface height and colour per
4-block cell — six bytes a column against five hundred for voxels, which is what
buys ten times the reach for 37 MiB. Camera rays that leave the voxel window
march it as a 2.5D heightfield against a maximum-height mip chain, shaded with
direct sun, the analytic sky, and their own shadow ray so ridges darken each
other at a low sun. Cells lying wholly inside the voxel window are blanked, so
the coarse copy can never paint over terrain the path tracer renders properly.

The other half of the fix is the fog integral. A ray that hits nothing has no far
plane, and stopping at `max_dist` is what left that band half-transparent. It now
integrates into open atmosphere: a descending ray saturates to pure haze, a
climbing one is untouched because its integral converges on its own. The ring
also dissolves into haze over its outermost cells, so its own edge closes even
with the fog knob at zero.

```
cargo run --release -p mcrender -- view worlds/alpha --horizon-extent 8192
cargo run --release -p mcrender -- view worlds/alpha --horizon-extent 0
```

`--horizon-extent` is blocks across, 0 for none; `--horizon-cell` is the cell
size. The survey reads far more chunks than the voxel bake — 7 s across a 14 GB
save — so the result is cached under `assets/generated/horizon/` and keyed on the
region files, and the runtime checkbox can only turn a baked ring off. The ring
ignores the render-distance knob, which now bounds voxel detail rather than how
far you can see.

What it gives up is everything a height cannot express, none of which is visible
at these distances: overhangs, caves, anything under the surface. It is seen by
the camera and in mirrors, so a lake shows the hills behind it wherever the
window ends, with the haze in front of them mixed in. Rays off a rough surface
still escape to the sky, so it lights nothing.

A far ridge does shade the window. No ray looks for it: all of the ring lies to
one side of the window, so for one position of the sun its shadow over any point
is a single height, dark below and lit above. Those heights are worked out on the
CPU when the sun moves, at most 128 of them along a side, and every sun ray,
the ones for haze and water included, looks its own up. The soft edge is as wide
as the disc makes it at that distance.

The ring is flat-shaded rather than path-traced, so its ambient is unoccluded and reads a
little brighter and flatter than the window it abuts. Its colour is resolved at
bake time, so the biome tint knobs do not reach it. A ray that skims a canopy for
kilometres can exhaust the march budget and fall back to sky, which the fog then
closes. Floating islands are rejected as outliers against their cell's median,
because one column of stone would otherwise raise a whole cell and force the
marcher to descend over everything under it.

## Version pins

`wgpu` is pinned to **29.0.4**, not 30: `egui-wgpu` 0.35.0 declares `wgpu ^29.0`,
and the knobs UI matters more here than wgpu 30's procedural-AABB hardware-RT
path. `naga_oil` is pinned to **0.22.0** for the same reason — 0.23 moved to
`naga ^30` and will not resolve. Minecraft is pinned to **26.4.1**. Pumpkin's crates
are unpublished and are pinned to a git revision in the workspace `Cargo.toml`;
bump it deliberately, run `cargo test -p mcpumpkin` and re-run `scenic` on a
known seed to compare. The current revision targets the same Minecraft version as
the assets, so every block it places has a model.
