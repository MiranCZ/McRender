# Rendering roadmap

What is known to be missing from the picture, in the order it is being worked
through. Limits that are deliberate are in [RENDERING.md](RENDERING.md).

- [x] **Real water and lava shapes.** Streams slope and thin out as in the
      game, and still water sits a little below its shore. Views full of water
      take about a fifth longer for it, others about 3%.
- [ ] **Chests, beds, signs, banners, heads.** The game draws these with code
      rather than models, so here they are cubes or stand-ins.
- [ ] **Denoiser.** Nothing smooths out the noise that is left, which costs the
      most samples in caves. It can smear fine texture, so it is to be a switch.
- [ ] **Light under water.** Sea pickles and magma do not light the bed, light
      does not bounce below the surface, there are no caustics, and the camera
      cannot go under.
- [ ] **Distant terrain in reflections.** Land past the detailed window does not
      show in water, and casts no shadow on the land near the camera.
