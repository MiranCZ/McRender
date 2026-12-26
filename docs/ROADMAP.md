# Rendering roadmap

What is known to be missing from the picture, in the order it is being worked
through. Limits that are deliberate are in [RENDERING.md](RENDERING.md).

- [x] **Real water and lava shapes.** Streams slope and thin out as in the
      game, and still water sits a little below its shore. Views full of water
      take about a fifth longer for it, others about 3%.
- [x] **Chests, banners, heads.** The blocks the game draws with code rather
      than models have their real shapes: also shulker boxes, decorated pots,
      conduits and copper golem statues. Beds and signs already did, because
      26.4 gave them models. Still missing is what a save keeps beside the
      block: banner patterns, writing on signs, players' own heads and pot
      sherds.
- [x] **Denoiser.** `--denoise`, or the switch under *Post*. Off by default,
      since it can soften fine detail. Having it there costs every render about
      2%, for the depth, colour and haze it is guided by.
- [ ] **Light under water.** Sea pickles and magma do not light the bed, light
      does not bounce below the surface, there are no caustics, and the camera
      cannot go under.
- [ ] **Distant terrain in reflections.** Land past the detailed window does not
      show in water, and casts no shadow on the land near the camera.

Found on the way:

- [ ] **White specks around glass in the sun.** At low sample counts, light that
      reaches the ground by way of a pane leaves single bright pixels.
