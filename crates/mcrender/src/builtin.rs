//! What the program carries inside itself, so that it runs from any folder.
//!
//! The files in the repository stay the originals. Each is preferred over its
//! copy here whenever it can be found, which is what keeps shaders editable while
//! the viewer runs.

/// A file's name and its text.
pub type File = (&'static str, &'static str);

macro_rules! embed {
    ($dir:literal: $($name:literal),+ $(,)?) => {
        &[$(($name, include_str!(concat!("../../../", $dir, "/", $name)))),+]
    };
}

pub const SHADERS: &[File] = embed!("shaders":
    "blit.wgsl",
    "bloom.wgsl",
    "clouds.wgsl",
    "common.wgsl",
    "converge.wgsl",
    "denoise.wgsl",
    "post.wgsl",
    "sky.wgsl",
    "tonemap.wgsl",
    "trace.wgsl",
);

pub const LOOKS: &[File] = embed!("assets/looks":
    "golden-hour.json",
    "high-noon.json",
    "hill.json",
    "island.json",
    "look.json",
    "overcast.json",
    "portal.json",
);

pub const CAMS: &[File] = embed!("assets/cams":
    "alpha-ridge.json",
    "autumn.json",
    "cam.json",
    "hill.json",
    "island.json",
    "portal.json",
);
