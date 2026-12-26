//! Sprite decoding and classification.
//!
//! This is the first place the pipeline can fail silently, so it is deliberately
//! explicit. Measured on 26.2's 1269 block sprites:
//!
//! | colour type            | count |
//! |------------------------|-------|
//! | 3 palette (1/2/4/8 bpp)| 1076  |
//! | 6 RGBA8                |  116  |
//! | 2 RGB8                 |   37  |
//! | 4 grey+alpha           |   21  |
//! | 0 greyscale            |   19  |
//!
//! and **439 of them carry transparency through a `tRNS` chunk** rather than an
//! alpha channel. A decoder that assumes RGBA8 classifies every leaf, glass pane
//! and grass overlay as fully opaque, and reports no error while doing it. The
//! `EXPAND` transformation is what turns tRNS into real alpha.
//!
//! 54 sprites are vertical animation frame strips, not squares -- `water_still`
//! is 16x512. Packed naively the atlas entry is a 32:1 smear.

use anyhow::{bail, Context, Result};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alpha {
    Solid,
    /// Every texel is fully opaque or fully transparent: an alpha test suffices.
    Cutout,
    /// At least one partially transparent texel, so it must actually blend.
    Translucent,
}

pub struct Sprite {
    pub name: String,
    /// Edge length of one frame. Frames are always square.
    pub size: u32,
    /// RGBA8, `size * size * 4` bytes, of the selected frame only.
    pub rgba: Vec<u8>,
    pub alpha: Alpha,
    /// Frames available in the source strip; 1 for a still sprite.
    pub frames: u32,
}

/// A whole image, for the sheets that hold more than one thing.
pub struct Image {
    width: i32,
    height: i32,
    rgba: Vec<u8>,
}

impl Image {
    pub fn open(path: &Path) -> Result<Self> {
        let (w, h, rgba) = to_rgba8(path)?;
        Ok(Self { width: w as i32, height: h as i32, rgba })
    }

    /// Clear outside the image.
    pub fn texel(&self, [x, y]: [i32; 2]) -> [u8; 4] {
        if x < 0 || y < 0 || x >= self.width || y >= self.height {
            return [0; 4];
        }
        let i = (y * self.width + x) as usize * 4;
        std::array::from_fn(|k| self.rgba[i + k])
    }
}

/// Expand whatever the file holds into straight RGBA8.
fn to_rgba8(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    // EXPAND: palette -> RGB, sub-byte greyscale -> 8-bit, and crucially tRNS ->
    // a real alpha channel. STRIP_16 flattens the rare 16-bit source.
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);

    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader.next_frame(&mut buf)?;
    let (w, h) = (info.width, info.height);
    let src = &buf[..info.buffer_size()];

    let rgba = match info.color_type {
        png::ColorType::Rgba => src.to_vec(),
        png::ColorType::Rgb => src
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => src
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        png::ColorType::Grayscale => src.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        // EXPAND is documented to remove Indexed; if it ever does not, guessing
        // would put wrong colours on the terrain, so refuse instead.
        png::ColorType::Indexed => bail!("{} stayed indexed after EXPAND", path.display()),
    };
    Ok((w, h, rgba))
}

pub fn classify(rgba: &[u8]) -> Alpha {
    let mut any_zero = false;
    for px in rgba.chunks_exact(4) {
        match px[3] {
            255 => {}
            0 => any_zero = true,
            _ => return Alpha::Translucent,
        }
    }
    if any_zero {
        Alpha::Cutout
    } else {
        Alpha::Solid
    }
}

/// How many are solid, cut-out and translucent.
pub fn counts(alphas: impl Iterator<Item = Alpha>) -> (usize, usize, usize) {
    alphas.fold((0, 0, 0), |(s, c, t), a| match a {
        Alpha::Solid => (s + 1, c, t),
        Alpha::Cutout => (s, c + 1, t),
        Alpha::Translucent => (s, c, t + 1),
    })
}

/// Load one sprite, cutting `frame` out of an animation strip.
///
/// A strip is `size x (size * n)` stacked top to bottom. Frame selection is a
/// knob rather than a clock: this is a stills tool.
pub fn load(path: &Path, name: &str, frame: u32) -> Result<Sprite> {
    let (w, h, rgba) = to_rgba8(path)?;
    if w == 0 || h == 0 {
        bail!("{} has a zero dimension", path.display());
    }
    if h % w != 0 {
        bail!("{} is {w}x{h}: not a square or a stack of squares", path.display());
    }
    let frames = h / w;
    let pick = frame.min(frames - 1);
    let stride = (w * w * 4) as usize;
    let start = pick as usize * stride;
    let cut = rgba[start..start + stride].to_vec();
    let alpha = classify(&cut);
    Ok(Sprite { name: name.to_string(), size: w, rgba: cut, alpha, frames })
}

/// Nearest-neighbour magnify by an integer factor.
///
/// 16 px art is point-upsampled to the atlas cell size so that the mip level
/// matching the original resolution is bit-identical to the source. Filtering it
/// up instead would soften every block in the world before a single mip is
/// generated.
pub fn point_upsample(src: &[u8], size: u32, factor: u32) -> Vec<u8> {
    let out_size = size * factor;
    let mut out = vec![0u8; (out_size * out_size * 4) as usize];
    for y in 0..out_size {
        let sy = y / factor;
        for x in 0..out_size {
            let sx = x / factor;
            let s = ((sy * size + sx) * 4) as usize;
            let d = ((y * out_size + x) * 4) as usize;
            out[d..d + 4].copy_from_slice(&src[s..s + 4]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
        [r, g, b, a]
    }

    #[test]
    fn alpha_classification_follows_texel_content() {
        assert_eq!(classify(&px(1, 2, 3, 255)), Alpha::Solid);
        assert_eq!(
            classify(&[px(1, 2, 3, 255), px(0, 0, 0, 0)].concat()),
            Alpha::Cutout
        );
        // A single partially transparent texel outranks any number of binary ones.
        assert_eq!(
            classify(&[px(1, 2, 3, 255), px(0, 0, 0, 0), px(9, 9, 9, 128)].concat()),
            Alpha::Translucent
        );
    }

    #[test]
    fn point_upsample_replicates_texels_exactly() {
        let src = [px(10, 0, 0, 255), px(20, 0, 0, 255), px(30, 0, 0, 255), px(40, 0, 0, 255)]
            .concat();
        let up = point_upsample(&src, 2, 2);
        assert_eq!(up.len(), 4 * 4 * 4);
        // Every texel of the source becomes a 2x2 block of identical texels.
        let at = |x: usize, y: usize| up[(y * 4 + x) * 4];
        assert_eq!([at(0, 0), at(1, 0), at(0, 1), at(1, 1)], [10, 10, 10, 10]);
        assert_eq!([at(2, 0), at(3, 0), at(2, 1), at(3, 1)], [20, 20, 20, 20]);
        assert_eq!([at(0, 2), at(0, 3)], [30, 30]);
        assert_eq!([at(2, 2), at(3, 3)], [40, 40]);
    }
}
