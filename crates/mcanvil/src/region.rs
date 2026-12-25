//! Region file reading.
//!
//! Uses `mca` for the container rather than `fastanvil::Region`: it handles the
//! 8 KiB header, sector maths, all four vanilla compression schemes *and*
//! scheme 127 / external `.mcc` chunks. Decompression is dispatched **per
//! chunk**, never per file -- `region-file-compression` does not rewrite
//! existing chunks, so one `.mca` can legitimately mix codecs.

use crate::chunk::{Chunk, ChunkSurface};
use anyhow::{Context, Result};
use std::path::Path;

pub struct Region {
    bytes: Vec<u8>,
}

/// Why a chunk was skipped. One bad chunk must never kill a whole bake.
#[derive(Debug)]
pub enum Skipped {
    Absent,
    NotFull(String),
    Failed(anyhow::Error),
}

impl Region {
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading region {}", path.display()))?;
        Ok(Self { bytes })
    }

    /// Chunk coordinates present in this region, as region-local `(0..32, 0..32)`.
    pub fn present(&self) -> Result<Vec<(u8, u8)>> {
        let reader = mca::RegionReader::new(&self.bytes)?;
        Ok(reader.generated_chunks()?)
    }

    pub fn read_chunk(&self, x: u8, z: u8) -> std::result::Result<Chunk, Skipped> {
        let mut reader = mca::RegionReader::new(&self.bytes)
            .map_err(|e| Skipped::Failed(anyhow::anyhow!(e)))?;

        let raw = match reader.chunk(x, z) {
            Ok(Some(b)) => b,
            Ok(None) => return Err(Skipped::Absent),
            Err(e) => return Err(Skipped::Failed(anyhow::anyhow!(e))),
        };

        let chunk: Chunk = fastnbt::from_bytes(raw)
            .map_err(|e| Skipped::Failed(anyhow::anyhow!("nbt: {e}")))?;

        if !chunk.is_full() {
            return Err(Skipped::NotFull(chunk.status));
        }
        Ok(chunk)
    }

    /// [`Self::read_chunk`] for a survey: heightmaps only, no block data.
    pub fn read_surface(&self, x: u8, z: u8) -> std::result::Result<ChunkSurface, Skipped> {
        let mut reader = mca::RegionReader::new(&self.bytes)
            .map_err(|e| Skipped::Failed(anyhow::anyhow!(e)))?;

        let raw = match reader.chunk(x, z) {
            Ok(Some(b)) => b,
            Ok(None) => return Err(Skipped::Absent),
            Err(e) => return Err(Skipped::Failed(anyhow::anyhow!(e))),
        };

        let chunk: ChunkSurface = fastnbt::from_bytes(raw)
            .map_err(|e| Skipped::Failed(anyhow::anyhow!("nbt: {e}")))?;

        if !chunk.is_full() {
            return Err(Skipped::NotFull(chunk.status));
        }
        Ok(chunk)
    }

    /// Every fully-generated chunk, with per-chunk failures collected rather
    /// than propagated.
    pub fn chunks(&self) -> Result<(Vec<Chunk>, Vec<((u8, u8), Skipped)>)> {
        let mut ok = Vec::new();
        let mut skipped = Vec::new();
        for (x, z) in self.present()? {
            match self.read_chunk(x, z) {
                Ok(c) => ok.push(c),
                Err(e) => skipped.push(((x, z), e)),
            }
        }
        Ok((ok, skipped))
    }
}
