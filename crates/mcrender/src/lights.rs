//! The light lists on the GPU, and keeping them up with the camera.
//!
//! [`mcbake::lights`] works out which block lights each brick can see, for the
//! bricks one view touches. An export waits for that; the viewer has a thread do
//! it and goes on drawing without, which is noisier and never wrong.

use crate::{gpu::Gpu, knobs::GpuKnobs};
use mcbake::lights::{LightField, List, View};
use std::sync::{
    mpsc::{channel, Receiver, TryRecvError},
    Arc,
};

/// Words of list the buffer holds: 64 MiB, some five views of a cave thick with
/// lights. When it is full the lists start over from the current view.
const CAPACITY: usize = 16 << 20;

pub struct Lights {
    field: Arc<LightField>,
    pub buffer: wgpu::Buffer,
    /// Per brick, the word its list starts at; 0 is a brick without one. Heads
    /// the buffer, so no list can start there.
    table: Arc<Vec<u32>>,
    used: usize,
    /// The last view lists were made for, or are being made for.
    view: Option<View>,
    /// The last view the lists were started over for. Once is enough: a view too
    /// big for the buffer would otherwise start over forever.
    restarted: Option<View>,
    job: Option<Receiver<Vec<(u32, List)>>>,
    /// Without lights there is nothing to keep up.
    idle: bool,
}

impl Lights {
    pub fn new(device: &wgpu::Device, field: LightField, bricks: usize) -> Self {
        let idle = field.clusters.is_empty();
        let words = bricks + if idle { 0 } else { CAPACITY };
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light-lists"),
            size: words as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            field: Arc::new(field),
            buffer,
            table: Arc::new(vec![0; bricks]),
            used: 0,
            view: None,
            restarted: None,
            job: None,
            idle,
        }
    }

    /// The view to make lists for, if this look asks anything of the lights.
    fn wanted(&self, knobs: &GpuKnobs, aspect: f32) -> Option<View> {
        let lit = knobs.emissive_intensity > 0.0
            && (knobs.gi_bounces > 0 || knobs.volumetric_samples > 0);
        (lit && !self.idle).then(|| View {
            pos: knobs.cam_pos.to_array(),
            fwd: knobs.cam_fwd.to_array(),
            right: knobs.cam_right.to_array(),
            up: knobs.cam_up.to_array(),
            tan_half_fov: knobs.tan_half_fov,
            aspect,
        })
    }

    /// Make the lists for this view before returning.
    pub fn wait_for(&mut self, gpu: &Gpu, knobs: &GpuKnobs, aspect: f32) {
        self.job = None;
        // Twice at most, when the first pass finds the buffer full.
        while let Some(view) = self.wanted(knobs, aspect).filter(|v| self.view != Some(*v)) {
            self.view = Some(view);
            let lists = self.field.lists(&view, |b| self.table[b as usize] != 0);
            self.store(gpu, lists);
        }
    }

    /// Keep up with a moving view without holding a frame up. True when new
    /// lists have just gone in, so what was gathered without them can go.
    pub fn follow(&mut self, gpu: &Gpu, knobs: &GpuKnobs, aspect: f32) -> bool {
        let mut fresh = false;
        if let Some(job) = &self.job {
            match job.try_recv() {
                Ok(lists) => {
                    fresh = !lists.is_empty();
                    self.store(gpu, lists);
                    self.job = None;
                }
                Err(TryRecvError::Empty) => return false,
                Err(TryRecvError::Disconnected) => self.job = None,
            }
        }
        if let Some(view) = self.wanted(knobs, aspect).filter(|v| self.view != Some(*v)) {
            self.view = Some(view);
            let (tx, rx) = channel();
            let (field, table) = (self.field.clone(), self.table.clone());
            std::thread::spawn(move || {
                let _ = tx.send(field.lists(&view, |b| table[b as usize] != 0));
            });
            self.job = Some(rx);
        }
        fresh
    }

    fn store(&mut self, gpu: &Gpu, lists: Vec<(u32, List)>) {
        if lists.is_empty() {
            return;
        }
        let table = Arc::make_mut(&mut self.table);
        let wanted = lists.iter().map(|(_, l)| l.len()).sum::<usize>();
        if self.used + wanted > CAPACITY && self.restarted != self.view {
            table.fill(0);
            self.used = 0;
            self.restarted = self.view;
            // What this view shares with earlier ones is to be made again.
            self.view = None;
        }
        let first = table.len() + self.used;
        let mut words: Vec<u32> = Vec::new();
        for (brick, list) in &lists {
            if self.used + words.len() + list.len() > CAPACITY {
                break;
            }
            table[*brick as usize] = (first + words.len()) as u32;
            words.extend(list);
        }
        self.used += words.len();
        gpu.queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(table));
        gpu.queue.write_buffer(&self.buffer, first as u64 * 4, bytemuck::cast_slice(&words));
    }
}
