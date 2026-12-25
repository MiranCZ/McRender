//! GPU pass timing.
//!
//! Every performance decision in this project is otherwise a guess -- M1 swaps a
//! dense grid for a hierarchical structure specifically to go faster and wider,
//! and without this there is no way to say whether it worked.
//!
//! Readback is deliberately non-blocking. Polling the device to completion each
//! frame would serialise CPU and GPU and change the very number being measured,
//! so results are read one or two frames late instead.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{channel, Receiver, Sender},
    Arc,
};

/// Timestamp slots: [trace begin, trace end].
const SLOTS: u32 = 2;

pub struct GpuTimer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period_ns: f32,
    inflight: Arc<AtomicBool>,
    tx: Sender<()>,
    rx: Receiver<()>,
    /// Exponentially smoothed, so the HUD is readable rather than jittering.
    pub trace_ms: f32,
    pub samples: u32,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: SLOTS,
        });
        let size = (SLOTS as u64) * 8;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ts-resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ts-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (tx, rx) = channel();
        Self {
            query_set,
            resolve,
            readback,
            period_ns: queue.get_timestamp_period(),
            inflight: Arc::new(AtomicBool::new(false)),
            tx,
            rx,
            trace_ms: 0.0,
            samples: 0,
        }
    }

    /// Pass this to the compute pass being measured.
    pub fn writes(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }

    /// Collect a previous frame's result, then queue this frame's copy. Call
    /// once per frame with the encoder that ran the measured pass.
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) {
        // A completed map from an earlier frame: read it and release the buffer.
        if self.rx.try_recv().is_ok() {
            {
                let view = self.readback.slice(..).get_mapped_range();
                let raw: &[u64] = bytemuck::cast_slice(&view);
                // Timestamps can go backwards across a device reset; ignore those.
                if raw[1] > raw[0] {
                    let ms = (raw[1] - raw[0]) as f32 * self.period_ns / 1.0e6;
                    self.trace_ms = if self.samples == 0 {
                        ms
                    } else {
                        self.trace_ms * 0.9 + ms * 0.1
                    };
                    self.samples += 1;
                }
            }
            self.readback.unmap();
            self.inflight.store(false, Ordering::Release);
        }

        encoder.resolve_query_set(&self.query_set, 0..SLOTS, &self.resolve, 0);
        if !self.inflight.load(Ordering::Acquire) {
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, (SLOTS as u64) * 8);
        }
    }

    /// Call after submitting the encoder.
    pub fn after_submit(&self) {
        if self.inflight.swap(true, Ordering::AcqRel) {
            return; // a map is already outstanding
        }
        let tx = self.tx.clone();
        let flag = self.inflight.clone();
        self.readback.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            if res.is_ok() {
                let _ = tx.send(());
            } else {
                flag.store(false, Ordering::Release);
            }
        });
    }

    /// Rays per second, given the primary ray count. Shadow rays are not counted,
    /// so this is a floor rather than a total.
    pub fn mrays_per_sec(&self, primary_rays: u64) -> f32 {
        if self.trace_ms <= 0.0 {
            return 0.0;
        }
        primary_rays as f32 / (self.trace_ms / 1000.0) / 1.0e6
    }
}
