//! One background worker, so a multi-minute bake does not freeze the window.
//!
//! The event loop already redraws every frame under `ControlFlow::Poll`, so the
//! UI polls this rather than being woken by it: a channel drained once per frame
//! is simpler than an event-loop proxy and cannot arrive mid-frame. It is the
//! same `mpsc` shape the GPU readback paths already use, with a thread on the
//! far end instead of a `map_async` callback.

use anyhow::Result;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc, Mutex,
    },
    time::Instant,
};

/// What the worker says about where it has got to.
#[derive(Clone, Debug)]
pub struct Update {
    pub phase: String,
    /// Absent when the phase has no countable unit, which is most of them. A bar
    /// needs a denominator and inventing one is worse than showing none.
    pub frac: Option<f32>,
}

/// The worker's end of a [`Job`].
///
/// `Sync` because the bake hands it to rayon, which calls it from every core.
/// The `Mutex` is what makes that legal -- `mpsc::Sender` is `Send` but not
/// `Sync` -- and it is taken once per region, which is invisible next to the
/// cost of opening one.
pub struct Sink {
    tx: Mutex<Sender<Update>>,
    cancel: Arc<AtomicBool>,
}

impl Sink {
    pub fn at(&self, phase: impl Into<String>, frac: Option<f32>) {
        // A dropped receiver means the UI has moved on; the cancel flag is what
        // stops the work, so a failed send is not worth reporting.
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(Update { phase: phase.into(), frac });
        }
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

/// Work running on another thread, with the latest thing it said about itself.
pub struct Job<T> {
    progress: Receiver<Update>,
    done: Receiver<Result<T>>,
    cancel: Arc<AtomicBool>,
    pub label: String,
    pub started: Instant,
    pub phase: String,
    pub frac: Option<f32>,
    finished: Option<Result<T>>,
    live: bool,
}

impl<T: Send + 'static> Job<T> {
    pub fn spawn<F>(label: impl Into<String>, work: F) -> Self
    where
        F: FnOnce(&Sink) -> Result<T> + Send + 'static,
    {
        let (ptx, progress) = mpsc::channel();
        let (dtx, done) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let sink = Sink { tx: Mutex::new(ptx), cancel: Arc::clone(&cancel) };

        std::thread::spawn(move || {
            let _ = dtx.send(work(&sink));
        });

        Self {
            progress,
            done,
            cancel,
            label: label.into(),
            started: Instant::now(),
            phase: "starting".into(),
            frac: None,
            finished: None,
            live: true,
        }
    }

    /// Drain everything queued. Call once a frame.
    pub fn poll(&mut self) {
        while let Ok(u) = self.progress.try_recv() {
            self.phase = u.phase;
            self.frac = u.frac;
        }
        if self.finished.is_none() {
            if let Ok(r) = self.done.try_recv() {
                self.finished = Some(r);
                self.live = false;
            }
        }
    }

    /// The result, once. `None` while the work is still running.
    pub fn take(&mut self) -> Option<Result<T>> {
        self.finished.take()
    }

    /// Ask the work to stop. It finishes whatever region it is inside -- there is
    /// no way to interrupt a rayon closure mid-flight -- so the job stays live
    /// until it actually returns, and that is why the caller must keep refusing
    /// a second one until then.
    pub fn cancel(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn cancelling(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// True until the work has returned, cancelled or not.
    pub fn live(&self) -> bool {
        self.live
    }
}

/// Adapts a bake's reports onto a [`Sink`].
///
/// Separate from `Sink` so `mcbake` never has to know what a channel is: the
/// bake speaks in [`mcbake::Phase`] and this is the only thing that turns one
/// into a line of text.
pub struct BakeReporter<'a>(pub &'a Sink);

impl mcbake::BakeSink for BakeReporter<'_> {
    fn at(&self, phase: mcbake::Phase) {
        let (text, frac) = match phase {
            mcbake::Phase::Regions { done, total, chunks } => (
                format!("reading {done}/{total} regions · {chunks} chunks"),
                (total > 0).then(|| done as f32 / total as f32),
            ),
            mcbake::Phase::Scanning => ("scanning the grid".to_string(), None),
            mcbake::Phase::Hashing { done, total } => (
                format!("identifying the world {done}/{total}"),
                (total > 0).then(|| done as f32 / total as f32),
            ),
        };
        self.0.at(text, frac);
    }

    fn cancelled(&self) -> bool {
        self.0.cancelled()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn settle<T: Send + 'static>(job: &mut Job<T>) -> Result<T> {
        for _ in 0..2000 {
            job.poll();
            if let Some(r) = job.take() {
                return r;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("job never finished");
    }

    #[test]
    fn a_job_reports_progress_and_hands_back_its_result() {
        let mut job = Job::spawn("count", |sink| {
            for i in 1..=4 {
                sink.at(format!("step {i}"), Some(i as f32 / 4.0));
            }
            Ok(42u32)
        });
        assert_eq!(settle(&mut job).unwrap(), 42);
        // Drained after the fact, so the last update is the one that stuck.
        assert_eq!(job.phase, "step 4");
        assert_eq!(job.frac, Some(1.0));
        assert!(!job.live());
        // The result comes out exactly once.
        assert!(job.take().is_none());
    }

    #[test]
    fn a_failed_job_carries_its_error_rather_than_panicking() {
        let mut job: Job<()> = Job::spawn("fail", |_| anyhow::bail!("no regions"));
        let err = settle(&mut job).unwrap_err();
        assert!(err.to_string().contains("no regions"));
    }

    /// Cancellation is cooperative: the flag is what the work polls, and the job
    /// stays live until the work actually returns.
    #[test]
    fn cancelling_is_visible_to_the_work_and_the_job_stays_live_until_it_returns() {
        let (gate_tx, gate_rx) = mpsc::channel::<()>();
        let mut job = Job::spawn("wait", move |sink| {
            gate_rx.recv().ok();
            Ok(sink.cancelled())
        });

        job.cancel();
        assert!(job.cancelling());
        job.poll();
        assert!(job.live(), "still live until the work returns");

        gate_tx.send(()).unwrap();
        assert!(settle(&mut job).unwrap(), "the work saw the flag");
        assert!(!job.live());
    }
}
