//! Driving `scripts/pregen.sh` and reading what it is doing.
//!
//! The script stays the thing that runs: JDK probing, Mojang manifest
//! resolution with SHA-1, the Fabric meta API and four Modrinth lookups are a
//! Java stack we do not control, and reimplementing them here is the cost the
//! script's own header warns about. What it needed was parameters and a way to
//! be told the EULA was accepted, not a rewrite.
//!
//! Progress comes out of `pregen.log`, which Chunky writes once a second and
//! which already carries everything a progress bar wants -- percentage, ETA,
//! rate -- and rather more than the script's own `grep` keeps.

use anyhow::{Context, Result};
use std::{
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

/// What Chunky reports while a task runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progress {
    pub processed: u64,
    pub percent: f32,
    pub eta: Option<Duration>,
    pub cps: Option<f32>,
    pub current: Option<[i32; 2]>,
}

/// Parse a `Task running` line.
///
/// Split on the labels rather than by position: Chunky omits `ETA` outright in
/// the first seconds of a task, and a positional parse would then read the rate
/// as the ETA and show a two-hour estimate for a job about to finish.
pub fn parse_running(line: &str) -> Option<Progress> {
    if !line.contains("[Chunky] Task running") {
        return None;
    }
    Some(Progress {
        processed: count(field(line, "Processed:")?)?,
        percent: line
            .split_once('(')
            .and_then(|(_, r)| r.split_once("%)"))
            .and_then(|(p, _)| p.parse().ok())?,
        eta: field(line, "ETA:").and_then(|v| parse_clock(v.trim())),
        cps: field(line, "Rate:").and_then(|v| v.trim_end_matches("cps").trim().parse().ok()),
        // `Current: 33, 7` holds a comma of its own, so it is read as the rest
        // of the line rather than as a comma-delimited field. It is always last.
        current: line.split_once("Current:").and_then(|(_, v)| {
            let (x, z) = v.trim().split_once(',')?;
            Some([x.trim().parse().ok()?, z.trim().parse().ok()?])
        }),
    })
}

/// Parse a `Task finished` line into chunks processed and total time.
pub fn parse_finished(line: &str) -> Option<(u64, Duration)> {
    if !line.contains("[Chunky] Task finished") {
        return None;
    }
    let processed = count(field(line, "Processed:")?)?;
    let total = parse_clock(field(line, "Total time:")?.trim())?;
    Some((processed, total))
}

/// The leading number of `" 1033 chunks (4.53%)"`. The field carries the unit
/// and the percentage too, so the count is the first token rather than the whole
/// of it.
fn count(field: &str) -> Option<u64> {
    field.split_whitespace().next()?.parse().ok()
}

/// The text between `label` and the next comma, if the label is present.
fn field<'a>(line: &'a str, label: &str) -> Option<&'a str> {
    let rest = line.split_once(label)?.1;
    Some(match rest.split_once(',') {
        Some((v, _)) => v,
        None => rest,
    })
}

/// `H:MM:SS`, which is how Chunky writes both ETA and elapsed.
fn parse_clock(s: &str) -> Option<Duration> {
    let mut secs = 0u64;
    let mut parts = 0;
    for p in s.split(':') {
        secs = secs * 60 + p.trim().parse::<u64>().ok()?;
        parts += 1;
    }
    (parts == 3).then(|| Duration::from_secs(secs))
}

/// What Chunky recorded about a save's last generation task.
///
/// Authoritative where the log is not: the log is a transcript and can be
/// truncated or rotated, this is the state the next run would resume from.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    pub world: String,
    pub cancelled: bool,
    pub center: [f64; 2],
    pub radius: f64,
    pub shape: String,
    pub pattern: String,
    pub chunks: u64,
}

impl Task {
    /// The generated area in blocks, `[x0, z0, x1, z1]`.
    ///
    /// Square is the only shape whose bounds are its extent; for the others this
    /// is the bounding box, which is what a map wants to outline anyway.
    pub fn bounds(&self) -> [i32; 4] {
        let r = self.radius as i32;
        let (x, z) = (self.center[0] as i32, self.center[1] as i32);
        [x - r, z - r, x + r, z + r]
    }
}

/// Read `<outdir>/config/chunky/tasks/minecraft/overworld.properties`.
pub fn read_task(outdir: &Path) -> Option<Task> {
    let path = outdir.join("config/chunky/tasks/minecraft/overworld.properties");
    let text = std::fs::read_to_string(path).ok()?;
    let get = |k: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(k).and_then(|r| r.strip_prefix('=')))
            .map(str::trim)
    };
    Some(Task {
        world: get("world")?.to_string(),
        // `cancelled=true` appears on completed runs too, because the script
        // issues `stop` as soon as the task finishes. It is information, not an
        // error, and nothing here should treat it as one.
        cancelled: get("cancelled") == Some("true"),
        center: [get("center-x")?.parse().ok()?, get("center-z")?.parse().ok()?],
        radius: get("radius")?.parse().ok()?,
        shape: get("shape").unwrap_or("square").to_string(),
        pattern: get("pattern").unwrap_or("region").to_string(),
        chunks: get("chunks").and_then(|v| v.parse().ok()).unwrap_or(0),
    })
}

/// What the launcher asks for when it wants a world generated.
#[derive(Clone, Debug)]
pub struct Request {
    pub seed: String,
    pub radius: u32,
    pub center: Option<[i32; 2]>,
    pub shape: String,
    pub outdir: PathBuf,
}

/// A running `pregen.sh`, and everything read back out of it.
pub struct Run {
    child: Child,
    log: PathBuf,
    /// Where the last read of the log stopped, so a growing file is only ever
    /// read forward.
    offset: u64,
    tail: String,
    polled: Instant,
    pub outdir: PathBuf,
    pub progress: Option<Progress>,
    pub finished: Option<(u64, Duration)>,
    pub note: String,
    pub started: Instant,
}

/// How often the log is re-read. Chunky writes once a second, so anything
/// faster is syscalls for nothing.
const POLL: Duration = Duration::from_millis(700);

impl Run {
    /// Spawn the script.
    ///
    /// `accept_eula` is passed through only when the user has actually ticked
    /// the box; without it the script refuses non-interactively, which is the
    /// behaviour that makes acceptance a distinct act rather than a default.
    pub fn spawn(req: &Request, accept_eula: bool) -> Result<Self> {
        let script = Path::new("scripts/pregen.sh");
        anyhow::ensure!(
            script.is_file(),
            "{} is missing -- generation runs the project's own script",
            script.display()
        );
        std::fs::create_dir_all(&req.outdir)
            .with_context(|| format!("creating {}", req.outdir.display()))?;

        let mut cmd = Command::new("bash");
        cmd.arg(script);
        if let Some(c) = req.center {
            cmd.arg("--center").arg(format!("{},{}", c[0], c[1]));
        }
        cmd.arg("--shape").arg(&req.shape);
        if accept_eula {
            cmd.arg("--accept-eula");
        }
        cmd.arg(&req.seed).arg(req.radius.to_string()).arg(&req.outdir);

        // Redirected to a file rather than piped: an unread pipe fills and
        // blocks the child, and this way the whole transcript is on disk where
        // a user can read it after the fact.
        let out = req.outdir.join("pregen.out");
        let f = std::fs::File::create(&out)
            .with_context(|| format!("creating {}", out.display()))?;
        let err = f.try_clone()?;
        cmd.stdin(Stdio::null()).stdout(Stdio::from(f)).stderr(Stdio::from(err));

        let child = cmd.spawn().with_context(|| format!("running {}", script.display()))?;
        Ok(Self {
            child,
            log: req.outdir.join("pregen.log"),
            offset: 0,
            tail: String::new(),
            polled: Instant::now() - POLL,
            outdir: req.outdir.clone(),
            progress: None,
            finished: None,
            note: "starting the server…".into(),
            started: Instant::now(),
        })
    }

    /// Read whatever the log has gained. Returns false once the script has exited.
    pub fn poll(&mut self) -> bool {
        if self.polled.elapsed() >= POLL {
            self.polled = Instant::now();
            self.read_log();
        }
        !matches!(self.child.try_wait(), Ok(Some(_)))
    }

    fn read_log(&mut self) {
        let Ok(mut f) = std::fs::File::open(&self.log) else { return };
        // A log that shrank was restarted, so start over rather than seeking
        // past the end of a fresh one.
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len < self.offset {
            self.offset = 0;
        }
        if f.seek(SeekFrom::Start(self.offset)).is_err() {
            return;
        }
        let mut buf = String::new();
        if f.read_to_string(&mut buf).is_err() {
            return;
        }
        self.offset += buf.len() as u64;
        self.tail.push_str(&buf);

        for line in self.tail.lines() {
            if let Some(p) = parse_running(line) {
                self.progress = Some(p);
                self.note = "generating".into();
            } else if let Some(f) = parse_finished(line) {
                self.finished = Some(f);
                self.note = "done — stopping the server".into();
            } else if self.progress.is_none()
                && (line.contains("For help, type") || line.contains("Done ("))
            {
                self.note = "server up, starting Chunky…".into();
            }
        }
        // Only the unterminated remainder is worth keeping: a completed line has
        // already been read, and a save generating for an hour would otherwise
        // accumulate a megabyte of transcript in memory.
        if let Some(i) = self.tail.rfind('\n') {
            self.tail.drain(..=i);
        }
    }

    /// Ask the server to stop cleanly.
    ///
    /// A hard kill mid-write can leave a torn region file, which is exactly why
    /// the server runs with `sync-chunk-writes=false`. The script's own EXIT
    /// trap kills the JVM, so terminating the script is the clean path.
    pub fn stop(&mut self) {
        self.note = "stopping…".into();
        let _ = self.child.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real lines, copied from `worlds/alpha/pregen.log`.
    const RUNNING: &str = "[02:53:54] [Server thread/INFO]: [Chunky] Task running for minecraft:overworld. Processed: 1033 chunks (4.53%), ETA: 0:00:23, Rate: 933.2 cps, Current: 33, 7";
    const FINISHED: &str = "[02:54:36] [Server thread/INFO]: [Chunky] Task finished for minecraft:overworld. Processed: 22801 chunks (100.00%), Total time: 0:00:42";

    #[test]
    fn a_running_line_yields_every_field_chunky_offers() {
        let p = parse_running(RUNNING).expect("parsed");
        assert_eq!(p.processed, 1033);
        assert!((p.percent - 4.53).abs() < 1e-4, "{}", p.percent);
        assert_eq!(p.eta, Some(Duration::from_secs(23)));
        assert_eq!(p.cps, Some(933.2));
        assert_eq!(p.current, Some([33, 7]));
    }

    /// Chunky omits ETA for the first seconds of a task. Parsing by position
    /// would read the rate as the ETA there and show a wild estimate.
    #[test]
    fn a_line_without_an_eta_still_parses_and_does_not_borrow_the_rate() {
        let line = "[02:53:50] [Server thread/INFO]: [Chunky] Task running for minecraft:overworld. Processed: 2 chunks (0.00%), Rate: 11.4 cps, Current: 1, 4";
        let p = parse_running(line).expect("parsed");
        assert_eq!(p.processed, 2);
        assert_eq!(p.eta, None);
        assert_eq!(p.cps, Some(11.4));
    }

    #[test]
    fn a_finished_line_yields_the_totals() {
        assert_eq!(parse_finished(FINISHED), Some((22801, Duration::from_secs(42))));
        // A long run: 28m56s from the beta log.
        let beta = "[20:38:54] [Server thread/INFO]: [Chunky] Task finished for minecraft:overworld. Processed: 1050625 chunks (100.00%), Total time: 0:28:56";
        assert_eq!(parse_finished(beta), Some((1_050_625, Duration::from_secs(28 * 60 + 56))));
    }

    #[test]
    fn the_two_line_kinds_do_not_answer_for_each_other() {
        assert!(parse_running(FINISHED).is_none());
        assert!(parse_finished(RUNNING).is_none());
        assert!(parse_running("[Server thread/INFO]: Done (12.3s)! For help, type \"help\"").is_none());
        assert!(parse_running("").is_none());
    }

    /// Real content, copied from `worlds/alpha/config/chunky/tasks/`.
    #[test]
    fn a_task_file_parses_and_becomes_a_rectangle() {
        let dir = std::env::temp_dir().join(format!("mcrender-task-{}", std::process::id()));
        let sub = dir.join("config/chunky/tasks/minecraft");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(
            sub.join("overworld.properties"),
            "world=minecraft:overworld\ncancelled=true\ncenter-x=0.0\ncenter-z=0.0\n\
             radius=1200.0\nshape=square\npattern=region\nchunks=22756\ntime=42144\n",
        )
        .unwrap();

        let t = read_task(&dir).expect("parsed");
        assert_eq!(t.world, "minecraft:overworld");
        assert_eq!(t.radius, 1200.0);
        assert_eq!(t.shape, "square");
        assert_eq!(t.chunks, 22756);
        // Both shipped worlds record `cancelled=true` and both are complete, so
        // this must stay a fact rather than becoming a warning.
        assert!(t.cancelled);
        assert_eq!(t.bounds(), [-1200, -1200, 1200, 1200]);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_save_with_no_task_file_is_none_rather_than_an_error() {
        assert!(read_task(Path::new("/nonexistent-mcrender-outdir")).is_none());
    }

    /// Against the whole of a real log, not two lines lifted out of it: a parser
    /// that handles the examples and chokes on the rest is a parser that shows a
    /// frozen progress bar. Skipped when no world has been generated.
    #[test]
    fn every_chunky_line_in_a_real_log_parses() {
        let Some(log) = ["../../worlds/alpha/pregen.log", "../../worlds/beta/pregen.log"]
            .iter()
            .map(Path::new)
            .find(|p| p.is_file())
        else {
            eprintln!("skipping: no pregen log (run scripts/pregen.sh)");
            return;
        };
        let text = std::fs::read_to_string(log).unwrap();

        let (mut running, mut finished, mut last) = (0usize, 0usize, 0.0f32);
        for line in text.lines() {
            if line.contains("[Chunky] Task running") {
                let p = parse_running(line)
                    .unwrap_or_else(|| panic!("failed to parse: {line}"));
                // Chunky counts up, so a parser reading the wrong field would
                // show percentages that jump around.
                assert!(p.percent >= last - 0.01, "percent went backwards: {line}");
                last = p.percent;
                running += 1;
            }
            if line.contains("[Chunky] Task finished") {
                let (n, _) = parse_finished(line)
                    .unwrap_or_else(|| panic!("failed to parse: {line}"));
                assert!(n > 0);
                finished += 1;
            }
        }
        assert!(running > 5, "only {running} progress lines in {}", log.display());
        assert_eq!(finished, 1, "expected exactly one completion line");
        // Chunky's last poll lands before the task ends, so the running lines
        // stop short of 100% -- alpha's stop at 98.58%. Only the `finished` line
        // ever says 100, which is why the bar is completed from that and not
        // from waiting for a progress line that never comes.
        assert!(last > 90.0, "progress only reached {last}%");
    }
}
