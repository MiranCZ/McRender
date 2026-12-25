//! Driving `mcrender pregen` from the launcher and reading what it is doing.
//!
//! The work itself is in [`crate::server`]. It runs as a second copy of this
//! program rather than on a thread, so that closing the window does not abandon
//! a server halfway through a world: the child sees it through and shuts it
//! down either way.
//!
//! Progress comes out of `pregen.log`, which Chunky writes once a second and
//! which already carries everything a progress bar wants -- percentage, ETA,
//! rate -- and rather more than the command itself prints. `--pumpkin` runs no
//! server and so has no Chunky; it writes the same lines under its own name.

use anyhow::{Context, Result};
use std::{
    ffi::OsString,
    io::{Read, Seek, SeekFrom, Write},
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
    if !by_a_generator(line, "Task running") {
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
    if !by_a_generator(line, "Task finished") {
        return None;
    }
    let processed = count(field(line, "Processed:")?)?;
    let total = parse_clock(field(line, "Total time:")?.trim())?;
    Some((processed, total))
}

fn by_a_generator(line: &str, what: &str) -> bool {
    ["[Chunky] ", "[Pumpkin] "].iter().any(|g| {
        line.split_once(g).is_some_and(|(_, rest)| rest.starts_with(what))
    })
}

impl Progress {
    /// Where `done` of `total` chunks after `elapsed` puts a run.
    pub fn of(done: usize, total: usize, elapsed: Duration) -> Self {
        let rate = done as f32 / elapsed.as_secs_f32().max(1e-3);
        let left = (total - done) as f32 / rate.max(1e-3);
        Self {
            processed: done as u64,
            percent: 100.0 * done as f32 / total as f32,
            eta: Some(Duration::from_secs_f32(left)),
            cps: Some(rate),
            current: None,
        }
    }

    /// As the log line [`parse_running`] reads.
    pub fn line(&self) -> String {
        format!(
            "[Pumpkin] Task running for minecraft:overworld. Processed: {} chunks ({:.2}%), ETA: {}, Rate: {:.1} cps",
            self.processed,
            self.percent,
            clock(self.eta.unwrap_or_default()),
            self.cps.unwrap_or_default(),
        )
    }
}

/// The line [`parse_finished`] reads.
pub fn finished_line(chunks: usize, took: Duration) -> String {
    format!(
        "[Pumpkin] Task finished for minecraft:overworld. Processed: {chunks} chunks (100.00%), Total time: {}",
        clock(took)
    )
}

/// The inverse of [`parse_clock`].
fn clock(d: Duration) -> String {
    let s = d.as_secs();
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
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
    /// Made by `--pumpkin` rather than by Minecraft's own server.
    pub pumpkin: bool,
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

/// Where `--pumpkin` records what it was asked for. It also marks the world as
/// one the real server must not be let loose on.
pub const PUMPKIN_TASK: &str = "pumpkin.properties";

/// Read [`PUMPKIN_TASK`], or else
/// `<outdir>/config/chunky/tasks/minecraft/overworld.properties`.
pub fn read_task(outdir: &Path) -> Option<Task> {
    let read = |file: &str| std::fs::read_to_string(outdir.join(file)).ok();
    let own = read(PUMPKIN_TASK);
    let pumpkin = own.is_some();
    let text = own.or_else(|| read("config/chunky/tasks/minecraft/overworld.properties"))?;
    let get = |k: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(k).and_then(|r| r.strip_prefix('=')))
            .map(str::trim)
    };
    Some(Task {
        world: get("world")?.to_string(),
        // `cancelled=true` appears on completed runs too, because
        // `stop` is issued as soon as the task finishes. It is information, not an
        // error, and nothing here should treat it as one.
        cancelled: get("cancelled") == Some("true"),
        center: [get("center-x")?.parse().ok()?, get("center-z")?.parse().ok()?],
        radius: get("radius")?.parse().ok()?,
        shape: get("shape").unwrap_or("square").to_string(),
        pattern: get("pattern").unwrap_or("region").to_string(),
        chunks: get("chunks").and_then(|v| v.parse().ok()).unwrap_or(0),
        pumpkin,
    })
}

/// What the launcher asks for when it wants a world generated.
#[derive(Clone, Debug)]
pub struct Request {
    pub seed: String,
    pub radius: u32,
    pub center: Option<[i32; 2]>,
    pub shape: String,
    /// Generate with Pumpkin instead of Minecraft's server. Squares only.
    pub pumpkin: bool,
    pub outdir: PathBuf,
}

impl Request {
    /// The command line that asks for this world.
    fn args(&self, accept_eula: bool) -> Vec<OsString> {
        let mut args: Vec<OsString> = vec!["pregen".into()];
        if let Some([x, z]) = self.center {
            args.push(format!("--center={x},{z}").into());
        }
        if self.pumpkin {
            args.push("--pumpkin".into());
        } else {
            args.push(format!("--shape={}", self.shape).into());
            if accept_eula {
                args.push("--accept-eula".into());
            }
        }
        // The seed is free text, and may start with a dash.
        args.push("--".into());
        args.push((&self.seed).into());
        args.push(self.radius.to_string().into());
        args.push((&self.outdir).into());
        args
    }
}

/// A growing log file, read forward one complete line at a time.
///
/// As bytes, because Java writes a redirected log in the system's code page: on
/// a Windows that is not set to English one accented letter is not UTF-8, and
/// insisting that it were would stop the progress at that line for good.
pub struct Log {
    path: PathBuf,
    /// Where the last read stopped.
    offset: u64,
    /// The unterminated remainder of the last read.
    tail: Vec<u8>,
}

impl Log {
    pub fn new(path: PathBuf) -> Self {
        Self { path, offset: 0, tail: Vec::new() }
    }

    /// Every line completed since the last call.
    pub fn lines(&mut self) -> Vec<String> {
        let Ok(mut f) = std::fs::File::open(&self.path) else { return Vec::new() };
        // A log that shrank was restarted, so start over rather than seeking
        // past the end of a fresh one.
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len < self.offset {
            self.offset = 0;
            self.tail.clear();
        }
        if f.seek(SeekFrom::Start(self.offset)).is_err() {
            return Vec::new();
        }
        self.offset += f.read_to_end(&mut self.tail).unwrap_or(0) as u64;
        let Some(end) = self.tail.iter().rposition(|&b| b == b'\n') else { return Vec::new() };
        let done: Vec<u8> = self.tail.drain(..=end).collect();
        String::from_utf8_lossy(&done).lines().map(str::to_string).collect()
    }
}

/// A running `mcrender pregen`, and everything read back out of it.
pub struct Run {
    child: Child,
    log: Log,
    polled: Instant,
    pub outdir: PathBuf,
    pub progress: Option<Progress>,
    pub finished: Option<(u64, Duration)>,
    pub note: String,
    /// Asked to stop, which takes a while and has to stay on screen while it does.
    stopping: bool,
    /// Whether there is a server to talk about.
    pumpkin: bool,
    pub started: Instant,
}

/// How often the log is re-read. Chunky writes once a second, so anything
/// faster is syscalls for nothing.
const POLL: Duration = Duration::from_millis(700);

/// This program, to run again.
///
/// Linux gives a binary that was rebuilt while running a name that no longer
/// exists, which would break the button for anyone working on this; the link in
/// `/proc` still leads to it.
fn this_program() -> std::io::Result<PathBuf> {
    if cfg!(target_os = "linux") {
        return Ok("/proc/self/exe".into());
    }
    std::env::current_exe()
}

impl Run {
    /// Start generating.
    ///
    /// `accept_eula` is passed through only when the user has actually ticked
    /// the box; without it the command refuses non-interactively, which is the
    /// behaviour that makes acceptance a distinct act rather than a default.
    pub fn spawn(req: &Request, accept_eula: bool) -> Result<Self> {
        std::fs::create_dir_all(&req.outdir)
            .with_context(|| format!("creating {}", req.outdir.display()))?;
        // The last run's log would otherwise be read as this one's until the
        // server is up, and a finished one says "finished".
        let log = req.outdir.join("pregen.log");
        std::fs::write(&log, "").with_context(|| format!("creating {}", log.display()))?;

        // Redirected to a file rather than piped: an unread pipe fills and
        // blocks the child, and this way the whole transcript is on disk where
        // a user can read it after the fact.
        let out = req.outdir.join("pregen.out");
        let f = std::fs::File::create(&out)
            .with_context(|| format!("creating {}", out.display()))?;
        let err = f.try_clone()?;

        let child = Command::new(this_program()?)
            .args(req.args(accept_eula))
            .stdin(Stdio::piped())
            .stdout(Stdio::from(f))
            .stderr(Stdio::from(err))
            .spawn()
            .context("starting the generator")?;
        Ok(Self {
            child,
            log: Log::new(log),
            polled: Instant::now() - POLL,
            outdir: req.outdir.clone(),
            progress: None,
            finished: None,
            note: if req.pumpkin { "generating…" } else { "starting the server…" }.into(),
            stopping: false,
            pumpkin: req.pumpkin,
            started: Instant::now(),
        })
    }

    /// Read whatever the log has gained. Returns false once the command has
    /// exited.
    pub fn poll(&mut self) -> bool {
        let running = !matches!(self.child.try_wait(), Ok(Some(_)));
        // Once more after it has gone, or the line that says it finished is lost
        // when it exits between two polls.
        if !running || self.polled.elapsed() >= POLL {
            self.polled = Instant::now();
            self.read_log();
        }
        running
    }

    fn read_log(&mut self) {
        for line in self.log.lines() {
            let note = if let Some(p) = parse_running(&line) {
                self.progress = Some(p);
                "generating"
            } else if let Some(f) = parse_finished(&line) {
                self.finished = Some(f);
                if self.pumpkin { "done" } else { "done — stopping the server" }
            } else if self.progress.is_none()
                && (line.contains("For help, type") || line.contains("Done ("))
            {
                "server up, starting Chunky…"
            } else {
                continue;
            };
            if !self.stopping {
                self.note = note.into();
            }
        }
    }

    /// Ask the server to stop cleanly.
    ///
    /// Asked, never killed. A hard kill of the server can leave a torn region
    /// file, because it runs with `sync-chunk-writes=false`; a hard kill of the
    /// command would leave the server running with nobody to stop it.
    pub fn stop(&mut self) {
        self.stopping = true;
        self.note = if self.pumpkin {
            "stopping after the current band…"
        } else {
            "stopping the server…"
        }
        .into();
        if let Some(stdin) = self.child.stdin.as_mut() {
            let _ = writeln!(stdin, "{}", crate::server::STOP).and_then(|()| stdin.flush());
        }
    }

    /// Why it failed, in its own words, for a run that has exited.
    pub fn error(&self) -> Option<String> {
        let out = std::fs::read(self.outdir.join("pregen.out")).ok()?;
        last_error(&String::from_utf8_lossy(&out))
    }
}

/// The error a transcript ends with. `main` returns it, so it is printed as
/// `Error: …` with any causes on the lines below.
fn last_error(transcript: &str) -> Option<String> {
    let (_, text) = transcript.rsplit_once("Error: ")?;
    Some(text.split_whitespace().collect::<Vec<_>>().join(" ").replace(" Caused by: ", ": "))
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

    /// What the launcher asks for has to be what the command understands,
    /// including a Windows path and a seed that looks like a flag.
    #[test]
    fn a_request_survives_the_command_line() {
        use clap::Parser;
        let req = Request {
            seed: "-5".into(),
            radius: 1024,
            center: Some([-3600, 2100]),
            shape: "circle".into(),
            pumpkin: false,
            outdir: r"C:\Users\Jan Novák\worlds\new world".into(),
        };
        let argv = std::iter::once("mcrender".into()).chain(req.args(true));
        let cli = crate::Cli::try_parse_from(argv).unwrap_or_else(|e| panic!("{e}"));
        let Some(crate::Cmd::Pregen { seed, radius, center, shape, outdir, accept_eula, .. }) =
            cli.cmd
        else {
            panic!("not a pregen command")
        };
        assert_eq!((seed, radius, shape), (req.seed.clone(), 1024, req.shape.clone()));
        assert_eq!(center.as_deref(), Some("-3600,2100"));
        assert_eq!(outdir.as_deref(), Some(req.outdir.as_path()));
        assert!(accept_eula);
        // Neither a shape nor an answer about the EULA goes to Pumpkin, which
        // has no use for them and refuses the first.
        let quick = Request { pumpkin: true, ..req.clone() };
        let argv = std::iter::once("mcrender".into()).chain(quick.args(true));
        let cli = crate::Cli::try_parse_from(argv).unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(cli.cmd, Some(crate::Cmd::Pregen { pumpkin: true, accept_eula: false, .. })));
        // Never on its own account.
        assert!(!req.args(false).iter().any(|a| a == "--accept-eula"));
    }

    #[test]
    fn pumpkins_progress_reads_back_like_chunkys() {
        let p = Progress::of(1500, 6000, Duration::from_secs(3));
        assert_eq!(parse_running(&p.line()), Some(p));
        assert_eq!((p.percent, p.eta), (25.0, Some(Duration::from_secs(9))));
        let took = Duration::from_secs(3725);
        assert_eq!(parse_finished(&finished_line(6000, took)), Some((6000, took)));
        assert!(parse_running(&finished_line(6000, took)).is_none());
    }

    /// Java on a Czech Windows writes its log in code page 1250, and a line can
    /// be half written when it is read.
    #[test]
    fn a_log_that_is_not_utf8_is_still_read_to_the_end() {
        let path = std::env::temp_dir().join(format!("mcrender-log-{}", std::process::id()));
        std::fs::write(&path, b"cesta: C:\\Users\\Milo\x9a\r\n").unwrap();
        let mut log = Log::new(path.clone());
        assert_eq!(log.lines().len(), 1);
        assert!(log.lines().is_empty());

        let (a, b) = RUNNING.split_at(90);
        let append = |s: &str| {
            let mut f = std::fs::File::options().append(true).open(&path).unwrap();
            f.write_all(s.as_bytes()).unwrap();
        };
        append(a);
        assert!(log.lines().is_empty(), "half a line is not a line");
        append(&format!("{b}\r\n"));
        let lines = log.lines();
        assert_eq!(lines, [RUNNING]);
        assert!(parse_running(&lines[0]).is_some());

        // A new run truncates it.
        std::fs::write(&path, "fresh\n").unwrap();
        assert_eq!(log.lines(), ["fresh"]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn the_error_shown_is_the_last_one_with_its_causes() {
        let out = ":: java x\r\nError: downloading y failed\r\n\r\nCaused by:\r\n    no network\r\n";
        assert_eq!(last_error(out).as_deref(), Some("downloading y failed: no network"));
        assert_eq!(last_error(":: world at x\n"), None);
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
            eprintln!("skipping: no pregen log (run `mcrender pregen`)");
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
