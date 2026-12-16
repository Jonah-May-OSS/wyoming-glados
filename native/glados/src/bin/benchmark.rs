//! Benchmark the GLaDOS voice through the same Wyoming TCP endpoint as clients.

use anyhow::{bail, ensure, Context, Result};
use clap::Parser;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Barrier;
use std::time::{Duration, Instant};
use wyoming_wire::Event;

const RATE: u32 = 22_050;
const PROMPTS: [(&str, &str); 5] = [
    ("short", "Yes."),
    ("command", "The living room lights are on."),
    ("numbers", "The temperature is 72 degrees and the humidity is 45 percent."),
    ("multi", "Your timer has finished. Please check the oven before you leave."),
    ("long", "When you leave the house this morning, remember to close the windows in the kitchen, turn off the lights in the hallway, pick up the blue notebook from the table, and take an umbrella because the weather forecast says it will rain all afternoon."),
];

#[derive(Parser)]
#[command(about = "Measure first PCM and completion on a running Wyoming GLaDOS server")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 10201)]
    port: u16,
    /// Timed requests per prompt.
    #[arg(long, default_value = "30")]
    runs: NonZeroUsize,
    /// Untimed requests per prompt.
    #[arg(long, default_value_t = 5)]
    warmup: usize,
    /// Write plain and streamed WAV pairs to a new directory instead of timing.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Captures per prompt and mode with --capture or --check.
    #[arg(long, default_value = "3")]
    repeats: NonZeroUsize,
    /// Check discovery, five prompts in both modes, clipping and simultaneous clients.
    #[arg(long)]
    check: bool,
}

fn connect(addresses: &[SocketAddr], deadline: Instant) -> Result<TcpStream> {
    let mut last_error = None;
    for addr in addresses {
        let timeout = deadline
            .checked_duration_since(Instant::now())
            .context("connection timed out")?;
        match TcpStream::connect_timeout(addr, timeout) {
            Ok(stream) => {
                stream.set_nodelay(true)?;
                stream.set_write_timeout(Some(timeout))?;
                stream.set_read_timeout(Some(Duration::from_millis(250)))?;
                return Ok(stream);
            }
            Err(e) => last_error = Some(e),
        }
    }
    Err(last_error.context("no TCP addresses for host")?).context("connect to Wyoming server")
}

// Check the deadline between reads even if a peer is dribbling out one frame.
// The socket timeout also wakes a request that has received no bytes at all.
struct TimedReader<'a> {
    socket: &'a TcpStream,
    deadline: Instant,
}

impl Read for TimedReader<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        while Instant::now() < self.deadline {
            match self.socket.read(bytes) {
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) =>
                {
                    continue
                }
                result => return result,
            }
        }
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "Wyoming response timed out",
        ))
    }
}

fn send(writer: &mut impl Write, kind: &str, data: Value) -> Result<()> {
    Ok(Event::new(kind, data, vec![]).write(writer)?)
}

fn send_request(socket: &TcpStream, text: &str, stream: bool) -> Result<()> {
    let mut writer = BufWriter::new(socket);
    if stream {
        send(&mut writer, "synthesize-start", json!({}))?;
        for word in text.split_whitespace() {
            send(
                &mut writer,
                "synthesize-chunk",
                json!({"text": format!("{word} ")}),
            )?;
        }
        send(&mut writer, "synthesize-stop", json!({}))
    } else {
        send(&mut writer, "synthesize", json!({"text": text}))
    }
}

fn next(reader: &mut impl io::BufRead) -> Result<Event> {
    let event =
        Event::read(reader)?.context("Wyoming connection closed before response completed")?;
    ensure!(
        event.kind != "error",
        "server returned error: {}",
        event.data
    );
    Ok(event)
}

fn verify_format(event: &Event) -> Result<()> {
    let fmt = &event.data;
    ensure!(
        fmt["rate"] == RATE && fmt["width"] == 2 && fmt["channels"] == 1,
        "{} carries unexpected PCM format {}",
        event.kind,
        fmt
    );
    Ok(())
}

struct Recording {
    first_ms: f64,
    total_ms: f64,
    pcm: Vec<u8>,
}

impl Recording {
    fn seconds(&self) -> f64 {
        self.pcm.len() as f64 / (RATE as f64 * 2.0)
    }

    fn clipped(&self) -> usize {
        let (frames, _) = self.pcm.as_chunks::<2>();
        frames
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .filter(|sample| sample.unsigned_abs() >= i16::MAX as u16)
            .count()
    }
}

fn receive(reader: &mut impl io::BufRead, start: Instant, stream: bool) -> Result<Recording> {
    let mut started = false;
    let mut first = None;
    let mut pcm = vec![];
    loop {
        let response = next(reader)?;
        match response.kind.as_str() {
            "audio-start" => {
                ensure!(!started, "duplicate audio-start");
                verify_format(&response)?;
                started = true;
            }
            "audio-chunk" => {
                ensure!(started, "audio-chunk before audio-start");
                verify_format(&response)?;
                ensure!(
                    response.payload.len() % 2 == 0,
                    "incomplete 16-bit PCM sample"
                );
                if !response.payload.is_empty() {
                    first.get_or_insert_with(Instant::now);
                }
                pcm.extend(response.payload);
            }
            "audio-stop" => {
                let end = Instant::now();
                ensure!(started, "audio-stop before audio-start");
                if stream {
                    ensure!(
                        next(reader)?.kind == "synthesize-stopped",
                        "missing synthesize-stopped after audio-stop"
                    );
                }
                let first = first.context("missing nonempty audio-chunk")?;
                ensure!(pcm.iter().any(|b| *b != 0), "silent PCM");
                return Ok(Recording {
                    first_ms: (first - start).as_secs_f64() * 1000.0,
                    total_ms: (end - start).as_secs_f64() * 1000.0,
                    pcm,
                });
            }
            other => bail!("unexpected Wyoming event {other}"),
        }
    }
}

fn measure(
    addresses: &[SocketAddr],
    text: &str,
    stream: bool,
    timeout_secs: u64,
) -> Result<Recording> {
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let socket = connect(addresses, deadline)?;
    let mut reader = BufReader::new(TimedReader {
        socket: &socket,
        deadline,
    });
    let start = Instant::now();
    send_request(&socket, text, stream)?;
    receive(&mut reader, start, stream)
}

fn describe(addresses: &[SocketAddr]) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(30);
    let socket = connect(addresses, deadline)?;
    send(&mut BufWriter::new(&socket), "describe", json!({}))?;
    let info = next(&mut BufReader::new(TimedReader {
        socket: &socket,
        deadline,
    }))?;
    ensure!(info.kind == "info", "describe returned {}", info.kind);
    let programs = info.data["tts"]
        .as_array()
        .context("info missing tts list")?;
    ensure!(
        programs.iter().any(|p| p["installed"] == true
            && p["supports_synthesize_streaming"] == true
            && p["voices"].as_array().is_some_and(|v| v.iter().any(
                |v| v["installed"] == true && v["name"].as_str().is_some_and(|s| !s.is_empty())
            ))),
        "no installed TTS voice with streaming enabled"
    );
    Ok(())
}

fn write_wav(path: &Path, pcm: &[u8]) -> Result<()> {
    let length = u32::try_from(pcm.len())?;
    let riff_length = length
        .checked_add(36)
        .context("audio exceeds RIFF WAV size")?;
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(b"RIFF")?;
    out.write_all(&riff_length.to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&16_u32.to_le_bytes())?;
    out.write_all(&1_u16.to_le_bytes())?; // PCM
    out.write_all(&1_u16.to_le_bytes())?; // mono
    out.write_all(&RATE.to_le_bytes())?;
    out.write_all(&(RATE * 2).to_le_bytes())?;
    out.write_all(&2_u16.to_le_bytes())?; // block alignment
    out.write_all(&16_u16.to_le_bytes())?;
    out.write_all(b"data")?;
    out.write_all(&length.to_le_bytes())?;
    out.write_all(pcm)?;
    Ok(out.flush()?)
}

fn captures(args: &Args, addresses: &[SocketAddr]) -> Result<()> {
    if args.check {
        describe(addresses)?;
    }
    if let Some(folder) = &args.capture {
        if let Some(parent) = folder.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(folder)
            .with_context(|| format!("create a new capture directory {}", folder.display()))?;
    }
    for (name, text) in PROMPTS {
        for (mode, stream) in [("plain", false), ("stream", true)] {
            for index in 0..args.repeats.get() {
                let audio = measure(addresses, text, stream, 60)
                    .with_context(|| format!("{name}-{mode}-{index}"))?;
                let file = format!("{name}-{mode}-{index}.wav");
                let clipped = audio.clipped();
                if let Some(folder) = &args.capture {
                    write_wav(&folder.join(&file), &audio.pcm)?;
                }
                let mut row = json!({"text": text, "seconds": audio.seconds(), "clipped": clipped});
                if args.capture.is_some() {
                    row["file"] = json!(file);
                } else {
                    row["prompt"] = json!(name);
                    row["mode"] = json!(mode);
                    row["repeat"] = json!(index);
                }
                println!("{row}");
                ensure!(
                    !args.check || clipped == 0,
                    "{file} contains {clipped} full-scale samples"
                );
            }
        }
    }
    if args.check {
        let start = Barrier::new(2);
        std::thread::scope(|scope| -> Result<()> {
            let jobs = [(0, true), (1, false)].map(|(i, stream)| {
                let start = &start;
                scope.spawn(move || -> Result<()> {
                    start.wait();
                    let audio = measure(addresses, PROMPTS[i].1, stream, 60)?;
                    ensure!(
                        audio.clipped() == 0,
                        "full-scale sample from concurrent request"
                    );
                    Ok(())
                })
            });
            for job in jobs {
                job.join()
                    .map_err(|_| anyhow::anyhow!("concurrent client panicked"))??;
            }
            Ok(())
        })?;
        println!(
            "{}",
            json!({"check": "concurrent_clients", "clients": 2, "passed": true})
        );
    }
    Ok(())
}

// Linear interpolation, matching numpy.percentile's default.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let i = (sorted.len() - 1) as f64 * q;
    let low = sorted[i.floor() as usize];
    low + (sorted[i.ceil() as usize] - low) * i.fract()
}

fn timing(args: &Args, addresses: &[SocketAddr]) -> Result<()> {
    for &(name, text) in &PROMPTS[..4] {
        for _ in 0..args.warmup {
            measure(addresses, text, false, 30).with_context(|| format!("{name} warmup"))?;
        }
        let mut first = Vec::new();
        let mut total = Vec::new();
        let mut duration = Vec::new();
        for _ in 0..args.runs.get() {
            let recording =
                measure(addresses, text, false, 30).with_context(|| format!("{name} run"))?;
            first.push(recording.first_ms);
            total.push(recording.total_ms);
            duration.push(recording.seconds());
        }
        for series in [&mut first, &mut total, &mut duration] {
            series.sort_by(f64::total_cmp);
        }
        println!(
            "{}",
            json!({
                "prompt":name, "runs":args.runs.get(),
                "first_pcm_ms_p50":percentile(&first, 0.5), "first_pcm_ms_p95":percentile(&first, 0.95),
                "complete_ms_p50":percentile(&total, 0.5), "complete_ms_p95":percentile(&total, 0.95),
                "audio_seconds_p50":percentile(&duration, 0.5),
            })
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let addresses: Vec<_> = (args.host.as_str(), args.port).to_socket_addrs()?.collect();
    if args.check || args.capture.is_some() {
        captures(&args, &addresses)
    } else {
        timing(&args, &addresses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio(kind: &str, bytes: &[u8]) -> Event {
        Event::new(
            kind,
            json!({"rate": RATE, "width": 2, "channels": 1}),
            bytes.to_vec(),
        )
    }

    fn parse(events: &[Event], stream: bool) -> Result<Recording> {
        let mut bytes = Vec::new();
        for event in events {
            event.write(&mut bytes)?;
        }
        receive(&mut bytes.as_slice(), Instant::now(), stream)
    }

    #[test]
    fn errors_and_invalid_framing_fail_acceptance() {
        let start = audio("audio-start", &[]);
        let chunk = audio("audio-chunk", &[1, 2]);
        let stop = audio("audio-stop", &[]);
        let error = Event::new("error", json!({"text": "engine failed"}), vec![]);
        let wrong_rate = Event::new(
            "audio-chunk",
            json!({"rate": 16000, "width": 2, "channels": 1}),
            vec![1, 2],
        );
        for sequence in [
            vec![chunk.clone()],
            vec![start.clone(), start.clone()],
            vec![start.clone(), wrong_rate],
            vec![start.clone(), audio("audio-chunk", &[7])],
            vec![start.clone(), audio("audio-chunk", &[0, 0]), stop.clone()],
            vec![start.clone(), stop.clone()],
            vec![start.clone(), chunk.clone(), error],
        ] {
            assert!(parse(&sequence, false).is_err());
        }
        assert!(parse(&[start, chunk, stop], true).is_err());
    }

    #[test]
    fn validates_streamed_pcm_and_counts_both_full_scale_limits() {
        let data: Vec<u8> = [i16::MIN, -32767, -32766, 32766, 32767]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let recording = parse(
            &[
                audio("audio-start", &[]),
                audio("audio-chunk", &data),
                audio("audio-stop", &[]),
                Event::new("synthesize-stopped", json!({}), vec![]),
            ],
            true,
        )
        .unwrap();
        assert_eq!(recording.pcm, data);
        assert_eq!(recording.clipped(), 3);
        assert_eq!(recording.seconds(), 5.0 / RATE as f64);
        assert!(recording.first_ms <= recording.total_ms);
    }

    #[test]
    fn percentiles_match_numpy_linear_interpolation() {
        assert_eq!(percentile(&[1.0, 3.0], 0.5), 2.0);
        assert_eq!(percentile(&[0.0, 20.0], 0.95), 19.0);
        assert_eq!(percentile(&[4.0], 0.95), 4.0);
    }
}
