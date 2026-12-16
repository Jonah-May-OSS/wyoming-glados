//! Blocking Wyoming TTS server. Each connection reads independently while a
//! bounded pipeline drains its streaming sentences in order.

mod sentence_boundary;
#[cfg(test)]
mod tests;

use self::sentence_boundary::{remove_asterisks, Sentences};
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use wyoming_wire::Event;

type Pcm = mpsc::Receiver<Result<Vec<u8>, String>>;
type Sentence = Result<Pcm, String>;
pub type Synth = Arc<dyn Fn(String) -> Sentence + Send + Sync>;

struct Server {
    synth: Synth,
    info: Event,
    streaming: bool,
    format: Value,
    first_bytes: usize,
    rest_bytes: usize,
}

impl Server {
    fn new(
        voice: &str,
        streaming: bool,
        version: &str,
        rate: u32,
        samples: Option<usize>,
        synth: Synth,
    ) -> Self {
        let attribution = json!({
            "name": "Jonah-May-OSS",
            "url": "https://github.com/Jonah-May-OSS/wyoming-glados",
        });
        let info = json!({
            "asr": [], "handle": [], "intent": [], "wake": [], "mic": [], "snd": [],
            "tts": [{
                "name": "glados-tts", "installed": true, "version": version,
                "description": "GLaDOS VITS speech synthesis using TensorRT.",
                "attribution": attribution, "supports_synthesize_streaming": streaming,
                "voices": [{
                    "name": voice, "installed": true, "version": "2", "languages": ["en"],
                    "description": format!("GLaDOS VITS voice ({voice})"),
                    "attribution": attribution, "speakers": null,
                }]
            }]
        });
        // The largest Wyoming payload is 16 MiB, or 8 Mi mono i16 samples.
        let chunk_bytes = |default| samples.unwrap_or(default).clamp(1, 8 * 1024 * 1024) * 2;
        Self {
            synth,
            info: event("info", info),
            streaming,
            format: json!({"rate": rate, "width": 2, "channels": 1, "timestamp": null}),
            first_bytes: chunk_bytes(1024),
            rest_bytes: chunk_bytes(4096),
        }
    }

    fn connection<W: Write + Send + 'static>(
        self: &Arc<Self>,
        mut reader: impl BufRead,
        writer: W,
    ) -> io::Result<()> {
        let writer = Arc::new(Mutex::new(BufWriter::new(writer)));
        let mut sentences = Sentences::default();
        let mut stream: Option<Pipeline> = None;
        while let Some(request) = Event::read(&mut reader)? {
            let invalid = |message: &str| {
                send(&writer, &error("InvalidRequest", message))?;
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    message.to_owned(),
                ))
            };
            match request.kind.as_str() {
                "describe" => send(&writer, &self.info)?,
                "synthesize" if stream.is_none() => {
                    let Some(text) = request.data["text"].as_str() else {
                        return invalid("synthesize requires a string text field");
                    };
                    let mut audio = Audio::new(self.clone(), writer.clone());
                    audio.sentence((self.synth)(remove_asterisks(text)), None)?;
                    audio.stop()?;
                }
                "synthesize-start" if self.streaming => {
                    // Joining the previous drain on reset prevents stale audio
                    // from being interleaved with the replacement stream.
                    drop(stream.take());
                    sentences = Sentences::default();
                    stream = Some(Pipeline::start(Audio::new(self.clone(), writer.clone()))?);
                }
                "synthesize-chunk" if self.streaming => {
                    let Some(stream) = stream.as_ref() else {
                        return invalid("synthesize-chunk requires synthesize-start");
                    };
                    let Some(text) = request.data["text"].as_str() else {
                        return invalid("synthesize-chunk requires a string text field");
                    };
                    sentences.push(text, |sentence| stream.enqueue((self.synth)(sentence)))?;
                }
                "synthesize-stop" if self.streaming => {
                    let Some(stream) = stream.take() else {
                        return invalid("synthesize-stop requires synthesize-start");
                    };
                    let tail = sentences.finish();
                    if !tail.is_empty() {
                        stream.enqueue((self.synth)(tail))?;
                    }
                    stream.finish()?;
                }
                _ => {} // Includes the compatibility synthesize during a stream.
            }
        }
        Ok(())
    }
}

fn event(kind: &str, data: Value) -> Event {
    Event::new(kind, data, vec![])
}

fn error(code: &str, message: &str) -> Event {
    event("error", json!({"code": code, "text": message}))
}

type Writer<W> = Arc<Mutex<BufWriter<W>>>;

fn send<W: Write>(writer: &Writer<W>, event: &Event) -> io::Result<()> {
    let mut out = writer
        .lock()
        .map_err(|_| io::Error::other("Wyoming writer failed"))?;
    event.write(&mut *out)
}

struct Audio<W: Write> {
    server: Arc<Server>,
    writer: Writer<W>,
    started: bool,
}

impl<W: Write> Audio<W> {
    fn new(server: Arc<Server>, writer: Writer<W>) -> Self {
        Self {
            server,
            writer,
            started: false,
        }
    }

    fn stop(&mut self) -> io::Result<()> {
        if self.started {
            send(
                &self.writer,
                &event("audio-stop", json!({"timestamp": null})),
            )?;
            self.started = false;
        }
        Ok(())
    }

    fn tts_error(&mut self, message: &str) -> io::Result<()> {
        send(&self.writer, &error("TTSProcessingError", message))?;
        self.stop()
    }

    fn sentence(&mut self, sentence: Sentence, cancel: Option<&AtomicBool>) -> io::Result<()> {
        let receiver = match sentence {
            Err(message) => return self.tts_error(&message),
            Ok(pcm) => pcm,
        };
        loop {
            let item = if let Some(cancel) = cancel {
                if cancel.load(Ordering::Acquire) {
                    return Ok(());
                }
                match receiver.recv_timeout(Duration::from_millis(100)) {
                    Ok(item) => item,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                }
            } else {
                match receiver.recv() {
                    Ok(item) => item,
                    Err(_) => return Ok(()),
                }
            };
            let pcm = match item {
                Err(message) => return self.tts_error(&message),
                Ok(pcm) if pcm.is_empty() => continue,
                Ok(pcm) => pcm,
            };
            if pcm.len() % 2 != 0 {
                return self.tts_error("worker returned an incomplete PCM sample");
            }
            if !self.started {
                send(
                    &self.writer,
                    &event("audio-start", self.server.format.clone()),
                )?;
                self.started = true;
            }
            let mut remaining = pcm.as_slice();
            let mut size = self.server.first_bytes;
            while !remaining.is_empty() {
                if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Ok(());
                }
                let (chunk, rest) = remaining.split_at(size.min(remaining.len()));
                send(
                    &self.writer,
                    &Event::new("audio-chunk", self.server.format.clone(), chunk.to_vec()),
                )?;
                remaining = rest;
                size = self.server.rest_bytes;
            }
        }
    }
}

struct Pipeline {
    sentences: Option<mpsc::SyncSender<Sentence>>,
    cancelled: Arc<AtomicBool>,
    drain: Option<JoinHandle<io::Result<()>>>,
}

impl Pipeline {
    fn start<W: Write + Send + 'static>(mut audio: Audio<W>) -> io::Result<Self> {
        // One being written, one waiting, one blocked at enqueue. Applying
        // backpressure here keeps arbitrarily large streams off the GPU queue.
        let (tx, rx) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = cancelled.clone();
        let drain = thread::Builder::new()
            .name("wyoming-audio".into())
            .spawn(move || {
                for sentence in rx {
                    if flag.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    audio.sentence(sentence, Some(&flag))?;
                }
                if !flag.load(Ordering::Acquire) {
                    audio.stop()?;
                    send(&audio.writer, &event("synthesize-stopped", json!({})))?;
                }
                Ok(())
            })?;
        Ok(Self {
            sentences: Some(tx),
            cancelled,
            drain: Some(drain),
        })
    }

    fn enqueue(&self, sentence: Sentence) -> io::Result<()> {
        self.sentences
            .as_ref()
            .unwrap()
            .send(sentence)
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "Wyoming audio writer stopped"))
    }

    fn join(&mut self) -> io::Result<()> {
        drop(self.sentences.take());
        if let Some(drain) = self.drain.take() {
            drain
                .join()
                .map_err(|_| io::Error::other("Wyoming audio writer panicked"))??;
        }
        Ok(())
    }

    fn finish(mut self) -> io::Result<()> {
        self.join()
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        let _ = self.join();
    }
}

/// Start serving a prepared voice. Each call to `synth` queues text on the
/// inference worker and returns the ordered PCM stream for that request.
pub fn serve(
    uri: &str,
    voice_name: &str,
    streaming: bool,
    version: &str,
    sample_rate: u32,
    samples_per_chunk: Option<usize>,
    synth: Synth,
) -> Result<(), String> {
    let server = Arc::new(Server::new(
        voice_name,
        streaming,
        version,
        sample_rate,
        samples_per_chunk,
        synth,
    ));
    if uri == "stdio://" {
        return server
            .connection(io::stdin().lock(), io::stdout())
            .map_err(|e| e.to_string());
    }
    if let Some(address) = uri.strip_prefix("tcp://") {
        let listener = TcpListener::bind(address.trim_end_matches('/'))
            .map_err(|e| format!("bind {uri}: {e}"))?;
        eprintln!("Server started and listening on {uri}");
        return listen(server, listener.incoming(), |socket| {
            socket.set_nodelay(true)?;
            socket.set_write_timeout(Some(Duration::from_secs(30)))?;
            Ok((socket.try_clone()?, socket))
        })
        .map_err(|e| format!("{uri}: {e}"));
    }
    #[cfg(unix)]
    if let Some(path) = uri.strip_prefix("unix://") {
        use std::os::unix::fs::FileTypeExt;
        use std::os::unix::net::{UnixListener, UnixStream};
        let listener = match UnixListener::bind(path) {
            Err(e)
                if e.kind() == io::ErrorKind::AddrInUse
                    && std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket())
                    && UnixStream::connect(path)
                        .is_err_and(|e| e.kind() == io::ErrorKind::ConnectionRefused) =>
            {
                std::fs::remove_file(path).and_then(|()| UnixListener::bind(path))
            }
            result => result,
        }
        .map_err(|e| format!("bind {uri}: {e}"))?;
        eprintln!("Server started and listening on {uri}");
        return listen(server, listener.incoming(), |socket| {
            socket.set_write_timeout(Some(Duration::from_secs(30)))?;
            Ok((socket.try_clone()?, socket))
        })
        .map_err(|e| format!("{uri}: {e}"));
    }
    Err(format!("unsupported Wyoming server URI: {uri}"))
}

fn listen<S, R: Read + Send + 'static, W: Write + Send + 'static>(
    server: Arc<Server>,
    incoming: impl Iterator<Item = io::Result<S>>,
    split: impl Fn(S) -> io::Result<(R, W)>,
) -> io::Result<()> {
    for connection in incoming {
        let socket = match connection {
            Ok(socket) => socket,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted
                ) =>
            {
                continue
            }
            Err(e) => return Err(e),
        };
        let result = split(socket).and_then(|(reader, writer)| {
            let server = server.clone();
            thread::Builder::new()
                .name("wyoming-client".into())
                .spawn(move || {
                    if let Err(e) = server.connection(BufReader::new(reader), writer) {
                        eprintln!("Wyoming connection closed: {e}");
                    }
                })
        });
        if let Err(e) = result {
            eprintln!("Could not accept Wyoming connection: {e}");
        }
    }
    Ok(())
}
