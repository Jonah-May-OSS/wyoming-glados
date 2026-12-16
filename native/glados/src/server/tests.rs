use super::*;
use std::net::{Shutdown, TcpStream};

fn test_server(streaming: bool, samples: Option<usize>, synth: Synth) -> Arc<Server> {
    Arc::new(Server::new(
        "test-voice",
        streaming,
        "3.0",
        16000,
        samples,
        synth,
    ))
}

fn pcm(items: impl IntoIterator<Item = Result<Vec<u8>, String>>) -> Sentence {
    let (tx, rx) = mpsc::channel();
    for item in items {
        tx.send(item).unwrap();
    }
    Ok(rx)
}

struct Client {
    reader: BufReader<TcpStream>,
    socket: TcpStream,
    handler: JoinHandle<io::Result<()>>,
}

impl Client {
    fn new(server: Arc<Server>) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let handler = thread::spawn(move || {
            let socket = listener.accept()?.0;
            server.connection(BufReader::new(socket.try_clone()?), socket)
        });
        Self {
            reader: BufReader::new(socket.try_clone().unwrap()),
            socket,
            handler,
        }
    }

    fn send(&mut self, kind: &str, data: Value) {
        event(kind, data).write(&mut self.socket).unwrap();
    }

    fn next(&mut self, kind: &str) -> Event {
        let response = Event::read(&mut self.reader).unwrap().unwrap();
        assert_eq!(response.kind, kind);
        response
    }

    fn disconnect(self) -> io::Result<()> {
        self.socket.shutdown(Shutdown::Both).unwrap();
        self.handler.join().unwrap()
    }
}

#[test]
fn describe_and_synthesize_share_a_persistent_connection() {
    let data: Vec<u8> = (0..=255).cycle().take(1024 * 2 + 4096 * 2 + 34).collect();
    let buffer = data.clone();
    let synth = Arc::new(move |text: String| {
        assert_eq!(text, "Hello");
        pcm([Ok(buffer.clone()), Ok(buffer.clone())])
    });
    let mut client = Client::new(test_server(false, None, synth));
    client.send("describe", json!({}));
    let program = client.next("info").data["tts"][0].clone();
    assert_eq!(program["supports_synthesize_streaming"], false);
    assert_eq!(program["version"], "3.0");
    assert_eq!(program["voices"][0]["name"], "test-voice");
    client.send("synthesize-start", json!({}));
    client.send("synthesize-chunk", json!({"text": "ignored."}));
    client.send("synthesize-stop", json!({}));
    for _ in 0..2 {
        client.send("synthesize", json!({"text": "**Hello**"}));
        let format = client.next("audio-start").data;
        assert_eq!(
            format,
            json!({"rate": 16000, "width": 2, "channels": 1, "timestamp": null})
        );
        for _ in 0..2 {
            let mut bytes = vec![];
            for size in [2048, 8192, 34] {
                let chunk = client.next("audio-chunk");
                assert_eq!(chunk.data, format);
                assert_eq!(chunk.payload.len(), size);
                bytes.extend(chunk.payload);
            }
            assert_eq!(bytes, data);
        }
        client.next("audio-stop");
    }
    client.disconnect().unwrap();
}

#[test]
fn streams_before_stop_and_recovers_from_a_failed_sentence() {
    let synth = Arc::new(|text: String| match text.as_str() {
        "First." => pcm([Ok(vec![1, 2, 3, 4, 5, 6])]),
        "Broken." => pcm([Err("bad sentence".into())]),
        "Tail" => pcm([Ok(vec![7, 8])]),
        _ => panic!("unexpected sentence {text:?}"),
    });
    let mut client = Client::new(test_server(true, Some(2), synth));
    client.send("synthesize-start", json!({}));
    client.send("synthesize-chunk", json!({"text": "First. "}));
    client.next("audio-start");
    assert_eq!(client.next("audio-chunk").payload, [1, 2, 3, 4]);
    assert_eq!(client.next("audio-chunk").payload, [5, 6]);
    client.send(
        "synthesize",
        json!({"text": "duplicate compatibility request"}),
    );
    client.send("synthesize-chunk", json!({"text": "Broken. *Tail*"}));
    client.send("synthesize-stop", json!({}));
    assert_eq!(
        client.next("error").data,
        json!({"text": "bad sentence", "code": "TTSProcessingError"})
    );
    client.next("audio-stop");
    client.next("audio-start");
    assert_eq!(client.next("audio-chunk").payload, [7, 8]);
    client.next("audio-stop");
    client.next("synthesize-stopped");
    client.send("synthesize-start", json!({}));
    client.send("synthesize-stop", json!({}));
    client.next("synthesize-stopped");
    client.disconnect().unwrap();
}

#[test]
fn skips_empty_pcm_and_preserves_the_connection_after_worker_errors() {
    let synth = Arc::new(|text: String| match text.as_str() {
        "empty" => pcm([Ok(vec![])]),
        "bad" => Err("worker offline".into()),
        _ => pcm([Ok(vec![0, 0]), Err("worker failed".into())]),
    });
    let mut client = Client::new(test_server(true, None, synth));
    for text in ["empty", "bad", "partial"] {
        client.send("synthesize", json!({"text": text}));
    }
    assert_eq!(client.next("error").data["text"], "worker offline");
    client.next("audio-start");
    client.next("audio-chunk");
    assert_eq!(client.next("error").data["text"], "worker failed");
    client.next("audio-stop");
    client.send("describe", json!({}));
    client.next("info");
    client.disconnect().unwrap();
}

#[test]
fn rejects_stream_chunks_without_start() {
    let mut client = Client::new(test_server(true, None, Arc::new(|_| unreachable!())));
    client.send("synthesize-chunk", json!({"text": "orphan"}));
    assert_eq!(client.next("error").data["code"], "InvalidRequest");
    assert_eq!(
        client.disconnect().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn prefetch_is_limited_to_three_sentences_and_preserves_playback_order() {
    let (jobs, pending) = mpsc::channel();
    let server = test_server(
        true,
        None,
        Arc::new(move |text| {
            let (tx, rx) = mpsc::channel();
            jobs.send((text, tx)).unwrap();
            Ok(rx)
        }),
    );
    let mut client = Client::new(server);
    client.send("synthesize-start", json!({}));
    client.send(
        "synthesize-chunk",
        json!({"text": "First. Second. Third. Fourth."}),
    );
    client.send("synthesize-stop", json!({}));
    let job = |name| {
        let (text, pcm) = pending.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(text, name);
        pcm
    };
    let first = job("First.");
    let second = job("Second.");
    let third = job("Third.");
    assert!(matches!(
        pending.recv_timeout(Duration::from_millis(50)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    for (sender, sample) in [(third, 3), (second, 2), (first, 1)] {
        sender.send(Ok(vec![sample, 0])).unwrap();
    }
    job("Fourth.").send(Ok(vec![4, 0])).unwrap();
    client.next("audio-start");
    for sample in 1..=4 {
        assert_eq!(client.next("audio-chunk").payload, [sample, 0]);
    }
    client.next("audio-stop");
    client.next("synthesize-stopped");
    client.disconnect().unwrap();
}

#[test]
fn replacement_and_disconnect_release_worker_receivers_without_blocking_other_clients() {
    let (jobs, pending) = mpsc::channel();
    let server = test_server(
        true,
        None,
        Arc::new(move |_| {
            let (tx, rx) = mpsc::channel();
            jobs.send(tx).unwrap();
            Ok(rx)
        }),
    );
    let mut first = Client::new(server.clone());
    first.send("synthesize-start", json!({}));
    first.send("synthesize-chunk", json!({"text": "Pending."}));
    let pending_audio = pending.recv_timeout(Duration::from_secs(5)).unwrap();
    let mut second = Client::new(server);
    second.send("synthesize", json!({"text": "Hello"}));
    pending
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .send(Ok(vec![1, 2]))
        .unwrap();
    second.next("audio-start");
    second.next("audio-chunk");
    second.next("audio-stop");
    second.disconnect().unwrap();

    first.send("synthesize-start", json!({}));
    first.send("describe", json!({}));
    first.next("info");
    assert!(pending_audio.send(Ok(vec![3, 4])).is_err());
    first.send("synthesize-chunk", json!({"text": "Pending again."}));
    let pending_audio = pending.recv_timeout(Duration::from_secs(5)).unwrap();
    first.disconnect().unwrap();
    assert!(pending_audio.send(Ok(vec![5, 6])).is_err());
}
