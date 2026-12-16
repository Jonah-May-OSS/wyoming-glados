mod server;
use clap::Parser;
use glados_native::{cache, engine::Engine, front::Front};
use std::{
    path::PathBuf,
    sync::{mpsc, Arc},
    thread,
    time::Instant,
};

#[derive(Parser)]
#[command(version=include_str!("../../../VERSION").trim(),about="Serve a prepared GLaDOS voice over Wyoming")]
struct Args {
    #[arg(long, default_value = "tcp://0.0.0.0:10201")]
    uri: String,
    #[arg(long, env = "MODELS_DIR")]
    models_dir: Option<PathBuf>,
    #[arg(long, env = "VOICE_NAME", default_value = "glados")]
    voice_name: String,
    #[arg(long, env = "SPEAKER")]
    speaker: Option<String>,
    #[arg(long,env="STREAMING",default_value_t=true,action=clap::ArgAction::Set,num_args=0..=1,default_missing_value="true",value_parser=clap::builder::BoolishValueParser::new())]
    streaming: bool,
    #[arg(long)]
    samples_per_chunk: Option<std::num::NonZeroUsize>,
    #[arg(long,env="DEBUG",value_parser=clap::builder::BoolishValueParser::new())]
    debug: bool,
    /// Accepted for existing deployments. Serving always requires verified engines.
    #[arg(long)]
    prepared_only: bool,
}

struct Job {
    text: String,
    output: mpsc::SyncSender<Result<Vec<u8>, String>>,
}

fn initialize(
    models: PathBuf,
    voice: &str,
    speaker: Option<&str>,
) -> Result<(Front, Engine), String> {
    let dir = cache::directory(&models, voice)?;
    let plans =
        cache::verified(&dir).map_err(|e| format!("{e}. Run the matching builder first."))?;
    let mut front = Front::load(&models.join(format!("{voice}.onnx.json")), speaker)?;
    eprintln!(
        "Loading verified plans for {voice}, speaker id {}",
        front.speaker_id
    );
    let mut engine = Engine::open(&plans)?;
    front.warmup(|ids, len, scales, sid| engine.infer(ids, len, scales, sid))?;
    Ok((front, engine))
}

fn main() -> Result<(), String> {
    let start = Instant::now();
    let args = Args::parse();
    let models = args
        .models_dir
        .or_else(|| std::env::var_os("MODEL_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/usr/src/models"));
    let (jobs, requests) = mpsc::sync_channel::<Job>(8);
    let (ready, status) = mpsc::sync_channel(1);
    let voice = args.voice_name.clone();
    // eSpeak and the CUDA contexts stay on one thread for their entire lifetime.
    thread::Builder::new()
        .name("synthesis".into())
        .spawn(move || {
            let (mut front, mut engine) = match initialize(
                models,
                &voice,
                args.speaker.as_deref().filter(|v| !v.is_empty()),
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    let _ = ready.send(Err(e));
                    return;
                }
            };
            if ready.send(Ok(front.sample_rate)).is_err() {
                return;
            }
            drop(ready);
            for Job { text, output } in requests {
                let then = Instant::now();
                if let Err(e) = front.synthesize(
                    &text,
                    1.0,
                    |ids, len, scales, sid| engine.infer(ids, len, scales, sid),
                    |pcm| {
                        output
                            .send(Ok(pcm))
                            .map_err(|_| "client disconnected".into())
                    },
                ) {
                    let _ = output.send(Err(e));
                }
                if args.debug {
                    eprintln!("synthesis took {:?}", then.elapsed());
                }
            }
        })
        .map_err(|e| e.to_string())?;
    let rate = status
        .recv()
        .map_err(|_| "synthesis worker exited during startup")??;
    let synth: server::Synth = Arc::new(move |text| {
        let (output, pcm) = mpsc::sync_channel(4);
        jobs.send(Job { text, output })
            .map_err(|_| "synthesis worker unavailable")?;
        Ok(pcm)
    });
    eprintln!("Voice ready in {:?} on {}", start.elapsed(), args.uri);
    server::serve(
        &args.uri,
        &args.voice_name,
        args.streaming,
        include_str!("../../../VERSION").trim(),
        rate,
        args.samples_per_chunk.map(Into::into),
        synth,
    )
}
