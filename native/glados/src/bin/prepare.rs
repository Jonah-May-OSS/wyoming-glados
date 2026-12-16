//! One-shot preparation on the deployment GPU. The server never opens ORT.
use anyhow::{anyhow, ensure, Context, Result};
use clap::Parser;
use glados_native::{cache, front::Front};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    time::Duration,
};
use tempfile::TempDir;

#[derive(Parser)]
#[command(about = "Prepare both FP32 TensorRT engines for the GLaDOS voice")]
struct Args {
    #[arg(long, env = "MODELS_DIR", default_value = "/usr/src/models")]
    models_dir: PathBuf,
    #[arg(long, env = "VOICE_NAME", default_value = "glados")]
    voice_name: String,
    #[arg(long, env = "SPEAKER")]
    speaker: Option<String>,
    /// Use existing model and config files without contacting the release server.
    #[arg(long)]
    local: bool,
}

const RELEASE: &str =
    "https://github.com/Jonah-May-OSS/wyoming-glados/releases/download/voice-2026.11.07";
const ASSETS: [(&str, &str); 2] = [
    (
        "onnx",
        "346b765cd4611e4ee29731b7dac18bcc3801f42de1fd33b4b17a046afc4dc409",
    ),
    (
        "onnx.json",
        "5e6cb28e17fb28189f22a1e0e2d46380281de054913d14c316d917717a2ab580",
    ),
];

// Keep the previous voice pair or engine directory recoverable until every
// rename has succeeded. Both the staging area and backups live on the same FS.
fn publish(tmp: TempDir, changes: &[(PathBuf, PathBuf)]) -> Result<()> {
    let mut backups = Vec::new();
    let result: io::Result<()> = (|| {
        for (stage, dest) in changes {
            let backup = tmp.path().join(format!("previous-{}", backups.len()));
            let existed = dest.try_exists()?;
            if existed {
                fs::rename(dest, &backup)?;
            }
            backups.push((dest, existed.then_some(backup)));
            fs::rename(stage, dest)?;
        }
        Ok(())
    })();
    if let Err(error) = result {
        for (dest, backup) in backups.into_iter().rev() {
            let restored = match backup {
                Some(old) => fs::rename(old, dest),
                None if dest.exists() => fs::remove_file(dest),
                None => Ok(()),
            };
            if let Err(rollback) = restored {
                return Err(anyhow!(
                    "publish failed: {error}, rollback failed: {rollback}, backups in {}",
                    tmp.keep().display()
                ));
            }
        }
        return Err(error.into());
    }
    Ok(())
}

fn valid(path: &Path, checksum: Option<&str>) -> Result<bool> {
    if !path.try_exists()? || fs::metadata(path)?.len() < 1024 {
        return Ok(false);
    }
    match checksum {
        Some(hash) => Ok(cache::sha256(path).map_err(anyhow::Error::msg)? == hash),
        None => Ok(true),
    }
}

fn release_url(name: &str) -> String {
    let mut url = format!("{RELEASE}/");
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            url.push(char::from(b));
        } else {
            url.push_str(&format!("%{b:02X}"));
        }
    }
    url
}

fn download(agent: &ureq::Agent, url: &str, stage: &Path) -> Result<()> {
    let mut response = agent.get(url).call()?;
    let written = io::copy(
        &mut response.body_mut().as_reader(),
        &mut fs::File::create(stage)?,
    )?;
    if let Some(length) = response.headers().get("content-length") {
        if written != length.to_str()?.parse::<u64>()? {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
        }
    }
    Ok(())
}

fn transient(error: &anyhow::Error) -> bool {
    use io::ErrorKind::*;
    matches!(
        error.downcast_ref::<ureq::Error>(),
        Some(
            ureq::Error::StatusCode(408 | 429 | 500..=599)
                | ureq::Error::Io(_)
                | ureq::Error::Timeout(_)
                | ureq::Error::ConnectionFailed
                | ureq::Error::HostNotFound
        )
    ) || matches!(
        error.downcast_ref::<io::Error>().map(io::Error::kind),
        Some(ConnectionReset | ConnectionAborted | TimedOut | UnexpectedEof | BrokenPipe)
    )
}

fn fetch_voice(dir: &Path, voice: &str) -> Result<()> {
    let timeout = Some(Duration::from_secs(60));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_resolve(timeout)
        .timeout_connect(timeout)
        .timeout_recv_response(timeout)
        .timeout_per_read(timeout)
        .build()
        .into();
    let mut pending = Vec::new();
    for (suffix, hash) in ASSETS {
        let filename = format!("{voice}.{suffix}");
        let dest = dir.join(&filename);
        let url = release_url(&filename);
        let checksum = (voice == "glados").then_some(hash);
        if valid(&dest, checksum)? {
            if checksum.is_some() {
                continue;
            }
            // A custom release asset has no pinned checksum. Keep a usable
            // local copy if the host is unavailable or doesn't answer HEAD.
            let remote = agent.head(&url).call().ok().and_then(|res| {
                res.headers()
                    .get("content-length")?
                    .to_str()
                    .ok()?
                    .parse::<u64>()
                    .ok()
            });
            let local = fs::metadata(&dest)?.len();
            if remote.is_none_or(|len| len == local) {
                continue;
            }
        }
        pending.push((filename, dest, url, checksum));
    }
    if pending.is_empty() {
        return Ok(());
    }
    fs::create_dir_all(dir)?;
    let tmp = tempfile::Builder::new().prefix(".voice-").tempdir_in(dir)?;
    let mut changes = Vec::new();
    for (filename, dest, url, checksum) in pending {
        eprintln!("Downloading {filename}");
        let stage = tmp.path().join(filename);
        // Slow links can take minutes. Bound inactivity, not total transfer
        // time, and restart an interrupted sidecar without touching the voice.
        for attempt in 0..3 {
            match download(&agent, &url, &stage) {
                Ok(()) => break,
                Err(error) if attempt < 2 && transient(&error) => {
                    eprintln!("Retrying {url} after {error}");
                    std::thread::sleep(Duration::from_secs(1 << attempt));
                }
                Err(error) => return Err(error.context(format!("fetching {url}"))),
            }
        }
        ensure!(valid(&stage, checksum)?, "failed verification of {url}");
        changes.push((stage, dest));
    }
    publish(tmp, &changes)
}

// These are the explicit profiles discovered by 2.3.0 for the published
// two-partition graph. Only the CUDA Range result scales with duration.
fn shapes(phonemes: usize, frames: usize) -> String {
    format!(
        "input:1x{phonemes},input_lengths:1,\
             /Transpose_4_output_0:1x{phonemes}x192,/Transpose_2_output_0:1x{phonemes}x192,\
             /Unsqueeze_7_output_0:{phonemes}x1,/enc_p/encoder/Unsqueeze_output_0:1x1x1x{phonemes},\
             /Unsqueeze_2_output_0:1x1,/Range_output_0:{frames}"
    )
}

fn profiles() -> Value {
    json!({
        "bounds": {"phonemes": [8, 128, 512], "frames": [8, 512, 2048]},
        "profiles": {
            "trt_profile_min_shapes": shapes(8, 8),
            "trt_profile_opt_shapes": shapes(128, 512),
            "trt_profile_max_shapes": shapes(512, 2048)
        }
    })
}

type Ranges = BTreeMap<String, Vec<i64>>;

// ORT writes per-partition maps but compares each against the session-wide
// map on reload. Unify only after checking both partitions against the graph.
fn unify_profiles(stage: &Path) -> Result<()> {
    let mut files = Vec::new();
    let mut union = Ranges::new();
    for entry in fs::read_dir(stage)? {
        let path = entry?.path();
        if path.extension().is_none_or(|ext| ext != "profile") {
            continue;
        }
        let ranges: Ranges = flexbuffers::from_slice(&fs::read(&path)?)?;
        ensure!(!ranges.is_empty(), "empty TensorRT shape profile");
        for (name, dims) in ranges {
            ensure!(
                !dims.is_empty() && dims.len().is_multiple_of(4),
                "invalid ranges for {name}"
            );
            ensure!(
                union.insert(name, dims).is_none(),
                "overlapping TensorRT profiles"
            );
        }
        files.push(path);
    }
    let expected = shapes(128, 512);
    ensure!(
        files.len() == 2
            && union.len() == expected.split(',').count()
            && expected
                .split(',')
                .all(|entry| union.contains_key(entry.split_once(':').unwrap().0)),
        "expected the two TensorRT partitions of the published GLaDOS graph"
    );
    let merged = flexbuffers::to_vec(&union)?;
    for path in files {
        fs::write(path, &merged)?;
    }
    fs::write(
        stage.join("profiles.json"),
        serde_json::to_vec(&profiles())?,
    )?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn build(model: &Path, stage: &Path, timing_dir: &Path, front: &Front) -> Result<()> {
    use std::ffi::{c_char, c_int, CString};
    unsafe extern "C" {
        fn prepare_ort(
            model: *const c_char,
            keys: *const *const c_char,
            values: *const *const c_char,
            options: usize,
            ids: *mut i64,
            count: i64,
            scales: *mut f32,
            speaker: i64,
        ) -> c_int;
    }
    let spec = profiles();
    let mut options = vec![
        ("trt_engine_cache_enable", "1"),
        (
            "trt_engine_cache_path",
            stage.to_str().context("invalid cache path")?,
        ),
        ("trt_timing_cache_enable", "1"),
        (
            "trt_timing_cache_path",
            timing_dir.to_str().context("invalid timing cache path")?,
        ),
        ("trt_force_timing_cache", "1"),
        ("trt_builder_optimization_level", "2"),
        ("trt_fp16_enable", "0"),
    ];
    for (key, shape) in spec["profiles"].as_object().unwrap() {
        options.push((key, shape.as_str().unwrap()));
    }
    let model = CString::new(model.as_os_str().as_encoded_bytes())?;
    let mut keys = Vec::new();
    let mut values = Vec::new();
    for (key, value) in options {
        keys.push(CString::new(key)?);
        values.push(CString::new(value)?);
    }
    let key_ptrs: Vec<_> = keys.iter().map(|s| s.as_ptr()).collect();
    let value_ptrs: Vec<_> = values.iter().map(|s| s.as_ptr()).collect();
    let mut ids = front.warmup_ids();
    let mut scales = front.scales(1.0);
    // SAFETY: all strings, pointer tables and the two contiguous input
    // buffers outlive the synchronous call. ORT releases its views on return.
    let ok = unsafe {
        prepare_ort(
            model.as_ptr(),
            key_ptrs.as_ptr(),
            value_ptrs.as_ptr(),
            keys.len(),
            ids.as_mut_ptr(),
            ids.len() as i64,
            scales.as_mut_ptr(),
            front.speaker_id,
        )
    };
    ensure!(ok != 0, "TensorRT preparation or warmup synthesis failed");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn build(_: &Path, _: &Path, _: &Path, _: &Front) -> Result<()> {
    anyhow::bail!("TensorRT preparation requires Linux")
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dir = &args.models_dir;
    let name = &args.voice_name;
    cache::validate_name(name).map_err(anyhow::Error::msg)?;
    if !args.local {
        fetch_voice(dir, name)?;
    }
    let model = dir.join(format!("{name}.onnx"));
    let config = dir.join(format!("{name}.onnx.json"));
    let speaker = args.speaker.as_deref().filter(|s| !s.is_empty());
    let front = Front::load(&config, speaker).map_err(anyhow::Error::msg)?;
    eprintln!("Preparing {name}, speaker id {}", front.speaker_id);
    let identity = || cache::directory(dir, name).map_err(anyhow::Error::msg);
    let dest = identity()?;
    if cache::verified(&dest).is_ok()
        && serde_json::from_slice::<Value>(&fs::read(dest.join("profiles.json"))?)
            .is_ok_and(|spec| spec == profiles())
    {
        eprintln!("Reusing {}", dest.display());
        return Ok(());
    }
    let timing = dest.parent().context("invalid cache path")?;
    fs::create_dir_all(timing)?;
    let tmp = tempfile::Builder::new()
        .prefix(".build-")
        .tempdir_in(timing)?;
    let stage = tmp.path().join("engines");
    fs::create_dir(&stage)?;
    build(&model, &stage, timing, &front)?;
    unify_profiles(&stage)?;
    ensure!(
        identity()? == dest,
        "voice or runtime changed during preparation"
    );
    cache::seal(&stage, &dest).map_err(anyhow::Error::msg)?;
    publish(tmp, &[(stage, dest.clone())])?;
    eprintln!("Prepared {}", dest.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_second_rename_restores_the_voice_pair() -> Result<()> {
        let root = tempfile::tempdir()?;
        let tmp = tempfile::tempdir_in(root.path())?;
        let model = root.path().join("voice.onnx");
        let config = root.path().join("voice.onnx.json");
        let new = tmp.path().join("new");
        let missing = tmp.path().join("missing");
        fs::write(&model, "old model")?;
        fs::write(&config, "old config")?;
        fs::write(&new, "new model")?;
        assert!(publish(tmp, &[(new, model.clone()), (missing, config.clone())]).is_err());
        assert_eq!(fs::read_to_string(model)?, "old model");
        assert_eq!(fs::read_to_string(config)?, "old config");
        Ok(())
    }

    #[test]
    fn only_retry_transient_transfer_failures() {
        assert!(transient(&ureq::Error::StatusCode(503).into()));
        assert!(transient(&io::Error::from(io::ErrorKind::TimedOut).into()));
        assert!(!transient(&ureq::Error::StatusCode(404).into()));
        assert!(!transient(
            &io::Error::from(io::ErrorKind::PermissionDenied).into()
        ));
    }

    #[test]
    fn rejects_small_and_unverified_assets() -> Result<()> {
        let file = tempfile::NamedTempFile::new()?;
        assert!(!valid(file.path(), None)?);
        fs::write(file.path(), [0; 1024])?;
        assert!(valid(file.path(), None)?);
        assert!(!valid(file.path(), Some(ASSETS[0].1))?);
        assert_eq!(release_url("a b#.onnx"), format!("{RELEASE}/a%20b%23.onnx"));
        Ok(())
    }

    #[test]
    fn both_partitions_must_cover_the_published_profile() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let first = dir.path().join("first.profile");
        let second = dir.path().join("second.profile");
        let mut encoder = Ranges::new();
        let mut decoder = Ranges::new();
        for (i, entry) in shapes(8, 8).split(',').enumerate() {
            let name = entry.split_once(':').unwrap().0;
            let ranges = if i < 2 { &mut encoder } else { &mut decoder };
            ranges.insert(name.to_owned(), vec![0, 8, 512, 128]);
        }
        fs::write(&first, flexbuffers::to_vec(&encoder)?)?;
        assert!(unify_profiles(dir.path()).is_err());
        fs::write(&second, flexbuffers::to_vec(&decoder)?)?;
        unify_profiles(dir.path())?;
        let merged = fs::read(first)?;
        assert_eq!(merged, fs::read(second)?);
        encoder.extend(decoder);
        assert_eq!(flexbuffers::from_slice::<Ranges>(&merged)?, encoder);
        let spec: Value = serde_json::from_slice(&fs::read(dir.path().join("profiles.json"))?)?;
        let opt = spec["profiles"]["trt_profile_opt_shapes"].as_str().unwrap();
        assert!(opt.starts_with("input:1x128,input_lengths:1,"));
        assert!(opt.ends_with("/Range_output_0:512"));
        Ok(())
    }
}
