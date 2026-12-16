//! Compatible with the 2.3.0 cache. Hashes detect damage, not malicious
//! replacement. Only mount plans produced by a trusted builder.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    ffi::CStr,
    fmt::Write,
    fs,
    io::Read,
    path::{Path, PathBuf},
};

fn hex(bytes: &[u8]) -> String {
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(result, "{byte:02x}").expect("writing to a String cannot fail");
    }
    result
}

pub fn sha256(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => digest.update(&buffer[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    Ok(hex(&digest.finalize()))
}

// Reproduce the sorted, ASCII-escaped JSON encoding of 2.3.0 byte for byte.
fn canonical(value: &Value) -> String {
    match value {
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(canonical).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(fields) => {
            let mut keys = fields.keys().collect::<Vec<_>>();
            keys.sort_unstable();
            format!(
                "{{{}}}",
                keys.iter()
                    .map(|k| format!("{}: {}", canonical(&json!(k)), canonical(&fields[*k])))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        _ => value
            .to_string()
            .encode_utf16()
            .map(|c| {
                if c >= 127 {
                    format!("\\u{c:04x}")
                } else {
                    (c as u8 as char).to_string()
                }
            })
            .collect(),
    }
}
fn key(value: Value) -> String {
    hex(&Sha256::digest(canonical(&value).as_bytes())[..12])
}

fn gpu() -> Result<String, String> {
    unsafe extern "C" {
        fn gpu_name(out: *mut std::ffi::c_char, capacity: usize) -> bool;
    }
    let mut name = [0; 320];
    // SAFETY: the bridge checks capacity and returns true only for a complete C string.
    if !unsafe { gpu_name(name.as_mut_ptr(), name.len()) } {
        return Err("cannot identify CUDA device 0".into());
    }
    Ok(unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned())
}

fn target(name: &str, ort: &str) -> String {
    key(json!({"gpu":name,"tensorrt":"10.16.1.11","onnxruntime":ort}))
}

fn voice_key(name: &str, model: &str, config: &str) -> String {
    key(
        json!({"filename":format!("{name}.onnx"),"model":&model[..16],"config":&config[..16],
          "profiles":{"phonemes":[8,128,512],"frames":[8,512,2048]},"fp16":false,"optimization":2}),
    )
}

pub fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\', '\0']) {
        return Err("expected a model basename".into());
    }
    Ok(())
}

pub fn directory(models_dir: &Path, voice_name: &str) -> Result<PathBuf, String> {
    validate_name(voice_name)?;
    let model = sha256(&models_dir.join(format!("{voice_name}.onnx")))?;
    let config = sha256(&models_dir.join(format!("{voice_name}.onnx.json")))?;
    let target = target(&gpu()?, env!("GLADOS_ORT_VERSION"));
    Ok(models_dir
        .join("trt_cache")
        .join(target)
        .join(voice_key(voice_name, &model, &config)))
}

fn inventory(dir: &Path, dest: &Path) -> Result<(Value, [PathBuf; 2]), String> {
    let mut plans = Vec::new();
    let mut profiles = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        match path.extension().and_then(|s| s.to_str()) {
            Some("engine") => plans.push(path),
            Some("profile") => profiles.push(path),
            _ => (),
        }
    }
    plans.sort();
    profiles.sort();
    let plans: [PathBuf; 2] = plans
        .try_into()
        .map_err(|_| "expected two TensorRT plans")?;
    if profiles.len() != 2 {
        return Err("expected two profile files".into());
    }
    let mut files = serde_json::Map::new();
    for (i, plan) in plans.iter().enumerate() {
        if profiles[i] != plan.with_extension("profile")
            || !plan
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .contains(&format!("_{i}_{i}_sm"))
        {
            return Err("unexpected TensorRT partition names".into());
        }
    }
    let spec = dir.join("profiles.json");
    for file in plans.iter().chain(&profiles).chain([&spec]) {
        let meta = fs::symlink_metadata(file).map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(format!("invalid artifact {}", file.display()));
        }
        let name = file
            .file_name()
            .and_then(|x| x.to_str())
            .ok_or("invalid artifact name")?;
        files.insert(name.into(), Value::String(sha256(file)?));
    }
    let target = dest
        .parent()
        .and_then(Path::file_name)
        .and_then(|s| s.to_str())
        .ok_or("missing GPU cache identity")?;
    let voice = dest
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("missing voice cache identity")?;
    Ok((
        json!({"schema":1,"target":target,"voice":voice,"files":files}),
        plans,
    ))
}

pub fn seal(stage: &Path, dest: &Path) -> Result<(), String> {
    let (manifest, _) = inventory(stage, dest)?;
    fs::write(stage.join("manifest.json"), manifest.to_string()).map_err(|e| e.to_string())
}

pub fn verified(dir: &Path) -> Result<[PathBuf; 2], String> {
    let saved: Value = serde_json::from_slice(
        &fs::read(dir.join("manifest.json"))
            .map_err(|e| format!("missing prepared cache {}: {e}", dir.display()))?,
    )
    .map_err(|e| e.to_string())?;
    let (current, plans) = inventory(dir, dir)?;
    if saved != current {
        return Err("prepared cache failed identity or checksum validation".into());
    }
    Ok(plans)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streams_multiple_buffers_into_a_standard_sha256_digest() {
        let file = tempfile::NamedTempFile::new().unwrap();
        fs::write(file.path(), vec![b'a'; 1_000_000]).unwrap();
        assert_eq!(
            sha256(file.path()).unwrap(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn published_keys() {
        assert_eq!(
            target("NVIDIA GeForce RTX 3050 (sm86)", "1.32.0"),
            "836159f96d4927e262784a39"
        );
        assert_eq!(
            voice_key("glados", "346b765cd4611e4e", "5e6cb28e17fb2818"),
            "905ff2d6ab8940b97e2ec2cd"
        );
    }
    #[test]
    fn rejects_damage_and_mismatched_identity() {
        let root = tempfile::tempdir().unwrap();
        let d = root.path().join("target/voice");
        fs::create_dir_all(&d).unwrap();
        for name in [
            "a_0_0_sm86.engine",
            "a_1_1_sm86.engine",
            "a_0_0_sm86.profile",
            "a_1_1_sm86.profile",
            "profiles.json",
        ] {
            fs::write(d.join(name), "contents").unwrap();
        }
        seal(&d, &d).unwrap();
        assert!(verified(&d).is_ok());
        fs::write(d.join("a_0_0_sm86.engine"), "modified").unwrap();
        assert!(verified(&d).is_err());
        seal(&d, &d.with_file_name("different")).unwrap();
        assert!(verified(&d).is_err());
    }
}
