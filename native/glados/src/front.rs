//! Text and waveform processing for the GLaDOS Piper VITS voice.
mod espeak;
mod normalize;

use serde::Deserialize;
use std::{collections::HashMap, ffi::CString, fs, path::Path};

const MAX_IDS: usize = 512;
const MIN_IDS: usize = 8;
const MAX_RETRIES: usize = 2;

#[derive(Default, Deserialize)]
struct Audio {
    sample_rate: Option<u32>,
}
#[derive(Default, Deserialize)]
struct Espeak {
    voice: Option<String>,
}
#[derive(Default, Deserialize)]
struct Inference {
    noise_scale: Option<f32>,
    length_scale: Option<f64>,
    noise_w: Option<f32>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Speaker {
    Name(String),
    Id(i64),
}
#[derive(Deserialize)]
struct Config {
    phoneme_id_map: HashMap<String, Vec<i64>>,
    audio: Option<Audio>,
    espeak: Option<Espeak>,
    inference: Option<Inference>,
    num_speakers: Option<i64>,
    default_speaker: Option<Speaker>,
    speaker_id_map: Option<HashMap<String, i64>>,
}

impl Config {
    fn speaker(&self, requested: Option<&str>) -> Result<i64, String> {
        if self.num_speakers == Some(1) {
            return Ok(0);
        }
        let names = self.speaker_id_map.as_ref();
        let speaker = requested.map(|s| Speaker::Name(s.into()));
        let id = match speaker.as_ref().or(self.default_speaker.as_ref()) {
            None => 0,
            Some(Speaker::Id(id)) => *id,
            Some(Speaker::Name(name)) => {
                if let Some(id) = names.and_then(|m| m.get(name)) {
                    *id
                } else if !name.is_empty() && name.bytes().all(|c| c.is_ascii_digit()) {
                    name.parse()
                        .map_err(|_| format!("Invalid speaker id {name}"))?
                } else {
                    return Err(format!("Unknown speaker {name:?}"));
                }
            }
        };
        let count = self
            .num_speakers
            .filter(|n| *n > 0)
            .or_else(|| names?.values().max()?.checked_add(1));
        if id < 0 || count.is_some_and(|n| id >= n) {
            return Err(format!(
                "Speaker id {id} out of range (speaker count {count:?})"
            ));
        }
        Ok(id)
    }
}

pub struct Front {
    pub sample_rate: u32,
    pub speaker_id: i64,
    voice: CString,
    inference: Inference,
    phonemes: HashMap<char, Vec<i64>>,
    bos: Vec<i64>,
    pad: Vec<i64>,
    eos: Vec<i64>,
    warmup_id: i64,
}

impl Front {
    pub fn load(config_path: &Path, speaker: Option<&str>) -> Result<Self, String> {
        let data = fs::read(config_path).map_err(|e| format!("{}: {e}", config_path.display()))?;
        let config: Config =
            serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", config_path.display()))?;
        Self::from_config(config, speaker)
    }

    fn from_config(config: Config, speaker: Option<&str>) -> Result<Self, String> {
        let speaker_id = config.speaker(speaker)?;
        let map = config.phoneme_id_map;
        let marker = |name: &str| {
            map.get(name)
                .filter(|ids| !ids.is_empty())
                .cloned()
                .ok_or_else(|| format!("Missing phoneme ids for {name:?}"))
        };
        let bos = marker("^")?;
        let pad = marker("_")?;
        let eos = marker("$")?;
        if bos.len() + pad.len() + eos.len() >= MAX_IDS {
            return Err("Sequence markers exceed phoneme profile".into());
        }
        let warmup_id = ["ɑ", "a", "ə", "ɪ", "i", "oʊ", "ˈoʊ"]
            .into_iter()
            .find_map(|key| map.get(key)?.first().copied())
            .unwrap_or(pad[0]);
        // The released phonemizer passes one NFD code point at a time to the map.
        let phonemes = map
            .into_iter()
            .filter_map(|(k, ids)| {
                let mut chars = k.chars();
                let ch = chars.next()?;
                chars.next().is_none().then_some((ch, ids))
            })
            .collect();
        let voice = config
            .espeak
            .unwrap_or_default()
            .voice
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "en-us".into());
        let sample_rate = config
            .audio
            .unwrap_or_default()
            .sample_rate
            .unwrap_or(22_050);
        if sample_rate == 0 {
            return Err("Invalid zero sample rate".into());
        }
        Ok(Self {
            sample_rate,
            speaker_id,
            voice: CString::new(voice).map_err(|_| "Invalid eSpeak voice")?,
            inference: config.inference.unwrap_or_default(),
            phonemes,
            bos,
            pad,
            eos,
            warmup_id,
        })
    }

    pub fn scales(&self, alpha: f32) -> [f32; 3] {
        [
            self.inference.noise_scale.unwrap_or(0.667),
            (f64::from(alpha) * self.inference.length_scale.unwrap_or(1.0)) as f32,
            self.inference.noise_w.unwrap_or(0.8),
        ]
    }

    pub fn warmup_ids(&self) -> Vec<i64> {
        [self.warmup_id, self.pad[0]].repeat(16)
    }

    pub fn warmup(
        &mut self,
        mut infer: impl FnMut(&[i64], i64, [f32; 3], i64) -> Result<Vec<f32>, String>,
    ) -> Result<(), String> {
        // Load the dictionary and validate the voice before announcing readiness.
        espeak::phonemize(&self.voice, "")?;
        let ids = self.warmup_ids();
        infer(&ids, ids.len() as i64, self.scales(1.0), self.speaker_id).map(|_| ())
    }

    fn to_ids(&self, piece: &[char]) -> (Vec<i64>, i64) {
        let mut ids = Vec::with_capacity(piece.len() * 2 + 3);
        ids.extend_from_slice(&self.bos);
        ids.extend_from_slice(&self.pad);
        for ch in piece {
            if let Some(mapped) = self.phonemes.get(ch) {
                ids.extend_from_slice(mapped);
                ids.extend_from_slice(&self.pad);
            }
        }
        ids.extend_from_slice(&self.eos);
        let length = ids.len();
        if length < MIN_IDS {
            ids.resize(MIN_IDS, self.pad[0]);
        }
        (ids, length as i64)
    }

    pub fn synthesize(
        &mut self,
        text: &str,
        alpha: f32,
        mut infer: impl FnMut(&[i64], i64, [f32; 3], i64) -> Result<Vec<f32>, String>,
        mut emit: impl FnMut(Vec<u8>) -> Result<(), String>,
    ) -> Result<(), String> {
        if text.trim().is_empty() {
            return Ok(());
        }
        let normalized = normalize::normalize(text);
        let scales = self.scales(alpha);
        for sentence in espeak::phonemize(&self.voice, &normalized)? {
            let mut rest = sentence.as_slice();
            while !rest.is_empty() {
                let limit = self.piece_limit(rest);
                if limit == 0 {
                    return Err("Phoneme does not fit in engine profile".into());
                }
                let (piece, tail) = cut(rest, limit);
                let mut chunks = Vec::new();
                self.synthesize_piece(piece, scales, 0, &mut infer, &mut chunks)?;
                for bytes in chunks {
                    emit(bytes)?;
                }
                rest = tail;
            }
        }
        Ok(())
    }

    // The released server cuts after at most 254 code points. Custom maps may
    // expand an individual phoneme to multiple ids and reach the profile sooner.
    fn piece_limit(&self, slice: &[char]) -> usize {
        let limit = slice.len().min((MAX_IDS - 3) / 2);
        let mut ids = self.bos.len() + self.pad.len() + self.eos.len();
        for (index, ch) in slice[..limit].iter().enumerate() {
            if let Some(mapped) = self.phonemes.get(ch) {
                ids += mapped.len() + self.pad.len();
                if ids > MAX_IDS {
                    return index;
                }
            }
        }
        limit
    }

    fn synthesize_piece(
        &self,
        piece: &[char],
        scales: [f32; 3],
        depth: usize,
        infer: &mut impl FnMut(&[i64], i64, [f32; 3], i64) -> Result<Vec<f32>, String>,
        chunks: &mut Vec<Vec<u8>>,
    ) -> Result<(), String> {
        let (ids, length) = self.to_ids(piece);
        match infer(&ids, length, scales, self.speaker_id) {
            Ok(samples) => {
                if !samples.is_empty() {
                    chunks.push(pcm16(&samples));
                }
                Ok(())
            }
            Err(error) if depth < MAX_RETRIES && piece.len() > 1 => {
                eprintln!(
                    "TensorRT rejected a {}-phoneme piece; splitting: {error}",
                    piece.len()
                );
                let half = piece.len().div_ceil(2);
                let mut rest = piece;
                while !rest.is_empty() {
                    let (part, tail) = cut(rest, half);
                    self.synthesize_piece(part, scales, depth + 1, infer, chunks)?;
                    rest = tail;
                }
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
}

fn cut(phonemes: &[char], limit: usize) -> (&[char], &[char]) {
    if phonemes.len() <= limit {
        return (phonemes, &[]);
    }
    let window = &phonemes[limit / 2..limit];
    let preferred = window
        .iter()
        .rposition(|ch| ",;:.!?".contains(*ch))
        .or_else(|| window.iter().rposition(|ch| *ch == ' '));
    let index = preferred.map_or(limit, |p| limit / 2 + p + 1);
    let (first, mut rest) = phonemes.split_at(index);
    while rest.first() == Some(&' ') {
        rest = &rest[1..];
    }
    (first, rest)
}

fn pcm16(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let pcm = (sample.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16;
        bytes.extend_from_slice(&pcm.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config() -> Config {
        serde_json::from_value(json!({
            "phoneme_id_map":{"_":[0],"^":[1],"$":[2],"a":[5,6],"ɑ":[7]},
            "default_speaker":"p2","num_speakers":3,"speaker_id_map":{"p2":2,"p1":0},
            "inference":{"length_scale":1.15,"noise_scale":0.5,"noise_w":0.7},
            "audio":{"sample_rate":24000}
        }))
        .unwrap()
    }

    #[test]
    fn piper_192_phonemes_and_clause_boundaries() {
        // Captured from the released piper-tts 1.9.2 wheel with the en-us voice.
        let voice = CString::new("en-us").unwrap();
        for (text, expected) in [
            (
                "Hello, test! Mr. Smith? Three; four: five.",
                vec![
                    "həlˈoʊ, tˈɛst!",
                    "mˈɪstɚ.",
                    "smˈɪθ?",
                    "θɹˈiː; fˈɔːɹ: fˈaɪv.",
                ],
            ),
            ("This is a triumph.", vec!["ðɪs ɪz ɐ tɹˈaɪʲʌmf."]),
            ("still… Anna", vec!["stˈɪl ˈænə"]),
            ("testing", vec!["tˈɛstɪŋ"]),
        ] {
            let result: Vec<String> = espeak::phonemize(&voice, text)
                .unwrap()
                .into_iter()
                .map(|s| s.into_iter().collect())
                .collect();
            assert_eq!(result, expected);
        }
        assert!(espeak::phonemize(&voice, "A\0B").is_err());
    }

    #[test]
    fn speaker_selection() {
        let mut cfg = config();
        assert_eq!(cfg.speaker(None).unwrap(), 2);
        assert_eq!(cfg.speaker(Some("p1")).unwrap(), 0);
        assert_eq!(cfg.speaker(Some("1")).unwrap(), 1);
        assert!(cfg.speaker(Some("3")).is_err());
        assert!(cfg.speaker(Some("unknown")).is_err());
        cfg.num_speakers = None;
        assert!(cfg.speaker(Some("3")).is_err());
        cfg.num_speakers = Some(1);
        assert_eq!(cfg.speaker(Some("unused")).unwrap(), 0);
    }

    #[test]
    fn profile_inputs_and_warmup() {
        let mut front = Front::from_config(config(), None).unwrap();
        assert_eq!(front.to_ids(&['a', '?']), (vec![1, 0, 5, 6, 0, 2, 0, 0], 6));
        assert_eq!(front.piece_limit(&['a'; 254]), 169);
        assert_eq!(front.sample_rate, 24_000);
        front
            .warmup(|ids, length, scales, sid| {
                assert_eq!(ids, [7, 0].repeat(16));
                assert_eq!(length, 32);
                assert_eq!(scales, [0.5, 1.15, 0.7]);
                assert_eq!(sid, 2);
                Ok(vec![])
            })
            .unwrap();
    }

    #[test]
    fn cuts_and_frame_profile_retry() {
        assert_eq!(
            cut(&['a', 'b', 'c', 'd', ',', ' ', 'x'], 6),
            (&['a', 'b', 'c', 'd', ','][..], &['x'][..])
        );
        let front = Front::from_config(config(), None).unwrap();
        let mut chunks = vec![];
        let mut lengths = vec![];
        front
            .synthesize_piece(
                &['a'; 8],
                front.scales(2.0),
                0,
                &mut |_, length, scales, _| {
                    lengths.push(length);
                    assert_eq!(scales, [0.5, 2.3, 0.7]);
                    if length > 9 {
                        Err("decoder frame overflow".into())
                    } else {
                        Ok(vec![0.5])
                    }
                },
                &mut chunks,
            )
            .unwrap();
        assert_eq!(lengths, [27, 15, 9, 9, 15, 9, 9]);
        assert_eq!(chunks, vec![vec![0, 64]; 4]);
        let err = front.synthesize_piece(
            &['a'; 8],
            front.scales(1.0),
            0,
            &mut |_, _, _, _| Err("decoder error".into()),
            &mut vec![],
        );
        assert_eq!(err, Err("decoder error".into()));
    }

    #[test]
    fn clips_and_rounds_ties_like_numpy() {
        let bytes = pcm16(&[-2., -0.5, 0.5 / 32767., 1.5 / 32767., 0.5, 2., f32::NAN]);
        let samples: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        assert_eq!(samples, [-32767, -16384, 0, 2, 16384, 32767, 0]);
    }
}
