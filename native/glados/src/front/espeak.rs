use regex::Regex;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::{LazyLock, Mutex};
use unicode_normalization::UnicodeNormalization;

#[link(name = "espeak-ng")]
unsafe extern "C" {
    fn espeak_Initialize(mode: c_int, buffer: c_int, path: *const c_char, options: c_int) -> c_int;
    fn espeak_SetVoiceByName(name: *const c_char) -> c_int;
    fn espeak_TextToPhonemesWithTerminator(
        cursor: *mut *const c_void,
        text_mode: c_int,
        phoneme_mode: c_int,
        terminator: *mut c_int,
    ) -> *const c_char;
}

// eSpeak stores the translator, selected voice and output buffer in process globals.
static INITIALIZED: Mutex<bool> = Mutex::new(false);
static LANGUAGE_FLAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\([^)]+\)").unwrap());

pub(super) fn phonemize(voice: &CString, text: &str) -> Result<Vec<Vec<char>>, String> {
    let text = CString::new(text).map_err(|_| "Text contains a NUL character")?;
    let mut initialized = INITIALIZED.lock().map_err(|_| "eSpeak lock poisoned")?;
    if !*initialized {
        // AUDIO_OUTPUT_SYNCHRONOUS, default data directory, return errors instead of exiting.
        if unsafe { espeak_Initialize(2, 0, ptr::null(), 0x8000) } <= 0 {
            return Err("Cannot initialize eSpeak NG phonemizer".into());
        }
        *initialized = true;
    }
    if unsafe { espeak_SetVoiceByName(voice.as_ptr()) } != 0 {
        return Err(format!("Unknown eSpeak voice {voice:?}"));
    }

    let mut sentences = Vec::new();
    let mut sentence = Vec::new();
    let mut cursor = text.as_ptr().cast::<c_void>();
    while !cursor.is_null() {
        let mut terminator = 0;
        // The input outlives this loop. Copy each borrowed IPA result before the next C call.
        let ipa =
            unsafe { espeak_TextToPhonemesWithTerminator(&mut cursor, 0, 2, &mut terminator) };
        if ipa.is_null() {
            return Err("eSpeak returned no phonemes".into());
        }
        let clause = unsafe { CStr::from_ptr(ipa) }
            .to_str()
            .map_err(|e| e.to_string())?;
        sentence.extend(LANGUAGE_FLAG.replace_all(clause, "").nfd());

        // eSpeak's clause type, intonation and pause duration encode Piper's punctuation.
        let punct = match terminator & 0x000f_ffff {
            0x80028 => Some('.'),
            0x82028 => Some('?'),
            0x8302d => Some('!'),
            0x41014 => Some(','),
            0x4001e => Some(':'),
            0x4101e => Some(';'),
            _ => None,
        };
        sentence.extend(punct);
        if terminator & 0x80000 != 0 {
            sentences.push(std::mem::take(&mut sentence));
        } else {
            sentence.push(' ');
        }
    }
    if !sentence.is_empty() {
        sentences.push(sentence);
    }
    Ok(sentences)
}
