//! GLaDOS p2 lab worker. Use only verified 2.3.0 plans and trusted local feeds.
use std::{
    env,
    ffi::c_void,
    fs,
    io::{self, Read, Write},
    ptr::NonNull,
    time::Instant,
};

const MAX_FRAMES: usize = 2048;
const HOP: usize = 256;

unsafe extern "C" {
    fn open_pair(range: *const i64, count: usize) -> *mut c_void;
    fn load_plan(p: *mut c_void, index: i32, data: *const u8, size: usize) -> bool;
    fn predict(
        p: *mut c_void,
        ids: *const i64,
        n: i32,
        len: *const i64,
        scales: *const f32,
        sid: *const i64,
        frames: *mut i64,
    ) -> bool;
    fn synthesize(
        p: *mut c_void,
        frames: i32,
        out: *mut f32,
        capacity: usize,
        count: *mut usize,
    ) -> bool;
    fn close_pair(p: *mut c_void);
    fn malloc_trim(pad: usize) -> i32;
}

struct Feed {
    ids: Vec<i64>,
    len: i64,
    scales: [f32; 3],
    sid: i64,
}
fn read<const N: usize>(input: &mut &[u8]) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}
fn feeds(mut input: &[u8]) -> io::Result<Vec<Feed>> {
    let mut rows = Vec::new();
    while !input.is_empty() {
        let n = i64::from_le_bytes(read(&mut input)?);
        if !(8..=512).contains(&n) {
            return Err(io::Error::other("outside p2 input profile"));
        }
        let ids = (0..n)
            .map(|_| read(&mut input).map(i64::from_le_bytes))
            .collect::<io::Result<_>>()?;
        let len = i64::from_le_bytes(read(&mut input)?);
        let mut scales = [0.0; 3];
        for x in &mut scales {
            *x = f32::from_le_bytes(read(&mut input)?);
        }
        let sid = i64::from_le_bytes(read(&mut input)?);
        if !(1..=n).contains(&len)
            || sid != 2
            || !scales.iter().all(|x| x.is_finite())
            || scales[1] <= 0.0
        {
            return Err(io::Error::other("invalid p2 feed"));
        }
        rows.push(Feed {
            ids,
            len,
            scales,
            sid,
        });
    }
    if rows.is_empty() {
        return Err(io::Error::other("empty replay"));
    }
    Ok(rows)
}

struct Pair(NonNull<c_void>);
impl Drop for Pair {
    fn drop(&mut self) {
        // SAFETY: This is the unique owner returned by open_pair.
        unsafe { close_pair(self.0.as_ptr()) }
    }
}
impl Pair {
    fn new(plans: &[String; 2]) -> io::Result<Self> {
        // The ONNX Range starts at zero, steps by one and ends at the predicted
        // duration (exclusive). Every invocation can use a prefix of one GPU array.
        let range: Vec<i64> = (0..MAX_FRAMES as i64).collect();
        // SAFETY: open_pair copies the slice before returning.
        let p = Self(
            NonNull::new(unsafe { open_pair(range.as_ptr(), range.len()) })
                .ok_or_else(|| io::Error::other("runtime unavailable"))?,
        );
        for (index, path) in plans.iter().enumerate() {
            let plan = fs::read(path)?;
            // SAFETY: The two trusted plans are deserialized synchronously, in order.
            if !unsafe { load_plan(p.0.as_ptr(), index as i32, plan.as_ptr(), plan.len()) } {
                return Err(io::Error::other("cannot load engine"));
            }
        }
        Ok(p)
    }
    fn run<'a>(&mut self, row: &Feed, audio: &'a mut [f32]) -> io::Result<&'a [f32]> {
        let mut frames = 0;
        let p = self.0.as_ptr();
        // SAFETY: All inputs are borrowed until the stream synchronizes in predict.
        if !unsafe {
            predict(
                p,
                row.ids.as_ptr(),
                row.ids.len() as i32,
                &row.len,
                row.scales.as_ptr(),
                &row.sid,
                &mut frames,
            )
        } {
            return Err(io::Error::other("duration prediction failed"));
        }
        if !(8..=MAX_FRAMES as i64).contains(&frames) {
            return Err(io::Error::other(format!(
                "duration {frames} outside p2 profile, split required"
            )));
        }
        let mut count = 0;
        // SAFETY: The bridge checks the output capacity before the synchronous copy.
        if !unsafe {
            synthesize(
                p,
                frames as i32,
                audio.as_mut_ptr(),
                audio.len(),
                &mut count,
            )
        } || count != frames as usize * HOP
        {
            return Err(io::Error::other("invalid waveform shape"));
        }
        Ok(&audio[..count])
    }
}
// Worker protocol: one little-endian u32 byte length and one feed per request.
// Return a u32 sample count followed by FP32 PCM. Zero requests a split.
fn worker(plans: &[String; 2]) -> io::Result<()> {
    let mut pair = Pair::new(plans)?;
    let mut audio = vec![0.; MAX_FRAMES * HOP];
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    // SAFETY: release spare pages from deserialization before serving.
    unsafe {
        malloc_trim(0);
    }
    let mut header = [0; 4];
    while input.read(&mut header[..1])? != 0 {
        input.read_exact(&mut header[1..])?;
        let size = u32::from_le_bytes(header) as usize;
        if size > 512 * 8 + 36 {
            return Err(io::Error::other("oversized frame"));
        }
        let mut packet = vec![0; size];
        input.read_exact(&mut packet)?;
        let rows = feeds(&packet)?;
        if rows.len() != 1 {
            return Err(io::Error::other("expected one feed"));
        }
        match pair.run(&rows[0], &mut audio) {
            Ok(wave) => {
                out.write_all(&(wave.len() as u32).to_le_bytes())?;
                for x in wave {
                    out.write_all(&x.to_le_bytes())?;
                }
            }
            Err(e) => {
                eprintln!("{e}");
                out.write_all(&0u32.to_le_bytes())?;
            }
        }
        out.flush()?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() == 3 && args[2] == "--worker" {
        return worker(&[args[0].clone(), args[1].clone()]);
    }
    if args.len() != 4 {
        return Err(io::Error::other(
            "usage: replay first.engine second.engine feeds.bin repeats",
        ));
    }
    let rows = feeds(&fs::read(&args[2])?)?;
    let repeats = args[3]
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0 && n <= 1000)
        .ok_or_else(|| io::Error::other("invalid repeats"))?;
    let start = Instant::now();
    let mut pair = Pair::new(&[args[0].clone(), args[1].clone()])?;
    let mut audio = vec![0.; MAX_FRAMES * HOP];
    let mut times = Vec::new();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    eprintln!("load_ms={}", start.elapsed().as_millis());
    for pass in 0..=repeats {
        for row in &rows {
            let now = Instant::now();
            let wave = pair.run(row, &mut audio)?;
            if pass > 0 {
                times.push(now.elapsed().as_micros());
            }
            if !wave.iter().all(|v| v.is_finite()) || !wave.iter().any(|v| v.abs() > 0.001) {
                return Err(io::Error::other("invalid audio"));
            }
            if pass == 1 {
                stdout.write_all(&(wave.len() as u32).to_le_bytes())?;
                for sample in wave {
                    stdout.write_all(&sample.to_le_bytes())?;
                }
            }
        }
    }
    stdout.flush()?;
    times.sort_unstable();
    eprintln!(
        "sentences={} p50_us={} p95_us={}",
        times.len(),
        times[times.len() / 2],
        times[times.len() * 95 / 100]
    );
    // SAFETY: glibc trim releases spare pages, as in the Python measurement.
    unsafe {
        malloc_trim(0);
    }
    for line in fs::read_to_string("/proc/self/status")?
        .lines()
        .filter(|s| s.starts_with("VmRSS") || s.starts_with("VmHWM") || s.starts_with("RssAnon"))
    {
        eprintln!("{line}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::feeds;
    fn packet(n: i64, len: i64, sid: i64, length_scale: f32) -> Vec<u8> {
        let mut bytes = n.to_le_bytes().to_vec();
        bytes.extend(vec![0; n as usize * 8]);
        bytes.extend(len.to_le_bytes());
        for x in [0.667, length_scale, 0.8] {
            bytes.extend(x.to_le_bytes());
        }
        bytes.extend(sid.to_le_bytes());
        bytes
    }

    #[test]
    fn preserves_padding_and_feed_boundaries() {
        let mut data = packet(8, 7, 2, 1.);
        data.extend(packet(512, 512, 2, 3.));
        let rows = feeds(&data).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].ids.len(), 8);
        assert_eq!(rows[0].len, 7);
        assert_eq!(rows[1].scales[1], 3.);
    }
    #[test]
    fn rejects_truncated_or_empty_input() {
        let data = packet(8, 7, 2, 1.);
        for end in 0..data.len() {
            assert!(feeds(&data[..end]).is_err());
        }
    }
    #[test]
    fn rejects_invalid_shapes_speaker_and_scales() {
        for data in [
            packet(7, 7, 2, 1.),
            packet(513, 513, 2, 1.),
            packet(8, 9, 2, 1.),
            packet(8, 0, 2, 1.),
            packet(8, 7, 0, 1.),
            packet(8, 7, 2, f32::NAN),
            packet(8, 7, 2, 0.),
        ] {
            assert!(feeds(&data).is_err());
        }
    }
}
