//! One worker owns both TensorRT contexts and their shared device buffers.
use std::{ffi::c_void, fs, path::PathBuf, ptr::NonNull};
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

pub struct Engine(NonNull<c_void>);
impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: This is the unique owner returned by open_pair.
        unsafe { close_pair(self.0.as_ptr()) }
    }
}
impl Engine {
    pub fn open(plans: &[PathBuf; 2]) -> Result<Self, String> {
        // The ONNX Range starts at zero, steps by one and ends at the predicted
        // duration (exclusive). Every invocation can use a prefix of one GPU array.
        let range: Vec<i64> = (0..MAX_FRAMES as i64).collect();
        // SAFETY: open_pair copies the slice before returning.
        let p = Self(
            NonNull::new(unsafe { open_pair(range.as_ptr(), range.len()) })
                .ok_or_else(|| "runtime unavailable")?,
        );
        for (index, path) in plans.iter().enumerate() {
            let plan = fs::read(path).map_err(|e| e.to_string())?;
            // SAFETY: The two trusted plans are deserialized synchronously, in order.
            if !unsafe { load_plan(p.0.as_ptr(), index as i32, plan.as_ptr(), plan.len()) } {
                return Err("cannot load engine".into());
            }
        }
        // SAFETY: glibc may return unused pages from plan deserialization.
        unsafe {
            malloc_trim(0);
        }
        Ok(p)
    }
    pub fn infer(
        &mut self,
        ids: &[i64],
        len: i64,
        scales: [f32; 3],
        sid: i64,
    ) -> Result<Vec<f32>, String> {
        if !(8..=512).contains(&ids.len())
            || !(1..=ids.len() as i64).contains(&len)
            || sid < 0
            || !scales.iter().all(|x| x.is_finite())
            || scales[1] <= 0.0
        {
            return Err("invalid TensorRT feed".into());
        }
        let p = self.0.as_ptr();
        let mut frames = 0;
        // SAFETY: predict synchronizes all copies from these borrowed buffers.
        if !unsafe {
            predict(
                p,
                ids.as_ptr(),
                ids.len() as i32,
                &len,
                scales.as_ptr(),
                &sid,
                &mut frames,
            )
        } {
            return Err("duration prediction failed".into());
        }
        if !(8..=MAX_FRAMES as i64).contains(&frames) {
            return Err(format!(
                "duration {frames} outside p2 profile, split required"
            ));
        }
        let mut audio = vec![0.0; frames as usize * HOP];
        let mut count = 0;
        // SAFETY: synthesize bounds-checks the output and completes the copy before returning.
        if !unsafe {
            synthesize(
                p,
                frames as i32,
                audio.as_mut_ptr(),
                audio.len(),
                &mut count,
            )
        } || count != audio.len()
            || !audio.iter().all(|x| x.is_finite())
        {
            return Err("invalid waveform".into());
        }
        Ok(audio)
    }
}
