use std::fs;
unsafe extern "C" {
    fn setup();
    fn one();
    fn finish();
}
fn main() {
    // Single-threaded, one process per trial. The shim holds all ORT state.
    unsafe {
        setup();
        for _ in 0..175 {
            one();
        }
        finish();
    }
    for line in fs::read_to_string("/proc/self/status").unwrap().lines() {
        if line.starts_with("VmRSS") || line.starts_with("VmHWM") {
            println!("{line}");
        }
    }
}
