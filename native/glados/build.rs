use std::env;
fn main() {
    let include = env::var("GLADOS_INCLUDE").unwrap_or_else(|_| "/headers".into());
    let ort = if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "aarch64" {
        "1.29.0"
    } else {
        "1.32.0"
    };
    println!("cargo:rustc-env=GLADOS_ORT_VERSION={ort}");
    println!("cargo:rerun-if-env-changed=GLADOS_INCLUDE");
    println!("cargo:rerun-if-changed=../direct-trt/bridge.cpp");
    println!("cargo:rerun-if-changed=ort.c");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(&include)
        .file("../direct-trt/bridge.cpp")
        .flag_if_supported("-Wno-deprecated-declarations")
        .compile("glados_trt");
    let soname = format!("\"libonnxruntime.so.{ort}\"");
    cc::Build::new()
        .include(&include)
        .file("ort.c")
        .define("ORT_SONAME", Some(soname.as_str()))
        .compile("prepare_ort");
    println!("cargo:rustc-link-search=native=/native");
    for lib in ["cudart", "dl", "espeak-ng"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
