fn abi_version(crate_dir: &str) -> u32 {
    let src = std::fs::read_to_string(format!("{crate_dir}/src/lib.rs"))
        .expect("failed to read src/lib.rs");
    for line in src.lines() {
        if let Some(rest) = line
            .trim()
            .strip_prefix("pub const VANEDB_RS_ABI_VERSION: u32 = ")
        {
            return rest
                .trim_end_matches(';')
                .trim()
                .parse()
                .expect("VANEDB_RS_ABI_VERSION must be an integer");
        }
    }
    panic!("src/lib.rs does not define VANEDB_RS_ABI_VERSION");
}

fn main() {
    let crate_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let abi_version = abi_version(&crate_dir);

    if target_os == "linux" {
        println!("cargo:rustc-link-arg-cdylib=-Wl,-soname,libvanedb_capi.so.{abi_version}");
    }
    if target_os == "macos" {
        println!("cargo:rustc-link-arg-cdylib=-Wl,-current_version,{abi_version}.0.0");
        println!("cargo:rustc-link-arg-cdylib=-Wl,-compatibility_version,{abi_version}.0.0");
    }

    if target_os == "android" {
        // NDK r26 (used in CI) needs explicit alignment for Android 15's
        // 16 KiB page configurations. Static-library consumers set their own
        // final linker flags; these apply to the C ABI shared library.
        println!("cargo:rustc-link-arg-cdylib=-Wl,-z,max-page-size=16384");
        println!("cargo:rustc-link-arg-cdylib=-Wl,-z,common-page-size=16384");
    }

    // The exported-symbol allowlist (RFC 0002 stage 1). `exports/` holds
    // the `vanedb_rs_*` set generated from the header by
    // `scripts/capi_exports.py`; a test checks it matches the header and CI
    // checks the built library exports exactly that set. rustc already
    // restricts a cdylib's exports to its `#[no_mangle]` items on every
    // platform, so the list is only handed to a linker that accepts a second
    // copy beside rustc's own.
    //
    // Apple's ld64 does. GNU ld does not: rustc's list is an anonymous
    // version script and ld refuses any other version script beside it
    // ("anonymous version tag cannot be combined with other version tags";
    // lld tolerates the pair, which is why only the ARM64 leg, still on ld,
    // failed). On ELF the CI `nm` assertion is the gate. MSVC's link.exe
    // takes one `/DEF`, which rustc passes; the generated `.def` there feeds
    // the `dumpbin` check. Windows GNU is left to rustc for the ld reason.
    let exports = format!("{crate_dir}/exports");
    if target_os == "macos" || target_os == "ios" {
        println!(
            "cargo:rustc-link-arg-cdylib=-Wl,-exported_symbols_list,{exports}/vanedb_capi.exp"
        );
        println!("cargo:rerun-if-changed=exports/vanedb_capi.exp");
    }

    let out = format!("{crate_dir}/include/vanedb_rs_capi.h");
    cbindgen::generate(&crate_dir)
        .expect("failed to generate the C ABI header")
        .write_to_file(&out);

    // The header's VANEDB_RS_VERSION exists so a consumer can catch a shared
    // object that does not match the header it compiled against. cbindgen
    // copies `after_includes` verbatim, so a literal there is a second place
    // to remember at every version bump, and nothing reads the macro back --
    // the drift would be silent, in the one macro whose whole job is to detect
    // drift. Substitute the crate version instead.
    let generated = std::fs::read_to_string(&out).expect("failed to read the generated header");
    let version = std::env::var("CARGO_PKG_VERSION").unwrap();
    let stamped = generated.replace("@CARGO_PKG_VERSION@", &version);
    assert!(
        stamped != generated,
        "cbindgen.toml no longer contains the @CARGO_PKG_VERSION@ placeholder, so the \
         header's VANEDB_RS_VERSION is not being stamped; a replace that matches nothing \
         would leave it silently wrong"
    );
    std::fs::write(&out, stamped).expect("failed to write the stamped header");
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");
    // Belt and braces. Cargo's fingerprint already includes the package id, so
    // a version bump re-runs this script on its own -- an earlier comment here
    // claimed otherwise and was wrong. This makes the dependency explicit.
    println!("cargo:rerun-if-env-changed=CARGO_PKG_VERSION");
}
