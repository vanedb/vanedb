use std::process::{Command, Output};

use tempfile::tempdir;
use vanedb_compare::fixture::{load_fixture, write_smoke_fixture};

fn assert_rejected(output: Output, reason: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(
        stderr
            .lines()
            .any(|line| line.starts_with("error: ") && line.contains(reason)),
        "{stderr}"
    );
    assert!(!stderr.contains("round 1/"), "{stderr}");
}

#[test]
fn write_smoke_checks_shape_before_writing() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("smoke.vnef");
    let write = |dim, docs, queries| {
        Command::new(env!("CARGO_BIN_EXE_compare"))
            .arg("write-smoke")
            .arg("--out")
            .arg(&path)
            .args(["--dim", dim, "--n-docs", docs, "--n-queries", queries])
            .output()
            .unwrap()
    };
    assert_rejected(write("0", "4", "1"), "--dim");
    assert_rejected(write("4", "0", "1"), "--n-docs");
    assert!(!path.exists());
    assert!(!dir.path().join("metadata.smoke.json").exists());

    assert!(write("4", "0", "0").status.success());
    let empty = load_fixture(&path).unwrap();
    assert_eq!((empty.dim, empty.n_docs(), empty.n_queries()), (4, 0, 0));
}

#[test]
fn run_rejects_invalid_parameters_before_any_round() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("smoke.vnef");
    write_smoke_fixture(&path, 32, 4, 16).unwrap();
    let run = |engine, metric, flag, value| {
        Command::new(env!("CARGO_BIN_EXE_compare"))
            .args(["run", "--allow-smoke", "--fixture"])
            .arg(&path)
            .arg("--out-dir")
            .arg(dir.path())
            .args(["--engine", engine, "--metric", metric, "--max-queries", "1"])
            .args(["--skip-save", "--skip-delete", flag, value])
            .output()
            .unwrap()
    };
    for (engine, metric, flag, value) in [
        ("vanedb", "l2", "--rounds", "0"),
        ("hnswlib", "l2", "--m", "0"),
        ("hnswlib", "cosine", "--m", "0"),
        ("hnswlib", "l2", "--m", "1"),
        ("instant-distance", "l2", "--m", "0"),
        ("sqlite-vec", "l2", "--k", "0"),
    ] {
        assert_rejected(run(engine, metric, flag, value), flag);
        assert!(!dir.path().join("report.json").exists());
    }

    assert!(run("hnswlib", "l2", "--m", "2").status.success());
    assert!(dir.path().join("report.json").is_file());
}
