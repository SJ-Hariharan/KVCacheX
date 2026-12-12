//! Command-line behaviour of the `kvx` binary (regressions for audit finding L5).

use std::process::Command;

fn kvx(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_kvx"))
        .args(args)
        .output()
        .expect("run kvx")
}

#[test]
fn subcommand_help_prints_usage_and_does_not_run() {
    for cmd in ["simulate", "estimate", "bench", "report", "gpu-bench"] {
        for flag in ["--help", "-h"] {
            let o = kvx(&[cmd, flag]);
            let out = String::from_utf8_lossy(&o.stdout);
            assert!(o.status.success(), "kvx {cmd} {flag}: {o:?}");
            assert!(out.contains("USAGE:"), "kvx {cmd} {flag} printed: {out}");
            // `simulate` would print a results table if it ran.
            assert!(!out.contains("backend"), "kvx {cmd} {flag} ran the command");
        }
    }
}

#[test]
fn unknown_flags_fail_with_exit_code_2() {
    let o = kvx(&["simulate", "--requests", "5", "--seeds", "2"]);
    assert_eq!(o.status.code(), Some(2), "{o:?}");
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("--seeds"), "{err}");
    let o = kvx(&["estimate", "--modle", "llama-3-8b"]);
    assert_eq!(o.status.code(), Some(2), "{o:?}");
}

#[test]
fn known_flags_still_work() {
    let o = kvx(&[
        "estimate",
        "--model",
        "llama-3-8b",
        "--dtype",
        "int8",
        "--batch",
        "2",
    ]);
    assert!(o.status.success(), "{o:?}");
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(out.contains("int8"), "{out}");
    assert!(
        out.contains("f32"),
        "estimate must state that storage is f32: {out}"
    );
}
