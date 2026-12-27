use std::io::Write;
use std::process::{Command, Stdio};

use hybrid_ml_scheduler::wire::{parse_json, JsonNum, JsonValue};

fn run_cli(input: &str, args: &[&str]) -> (i32, String) {
    let bin = env!("CARGO_BIN_EXE_hybrid-ml-scheduler");
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn scheduler binary");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(input.as_bytes())
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait cli");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).expect("utf-8 stdout"),
    )
}

#[test]
fn fixtures_produce_expected_exit_codes_and_json_v1_schema() {
    let (code, out) = run_cli(include_str!("fixtures/tiny_dag.json"), &[]);
    assert_eq!(code, 0);
    let JsonValue::Object(root) = parse_json(out.trim()).unwrap() else {
        panic!("expected object");
    };
    assert_eq!(root["version"], JsonValue::Number(JsonNum::UInt(1)));
    assert_eq!(root["status"], JsonValue::String("ok".into()));
    assert_eq!(root["makespan_us"], JsonValue::Number(JsonNum::UInt(10)));

    let (code, out) = run_cli(include_str!("fixtures/heterogeneous_gpu.json"), &[]);
    assert_eq!(code, 0);
    let JsonValue::Object(root) = parse_json(out.trim()).unwrap() else {
        panic!("expected object");
    };
    assert_eq!(root["status"], JsonValue::String("ok".into()));
    assert!(root.contains_key("observations"));

    let (code, _) = run_cli(include_str!("fixtures/infeasible_memory.json"), &[]);
    assert_eq!(code, 3);

    let (code, _) = run_cli(include_str!("fixtures/cycle_invalid.json"), &[]);
    assert_eq!(code, 2);
}

#[test]
fn cli_rejects_unknown_fields_duplicates_bad_args_and_plan_actuals() {
    let dup = r#"{"version":1,"version":1,"mode":"plan","policy":"heft","seed":1,"devices":[],"tasks":[],"edges":[]}"#;
    assert_eq!(run_cli(dup, &[]).0, 2);

    let extra = r#"{"version":1,"mode":"plan","policy":"heft","seed":1,"exec":"sh","devices":[],"tasks":[],"edges":[]}"#;
    assert_eq!(run_cli(extra, &[]).0, 2);

    let plan_actuals = r#"{"version":1,"mode":"plan","policy":"heft","seed":1,"actual_durations":{},"devices":[],"tasks":[],"edges":[]}"#;
    assert_eq!(run_cli(plan_actuals, &[]).0, 2);

    let trailing = r#"{"version":1} junk"#;
    assert_eq!(run_cli(trailing, &[]).0, 2);

    assert_eq!(run_cli("", &["--bad-flag"]).0, 2);
    assert_eq!(run_cli("", &["--version"]).0, 0);

    // Reject '+' sign in \uXXXX escape sequences.
    assert!(parse_json(r#""\u+041""#).is_err());
    assert_eq!(
        parse_json(r#""\u0041""#).unwrap(),
        JsonValue::String("A".into())
    );
}

#[cfg(unix)]
#[test]
fn cli_rejects_non_utf8_arg_without_panicking() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let bin = env!("CARGO_BIN_EXE_hybrid-ml-scheduler");
    let bad_arg = OsString::from_vec(vec![0x66, 0x6f, 0x80]);
    let status = Command::new(bin)
        .arg(bad_arg)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .status()
        .expect("run scheduler with non-utf8 arg");
    assert_eq!(status.code(), Some(2));
}
