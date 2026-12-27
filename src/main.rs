use std::io::{self, Read, Write};
use std::process::ExitCode;

use hybrid_ml_scheduler::domain::{Limits, PolicyMetrics, RunMode, SchedulerError};
use hybrid_ml_scheduler::scheduler::schedule_static;
use hybrid_ml_scheduler::sim::{simulate, SimResult};
use hybrid_ml_scheduler::wire::{decode_request, encode_error_response, encode_success_response};

fn run() -> Result<String, SchedulerError> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--version" {
        return Ok(format!(
            "{{\"version\":1,\"crate\":\"hybrid-ml-scheduler\",\"pkg_version\":\"{}\"}}",
            env!("CARGO_PKG_VERSION")
        ));
    }
    if !args.is_empty() {
        return Err(SchedulerError::InvalidInput(format!(
            "unexpected CLI arguments: {args:?}"
        )));
    }

    let limits = Limits::default();
    let mut buf = Vec::new();
    io::stdin()
        .take((limits.max_input_bytes as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|e| SchedulerError::Internal(format!("failed to read stdin: {e}")))?;
    if buf.len() > limits.max_input_bytes {
        return Err(SchedulerError::InvalidInput(format!(
            "stdin payload exceeds limit {} bytes",
            limits.max_input_bytes
        )));
    }
    let raw = String::from_utf8(buf)
        .map_err(|e| SchedulerError::InvalidInput(format!("stdin must be valid UTF-8: {e}")))?;

    let req = decode_request(&raw, &limits)?;
    let result = match req.mode {
        RunMode::Plan => {
            if matches!(
                req.policy,
                hybrid_ml_scheduler::domain::PolicyKind::FifoEft
                    | hybrid_ml_scheduler::domain::PolicyKind::Heft
            ) && req.observations.is_empty()
            {
                let schedule = schedule_static(&req.workload, req.policy, req.seed, &req.params)?;
                SimResult {
                    schedule,
                    observations: Vec::new(),
                    metrics: PolicyMetrics::default(),
                }
            } else {
                simulate(
                    &req.workload,
                    req.policy,
                    req.seed,
                    &req.params,
                    None,
                    &req.observations,
                )?
            }
        }
        RunMode::Simulate => simulate(
            &req.workload,
            req.policy,
            req.seed,
            &req.params,
            req.actual_durations.as_ref(),
            &req.observations,
        )?,
    };

    encode_success_response(req.mode, &req.workload, &result)
}

fn write_stdout_line(line: &str) -> io::Result<()> {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    writeln!(handle, "{line}")?;
    handle.flush()
}

fn main() -> ExitCode {
    match run() {
        Ok(json) => {
            if write_stdout_line(&json).is_err() {
                ExitCode::from(4)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(err) => {
            let code = err.exit_code() as u8;
            if write_stdout_line(&encode_error_response(&err)).is_err() {
                ExitCode::from(4)
            } else {
                ExitCode::from(code)
            }
        }
    }
}
