//! Typed domain records, policy parameters, limits, and error definitions.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// Maximum byte length allowed for custom `DeviceKind` names.
pub const MAX_DEVICE_KIND_LEN: usize = 128;

/// Maximum number of warmup observations accepted per request.
pub const MAX_OBSERVATIONS: usize = 100_000;

/// Hard input and graph bounds enforced before scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_input_bytes: usize,
    pub max_tasks: usize,
    pub max_devices: usize,
    pub max_edges: usize,
    pub max_features: usize,
    pub max_id_len: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_input_bytes: 16 * 1024 * 1024,
            max_tasks: 10_000,
            max_devices: 256,
            max_edges: 100_000,
            max_features: 64,
            max_id_len: 128,
        }
    }
}

/// Unique task identifier.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub String);

impl TaskId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Unique device identifier.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId(pub String);

impl DeviceId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Device class used to partition online runtime models.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceKind {
    Cpu,
    Gpu,
    Npu,
    Custom(String),
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Gpu => f.write_str("gpu"),
            Self::Npu => f.write_str("npu"),
            Self::Custom(name) => f.write_str(name),
        }
    }
}

/// Validates a device kind string against byte length and character rules before allocation.
pub fn validate_device_kind_name(raw: &str, max_len: usize) -> Result<(), SchedulerError> {
    let limit = max_len.min(MAX_DEVICE_KIND_LEN);
    if raw.is_empty() {
        return Err(SchedulerError::InvalidInput(
            "device kind must not be empty".to_string(),
        ));
    }
    if raw.len() > limit {
        return Err(SchedulerError::InvalidInput(format!(
            "device kind exceeds max length {limit}"
        )));
    }
    if raw.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(SchedulerError::InvalidInput(
            "device kind must not contain whitespace or control characters".to_string(),
        ));
    }
    Ok(())
}

impl FromStr for DeviceKind {
    type Err = SchedulerError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        validate_device_kind_name(raw, MAX_DEVICE_KIND_LEN)?;
        let lower = raw.to_ascii_lowercase();
        match lower.as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "npu" => Ok(Self::Npu),
            _ => Ok(Self::Custom(lower)),
        }
    }
}

/// Execution mode accepted by the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunMode {
    Simulate,
    Plan,
}

impl fmt::Display for RunMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Simulate => f.write_str("simulate"),
            Self::Plan => f.write_str("plan"),
        }
    }
}

impl FromStr for RunMode {
    type Err = SchedulerError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "simulate" => Ok(Self::Simulate),
            "plan" => Ok(Self::Plan),
            other => Err(SchedulerError::InvalidInput(format!(
                "unsupported mode: {other}"
            ))),
        }
    }
}

/// Scheduling policy selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyKind {
    FifoEft,
    Heft,
    RlsHeft,
    LinUcb,
}

impl fmt::Display for PolicyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FifoEft => f.write_str("fifo_eft"),
            Self::Heft => f.write_str("heft"),
            Self::RlsHeft => f.write_str("rls_heft"),
            Self::LinUcb => f.write_str("linucb"),
        }
    }
}

impl FromStr for PolicyKind {
    type Err = SchedulerError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "fifo_eft" => Ok(Self::FifoEft),
            "heft" => Ok(Self::Heft),
            "rls_heft" => Ok(Self::RlsHeft),
            "linucb" => Ok(Self::LinUcb),
            other => Err(SchedulerError::InvalidInput(format!(
                "unsupported policy: {other}"
            ))),
        }
    }
}

/// Tunable parameters for online prediction and bandit policies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyParams {
    pub rls_alpha: f64,
    pub rls_lambda: f64,
    pub bandit_alpha: f64,
    pub bandit_beta: f64,
    pub reward_horizon_us: u64,
}

impl Default for PolicyParams {
    fn default() -> Self {
        Self {
            rls_alpha: 1.0,
            rls_lambda: 0.99,
            bandit_alpha: 1.0,
            bandit_beta: 0.5,
            reward_horizon_us: 1_000_000,
        }
    }
}

/// Exclusive non-preemptive execution lane with dedicated memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub id: DeviceId,
    pub kind: DeviceKind,
    pub memory_bytes: u64,
    pub available_us: u64,
}

/// Task node with eligibility, cold-start runtime estimates, features, and parents.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    pub id: TaskId,
    pub arrival_us: u64,
    pub memory_bytes: u64,
    pub eligible: Vec<DeviceId>,
    pub est_duration_us: BTreeMap<DeviceId, u64>,
    pub features: Vec<f64>,
    pub parents: Vec<TaskId>,
}

/// Directed dependency edge with cross-device transfer latency.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edge {
    pub parent: TaskId,
    pub child: TaskId,
    pub transfer_us: u64,
}

/// Complete scheduling problem definition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Workload {
    pub devices: Vec<Device>,
    pub tasks: Vec<Task>,
    pub edges: Vec<Edge>,
}

/// Planned or simulated task execution interval on a single device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assignment {
    pub task_id: TaskId,
    pub device_id: DeviceId,
    pub start_us: u64,
    pub finish_us: u64,
}

/// Observed runtime revealed strictly upon task completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observation {
    pub task_id: TaskId,
    pub device_id: DeviceId,
    pub actual_us: u64,
    pub completed_us: u64,
}

/// Complete schedule output produced by a policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub assignments: Vec<Assignment>,
    pub makespan_us: u64,
    pub policy: PolicyKind,
    pub seed: u64,
}

/// Diagnostic counters reported alongside a schedule.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolicyMetrics {
    pub rls_updates: u64,
    pub rls_rejected: u64,
    pub bandit_updates: u64,
    pub bandit_rejected: u64,
    pub prediction_mae_us: Option<f64>,
}

/// Error categories mapped directly to CLI exit codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedulerError {
    InvalidInput(String),
    Infeasible(String),
    Internal(String),
}

impl SchedulerError {
    /// Exit code contract: `2` invalid input, `3` infeasible, `4` internal error.
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::InvalidInput(_) => 2,
            Self::Infeasible(_) => 3,
            Self::Internal(_) => 4,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidInput(_) => "invalid_input",
            Self::Infeasible(_) => "infeasible",
            Self::Internal(_) => "internal_error",
        }
    }
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Infeasible(msg) => write!(f, "infeasible workload: {msg}"),
            Self::Internal(msg) => write!(f, "internal error: {msg}"),
        }
    }
}

impl std::error::Error for SchedulerError {}
