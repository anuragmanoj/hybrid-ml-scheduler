//! Deterministic topological ordering and fixed-point HEFT upward ranks.

use std::collections::BTreeMap;

use crate::domain::{DeviceId, SchedulerError, TaskId};
use crate::validate::{validate_dag, ValidatedWorkload};

/// Fixed-point rank scale (`10^-6 us` per unit) for cross-language parity.
pub const RANK_SCALE: u128 = 1_000_000;

/// Returns deterministic Kahn topological order for a validated workload.
pub fn topological_order(validated: &ValidatedWorkload) -> Result<Vec<TaskId>, SchedulerError> {
    validate_dag(validated.tasks(), validated.parents(), validated.children())
}

/// Computes `round_half_up(sum * RANK_SCALE / count)` using checked `u128` math.
pub fn mean_scaled(sum: u128, count: u128) -> Result<u128, SchedulerError> {
    if count == 0 {
        return Err(SchedulerError::InvalidInput(
            "cannot average over zero elements".to_string(),
        ));
    }
    let scaled = sum.checked_mul(RANK_SCALE).ok_or_else(|| {
        SchedulerError::InvalidInput("arithmetic overflow scaling mean rank".to_string())
    })?;
    let rounded = scaled.checked_add(count / 2).ok_or_else(|| {
        SchedulerError::InvalidInput("arithmetic overflow rounding mean rank".to_string())
    })?;
    Ok(rounded / count)
}

/// Counts common elements between two strictly sorted device ID slices.
fn count_common(left: &[DeviceId], right: &[DeviceId]) -> u128 {
    let (mut i, mut j, mut common) = (0usize, 0usize, 0u128);
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                common += 1;
                i += 1;
                j += 1;
            }
        }
    }
    common
}

/// Validates that a device ID slice is non-empty and strictly sorted (no duplicates).
fn validate_sorted_unique(devices: &[DeviceId], label: &str) -> Result<(), SchedulerError> {
    if devices.is_empty() {
        return Err(SchedulerError::InvalidInput(format!(
            "{label} feasible device set must not be empty"
        )));
    }
    for pair in devices.windows(2) {
        if pair[0] >= pair[1] {
            return Err(SchedulerError::InvalidInput(format!(
                "{label} feasible device set must be strictly sorted and unique"
            )));
        }
    }
    Ok(())
}

/// Computes average transfer cost across eligible device pairs (`0` on same device).
pub fn mean_transfer_scaled(
    transfer_us: u64,
    parent_feasible: &[DeviceId],
    child_feasible: &[DeviceId],
) -> Result<u128, SchedulerError> {
    validate_sorted_unique(parent_feasible, "parent")?;
    validate_sorted_unique(child_feasible, "child")?;
    if transfer_us == 0 {
        return Ok(0);
    }
    let total_pairs = (parent_feasible.len() as u128)
        .checked_mul(child_feasible.len() as u128)
        .ok_or_else(|| SchedulerError::InvalidInput("device pair count overflow".to_string()))?;
    let common = count_common(parent_feasible, child_feasible);
    let diff_pairs = total_pairs - common;
    if diff_pairs == 0 {
        return Ok(0);
    }
    let sum = (transfer_us as u128)
        .checked_mul(diff_pairs)
        .ok_or_else(|| {
            SchedulerError::InvalidInput(
                "arithmetic overflow summing transfer latencies".to_string(),
            )
        })?;
    mean_scaled(sum, total_pairs)
}

/// Computes exact fixed-point HEFT upward ranks (`10^-6 us`) in reverse topological order.
///
/// When `duration_overrides` is provided, each task uses the supplied duration map
/// instead of its static `est_duration_us` (used by online prediction policies).
pub fn upward_ranks(
    validated: &ValidatedWorkload,
    duration_overrides: Option<&BTreeMap<TaskId, BTreeMap<DeviceId, u64>>>,
) -> Result<BTreeMap<TaskId, u128>, SchedulerError> {
    let order = topological_order(validated)?;
    let mut ranks = BTreeMap::new();

    for task_id in order.iter().rev() {
        let task = &validated.tasks()[task_id];
        let feas = &validated.feasible()[task_id];
        let mut dur_sum = 0u128;
        for dev_id in feas {
            let dur = duration_overrides
                .and_then(|m| m.get(task_id))
                .and_then(|m| m.get(dev_id))
                .copied()
                .unwrap_or_else(|| task.est_duration_us[dev_id]);
            if dur == 0 {
                return Err(SchedulerError::InvalidInput(format!(
                    "zero duration while ranking task '{task_id}' on device '{dev_id}'"
                )));
            }
            dur_sum = dur_sum.checked_add(dur as u128).ok_or_else(|| {
                SchedulerError::InvalidInput("arithmetic overflow summing task durations".into())
            })?;
        }
        let w_bar = mean_scaled(dur_sum, feas.len() as u128)?;

        let mut best_succ = 0u128;
        for (child_id, &transfer_us) in &validated.children()[task_id] {
            let c_bar = mean_transfer_scaled(transfer_us, feas, &validated.feasible()[child_id])?;
            let child_rank = ranks[child_id];
            let cand = c_bar.checked_add(child_rank).ok_or_else(|| {
                SchedulerError::InvalidInput("arithmetic overflow accumulating upward rank".into())
            })?;
            if cand > best_succ {
                best_succ = cand;
            }
        }

        let rank = w_bar.checked_add(best_succ).ok_or_else(|| {
            SchedulerError::InvalidInput("arithmetic overflow computing task rank".into())
        })?;
        ranks.insert(task_id.clone(), rank);
    }

    Ok(ranks)
}
