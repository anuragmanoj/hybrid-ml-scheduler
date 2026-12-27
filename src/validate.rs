//! Input limits, structural validation, DAG feasibility, and schedule verification.

use std::collections::{BTreeMap, BTreeSet};

use crate::domain::{
    Device, DeviceId, Edge, Limits, Observation, PolicyParams, SchedulerError, Task, TaskId,
    Workload,
};

/// Directed task adjacency map storing edge transfer latencies in microseconds.
pub type AdjacencyMap = BTreeMap<TaskId, BTreeMap<TaskId, u64>>;

/// Canonicalized dependency maps produced after validating a workload.
#[derive(Clone, Debug)]
pub struct ValidatedWorkload {
    pub devices: BTreeMap<DeviceId, Device>,
    pub tasks: BTreeMap<TaskId, Task>,
    /// Map `child -> { parent -> transfer_us }`.
    pub parents: AdjacencyMap,
    /// Map `parent -> { child -> transfer_us }`.
    pub children: AdjacencyMap,
    /// Map `task_id -> sorted feasible eligible device IDs`.
    pub feasible: BTreeMap<TaskId, Vec<DeviceId>>,
    pub feature_dim: usize,
}

/// Validates an identifier string against length and control-character rules.
pub fn validate_id(label: &str, raw: &str, limits: &Limits) -> Result<(), SchedulerError> {
    if raw.is_empty() {
        return Err(SchedulerError::InvalidInput(format!(
            "{label} must not be empty"
        )));
    }
    if raw.len() > limits.max_id_len {
        return Err(SchedulerError::InvalidInput(format!(
            "{label} exceeds max length {}",
            limits.max_id_len
        )));
    }
    if raw.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(SchedulerError::InvalidInput(format!(
            "{label} '{raw}' contains whitespace or control characters"
        )));
    }
    Ok(())
}

/// Validates RLS and LinUCB numerical policy parameters.
pub fn validate_policy_params(params: &PolicyParams) -> Result<(), SchedulerError> {
    if !params.rls_alpha.is_finite() || params.rls_alpha <= 0.0 {
        return Err(SchedulerError::InvalidInput(
            "rls_alpha must be finite and > 0".to_string(),
        ));
    }
    if !params.rls_lambda.is_finite() || params.rls_lambda <= 0.0 || params.rls_lambda > 1.0 {
        return Err(SchedulerError::InvalidInput(
            "rls_lambda must be finite and in (0, 1]".to_string(),
        ));
    }
    if !params.bandit_alpha.is_finite() || params.bandit_alpha <= 0.0 {
        return Err(SchedulerError::InvalidInput(
            "bandit_alpha must be finite and > 0".to_string(),
        ));
    }
    if !params.bandit_beta.is_finite() || params.bandit_beta < 0.0 {
        return Err(SchedulerError::InvalidInput(
            "bandit_beta must be finite and >= 0".to_string(),
        ));
    }
    if params.reward_horizon_us == 0 {
        return Err(SchedulerError::InvalidInput(
            "reward_horizon_us must be > 0".to_string(),
        ));
    }
    Ok(())
}

/// Validates device records and returns a deterministic ID-sorted map.
pub fn validate_devices(
    devices: &[Device],
    limits: &Limits,
) -> Result<BTreeMap<DeviceId, Device>, SchedulerError> {
    if devices.len() > limits.max_devices {
        return Err(SchedulerError::InvalidInput(format!(
            "device count {} exceeds limit {}",
            devices.len(),
            limits.max_devices
        )));
    }
    let mut map = BTreeMap::new();
    for dev in devices {
        validate_id("device id", dev.id.as_str(), limits)?;
        if map.insert(dev.id.clone(), dev.clone()).is_some() {
            return Err(SchedulerError::InvalidInput(format!(
                "duplicate device id '{}'",
                dev.id
            )));
        }
    }
    Ok(map)
}

/// Validates tasks, runtime estimates, feature dimensions, and eligible device references.
pub fn validate_tasks(
    tasks: &[Task],
    devices: &BTreeMap<DeviceId, Device>,
    limits: &Limits,
) -> Result<(BTreeMap<TaskId, Task>, usize), SchedulerError> {
    if tasks.len() > limits.max_tasks {
        return Err(SchedulerError::InvalidInput(format!(
            "task count {} exceeds limit {}",
            tasks.len(),
            limits.max_tasks
        )));
    }
    let mut map = BTreeMap::new();
    let mut expected_dim: Option<usize> = None;

    for task in tasks {
        validate_id("task id", task.id.as_str(), limits)?;
        if task.features.len() > limits.max_features {
            return Err(SchedulerError::InvalidInput(format!(
                "task '{}' feature count {} exceeds limit {}",
                task.id,
                task.features.len(),
                limits.max_features
            )));
        }
        if task.features.iter().any(|v| !v.is_finite()) {
            return Err(SchedulerError::InvalidInput(format!(
                "task '{}' contains non-finite feature value",
                task.id
            )));
        }
        match expected_dim {
            None => expected_dim = Some(task.features.len()),
            Some(dim) if dim != task.features.len() => {
                return Err(SchedulerError::InvalidInput(format!(
                    "task '{}' feature dim {} differs from expected {}",
                    task.id,
                    task.features.len(),
                    dim
                )));
            }
            Some(_) => {}
        }

        let mut seen_eligible = BTreeSet::new();
        for dev_id in &task.eligible {
            validate_id("eligible device id", dev_id.as_str(), limits)?;
            if !devices.contains_key(dev_id) {
                return Err(SchedulerError::InvalidInput(format!(
                    "task '{}' references unknown device '{}'",
                    task.id, dev_id
                )));
            }
            if !seen_eligible.insert(dev_id.clone()) {
                return Err(SchedulerError::InvalidInput(format!(
                    "task '{}' lists duplicate eligible device '{}'",
                    task.id, dev_id
                )));
            }
            match task.est_duration_us.get(dev_id) {
                Some(&dur) if dur > 0 => {}
                Some(_) => {
                    return Err(SchedulerError::InvalidInput(format!(
                        "task '{}' has zero estimated duration on device '{}'",
                        task.id, dev_id
                    )));
                }
                None => {
                    return Err(SchedulerError::InvalidInput(format!(
                        "task '{}' missing estimated duration on eligible device '{}'",
                        task.id, dev_id
                    )));
                }
            }
        }
        for dev_id in task.est_duration_us.keys() {
            if !seen_eligible.contains(dev_id) {
                return Err(SchedulerError::InvalidInput(format!(
                    "task '{}' provides duration for ineligible device '{}'",
                    task.id, dev_id
                )));
            }
        }

        if map.insert(task.id.clone(), task.clone()).is_some() {
            return Err(SchedulerError::InvalidInput(format!(
                "duplicate task id '{}'",
                task.id
            )));
        }
    }

    Ok((map, expected_dim.unwrap_or(0)))
}

/// Validates and merges `task.parents` (default zero transfer) with explicit `edges`.
pub fn validate_edges(
    tasks: &BTreeMap<TaskId, Task>,
    edges: &[Edge],
    limits: &Limits,
) -> Result<(AdjacencyMap, AdjacencyMap), SchedulerError> {
    if edges.len() > limits.max_edges {
        return Err(SchedulerError::InvalidInput(format!(
            "edge count {} exceeds limit {}",
            edges.len(),
            limits.max_edges
        )));
    }
    let mut parents: BTreeMap<TaskId, BTreeMap<TaskId, u64>> = tasks
        .keys()
        .map(|id| (id.clone(), BTreeMap::new()))
        .collect();
    let mut children: BTreeMap<TaskId, BTreeMap<TaskId, u64>> = tasks
        .keys()
        .map(|id| (id.clone(), BTreeMap::new()))
        .collect();

    let mut seen_edges = BTreeSet::new();
    for edge in edges {
        if !tasks.contains_key(&edge.parent) {
            return Err(SchedulerError::InvalidInput(format!(
                "edge references unknown parent '{}'",
                edge.parent
            )));
        }
        if !tasks.contains_key(&edge.child) {
            return Err(SchedulerError::InvalidInput(format!(
                "edge references unknown child '{}'",
                edge.child
            )));
        }
        if edge.parent == edge.child {
            return Err(SchedulerError::InvalidInput(format!(
                "self-dependency on task '{}'",
                edge.parent
            )));
        }
        if !seen_edges.insert((edge.parent.clone(), edge.child.clone())) {
            return Err(SchedulerError::InvalidInput(format!(
                "duplicate edge '{}' -> '{}'",
                edge.parent, edge.child
            )));
        }
        parents
            .get_mut(&edge.child)
            .expect("validated child exists")
            .insert(edge.parent.clone(), edge.transfer_us);
        children
            .get_mut(&edge.parent)
            .expect("validated parent exists")
            .insert(edge.child.clone(), edge.transfer_us);
    }

    for (task_id, task) in tasks {
        let mut seen_parents = BTreeSet::new();
        for parent_id in &task.parents {
            if !tasks.contains_key(parent_id) {
                return Err(SchedulerError::InvalidInput(format!(
                    "task '{}' references missing parent '{}'",
                    task_id, parent_id
                )));
            }
            if parent_id == task_id {
                return Err(SchedulerError::InvalidInput(format!(
                    "self-dependency on task '{}'",
                    task_id
                )));
            }
            if !seen_parents.insert(parent_id.clone()) {
                return Err(SchedulerError::InvalidInput(format!(
                    "task '{}' lists duplicate parent '{}'",
                    task_id, parent_id
                )));
            }
            parents
                .get_mut(task_id)
                .expect("validated child exists")
                .entry(parent_id.clone())
                .or_insert(0);
            children
                .get_mut(parent_id)
                .expect("validated parent exists")
                .entry(task_id.clone())
                .or_insert(0);
        }
    }

    let merged_edges: usize = parents.values().map(BTreeMap::len).sum();
    if merged_edges > limits.max_edges {
        return Err(SchedulerError::InvalidInput(format!(
            "merged edge count {merged_edges} exceeds limit {}",
            limits.max_edges
        )));
    }
    Ok((parents, children))
}

/// Validates historical/warm-start observations against known tasks and devices.
pub fn validate_observations(
    observations: &[Observation],
    workload: &Workload,
    limits: &Limits,
) -> Result<(), SchedulerError> {
    let devices: BTreeSet<&DeviceId> = workload.devices.iter().map(|d| &d.id).collect();
    let tasks: BTreeSet<&TaskId> = workload.tasks.iter().map(|t| &t.id).collect();
    for obs in observations {
        validate_id("observation task id", obs.task_id.as_str(), limits)?;
        validate_id("observation device id", obs.device_id.as_str(), limits)?;
        if !tasks.contains(&obs.task_id) {
            return Err(SchedulerError::InvalidInput(format!(
                "observation references unknown task '{}'",
                obs.task_id
            )));
        }
        if !devices.contains(&obs.device_id) {
            return Err(SchedulerError::InvalidInput(format!(
                "observation references unknown device '{}'",
                obs.device_id
            )));
        }
        if obs.actual_us == 0 {
            return Err(SchedulerError::InvalidInput(format!(
                "observation for task '{}' has zero actual_us",
                obs.task_id
            )));
        }
    }
    Ok(())
}
