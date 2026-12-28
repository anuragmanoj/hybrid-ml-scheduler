//! Input limits, structural validation, DAG feasibility, and schedule verification.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use crate::domain::{
    validate_device_kind_name, Assignment, Device, DeviceId, DeviceKind, Edge, Limits, Observation,
    PolicyParams, Schedule, SchedulerError, Task, TaskId, Workload, MAX_OBSERVATIONS,
};

/// Directed task adjacency map storing edge transfer latencies in microseconds.
pub type AdjacencyMap = BTreeMap<TaskId, BTreeMap<TaskId, u64>>;

/// Canonicalized dependency maps produced after validating a workload.
#[derive(Clone, Debug)]
pub struct ValidatedWorkload {
    devices: BTreeMap<DeviceId, Device>,
    tasks: BTreeMap<TaskId, Task>,
    /// Map `child -> { parent -> transfer_us }`.
    parents: AdjacencyMap,
    /// Map `parent -> { child -> transfer_us }`.
    children: AdjacencyMap,
    /// Map `task_id -> sorted feasible eligible device IDs`.
    feasible: BTreeMap<TaskId, Vec<DeviceId>>,
    feature_dim: usize,
}

impl ValidatedWorkload {
    pub fn devices(&self) -> &BTreeMap<DeviceId, Device> {
        &self.devices
    }

    pub fn tasks(&self) -> &BTreeMap<TaskId, Task> {
        &self.tasks
    }

    pub fn parents(&self) -> &AdjacencyMap {
        &self.parents
    }

    pub fn children(&self) -> &AdjacencyMap {
        &self.children
    }

    pub fn feasible(&self) -> &BTreeMap<TaskId, Vec<DeviceId>> {
        &self.feasible
    }

    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }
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
            "{label} {raw:?} contains whitespace or control characters"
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
        if let DeviceKind::Custom(name) = &dev.kind {
            validate_device_kind_name(name, limits.max_id_len)?;
        }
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
    if observations.len() > MAX_OBSERVATIONS {
        return Err(SchedulerError::InvalidInput(format!(
            "observation count {} exceeds limit {MAX_OBSERVATIONS}",
            observations.len()
        )));
    }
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

/// Checks acyclicity with deterministic Kahn topological sorting.
pub fn validate_dag(
    tasks: &BTreeMap<TaskId, Task>,
    parents: &AdjacencyMap,
    children: &AdjacencyMap,
) -> Result<Vec<TaskId>, SchedulerError> {
    let mut indegree: BTreeMap<TaskId, usize> = parents
        .iter()
        .map(|(id, ps)| (id.clone(), ps.len()))
        .collect();
    let mut ready: BinaryHeap<Reverse<TaskId>> = indegree
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(id, _)| Reverse(id.clone()))
        .collect();
    let mut order = Vec::with_capacity(tasks.len());

    while let Some(Reverse(node)) = ready.pop() {
        order.push(node.clone());
        if let Some(nexts) = children.get(&node) {
            for child in nexts.keys() {
                let deg = indegree.get_mut(child).expect("child exists in indegree");
                *deg -= 1;
                if *deg == 0 {
                    ready.push(Reverse(child.clone()));
                }
            }
        }
    }

    if order.len() != tasks.len() {
        return Err(SchedulerError::InvalidInput(
            "task dependency graph contains a cycle".to_string(),
        ));
    }
    Ok(order)
}

/// Computes sorted feasible eligible devices per task and rejects infeasible tasks.
pub fn validate_feasibility(
    tasks: &BTreeMap<TaskId, Task>,
    devices: &BTreeMap<DeviceId, Device>,
) -> Result<BTreeMap<TaskId, Vec<DeviceId>>, SchedulerError> {
    let mut feasible = BTreeMap::new();
    for (task_id, task) in tasks {
        if task.eligible.is_empty() {
            return Err(SchedulerError::Infeasible(format!(
                "task '{task_id}' has no eligible devices"
            )));
        }
        let mut eligible_ok = Vec::new();
        let mut overflow_count = 0usize;
        for dev_id in &task.eligible {
            let dev = devices.get(dev_id).expect("validated device exists");
            if dev.memory_bytes >= task.memory_bytes {
                let dur = task.est_duration_us[dev_id];
                if dev
                    .available_us
                    .max(task.arrival_us)
                    .checked_add(dur)
                    .is_none()
                {
                    overflow_count += 1;
                } else {
                    eligible_ok.push(dev_id.clone());
                }
            }
        }
        if eligible_ok.is_empty() {
            if overflow_count > 0 {
                return Err(SchedulerError::InvalidInput(format!(
                    "task '{task_id}' overflows u64 timestamp bounds on all feasible devices"
                )));
            }
            return Err(SchedulerError::Infeasible(format!(
                "task '{task_id}' requires {} bytes, exceeding every eligible device",
                task.memory_bytes
            )));
        }
        eligible_ok.sort();
        feasible.insert(task_id.clone(), eligible_ok);
    }
    Ok(feasible)
}

/// Runs full workload validation: limits, records, edges, DAG acyclicity, and feasibility.
pub fn validate_workload(
    workload: &Workload,
    limits: &Limits,
) -> Result<ValidatedWorkload, SchedulerError> {
    let devices = validate_devices(&workload.devices, limits)?;
    let (tasks, feature_dim) = validate_tasks(&workload.tasks, &devices, limits)?;
    let (parents, children) = validate_edges(&tasks, &workload.edges, limits)?;
    let _order = validate_dag(&tasks, &parents, &children)?;
    let feasible = validate_feasibility(&tasks, &devices)?;
    Ok(ValidatedWorkload {
        devices,
        tasks,
        parents,
        children,
        feasible,
        feature_dim,
    })
}

/// Checks if a schedule satisfies assignment, eligibility, memory, precedence, and overlap rules.
pub fn verify_schedule(
    workload: &Workload,
    schedule: &Schedule,
    expected_durations: Option<&BTreeMap<TaskId, u64>>,
    limits: &Limits,
) -> Result<(), SchedulerError> {
    let validated = validate_workload(workload, limits)?;
    if schedule.assignments.len() != validated.tasks.len() {
        return Err(SchedulerError::Internal(format!(
            "schedule assigned {} tasks, expected {}",
            schedule.assignments.len(),
            validated.tasks.len()
        )));
    }
    let mut by_task: BTreeMap<&TaskId, &Assignment> = BTreeMap::new();
    let mut by_device: BTreeMap<&DeviceId, Vec<&Assignment>> = BTreeMap::new();
    let mut max_finish = 0u64;

    for asgn in &schedule.assignments {
        let task = validated.tasks.get(&asgn.task_id).ok_or_else(|| {
            SchedulerError::Internal(format!(
                "schedule references unknown task '{}'",
                asgn.task_id
            ))
        })?;
        let dev = validated.devices.get(&asgn.device_id).ok_or_else(|| {
            SchedulerError::Internal(format!(
                "schedule references unknown device '{}'",
                asgn.device_id
            ))
        })?;
        if by_task.insert(&asgn.task_id, asgn).is_some() {
            return Err(SchedulerError::Internal(format!(
                "task '{}' assigned more than once",
                asgn.task_id
            )));
        }
        if !validated.feasible[&asgn.task_id].contains(&asgn.device_id) {
            return Err(SchedulerError::Internal(format!(
                "task '{}' assigned to ineligible or undersized device '{}'",
                asgn.task_id, asgn.device_id
            )));
        }
        if asgn.finish_us <= asgn.start_us {
            return Err(SchedulerError::Internal(format!(
                "task '{}' has non-positive duration interval [{}, {})",
                asgn.task_id, asgn.start_us, asgn.finish_us
            )));
        }
        if asgn.start_us < task.arrival_us {
            return Err(SchedulerError::Internal(format!(
                "task '{}' starts at {} before arrival {}",
                asgn.task_id, asgn.start_us, task.arrival_us
            )));
        }
        if asgn.start_us < dev.available_us {
            return Err(SchedulerError::Internal(format!(
                "task '{}' starts at {} before device '{}' availability {}",
                asgn.task_id, asgn.start_us, dev.id, dev.available_us
            )));
        }
        if let Some(durs) = expected_durations {
            let expected = durs.get(&asgn.task_id).copied().ok_or_else(|| {
                SchedulerError::Internal(format!(
                    "missing expected duration for task '{}'",
                    asgn.task_id
                ))
            })?;
            let expected_finish = asgn.start_us.checked_add(expected).ok_or_else(|| {
                SchedulerError::Internal(format!(
                    "finish time overflow verifying task '{}'",
                    asgn.task_id
                ))
            })?;
            if asgn.finish_us != expected_finish {
                return Err(SchedulerError::Internal(format!(
                    "task '{}' finish {} does not match start {} + duration {}",
                    asgn.task_id, asgn.finish_us, asgn.start_us, expected
                )));
            }
        }
        if asgn.finish_us > max_finish {
            max_finish = asgn.finish_us;
        }
        by_device.entry(&asgn.device_id).or_default().push(asgn);
    }

    for (child_id, parent_map) in &validated.parents {
        let child = by_task[child_id];
        for (parent_id, &transfer_us) in parent_map {
            let parent = by_task[parent_id];
            let xfer = if parent.device_id != child.device_id {
                transfer_us
            } else {
                0
            };
            let earliest = parent.finish_us.checked_add(xfer).ok_or_else(|| {
                SchedulerError::Internal(format!(
                    "precedence timestamp overflow on '{parent_id}' -> '{child_id}'"
                ))
            })?;
            if child.start_us < earliest {
                return Err(SchedulerError::Internal(format!(
                    "precedence violated: '{child_id}' starts at {} before '{parent_id}' ready at {}",
                    child.start_us, earliest
                )));
            }
        }
    }

    for (dev_id, mut list) in by_device {
        list.sort_by(|a, b| {
            (a.start_us, a.finish_us, &a.task_id).cmp(&(b.start_us, b.finish_us, &b.task_id))
        });
        for pair in list.windows(2) {
            if pair[0].finish_us > pair[1].start_us {
                return Err(SchedulerError::Internal(format!(
                    "overlap on device '{dev_id}': '{}' [{}, {}) vs '{}' [{}, {})",
                    pair[0].task_id,
                    pair[0].start_us,
                    pair[0].finish_us,
                    pair[1].task_id,
                    pair[1].start_us,
                    pair[1].finish_us
                )));
            }
        }
    }

    if schedule.makespan_us != max_finish {
        return Err(SchedulerError::Internal(format!(
            "makespan {} does not match max finish {}",
            schedule.makespan_us, max_finish
        )));
    }
    Ok(())
}
