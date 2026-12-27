//! Deterministic list-scheduling policies (`fifo_eft` and `heft`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use crate::calendar::DeviceCalendar;
use crate::domain::{
    Assignment, DeviceId, Limits, PolicyKind, PolicyParams, Schedule, SchedulerError, TaskId,
    Workload,
};
use crate::graph::upward_ranks;
use crate::validate::{
    validate_policy_params, validate_workload, verify_schedule, ValidatedWorkload,
};

/// Computes the earliest time task `task_id` can begin on `device_id` given scheduled parents.
pub(crate) fn earliest_ready_us(
    validated: &ValidatedWorkload,
    scheduled: &BTreeMap<TaskId, Assignment>,
    task_id: &TaskId,
    device_id: &DeviceId,
) -> Result<u64, SchedulerError> {
    let mut ready = validated.tasks()[task_id].arrival_us;
    for (parent_id, &transfer_us) in &validated.parents()[task_id] {
        let parent = scheduled.get(parent_id).ok_or_else(|| {
            SchedulerError::Internal(format!(
                "parent '{parent_id}' not scheduled before child '{task_id}'"
            ))
        })?;
        let xfer = if &parent.device_id != device_id {
            transfer_us
        } else {
            0
        };
        let arrived = parent.finish_us.checked_add(xfer).ok_or_else(|| {
            SchedulerError::InvalidInput(format!(
                "arithmetic overflow computing ready time for '{task_id}' from '{parent_id}'"
            ))
        })?;
        if arrived > ready {
            ready = arrived;
        }
    }
    Ok(ready)
}

/// Evaluates all feasible devices and selects minimum `(eft, start, device_id)`.
pub(crate) fn select_best_eft(
    validated: &ValidatedWorkload,
    calendars: &BTreeMap<DeviceId, DeviceCalendar>,
    scheduled: &BTreeMap<TaskId, Assignment>,
    task_id: &TaskId,
    duration_override: Option<&BTreeMap<DeviceId, u64>>,
) -> Result<Assignment, SchedulerError> {
    let task = &validated.tasks()[task_id];
    let mut best: Option<(u64, u64, DeviceId)> = None;

    for dev_id in &validated.feasible()[task_id] {
        let dur = duration_override
            .and_then(|m| m.get(dev_id))
            .copied()
            .unwrap_or_else(|| task.est_duration_us[dev_id]);
        if dur == 0 {
            return Err(SchedulerError::InvalidInput(format!(
                "zero duration for task '{task_id}' on device '{dev_id}'"
            )));
        }
        let ready = earliest_ready_us(validated, scheduled, task_id, dev_id)?;
        let start = calendars[dev_id].earliest_slot(ready, dur)?;
        let finish = start.checked_add(dur).ok_or_else(|| {
            SchedulerError::InvalidInput(format!(
                "finish timestamp overflow for task '{task_id}' on device '{dev_id}'"
            ))
        })?;
        let candidate = (finish, start, dev_id.clone());
        match &best {
            None => best = Some(candidate),
            Some(current) if candidate < *current => best = Some(candidate),
            Some(_) => {}
        }
    }

    let (finish_us, start_us, device_id) = best.ok_or_else(|| {
        SchedulerError::Infeasible(format!("task '{task_id}' has no feasible device"))
    })?;
    Ok(Assignment {
        task_id: task_id.clone(),
        device_id,
        start_us,
        finish_us,
    })
}

pub(crate) fn init_calendars(validated: &ValidatedWorkload) -> BTreeMap<DeviceId, DeviceCalendar> {
    validated
        .devices()
        .iter()
        .map(|(id, dev)| (id.clone(), DeviceCalendar::new(dev.available_us)))
        .collect()
}

pub(crate) fn finalize_schedule(
    workload: &Workload,
    scheduled: BTreeMap<TaskId, Assignment>,
    expected_durations: Option<&BTreeMap<TaskId, u64>>,
    policy: PolicyKind,
    seed: u64,
    limits: &Limits,
) -> Result<Schedule, SchedulerError> {
    let mut assignments: Vec<Assignment> = scheduled.into_values().collect();
    assignments.sort_by(|a, b| {
        (a.start_us, a.finish_us, &a.task_id).cmp(&(b.start_us, b.finish_us, &b.task_id))
    });
    let makespan_us = assignments.iter().map(|a| a.finish_us).max().unwrap_or(0);
    let schedule = Schedule {
        assignments,
        makespan_us,
        policy,
        seed,
    };
    verify_schedule(workload, &schedule, expected_durations, limits)?;
    Ok(schedule)
}

/// Schedules a workload using ready-task FIFO ordering by `(arrival_us, task_id)` and EFT.
pub fn schedule_fifo_eft(workload: &Workload, seed: u64) -> Result<Schedule, SchedulerError> {
    let limits = Limits::default();
    let validated = validate_workload(workload, &limits)?;
    let mut calendars = init_calendars(&validated);
    let mut remaining_deps: BTreeMap<TaskId, usize> = validated
        .parents()
        .iter()
        .map(|(id, ps)| (id.clone(), ps.len()))
        .collect();
    let mut ready = BinaryHeap::new();
    for (task_id, &deg) in &remaining_deps {
        if deg == 0 {
            let arrival = validated.tasks()[task_id].arrival_us;
            ready.push(Reverse((arrival, task_id.clone())));
        }
    }

    let mut scheduled = BTreeMap::new();
    let mut expected = BTreeMap::new();
    while let Some(Reverse((_, task_id))) = ready.pop() {
        let asgn = select_best_eft(&validated, &calendars, &scheduled, &task_id, None)?;
        calendars
            .get_mut(&asgn.device_id)
            .expect("device calendar exists")
            .insert(asgn.start_us, asgn.finish_us, task_id.clone())?;
        expected.insert(
            task_id.clone(),
            validated.tasks()[&task_id].est_duration_us[&asgn.device_id],
        );
        scheduled.insert(task_id.clone(), asgn);

        for child_id in validated.children()[&task_id].keys() {
            let deg = remaining_deps
                .get_mut(child_id)
                .expect("child in remaining_deps");
            *deg -= 1;
            if *deg == 0 {
                let arrival = validated.tasks()[child_id].arrival_us;
                ready.push(Reverse((arrival, child_id.clone())));
            }
        }
    }

    finalize_schedule(
        workload,
        scheduled,
        Some(&expected),
        PolicyKind::FifoEft,
        seed,
        &limits,
    )
}

/// Schedules a workload using HEFT with exact fixed-point upward ranks and gap insertion.
pub fn schedule_heft(workload: &Workload, seed: u64) -> Result<Schedule, SchedulerError> {
    let limits = Limits::default();
    let validated = validate_workload(workload, &limits)?;
    let ranks = upward_ranks(&validated, None)?;
    let mut calendars = init_calendars(&validated);
    let mut remaining_deps: BTreeMap<TaskId, usize> = validated
        .parents()
        .iter()
        .map(|(id, ps)| (id.clone(), ps.len()))
        .collect();
    let mut ready: BinaryHeap<(u128, Reverse<TaskId>)> = BinaryHeap::new();
    for (task_id, &deg) in &remaining_deps {
        if deg == 0 {
            ready.push((ranks[task_id], Reverse(task_id.clone())));
        }
    }

    let mut scheduled = BTreeMap::new();
    let mut expected = BTreeMap::new();
    while let Some((_, Reverse(task_id))) = ready.pop() {
        let asgn = select_best_eft(&validated, &calendars, &scheduled, &task_id, None)?;
        calendars
            .get_mut(&asgn.device_id)
            .expect("device calendar exists")
            .insert(asgn.start_us, asgn.finish_us, task_id.clone())?;
        expected.insert(
            task_id.clone(),
            validated.tasks()[&task_id].est_duration_us[&asgn.device_id],
        );
        scheduled.insert(task_id.clone(), asgn);

        for child_id in validated.children()[&task_id].keys() {
            let deg = remaining_deps
                .get_mut(child_id)
                .expect("child in remaining_deps");
            *deg -= 1;
            if *deg == 0 {
                ready.push((ranks[child_id], Reverse(child_id.clone())));
            }
        }
    }

    finalize_schedule(
        workload,
        scheduled,
        Some(&expected),
        PolicyKind::Heft,
        seed,
        &limits,
    )
}

/// Dispatches a static planning policy after validating parameters and workload.
pub fn schedule_static(
    workload: &Workload,
    policy: PolicyKind,
    seed: u64,
    params: &PolicyParams,
) -> Result<Schedule, SchedulerError> {
    validate_policy_params(params)?;
    match policy {
        PolicyKind::FifoEft => schedule_fifo_eft(workload, seed),
        PolicyKind::Heft => schedule_heft(workload, seed),
        PolicyKind::RlsHeft | PolicyKind::LinUcb => Err(SchedulerError::InvalidInput(format!(
            "policy '{policy}' requires event simulation"
        ))),
    }
}
