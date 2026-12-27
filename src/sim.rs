//! Deterministic discrete-event simulator with delayed completion feedback.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use crate::bandit::{build_context, compute_reward, LinUcbPolicy};
use crate::domain::{
    Assignment, DeviceId, Limits, Observation, PolicyKind, PolicyMetrics, PolicyParams, Schedule,
    SchedulerError, TaskId, Workload,
};
use crate::graph::upward_ranks;
use crate::predict::RlsPredictor;
use crate::scheduler::{finalize_schedule, schedule_fifo_eft, schedule_heft};
use crate::validate::{
    validate_observations, validate_policy_params, validate_workload, ValidatedWorkload,
};

/// Optional ground-truth durations revealed strictly upon completion in `simulate` mode.
pub type ActualDurations = BTreeMap<TaskId, BTreeMap<DeviceId, u64>>;

/// Full output produced by a simulation run.
#[derive(Clone, Debug, PartialEq)]
pub struct SimResult {
    pub schedule: Schedule,
    pub observations: Vec<Observation>,
    pub metrics: PolicyMetrics,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum EventKind {
    Completed = 0,
    Released = 1,
    Wake = 2,
}

fn validate_actuals(
    validated: &ValidatedWorkload,
    actuals: &ActualDurations,
) -> Result<(), SchedulerError> {
    for (task_id, dev_map) in actuals {
        if !validated.tasks().contains_key(task_id) {
            return Err(SchedulerError::InvalidInput(format!(
                "actual_durations references unknown task '{task_id}'"
            )));
        }
        for (dev_id, &dur) in dev_map {
            if !validated.devices().contains_key(dev_id) {
                return Err(SchedulerError::InvalidInput(format!(
                    "actual_durations for task '{task_id}' references unknown device '{dev_id}'"
                )));
            }
            if !validated.tasks()[task_id].eligible.contains(dev_id) {
                return Err(SchedulerError::InvalidInput(format!(
                    "actual_durations for task '{task_id}' references ineligible device '{dev_id}'"
                )));
            }
            if dur == 0 {
                return Err(SchedulerError::InvalidInput(format!(
                    "actual_durations for task '{task_id}' on device '{dev_id}' must be > 0"
                )));
            }
        }
    }
    Ok(())
}

fn ready_time_on_device(
    validated: &ValidatedWorkload,
    completed: &BTreeMap<TaskId, Assignment>,
    task_id: &TaskId,
    dev_id: &DeviceId,
) -> Result<u64, SchedulerError> {
    let mut ready = validated.tasks()[task_id]
        .arrival_us
        .max(validated.devices()[dev_id].available_us);
    for (parent_id, &transfer_us) in &validated.parents()[task_id] {
        let parent = completed.get(parent_id).ok_or_else(|| {
            SchedulerError::Internal(format!(
                "parent '{parent_id}' not completed before child '{task_id}'"
            ))
        })?;
        let xfer = if &parent.device_id != dev_id {
            transfer_us
        } else {
            0
        };
        let t = parent.finish_us.checked_add(xfer).ok_or_else(|| {
            SchedulerError::InvalidInput(format!(
                "ready timestamp overflow for '{task_id}' from '{parent_id}'"
            ))
        })?;
        if t > ready {
            ready = t;
        }
    }
    Ok(ready)
}

fn transfer_delay_on_device(
    validated: &ValidatedWorkload,
    completed: &BTreeMap<TaskId, Assignment>,
    task_id: &TaskId,
    dev_id: &DeviceId,
) -> Result<u64, SchedulerError> {
    let mut max_xfer = 0u64;
    for (parent_id, &transfer_us) in &validated.parents()[task_id] {
        let parent = &completed[parent_id];
        if &parent.device_id != dev_id && transfer_us > max_xfer {
            max_xfer = transfer_us;
        }
    }
    Ok(max_xfer)
}

struct DecisionContext<'a> {
    validated: &'a ValidatedWorkload,
    completed: &'a BTreeMap<TaskId, Assignment>,
    policy: PolicyKind,
    now: u64,
    rls: &'a RlsPredictor,
    bandit: &'a mut LinUcbPolicy,
}

fn choose_device(
    ctx: &mut DecisionContext<'_>,
    idle_ready: &[(DeviceId, u64)],
    task_id: &TaskId,
) -> Result<(DeviceId, u64, Option<Vec<f64>>), SchedulerError> {
    let task = &ctx.validated.tasks()[task_id];
    if matches!(ctx.policy, PolicyKind::LinUcb) {
        let mut best: Option<(f64, DeviceId, u64, Vec<f64>)> = None;
        for (dev_id, _) in idle_ready {
            let kind = &ctx.validated.devices()[dev_id].kind;
            let fallback = task.est_duration_us[dev_id];
            let pred = ctx.rls.predict(kind, &task.features, fallback)?;
            let queue_delay = ctx.now.saturating_sub(task.arrival_us);
            let xfer = transfer_delay_on_device(ctx.validated, ctx.completed, task_id, dev_id)?;
            let feat_ctx = build_context(
                &task.features,
                pred,
                queue_delay,
                xfer,
                ctx.bandit.horizon_us(),
            )?;
            let score = ctx.bandit.score(dev_id, &feat_ctx)?;
            let replace = match &best {
                None => true,
                Some((best_score, best_dev, _, _)) => match score.total_cmp(best_score) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => dev_id < best_dev,
                    std::cmp::Ordering::Less => false,
                },
            };
            if replace {
                best = Some((score, dev_id.clone(), pred, feat_ctx));
            }
        }
        let (_, dev_id, pred, feat_ctx) = best.expect("idle_ready is non-empty");
        return Ok((dev_id, pred, Some(feat_ctx)));
    }

    let mut best: Option<(u64, DeviceId, u64)> = None;
    for (dev_id, ready_us) in idle_ready {
        let fallback = task.est_duration_us[dev_id];
        let pred = if matches!(ctx.policy, PolicyKind::RlsHeft) {
            ctx.rls.predict(
                &ctx.validated.devices()[dev_id].kind,
                &task.features,
                fallback,
            )?
        } else {
            fallback
        };
        let eft = (*ready_us).max(ctx.now).checked_add(pred).ok_or_else(|| {
            SchedulerError::InvalidInput(format!(
                "predicted finish overflow for '{task_id}' on '{dev_id}'"
            ))
        })?;
        let replace = match &best {
            None => true,
            Some((best_eft, best_dev, _)) => (eft, dev_id) < (*best_eft, best_dev),
        };
        if replace {
            best = Some((eft, dev_id.clone(), pred));
        }
    }
    let (_, dev_id, pred) = best.expect("idle_ready is non-empty");
    Ok((dev_id, pred, None))
}

fn predict_ranks(
    validated: &ValidatedWorkload,
    rls: &RlsPredictor,
) -> Result<BTreeMap<TaskId, u128>, SchedulerError> {
    let mut overrides = BTreeMap::new();
    for (task_id, task) in validated.tasks() {
        let mut dev_map = BTreeMap::new();
        for dev_id in &validated.feasible()[task_id] {
            let kind = &validated.devices()[dev_id].kind;
            let pred = rls.predict(kind, &task.features, task.est_duration_us[dev_id])?;
            dev_map.insert(dev_id.clone(), pred);
        }
        overrides.insert(task_id.clone(), dev_map);
    }
    upward_ranks(validated, Some(&overrides))
}

/// Runs a causal discrete-event simulation or delegates static policies when no actuals drift.
pub fn simulate(
    workload: &Workload,
    policy: PolicyKind,
    seed: u64,
    params: &PolicyParams,
    actuals: Option<&ActualDurations>,
    warmup_observations: &[Observation],
) -> Result<SimResult, SchedulerError> {
    let limits = Limits::default();
    validate_policy_params(params)?;
    let validated = validate_workload(workload, &limits)?;
    validate_observations(warmup_observations, workload, &limits)?;
    if let Some(act) = actuals {
        validate_actuals(&validated, act)?;
    }

    if actuals.is_none()
        && warmup_observations.is_empty()
        && matches!(policy, PolicyKind::FifoEft | PolicyKind::Heft)
    {
        let schedule = match policy {
            PolicyKind::FifoEft => schedule_fifo_eft(workload, seed)?,
            PolicyKind::Heft => schedule_heft(workload, seed)?,
            _ => unreachable!(),
        };
        return Ok(SimResult {
            schedule,
            observations: Vec::new(),
            metrics: PolicyMetrics::default(),
        });
    }

    let mut rls = RlsPredictor::new(validated.feature_dim(), params)?;
    let mut bandit = LinUcbPolicy::new(validated.feature_dim(), params)?;
    let mut sorted_warmup = warmup_observations.to_vec();
    sorted_warmup.sort_by(|a, b| {
        (a.completed_us, &a.task_id, &a.device_id).cmp(&(b.completed_us, &b.task_id, &b.device_id))
    });
    for obs in &sorted_warmup {
        let kind = &validated.devices()[&obs.device_id].kind;
        let features = &validated.tasks()[&obs.task_id].features;
        let _ = rls.update(kind, features, obs.actual_us)?;
    }

    let static_ranks = upward_ranks(&validated, None)?;
    let mut remaining_deps: BTreeMap<TaskId, usize> = validated
        .parents()
        .iter()
        .map(|(id, ps)| (id.clone(), ps.len()))
        .collect();
    let mut events: BinaryHeap<Reverse<(u64, EventKind, TaskId)>> = BinaryHeap::new();
    let mut scheduled_wakes: BTreeSet<u64> = BTreeSet::new();
    for (task_id, &deg) in &remaining_deps {
        if deg == 0 {
            let arrival = validated.tasks()[task_id].arrival_us;
            events.push(Reverse((arrival, EventKind::Released, task_id.clone())));
        }
    }

    let mut pending_ready: BTreeSet<TaskId> = BTreeSet::new();
    let mut device_busy: BTreeSet<DeviceId> = BTreeSet::new();
    let mut scheduled: BTreeMap<TaskId, Assignment> = BTreeMap::new();
    let mut completed: BTreeMap<TaskId, Assignment> = BTreeMap::new();
    let mut expected_actual: BTreeMap<TaskId, u64> = BTreeMap::new();
    let mut in_flight_ctx: BTreeMap<TaskId, Vec<f64>> = BTreeMap::new();
    let mut observations: Vec<Observation> = Vec::new();
    let mut abs_err_sum = 0.0f64;
    let mut pred_count = 0u64;

    while let Some(Reverse((now, _, _))) = events.peek() {
        let now = *now;
        while let Some(Reverse((t, _, _))) = events.peek() {
            if *t != now {
                break;
            }
            let Reverse((_, kind, task_id)) = events.pop().expect("peeked event");
            match kind {
                EventKind::Completed => {
                    let asgn = scheduled[&task_id].clone();
                    device_busy.remove(&asgn.device_id);
                    let actual_us = expected_actual[&task_id];
                    let obs = Observation {
                        task_id: task_id.clone(),
                        device_id: asgn.device_id.clone(),
                        actual_us,
                        completed_us: asgn.finish_us,
                    };
                    if matches!(policy, PolicyKind::RlsHeft | PolicyKind::LinUcb) {
                        let dev_kind = &validated.devices()[&asgn.device_id].kind;
                        let feats = &validated.tasks()[&task_id].features;
                        let _ = rls.update(dev_kind, feats, actual_us)?;
                    }
                    if matches!(policy, PolicyKind::LinUcb) {
                        if let Some(ctx) = in_flight_ctx.remove(&task_id) {
                            let arrival = validated.tasks()[&task_id].arrival_us;
                            let reward =
                                compute_reward(asgn.finish_us, arrival, bandit.horizon_us())?;
                            let _ = bandit.update(&asgn.device_id, &ctx, reward)?;
                        }
                    }
                    observations.push(obs);
                    completed.insert(task_id.clone(), asgn);

                    for child_id in validated.children()[&task_id].keys() {
                        let deg = remaining_deps.get_mut(child_id).expect("child exists");
                        *deg -= 1;
                        if *deg == 0 {
                            let child_arr = validated.tasks()[child_id].arrival_us;
                            if child_arr <= now {
                                pending_ready.insert(child_id.clone());
                            } else {
                                events.push(Reverse((
                                    child_arr,
                                    EventKind::Released,
                                    child_id.clone(),
                                )));
                            }
                        }
                    }
                }
                EventKind::Released => {
                    pending_ready.insert(task_id);
                }
                EventKind::Wake => {
                    scheduled_wakes.remove(&now);
                }
            }
        }

        if pending_ready.is_empty() {
            continue;
        }
        let dynamic_ranks = if matches!(policy, PolicyKind::RlsHeft) {
            Some(predict_ranks(&validated, &rls)?)
        } else {
            None
        };
        let mut order: Vec<TaskId> = pending_ready.iter().cloned().collect();
        order.sort_by(|a, b| match policy {
            PolicyKind::Heft => (Reverse(static_ranks[a]), a).cmp(&(Reverse(static_ranks[b]), b)),
            PolicyKind::RlsHeft => {
                let r = dynamic_ranks.as_ref().expect("rls ranks");
                (Reverse(r[a]), a).cmp(&(Reverse(r[b]), b))
            }
            PolicyKind::FifoEft | PolicyKind::LinUcb => {
                let ta = validated.tasks()[a].arrival_us;
                let tb = validated.tasks()[b].arrival_us;
                (ta, a).cmp(&(tb, b))
            }
        });

        for task_id in order {
            let mut idle_ready = Vec::new();
            let mut next_wake: Option<u64> = None;
            for dev_id in &validated.feasible()[&task_id] {
                if device_busy.contains(dev_id) {
                    continue;
                }
                let rdy = ready_time_on_device(&validated, &completed, &task_id, dev_id)?;
                if rdy <= now {
                    idle_ready.push((dev_id.clone(), rdy));
                } else {
                    next_wake = Some(next_wake.map_or(rdy, |prev| prev.min(rdy)));
                }
            }
            if idle_ready.is_empty() {
                if let Some(wake_at) = next_wake {
                    if scheduled_wakes.insert(wake_at) {
                        events.push(Reverse((wake_at, EventKind::Wake, task_id.clone())));
                    }
                }
                continue;
            }
            let mut dctx = DecisionContext {
                validated: &validated,
                completed: &completed,
                policy,
                now,
                rls: &rls,
                bandit: &mut bandit,
            };
            let (dev_id, pred_us, ctx) = choose_device(&mut dctx, &idle_ready, &task_id)?;
            let actual_us = actuals
                .and_then(|m| m.get(&task_id))
                .and_then(|m| m.get(&dev_id))
                .copied()
                .unwrap_or_else(|| validated.tasks()[&task_id].est_duration_us[&dev_id]);
            let finish_us = now.checked_add(actual_us).ok_or_else(|| {
                SchedulerError::InvalidInput(format!(
                    "finish timestamp overflow executing '{task_id}' on '{dev_id}'"
                ))
            })?;
            abs_err_sum += ((actual_us as f64) - (pred_us as f64)).abs();
            pred_count += 1;
            if let Some(c) = ctx {
                in_flight_ctx.insert(task_id.clone(), c);
            }
            device_busy.insert(dev_id.clone());
            pending_ready.remove(&task_id);
            expected_actual.insert(task_id.clone(), actual_us);
            scheduled.insert(
                task_id.clone(),
                Assignment {
                    task_id: task_id.clone(),
                    device_id: dev_id,
                    start_us: now,
                    finish_us,
                },
            );
            events.push(Reverse((finish_us, EventKind::Completed, task_id)));
        }
    }

    let schedule = finalize_schedule(
        workload,
        scheduled,
        Some(&expected_actual),
        policy,
        seed,
        &limits,
    )?;
    let prediction_mae_us = if pred_count > 0 {
        Some(abs_err_sum / (pred_count as f64))
    } else {
        None
    };
    Ok(SimResult {
        schedule,
        observations,
        metrics: PolicyMetrics {
            rls_updates: rls.total_updates(),
            rls_rejected: rls.total_rejected(),
            bandit_updates: bandit.total_updates(),
            bandit_rejected: bandit.total_rejected(),
            prediction_mae_us,
        },
    })
}
