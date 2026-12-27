use std::collections::BTreeMap;

use hybrid_ml_scheduler::domain::{
    Assignment, Device, DeviceId, DeviceKind, Edge, Limits, PolicyKind, PolicyParams, RunMode,
    Schedule, SchedulerError, Task, TaskId, Workload,
};
use hybrid_ml_scheduler::validate::{validate_policy_params, validate_workload, verify_schedule};

fn make_device(id: &str, kind: DeviceKind, mem: u64, avail: u64) -> Device {
    Device {
        id: DeviceId(id.to_string()),
        kind,
        memory_bytes: mem,
        available_us: avail,
    }
}

fn make_task(
    id: &str,
    arrival: u64,
    mem: u64,
    durs: &[(&str, u64)],
    features: Vec<f64>,
    parents: &[&str],
) -> Task {
    let eligible = durs
        .iter()
        .map(|(d, _)| DeviceId((*d).to_string()))
        .collect();
    let est_duration_us = durs
        .iter()
        .map(|(d, t)| (DeviceId((*d).to_string()), *t))
        .collect::<BTreeMap<_, _>>();
    Task {
        id: TaskId(id.to_string()),
        arrival_us: arrival,
        memory_bytes: mem,
        eligible,
        est_duration_us,
        features,
        parents: parents.iter().map(|p| TaskId((*p).to_string())).collect(),
    }
}

fn basic_workload() -> Workload {
    Workload {
        devices: vec![
            make_device("cpu0", DeviceKind::Cpu, 1024, 0),
            make_device("gpu0", DeviceKind::Gpu, 2048, 5),
        ],
        tasks: vec![
            make_task("t1", 0, 512, &[("cpu0", 10), ("gpu0", 4)], vec![1.0], &[]),
            make_task("t2", 2, 1536, &[("gpu0", 8)], vec![2.0], &["t1"]),
        ],
        edges: vec![Edge {
            parent: TaskId("t1".to_string()),
            child: TaskId("t2".to_string()),
            transfer_us: 3,
        }],
    }
}

#[test]
fn enum_parsing_and_exit_codes() {
    assert_eq!("plan".parse::<RunMode>().unwrap(), RunMode::Plan);
    assert_eq!("simulate".parse::<RunMode>().unwrap(), RunMode::Simulate);
    assert!("exec".parse::<RunMode>().is_err());

    assert_eq!("heft".parse::<PolicyKind>().unwrap(), PolicyKind::Heft);
    assert_eq!(SchedulerError::InvalidInput("x".into()).exit_code(), 2);
    assert_eq!(SchedulerError::Infeasible("x".into()).exit_code(), 3);
    assert_eq!(SchedulerError::Internal("x".into()).exit_code(), 4);
}

#[test]
fn validates_basic_workload_and_rejects_bad_params() {
    let wl = basic_workload();
    let v = validate_workload(&wl, &Limits::default()).unwrap();
    assert_eq!(
        v.feasible()[&TaskId("t2".into())],
        vec![DeviceId("gpu0".into())]
    );
    assert_eq!(v.parents()[&TaskId("t2".into())][&TaskId("t1".into())], 3);

    let bad_lambda = PolicyParams {
        rls_lambda: 1.1,
        ..Default::default()
    };
    assert_eq!(
        validate_policy_params(&bad_lambda).unwrap_err().exit_code(),
        2
    );

    let bad_beta = PolicyParams {
        bandit_beta: -0.1,
        ..Default::default()
    };
    assert!(validate_policy_params(&bad_beta).is_err());

    let bad_horizon = PolicyParams {
        reward_horizon_us: 0,
        ..Default::default()
    };
    assert!(validate_policy_params(&bad_horizon).is_err());
}

#[test]
fn rejects_cycle_zero_duration_nan_and_infeasible_memory() {
    let mut cycle = basic_workload();
    cycle.edges.push(Edge {
        parent: TaskId("t2".into()),
        child: TaskId("t1".into()),
        transfer_us: 1,
    });
    assert!(validate_workload(&cycle, &Limits::default()).is_err());

    let mut zero_dur = basic_workload();
    zero_dur.tasks[0]
        .est_duration_us
        .insert(DeviceId("cpu0".into()), 0);
    assert!(validate_workload(&zero_dur, &Limits::default()).is_err());

    let mut nan_feat = basic_workload();
    nan_feat.tasks[0].features = vec![f64::NAN];
    assert!(validate_workload(&nan_feat, &Limits::default()).is_err());

    let mut oom = basic_workload();
    oom.tasks[1].memory_bytes = 4096;
    assert_eq!(
        validate_workload(&oom, &Limits::default())
            .unwrap_err()
            .exit_code(),
        3
    );

    let mut overflow = basic_workload();
    overflow.tasks[1].arrival_us = u64::MAX - 2;
    assert_eq!(
        validate_workload(&overflow, &Limits::default())
            .unwrap_err()
            .exit_code(),
        2
    );
}

#[test]
fn verifier_accepts_valid_and_catches_overlap_and_precedence() {
    let wl = basic_workload();
    let valid = Schedule {
        assignments: vec![
            Assignment {
                task_id: TaskId("t1".into()),
                device_id: DeviceId("cpu0".into()),
                start_us: 0,
                finish_us: 10,
            },
            Assignment {
                task_id: TaskId("t2".into()),
                device_id: DeviceId("gpu0".into()),
                start_us: 13,
                finish_us: 21,
            },
        ],
        makespan_us: 21,
        policy: PolicyKind::Heft,
        seed: 7,
    };
    let expected = BTreeMap::from([(TaskId("t1".into()), 10), (TaskId("t2".into()), 8)]);
    verify_schedule(&wl, &valid, Some(&expected), &Limits::default()).unwrap();

    let mut bad_xfer = valid.clone();
    bad_xfer.assignments[1].start_us = 12;
    bad_xfer.assignments[1].finish_us = 20;
    bad_xfer.makespan_us = 20;
    assert!(verify_schedule(&wl, &bad_xfer, Some(&expected), &Limits::default()).is_err());

    let mut bad_makespan = valid;
    bad_makespan.makespan_us = 22;
    assert!(verify_schedule(&wl, &bad_makespan, Some(&expected), &Limits::default()).is_err());
}
