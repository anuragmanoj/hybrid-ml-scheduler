use std::collections::BTreeMap;

use hybrid_ml_scheduler::calendar::DeviceCalendar;
use hybrid_ml_scheduler::domain::{
    Assignment, Device, DeviceId, DeviceKind, Edge, Limits, PolicyKind, Schedule, Task, TaskId,
    Workload,
};
use hybrid_ml_scheduler::validate::{validate_workload, verify_schedule};

fn mk_dev(id: &str, kind: DeviceKind, mem: u64, avail: u64) -> Device {
    Device {
        id: DeviceId(id.into()),
        kind,
        memory_bytes: mem,
        available_us: avail,
    }
}

fn mk_task(
    id: &str,
    arrival: u64,
    mem: u64,
    durs: &[(&str, u64)],
    features: Vec<f64>,
    parents: &[&str],
) -> Task {
    Task {
        id: TaskId(id.into()),
        arrival_us: arrival,
        memory_bytes: mem,
        eligible: durs.iter().map(|(d, _)| DeviceId((*d).into())).collect(),
        est_duration_us: durs
            .iter()
            .map(|(d, t)| (DeviceId((*d).into()), *t))
            .collect::<BTreeMap<_, _>>(),
        features,
        parents: parents.iter().map(|p| TaskId((*p).into())).collect(),
    }
}

#[test]
fn domain_edge_cases_memory_boundaries_and_overflow() {
    let exact_mem = Workload {
        devices: vec![mk_dev("cpu0", DeviceKind::Cpu, 1024, 10)],
        tasks: vec![mk_task("t0", 5, 1024, &[("cpu0", 7)], vec![1.0], &[])],
        edges: vec![],
    };
    assert!(validate_workload(&exact_mem, &Limits::default()).is_ok());

    let mut over_mem = exact_mem.clone();
    over_mem.tasks[0].memory_bytes = 1025;
    assert_eq!(
        validate_workload(&over_mem, &Limits::default())
            .unwrap_err()
            .exit_code(),
        3
    );

    let mut dup_dev = exact_mem.clone();
    dup_dev
        .devices
        .push(mk_dev("cpu0", DeviceKind::Cpu, 2048, 0));
    assert_eq!(
        validate_workload(&dup_dev, &Limits::default())
            .unwrap_err()
            .exit_code(),
        2
    );

    let mut self_edge = exact_mem.clone();
    self_edge.edges.push(Edge {
        parent: TaskId("t0".into()),
        child: TaskId("t0".into()),
        transfer_us: 1,
    });
    assert!(validate_workload(&self_edge, &Limits::default()).is_err());

    let mut bad_id = exact_mem;
    bad_id.tasks[0].id = TaskId("t0\nexec".into());
    let err = validate_workload(&bad_id, &Limits::default()).unwrap_err();
    assert!(!err.to_string().contains('\n'));
}

#[test]
fn verifier_rejects_every_violation_class() {
    let wl = Workload {
        devices: vec![
            mk_dev("cpu0", DeviceKind::Cpu, 1024, 5),
            mk_dev("gpu0", DeviceKind::Gpu, 512, 0),
        ],
        tasks: vec![
            mk_task("a", 2, 512, &[("cpu0", 4), ("gpu0", 3)], vec![1.0], &[]),
            mk_task("b", 0, 768, &[("cpu0", 5)], vec![1.0], &["a"]),
        ],
        edges: vec![Edge {
            parent: TaskId("a".into()),
            child: TaskId("b".into()),
            transfer_us: 4,
        }],
    };
    let expected = BTreeMap::from([(TaskId("a".into()), 3), (TaskId("b".into()), 5)]);
    let ok = Schedule {
        assignments: vec![
            Assignment {
                task_id: TaskId("a".into()),
                device_id: DeviceId("gpu0".into()),
                start_us: 2,
                finish_us: 5,
            },
            Assignment {
                task_id: TaskId("b".into()),
                device_id: DeviceId("cpu0".into()),
                start_us: 9,
                finish_us: 14,
            },
        ],
        makespan_us: 14,
        policy: PolicyKind::Heft,
        seed: 1,
    };
    verify_schedule(&wl, &ok, Some(&expected), &Limits::default()).unwrap();

    // Missing task
    let mut missing = ok.clone();
    missing.assignments.pop();
    assert!(verify_schedule(&wl, &missing, Some(&expected), &Limits::default()).is_err());

    // Wrong duration
    let mut wrong_dur = ok.clone();
    wrong_dur.assignments[0].finish_us = 6;
    assert!(verify_schedule(&wl, &wrong_dur, Some(&expected), &Limits::default()).is_err());

    // Memory / eligibility violation
    let mut bad_dev = ok.clone();
    bad_dev.assignments[1].device_id = DeviceId("gpu0".into());
    assert!(verify_schedule(&wl, &bad_dev, Some(&expected), &Limits::default()).is_err());

    // Before arrival
    let mut early_arr = ok.clone();
    early_arr.assignments[0].start_us = 1;
    early_arr.assignments[0].finish_us = 4;
    assert!(verify_schedule(&wl, &early_arr, Some(&expected), &Limits::default()).is_err());

    // Overlap on same device
    let mut overlap = ok;
    overlap.assignments[0].device_id = DeviceId("cpu0".into());
    overlap.assignments[0].start_us = 5;
    overlap.assignments[0].finish_us = 10;
    assert!(verify_schedule(&wl, &overlap, Some(&expected), &Limits::default()).is_err());
}

#[test]
fn calendar_handles_multiple_gaps_and_overflow() {
    let mut cal = DeviceCalendar::new(0);
    cal.insert(10, 15, TaskId("b".into())).unwrap();
    cal.insert(25, 30, TaskId("c".into())).unwrap();
    assert_eq!(cal.earliest_slot(0, 10).unwrap(), 0);
    assert_eq!(cal.earliest_slot(0, 11).unwrap(), 30);
    assert_eq!(cal.earliest_slot(12, 10).unwrap(), 15);
    assert!(cal.earliest_slot(u64::MAX - 2, 5).is_err());
}
