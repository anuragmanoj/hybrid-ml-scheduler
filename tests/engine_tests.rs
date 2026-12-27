use std::collections::BTreeMap;

use hybrid_ml_scheduler::calendar::DeviceCalendar;
use hybrid_ml_scheduler::domain::{
    Device, DeviceId, DeviceKind, Edge, Limits, PolicyKind, PolicyParams, Task, TaskId, Workload,
};
use hybrid_ml_scheduler::graph::{
    mean_transfer_scaled, topological_order, upward_ranks, RANK_SCALE,
};
use hybrid_ml_scheduler::scheduler::{schedule_fifo_eft, schedule_heft, schedule_static};
use hybrid_ml_scheduler::validate::validate_workload;

fn dev(id: &str, kind: DeviceKind, mem: u64, avail: u64) -> Device {
    Device {
        id: DeviceId(id.into()),
        kind,
        memory_bytes: mem,
        available_us: avail,
    }
}

fn task(id: &str, arrival: u64, mem: u64, durs: &[(&str, u64)], parents: &[&str]) -> Task {
    Task {
        id: TaskId(id.into()),
        arrival_us: arrival,
        memory_bytes: mem,
        eligible: durs.iter().map(|(d, _)| DeviceId((*d).into())).collect(),
        est_duration_us: durs
            .iter()
            .map(|(d, t)| (DeviceId((*d).into()), *t))
            .collect::<BTreeMap<_, _>>(),
        features: vec![1.0],
        parents: parents.iter().map(|p| TaskId((*p).into())).collect(),
    }
}

#[test]
fn calendar_inserts_into_earliest_fitting_gap() {
    let mut cal = DeviceCalendar::new(5);
    cal.insert(15, 25, TaskId("late".into())).unwrap();
    assert_eq!(cal.earliest_slot(0, 10).unwrap(), 5);
    assert_eq!(cal.earliest_slot(0, 11).unwrap(), 25);
    cal.insert(5, 15, TaskId("gap".into())).unwrap();
    assert_eq!(cal.intervals().len(), 2);
    assert_eq!(cal.makespan_us(), 25);
    assert!(cal.insert(10, 16, TaskId("bad".into())).is_err());
}

#[test]
fn empty_workload_and_cpu_only_disconnected_dag() {
    let empty = Workload::default();
    let s = schedule_heft(&empty, 1).unwrap();
    assert_eq!(s.makespan_us, 0);
    assert!(s.assignments.is_empty());

    let wl = Workload {
        devices: vec![
            dev("cpu0", DeviceKind::Cpu, 1024, 0),
            dev("gpu0", DeviceKind::Gpu, 1024, 0),
        ],
        tasks: vec![
            task("a", 0, 128, &[("cpu0", 12)], &[]),
            task("b", 0, 128, &[("cpu0", 6), ("gpu0", 2)], &[]),
        ],
        edges: vec![],
    };
    let s_heft = schedule_heft(&wl, 42).unwrap();
    assert_eq!(s_heft.makespan_us, 12);
    let s_fifo = schedule_fifo_eft(&wl, 42).unwrap();
    assert_eq!(s_fifo.makespan_us, 12);
}

#[test]
fn upward_ranks_match_exact_fixed_point_formula() {
    let wl = Workload {
        devices: vec![
            dev("cpu0", DeviceKind::Cpu, 1024, 0),
            dev("gpu0", DeviceKind::Gpu, 1024, 0),
        ],
        tasks: vec![
            task("root", 0, 100, &[("cpu0", 10), ("gpu0", 4)], &[]),
            task("leaf", 0, 100, &[("cpu0", 6), ("gpu0", 6)], &["root"]),
        ],
        edges: vec![Edge {
            parent: TaskId("root".into()),
            child: TaskId("leaf".into()),
            transfer_us: 8,
        }],
    };
    let v = validate_workload(&wl, &Limits::default()).unwrap();
    let order = topological_order(&v).unwrap();
    assert_eq!(order, vec![TaskId("root".into()), TaskId("leaf".into())]);
    let ranks = upward_ranks(&v, None).unwrap();
    // leaf w_bar = 6; root w_bar = 7; c_bar = 8 * (2/4) = 4; root rank = 7 + 4 + 6 = 17
    assert_eq!(ranks[&TaskId("leaf".into())], 6 * RANK_SCALE);
    assert_eq!(ranks[&TaskId("root".into())], 17 * RANK_SCALE);
}

#[test]
fn heft_schedules_critical_branch_first_and_static_rejects_online() {
    let wl = Workload {
        devices: vec![
            dev("cpu0", DeviceKind::Cpu, 2048, 0),
            dev("gpu0", DeviceKind::Gpu, 2048, 0),
        ],
        tasks: vec![
            task("short_a", 0, 100, &[("cpu0", 3), ("gpu0", 3)], &[]),
            task("crit_b", 0, 100, &[("cpu0", 3), ("gpu0", 3)], &[]),
            task(
                "crit_tail",
                0,
                100,
                &[("cpu0", 20), ("gpu0", 10)],
                &["crit_b"],
            ),
        ],
        edges: vec![Edge {
            parent: TaskId("crit_b".into()),
            child: TaskId("crit_tail".into()),
            transfer_us: 4,
        }],
    };
    let s = schedule_static(&wl, PolicyKind::Heft, 99, &PolicyParams::default()).unwrap();
    // crit_b pops first and ties on (3, 0), choosing cpu0; crit_tail incurs transfer 4 on gpu0 -> 3 + 4 + 10 = 17.
    assert_eq!(s.assignments[0].task_id, TaskId("crit_b".into()));
    assert_eq!(s.makespan_us, 17);
    assert!(schedule_static(&wl, PolicyKind::LinUcb, 1, &PolicyParams::default()).is_err());
}

#[test]
fn mean_transfer_rejects_empty_and_unsorted_slices() {
    let a = DeviceId("a".into());
    let b = DeviceId("b".into());
    assert!(mean_transfer_scaled(0, &[], std::slice::from_ref(&a)).is_err());
    assert!(mean_transfer_scaled(0, std::slice::from_ref(&a), &[]).is_err());
    assert!(mean_transfer_scaled(10, &[b.clone(), a.clone()], &[a.clone(), b.clone()]).is_err());
    assert_eq!(
        mean_transfer_scaled(10, &[a.clone(), b.clone()], &[a, b]).unwrap(),
        5 * RANK_SCALE
    );
}
