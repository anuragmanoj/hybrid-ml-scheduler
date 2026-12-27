use std::collections::BTreeMap;

use hybrid_ml_scheduler::bandit::LinUcbArm;
use hybrid_ml_scheduler::calendar::DeviceCalendar;
use hybrid_ml_scheduler::domain::{
    Assignment, Device, DeviceId, DeviceKind, Edge, Limits, PolicyKind, PolicyParams, Schedule,
    Task, TaskId, Workload,
};
use hybrid_ml_scheduler::predict::RlsModel;
use hybrid_ml_scheduler::scheduler::{schedule_fifo_eft, schedule_heft};
use hybrid_ml_scheduler::sim::simulate;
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

    // Wrong duration (isolated: finish_us = 4 still satisfies transfer 4 + 4 = 8 <= 9).
    let mut wrong_dur = ok.clone();
    wrong_dur.assignments[0].finish_us = 4;
    let err = verify_schedule(&wl, &wrong_dur, Some(&expected), &Limits::default()).unwrap_err();
    assert!(err.to_string().contains("does not match start"));

    // Eligibility violation with sufficient memory.
    let mut elig_wl = wl.clone();
    elig_wl.devices[1].memory_bytes = 1024;
    let mut bad_elig = ok.clone();
    bad_elig.assignments[1].device_id = DeviceId("gpu0".into());
    let err =
        verify_schedule(&elig_wl, &bad_elig, Some(&expected), &Limits::default()).unwrap_err();
    assert!(err.to_string().contains("ineligible or undersized"));

    // Memory violation on an otherwise eligible device.
    let mut mem_wl = wl.clone();
    mem_wl.tasks[1].eligible.push(DeviceId("gpu0".into()));
    mem_wl.tasks[1]
        .est_duration_us
        .insert(DeviceId("gpu0".into()), 5);
    let mut bad_mem = ok.clone();
    bad_mem.assignments[1].device_id = DeviceId("gpu0".into());
    let err = verify_schedule(&mem_wl, &bad_mem, Some(&expected), &Limits::default()).unwrap_err();
    assert!(err.to_string().contains("ineligible or undersized"));

    // Before arrival (duration 3 preserved).
    let mut early_arr = ok.clone();
    early_arr.assignments[0].start_us = 1;
    early_arr.assignments[0].finish_us = 4;
    let err = verify_schedule(&wl, &early_arr, Some(&expected), &Limits::default()).unwrap_err();
    assert!(err.to_string().contains("before arrival"));

    // Overlap on same device using independent CPU tasks with exact expected durations.
    let overlap_wl = Workload {
        devices: vec![mk_dev("cpu0", DeviceKind::Cpu, 1024, 0)],
        tasks: vec![
            mk_task("x", 0, 128, &[("cpu0", 5)], vec![1.0], &[]),
            mk_task("y", 0, 128, &[("cpu0", 5)], vec![1.0], &[]),
        ],
        edges: vec![],
    };
    let overlap_expected = BTreeMap::from([(TaskId("x".into()), 5), (TaskId("y".into()), 5)]);
    let overlap = Schedule {
        assignments: vec![
            Assignment {
                task_id: TaskId("x".into()),
                device_id: DeviceId("cpu0".into()),
                start_us: 0,
                finish_us: 5,
            },
            Assignment {
                task_id: TaskId("y".into()),
                device_id: DeviceId("cpu0".into()),
                start_us: 4,
                finish_us: 9,
            },
        ],
        makespan_us: 9,
        policy: PolicyKind::FifoEft,
        seed: 1,
    };
    let err = verify_schedule(
        &overlap_wl,
        &overlap,
        Some(&overlap_expected),
        &Limits::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("overlap"));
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

#[test]
fn exhaustive_tiny_dags_satisfy_all_policies() {
    let params = PolicyParams::default();
    let devices = vec![
        mk_dev("cpu0", DeviceKind::Cpu, 1024, 0),
        mk_dev("gpu0", DeviceKind::Gpu, 2048, 2),
        mk_dev("npu0", DeviceKind::Npu, 512, 0),
    ];

    for n in 1..=4usize {
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
            .collect();
        let masks = 1usize << pairs.len();
        for mask in 0..masks {
            let mut tasks = Vec::with_capacity(n);
            for i in 0..n {
                let durs: Vec<(&str, u64)> = match i % 3 {
                    0 => vec![("cpu0", 5 + i as u64), ("gpu0", 2 + i as u64)],
                    1 => vec![("cpu0", 8), ("gpu0", 3), ("npu0", 4)],
                    _ => vec![("cpu0", 6), ("npu0", 3)],
                };
                let mem = if i == 2 { 256 } else { 512 };
                let arr = (i as u64) * 2;
                tasks.push(mk_task(
                    &format!("t{i}"),
                    arr,
                    mem,
                    &durs,
                    vec![(i + 1) as f64, (mask % 5) as f64],
                    &[],
                ));
            }
            let mut edges = Vec::new();
            for (bit, &(u, v)) in pairs.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    edges.push(Edge {
                        parent: TaskId(format!("t{u}")),
                        child: TaskId(format!("t{v}")),
                        transfer_us: ((u + v + 1) as u64) * 2,
                    });
                }
            }
            let wl = Workload {
                devices: devices.clone(),
                tasks,
                edges,
            };
            let limits = Limits::default();
            let s_fifo = schedule_fifo_eft(&wl, 7).unwrap();
            let s_heft = schedule_heft(&wl, 7).unwrap();
            let exp_for = |sched: &Schedule| -> BTreeMap<TaskId, u64> {
                sched
                    .assignments
                    .iter()
                    .map(|a| {
                        let task = wl.tasks.iter().find(|t| t.id == a.task_id).unwrap();
                        (a.task_id.clone(), task.est_duration_us[&a.device_id])
                    })
                    .collect()
            };
            verify_schedule(&wl, &s_fifo, Some(&exp_for(&s_fifo)), &limits).unwrap();
            verify_schedule(&wl, &s_heft, Some(&exp_for(&s_heft)), &limits).unwrap();

            // Serial single-device bound holds when all tasks fit on cpu0.
            let serial_bound: u64 = wl
                .tasks
                .iter()
                .map(|t| t.est_duration_us[&DeviceId("cpu0".into())])
                .sum::<u64>()
                + wl.tasks.iter().map(|t| t.arrival_us).max().unwrap_or(0)
                + wl.edges.iter().map(|e| e.transfer_us).sum::<u64>();
            assert!(s_heft.makespan_us <= serial_bound);

            for policy in [PolicyKind::RlsHeft, PolicyKind::LinUcb] {
                let res = simulate(&wl, policy, 7, &params, None, &[]).unwrap();
                verify_schedule(&wl, &res.schedule, Some(&exp_for(&res.schedule)), &limits)
                    .unwrap();
                assert_eq!(res.observations.len(), n);
            }
        }
    }
}

#[test]
fn heft_gap_insertion_fills_hole_before_trailing_task() {
    let wl = Workload {
        devices: vec![
            mk_dev("cpu0", DeviceKind::Cpu, 1024, 0),
            mk_dev("gpu0", DeviceKind::Gpu, 1024, 0),
        ],
        tasks: vec![
            mk_task("prep", 0, 100, &[("cpu0", 10)], vec![1.0], &[]),
            mk_task("late_gpu", 0, 100, &[("gpu0", 10)], vec![1.0], &["prep"]),
            mk_task("filler", 0, 100, &[("gpu0", 6)], vec![1.0], &[]),
        ],
        edges: vec![Edge {
            parent: TaskId("prep".into()),
            child: TaskId("late_gpu".into()),
            transfer_us: 2,
        }],
    };
    let s = schedule_heft(&wl, 1).unwrap();
    let filler = s
        .assignments
        .iter()
        .find(|a| a.task_id == TaskId("filler".into()))
        .unwrap();
    assert_eq!(filler.start_us, 0);
    assert_eq!(filler.finish_us, 6);
    assert_eq!(s.makespan_us, 22);
}

#[test]
fn replay_and_input_permutation_are_deterministic_across_policies() {
    let wl = Workload {
        devices: vec![
            mk_dev("cpu0", DeviceKind::Cpu, 2048, 0),
            mk_dev("gpu0", DeviceKind::Gpu, 2048, 3),
            mk_dev("npu0", DeviceKind::Npu, 2048, 1),
        ],
        tasks: vec![
            mk_task(
                "a",
                0,
                256,
                &[("cpu0", 9), ("gpu0", 4), ("npu0", 5)],
                vec![1.0, 0.2],
                &[],
            ),
            mk_task(
                "b",
                0,
                256,
                &[("cpu0", 7), ("gpu0", 6), ("npu0", 4)],
                vec![0.4, 0.9],
                &[],
            ),
            mk_task(
                "c",
                2,
                256,
                &[("cpu0", 12), ("gpu0", 5)],
                vec![0.8, 0.3],
                &["a"],
            ),
            mk_task(
                "d",
                3,
                256,
                &[("cpu0", 10), ("npu0", 3)],
                vec![0.1, 0.8],
                &["b"],
            ),
            mk_task(
                "e",
                5,
                256,
                &[("cpu0", 6), ("gpu0", 3), ("npu0", 5)],
                vec![0.6, 0.6],
                &["c", "d"],
            ),
        ],
        edges: vec![
            Edge {
                parent: TaskId("a".into()),
                child: TaskId("c".into()),
                transfer_us: 4,
            },
            Edge {
                parent: TaskId("b".into()),
                child: TaskId("d".into()),
                transfer_us: 3,
            },
            Edge {
                parent: TaskId("c".into()),
                child: TaskId("e".into()),
                transfer_us: 2,
            },
            Edge {
                parent: TaskId("d".into()),
                child: TaskId("e".into()),
                transfer_us: 5,
            },
        ],
    };

    let mut permuted = wl.clone();
    permuted.devices.reverse();
    permuted.tasks.reverse();
    permuted.edges.reverse();
    for t in &mut permuted.tasks {
        t.eligible.reverse();
        t.parents.reverse();
    }

    let params = PolicyParams::default();
    for policy in [
        PolicyKind::FifoEft,
        PolicyKind::Heft,
        PolicyKind::RlsHeft,
        PolicyKind::LinUcb,
    ] {
        let r1 = simulate(&wl, policy, 123, &params, None, &[]).unwrap();
        let r2 = simulate(&wl, policy, 123, &params, None, &[]).unwrap();
        let rp = simulate(&permuted, policy, 123, &params, None, &[]).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1, rp);
    }
}

#[test]
fn rls_and_linucb_remain_stable_under_collinear_and_extreme_sequences() {
    let mut rls = RlsModel::new(3, 0.5, 0.85).unwrap();
    for step in 0..50u64 {
        let x = [1.0, 2.0, 3.0];
        let y = 100 + (step % 7) * 3;
        let _ = rls.update(&x, y).unwrap();
        assert!(rls.theta().iter().all(|v| v.is_finite()));
        for i in 0..3 {
            assert!(rls.cov()[i * 3 + i] >= 0.0);
            for j in 0..3 {
                assert!((rls.cov()[i * 3 + j] - rls.cov()[j * 3 + i]).abs() <= 1e-12);
            }
        }
    }
    // Huge observation must never panic or yield non-finite prediction.
    let _ = rls.update(&[1.0, 0.0, 0.0], u64::MAX).unwrap();
    let pred = rls.predict(&[1.0, 2.0, 3.0], 42).unwrap();
    assert!(pred >= 1);

    // Repeated identical updates in LinUCB preserve symmetry and positive diagonals.
    let mut arm = LinUcbArm::new(4, 1.0, 0.5).unwrap();
    let ctx = [0.5, 0.5, 0.25, 0.1];
    for step in 0..80u64 {
        let reward = -((step % 10) as f64) / 10.0;
        let _ = arm.update(&ctx, reward).unwrap();
        assert!(arm.score(&ctx).unwrap().is_finite());
        for i in 0..4 {
            assert!(arm.a_inv()[i * 4 + i] > 0.0);
            for j in 0..4 {
                assert!((arm.a_inv()[i * 4 + j] - arm.a_inv()[j * 4 + i]).abs() <= 1e-12);
            }
        }
    }
}
