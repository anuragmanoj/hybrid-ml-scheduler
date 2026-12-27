use std::collections::BTreeMap;

use hybrid_ml_scheduler::bandit::{build_context, compute_reward, LinUcbArm, LinUcbPolicy};
use hybrid_ml_scheduler::domain::{
    Device, DeviceId, DeviceKind, Edge, Observation, PolicyKind, PolicyParams, Task, TaskId,
    Workload,
};
use hybrid_ml_scheduler::predict::RlsModel;
use hybrid_ml_scheduler::sim::{simulate, ActualDurations};

fn dev(id: &str, kind: DeviceKind, mem: u64, avail: u64) -> Device {
    Device {
        id: DeviceId(id.into()),
        kind,
        memory_bytes: mem,
        available_us: avail,
    }
}

fn task(
    id: &str,
    arrival: u64,
    durs: &[(&str, u64)],
    features: Vec<f64>,
    parents: &[&str],
) -> Task {
    Task {
        id: TaskId(id.into()),
        arrival_us: arrival,
        memory_bytes: 100,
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
fn rls_learns_linear_model_and_rejects_extreme_updates() {
    let mut model = RlsModel::new(2, 0.01, 1.0).unwrap();
    assert_eq!(model.predict(&[1.0, 2.0], 77).unwrap(), 77);

    let samples = [
        (&[1.0, 0.0][..], 10u64),
        (&[0.0, 1.0][..], 20u64),
        (&[2.0, 1.0][..], 40u64),
        (&[1.0, 3.0][..], 70u64),
        (&[3.0, 2.0][..], 70u64),
    ];
    for (x, y) in samples {
        assert!(model.update(x, y).unwrap());
    }
    let pred = model.predict(&[2.0, 2.0], 1).unwrap();
    assert!((58..=62).contains(&pred), "unexpected pred {pred}");

    let theta_before = model.theta().to_vec();
    assert!(!model.update(&[1e9, 1e9], 10).unwrap());
    assert_eq!(model.theta(), theta_before.as_slice());
    assert_eq!(model.rejected(), 1);
}

#[test]
fn linucb_scores_updates_and_bounds_reward() {
    assert_eq!(compute_reward(50, 10, 100).unwrap(), -0.4);
    assert_eq!(compute_reward(500, 10, 100).unwrap(), -1.0);
    let ctx = build_context(&[1.0, 0.5], 50, 10, 5, 100).unwrap();
    assert_eq!(ctx.len(), 5);

    let mut arm = LinUcbArm::new(5, 1.0, 0.5).unwrap();
    let s0 = arm.score(&ctx).unwrap();
    assert!(s0 > 0.0);
    assert!(arm.update(&ctx, -0.2).unwrap());
    let s1 = arm.score(&ctx).unwrap();
    assert!(s1 < s0);

    let prev_inv = arm.a_inv().to_vec();
    assert!(!arm.update(&[1e9, 0.0, 0.0, 0.0, 0.0], -0.1).unwrap());
    assert_eq!(arm.a_inv(), prev_inv.as_slice());
}

#[test]
fn simulate_delayed_feedback_and_zero_future_leakage() {
    let wl = Workload {
        devices: vec![
            dev("cpu0", DeviceKind::Cpu, 1024, 5),
            dev("gpu0", DeviceKind::Gpu, 1024, 5),
        ],
        tasks: vec![
            task("t1", 0, &[("cpu0", 10), ("gpu0", 10)], vec![1.0, 0.0], &[]),
            task("t2", 2, &[("cpu0", 10), ("gpu0", 10)], vec![0.0, 1.0], &[]),
            task(
                "t3",
                30,
                &[("cpu0", 10), ("gpu0", 10)],
                vec![1.0, 1.0],
                &["t1"],
            ),
        ],
        edges: vec![Edge {
            parent: TaskId("t1".into()),
            child: TaskId("t3".into()),
            transfer_us: 4,
        }],
    };
    let mut act_a: ActualDurations = BTreeMap::new();
    act_a.insert(
        TaskId("t3".into()),
        BTreeMap::from([(DeviceId("cpu0".into()), 12), (DeviceId("gpu0".into()), 12)]),
    );
    let mut act_b = act_a.clone();
    act_b.insert(
        TaskId("t3".into()),
        BTreeMap::from([
            (DeviceId("cpu0".into()), 900),
            (DeviceId("gpu0".into()), 900),
        ]),
    );

    let params = PolicyParams::default();
    for policy in [
        PolicyKind::FifoEft,
        PolicyKind::Heft,
        PolicyKind::RlsHeft,
        PolicyKind::LinUcb,
    ] {
        let ra = simulate(&wl, policy, 7, &params, Some(&act_a), &[]).unwrap();
        let rb = simulate(&wl, policy, 7, &params, Some(&act_b), &[]).unwrap();
        assert_eq!(ra.observations.len(), 3);
        let early_a: Vec<_> = ra
            .schedule
            .assignments
            .iter()
            .filter(|a| a.task_id != TaskId("t3".into()))
            .collect();
        let early_b: Vec<_> = rb
            .schedule
            .assignments
            .iter()
            .filter(|a| a.task_id != TaskId("t3".into()))
            .collect();
        assert_eq!(early_a, early_b);
        if matches!(policy, PolicyKind::RlsHeft | PolicyKind::LinUcb) {
            assert_eq!(ra.metrics.rls_updates, 3);
        }
        if matches!(policy, PolicyKind::LinUcb) {
            assert_eq!(ra.metrics.bandit_updates, 3);
        }
    }

    let warmup = vec![Observation {
        task_id: TaskId("t1".into()),
        device_id: DeviceId("cpu0".into()),
        actual_us: 25,
        completed_us: 1,
    }];
    let warmed = simulate(&wl, PolicyKind::RlsHeft, 7, &params, None, &warmup).unwrap();
    assert_eq!(warmed.metrics.rls_updates, 4);
}

#[test]
fn guards_dimension_overflow_cancellation_and_saturated_context() {
    assert!(RlsModel::new(usize::MAX, 1.0, 0.99).is_err());
    assert!(LinUcbArm::new(usize::MAX, 1.0, 0.5).is_err());
    assert!(LinUcbPolicy::new(usize::MAX, &PolicyParams::default()).is_err());

    // Catastrophic Sherman-Morrison cancellation with tiny alpha must be rejected.
    let tiny_alpha = 2f64.powi(-54);
    let mut fragile = LinUcbArm::new(1, tiny_alpha, 0.5).unwrap();
    let prev = fragile.a_inv().to_vec();
    assert!(!fragile.update(&[1.0], -0.5).unwrap());
    assert_eq!(fragile.a_inv(), prev.as_slice());
    assert!(fragile.a_inv()[0] > 0.0);

    // Saturated multi-component context must be scaled into an updateable norm.
    let sat = build_context(&[1e6, 1e6, -1e6], u64::MAX, u64::MAX, u64::MAX, 1).unwrap();
    let norm_sq: f64 = sat.iter().map(|v| v * v).sum();
    assert!(norm_sq <= 1.01e6);
    let mut arm = LinUcbArm::new(sat.len(), 1.0, 0.5).unwrap();
    assert!(arm.score(&sat).unwrap().is_finite());
    assert!(arm.update(&sat, -1.0).unwrap());
}
