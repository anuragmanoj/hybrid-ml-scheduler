//! Deterministic adversarial, boundary, and malformed-input stress tests.

use std::collections::BTreeMap;

use hybrid_ml_scheduler::bandit::{build_context, compute_reward, LinUcbArm};
use hybrid_ml_scheduler::calendar::DeviceCalendar;
use hybrid_ml_scheduler::domain::{
    Device, DeviceId, DeviceKind, Limits, Observation, PolicyKind, PolicyParams, SchedulerError,
    Task, TaskId, Workload, MAX_DEVICE_KIND_LEN, MAX_OBSERVATIONS,
};
use hybrid_ml_scheduler::predict::RlsModel;
use hybrid_ml_scheduler::sim::simulate;
use hybrid_ml_scheduler::validate::{validate_devices, validate_observations, validate_workload};
use hybrid_ml_scheduler::wire::{
    decode_request, parse_json, parse_json_with_limit, MAX_JSON_CONTAINER_ITEMS,
};

fn single_task_workload() -> Workload {
    Workload {
        devices: vec![Device {
            id: DeviceId("d0".into()),
            kind: DeviceKind::Cpu,
            memory_bytes: 1024,
            available_us: 0,
        }],
        tasks: vec![Task {
            id: TaskId("t0".into()),
            arrival_us: 0,
            memory_bytes: 512,
            eligible: vec![DeviceId("d0".into())],
            est_duration_us: BTreeMap::from([(DeviceId("d0".into()), 10)]),
            features: vec![1.0, 0.5],
            parents: Vec::new(),
        }],
        edges: Vec::new(),
    }
}

#[test]
fn rejects_oversized_and_malformed_custom_device_kind() {
    let huge = "x".repeat(16 * 1024 * 1024);
    let err = huge.parse::<DeviceKind>().unwrap_err();
    assert_eq!(err.exit_code(), 2);

    let over_by_one = "a".repeat(MAX_DEVICE_KIND_LEN + 1);
    assert!(over_by_one.parse::<DeviceKind>().is_err());

    let exact = "A".repeat(MAX_DEVICE_KIND_LEN);
    assert_eq!(
        exact.parse::<DeviceKind>().unwrap(),
        DeviceKind::Custom("a".repeat(MAX_DEVICE_KIND_LEN))
    );

    assert!("   ".parse::<DeviceKind>().is_err());
    assert!(" cpu ".parse::<DeviceKind>().is_err());
    assert!(format!("{}cpu", " ".repeat(1024))
        .parse::<DeviceKind>()
        .is_err());
    assert!("gpu cluster".parse::<DeviceKind>().is_err());
    assert!("gpu\n0".parse::<DeviceKind>().is_err());
    assert!("tpu\0v5".parse::<DeviceKind>().is_err());

    let direct_bad = Device {
        id: DeviceId("d0".into()),
        kind: DeviceKind::Custom("x".repeat(MAX_DEVICE_KIND_LEN + 1)),
        memory_bytes: 1024,
        available_us: 0,
    };
    let raised_limits = Limits {
        max_id_len: 256,
        ..Limits::default()
    };
    assert_eq!(
        validate_devices(&[direct_bad], &raised_limits)
            .unwrap_err()
            .exit_code(),
        2
    );
}

#[test]
fn calendar_earliest_slot_rejects_overflow_and_zero_duration() {
    let mut cal = DeviceCalendar::new(0);
    assert_eq!(cal.earliest_slot(u64::MAX, 1).unwrap_err().exit_code(), 2);
    assert_eq!(cal.earliest_slot(0, 0).unwrap_err().exit_code(), 2);
    assert_eq!(
        cal.earliest_slot(u64::MAX - 5, 10).unwrap_err().exit_code(),
        2
    );

    cal.insert(10, 20, TaskId("t1".into())).unwrap();
    assert_eq!(cal.earliest_slot(u64::MAX, 1).unwrap_err().exit_code(), 2);
    assert_eq!(cal.earliest_slot(0, u64::MAX).unwrap_err().exit_code(), 2);
    assert_eq!(cal.earliest_slot(0, 10).unwrap(), 0);
    assert_eq!(cal.earliest_slot(5, 10).unwrap(), 20);
}

#[test]
fn build_context_and_online_models_reject_non_finite_and_extreme_inputs() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            build_context(&[1.0, bad], 10, 0, 0, 100)
                .unwrap_err()
                .exit_code(),
            2
        );
    }
    assert!(build_context(&[1.0], 10, 0, 0, 0).is_err());
    assert!(build_context(&vec![1.0; 126], 10, 0, 0, 100).is_err());
    assert!(compute_reward(10, 0, 0).is_err());

    let mut rls = RlsModel::new(2, 1.0, 0.99).unwrap();
    assert!(rls.predict(&[f64::NAN, 1.0], 10).is_err());
    assert!(rls.update(&[f64::INFINITY, 1.0], 10).is_err());
    assert!(rls.update(&[1.0, 1.0], 0).is_err());
    assert!(!rls.update(&[1e9, 1e9], u64::MAX).unwrap());
    assert_eq!(rls.updates(), 0);
    assert_eq!(rls.rejected(), 1);

    let mut arm = LinUcbArm::new(4, 1.0, 0.5).unwrap();
    assert!(arm.score(&[f64::NAN, 0.0, 0.0, 0.0]).is_err());
    assert!(!arm.update(&[1.0, 0.0, 0.0, 0.0], f64::NAN).unwrap());
    assert!(!arm.update(&[1e9, 0.0, 0.0, 0.0], -0.5).unwrap());
    assert_eq!(arm.updates(), 0);
    assert_eq!(arm.rejected(), 2);
}

#[test]
fn json_parser_and_wire_decoder_reject_hostile_payloads() {
    let deep_arrays = format!("{}{}", "[".repeat(80), "]".repeat(80));
    assert_eq!(parse_json(&deep_arrays).unwrap_err().exit_code(), 2);

    let deep_objects = format!(
        "{}{}",
        "{\"a\":".repeat(80),
        "1".to_string() + &"}".repeat(80)
    );
    assert_eq!(parse_json(&deep_objects).unwrap_err().exit_code(), 2);

    assert_eq!(
        parse_json_with_limit("{\"a\":1}", 4)
            .unwrap_err()
            .exit_code(),
        2
    );

    let mut oversized_array = String::with_capacity((MAX_JSON_CONTAINER_ITEMS + 1) * 2 + 2);
    oversized_array.push('[');
    for i in 0..=MAX_JSON_CONTAINER_ITEMS {
        if i > 0 {
            oversized_array.push(',');
        }
        oversized_array.push('0');
    }
    oversized_array.push(']');
    assert_eq!(parse_json(&oversized_array).unwrap_err().exit_code(), 2);

    let hostile_json = [
        "",
        "null trailing",
        "{",
        "[1,]",
        r#"{"a":1,"a":2}"#,
        r#""unterminated"#,
        "\"raw\nnewline\"",
        r#""\uD800""#,
        r#""\uDC00""#,
        r#""\uD800\u0041""#,
        r#""\uZZZZ""#,
        "01",
        "-01",
        "1e999",
        "999999999999999999999999999999",
        "-999999999999999999999999999999",
        "1.",
        "1e+",
        "NaN",
        "Infinity",
    ];
    for sample in hostile_json {
        assert!(
            parse_json(sample).is_err(),
            "expected malformed JSON to fail: {sample:?}"
        );
    }

    let tight = Limits {
        max_input_bytes: 4096,
        max_tasks: 1,
        max_devices: 1,
        max_edges: 1,
        max_features: 2,
        max_id_len: 16,
    };
    let too_many_devices = r#"{"version":1,"mode":"plan","policy":"heft","seed":1,"devices":[{"id":"d0","kind":"cpu","memory_bytes":1,"available_us":0},{"id":"d1","kind":"cpu","memory_bytes":1,"available_us":0}],"tasks":[],"edges":[]}"#;
    assert_eq!(
        decode_request(too_many_devices, &tight)
            .unwrap_err()
            .exit_code(),
        2
    );

    let too_many_features = r#"{"version":1,"mode":"plan","policy":"heft","seed":1,"devices":[{"id":"d0","kind":"cpu","memory_bytes":1,"available_us":0}],"tasks":[{"id":"t0","arrival_us":0,"memory_bytes":1,"eligible":["d0"],"est_duration_us":{"d0":1},"features":[1,2,3],"parents":[]}],"edges":[]}"#;
    assert_eq!(
        decode_request(too_many_features, &tight)
            .unwrap_err()
            .exit_code(),
        2
    );
}

#[test]
fn rejects_excessive_warmup_observations_and_enforces_simulation_invariants() {
    let wl = single_task_workload();
    let too_many = vec![
        Observation {
            task_id: TaskId("t0".into()),
            device_id: DeviceId("d0".into()),
            actual_us: 10,
            completed_us: 10,
        };
        MAX_OBSERVATIONS + 1
    ];
    assert_eq!(
        validate_observations(&too_many, &wl, &Limits::default())
            .unwrap_err()
            .exit_code(),
        2
    );

    // Deterministic fuzzed JSON mutations must never panic.
    let mut state: u64 = 0x5EED_CAFE_1234_5678;
    let alphabet = b"[]{}\":,0123456789-eE.\\utruefalsen \t\n";
    for _ in 0..250 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let len = ((state >> 32) as usize % 64) + 1;
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let idx = ((state >> 32) as usize) % alphabet.len();
            s.push(alphabet[idx] as char);
        }
        let _ = parse_json(&s);
        let _ = decode_request(&s, &Limits::default());
    }

    // Valid boundary workload runs cleanly across every policy.
    validate_workload(&wl, &Limits::default()).unwrap();
    for policy in [
        PolicyKind::FifoEft,
        PolicyKind::Heft,
        PolicyKind::RlsHeft,
        PolicyKind::LinUcb,
    ] {
        let res = simulate(&wl, policy, 42, &PolicyParams::default(), None, &[]).unwrap();
        assert_eq!(res.schedule.makespan_us, 10);
        assert_eq!(res.schedule.assignments.len(), 1);
    }

    // Overflowing actual duration in simulate mode returns InvalidInput (exit code 2).
    let overflow_actual = BTreeMap::from([(
        TaskId("t0".into()),
        BTreeMap::from([(DeviceId("d0".into()), u64::MAX)]),
    )]);
    let mut late_wl = wl;
    late_wl.tasks[0].arrival_us = 5;
    let err = simulate(
        &late_wl,
        PolicyKind::RlsHeft,
        42,
        &PolicyParams::default(),
        Some(&overflow_actual),
        &[],
    )
    .unwrap_err();
    assert!(matches!(err, SchedulerError::InvalidInput(_)));
}
