//! Deterministic heterogeneous DAG task scheduler.
//!
//! Operates strictly offline in `plan` and `simulate` modes with explicit
//! validation, checked arithmetic, and independent schedule verification.

pub mod bandit;
pub mod calendar;
pub mod domain;
pub mod graph;
pub mod predict;
pub mod scheduler;
pub mod sim;
pub mod validate;
pub mod wire;
