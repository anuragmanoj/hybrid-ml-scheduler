//! LinUCB contextual bandit policy with Sherman-Morrison inverse caching.

use std::collections::BTreeMap;

use crate::domain::{DeviceId, PolicyParams, SchedulerError};

const MAX_INV_DIAG: f64 = 1e18;
const MIN_DIAG: f64 = 1e-12;
const MAX_NORM_SQ: f64 = 1e12;
const MAX_CTX_NORM: f64 = 1e3;
const MAX_XAX: f64 = 1e9;
const MIN_DENOM: f64 = 1e-12;
const MAX_CTX_VAL: f64 = 1e6;
const MAX_MODEL_DIM: usize = 128;

/// Builds a bounded context vector from task features and normalized scheduling terms.
pub fn build_context(
    features: &[f64],
    pred_us: u64,
    queue_delay_us: u64,
    transfer_us: u64,
    horizon_us: u64,
) -> Result<Vec<f64>, SchedulerError> {
    if horizon_us == 0 {
        return Err(SchedulerError::InvalidInput(
            "reward_horizon_us must be > 0".to_string(),
        ));
    }
    let dim = features
        .len()
        .checked_add(3)
        .ok_or_else(|| SchedulerError::InvalidInput("context dimension overflow".to_string()))?;
    if dim > MAX_MODEL_DIM {
        return Err(SchedulerError::InvalidInput(format!(
            "context dimension {dim} exceeds limit {MAX_MODEL_DIM}"
        )));
    }
    if features.iter().any(|v| !v.is_finite()) {
        return Err(SchedulerError::InvalidInput(
            "context features contain non-finite value".to_string(),
        ));
    }
    let h = horizon_us as f64;
    let mut ctx = Vec::with_capacity(dim);
    for &v in features {
        ctx.push(v.clamp(-MAX_CTX_VAL, MAX_CTX_VAL));
    }
    ctx.push(((pred_us as f64) / h).min(MAX_CTX_VAL));
    ctx.push(((queue_delay_us as f64) / h).min(MAX_CTX_VAL));
    ctx.push(((transfer_us as f64) / h).min(MAX_CTX_VAL));
    let norm_sq: f64 = ctx.iter().map(|v| v * v).sum();
    if !norm_sq.is_finite() {
        return Err(SchedulerError::InvalidInput(
            "context vector norm overflow".to_string(),
        ));
    }
    if norm_sq > MAX_CTX_NORM * MAX_CTX_NORM {
        let scale = MAX_CTX_NORM / norm_sq.sqrt();
        for v in &mut ctx {
            *v *= scale;
        }
    }
    Ok(ctx)
}

/// Computes bounded completion reward `r = -min(1, (finish_us - arrival_us) / H)`.
pub fn compute_reward(
    finish_us: u64,
    arrival_us: u64,
    horizon_us: u64,
) -> Result<f64, SchedulerError> {
    if horizon_us == 0 {
        return Err(SchedulerError::InvalidInput(
            "reward_horizon_us must be > 0".to_string(),
        ));
    }
    let flow = finish_us.saturating_sub(arrival_us) as f64;
    Ok(-(flow / (horizon_us as f64)).min(1.0))
}

/// Per-device LinUCB arm storing cached `A_p^-1` and `b_p`.
#[derive(Clone, Debug)]
pub struct LinUcbArm {
    dim: usize,
    beta: f64,
    a_inv: Vec<f64>,
    b: Vec<f64>,
    updates: u64,
    rejected: u64,
}

impl LinUcbArm {
    /// Initializes `A_p = alpha * I` (`A_p^-1 = (1/alpha) * I`) and `b_p = 0`.
    pub fn new(dim: usize, alpha: f64, beta: f64) -> Result<Self, SchedulerError> {
        if dim == 0 {
            return Err(SchedulerError::InvalidInput(
                "linucb context dimension must be > 0".to_string(),
            ));
        }
        if dim > MAX_MODEL_DIM {
            return Err(SchedulerError::InvalidInput(format!(
                "linucb context dimension {dim} exceeds limit {MAX_MODEL_DIM}"
            )));
        }
        let size = dim.checked_mul(dim).ok_or_else(|| {
            SchedulerError::InvalidInput("linucb matrix size overflow".to_string())
        })?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(SchedulerError::InvalidInput(
                "bandit alpha must be finite and > 0".to_string(),
            ));
        }
        if !beta.is_finite() || beta < 0.0 {
            return Err(SchedulerError::InvalidInput(
                "bandit beta must be finite and >= 0".to_string(),
            ));
        }
        let inv_alpha = 1.0 / alpha;
        if !inv_alpha.is_finite() || inv_alpha <= MIN_DIAG || inv_alpha > MAX_INV_DIAG {
            return Err(SchedulerError::InvalidInput(
                "bandit initial inverse exceeds numerical bounds".to_string(),
            ));
        }
        let mut a_inv = vec![0.0; size];
        for i in 0..dim {
            a_inv[i * dim + i] = inv_alpha;
        }
        Ok(Self {
            dim,
            beta,
            a_inv,
            b: vec![0.0; dim],
            updates: 0,
            rejected: 0,
        })
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    pub fn rejected(&self) -> u64 {
        self.rejected
    }

    pub fn a_inv(&self) -> &[f64] {
        &self.a_inv
    }

    fn validate_ctx(&self, ctx: &[f64]) -> Result<(), SchedulerError> {
        if ctx.len() != self.dim {
            return Err(SchedulerError::InvalidInput(format!(
                "expected context dim {}, got {}",
                self.dim,
                ctx.len()
            )));
        }
        if ctx.iter().any(|v| !v.is_finite()) {
            return Err(SchedulerError::InvalidInput(
                "context vector contains non-finite value".to_string(),
            ));
        }
        Ok(())
    }

    /// Computes `x^T A^-1 b + beta * sqrt(x^T A^-1 x)`.
    pub fn score(&self, ctx: &[f64]) -> Result<f64, SchedulerError> {
        self.validate_ctx(ctx)?;
        let d = self.dim;
        let mut mean = 0.0;
        let mut variance = 0.0;
        for (i, &xi) in ctx.iter().enumerate() {
            let mut ai_b = 0.0;
            let mut ai_x = 0.0;
            for (j, &xj) in ctx.iter().enumerate() {
                let entry = self.a_inv[i * d + j];
                ai_b += entry * self.b[j];
                ai_x += entry * xj;
            }
            mean += xi * ai_b;
            variance += xi * ai_x;
        }
        if !mean.is_finite() || !variance.is_finite() || variance < -1e-9 {
            return Err(SchedulerError::Internal(
                "invalid numerical state scoring linucb arm".to_string(),
            ));
        }
        let ucb = mean + self.beta * variance.max(0.0).sqrt();
        if !ucb.is_finite() {
            return Err(SchedulerError::Internal(
                "non-finite linucb score".to_string(),
            ));
        }
        Ok(ucb)
    }

    /// Updates `A^-1` via Sherman-Morrison and `b += reward * x`; retains prior state on rejection.
    pub fn update(&mut self, ctx: &[f64], reward: f64) -> Result<bool, SchedulerError> {
        self.validate_ctx(ctx)?;
        if !reward.is_finite() {
            self.rejected += 1;
            return Ok(false);
        }
        let norm_sq: f64 = ctx.iter().map(|v| v * v).sum();
        if !norm_sq.is_finite() || norm_sq > MAX_NORM_SQ {
            self.rejected += 1;
            return Ok(false);
        }
        let d = self.dim;
        let mut v = vec![0.0; d];
        for (i, vi) in v.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, &xj) in ctx.iter().enumerate() {
                sum += self.a_inv[i * d + j] * xj;
            }
            *vi = sum;
        }
        let xax: f64 = ctx.iter().zip(v.iter()).map(|(x, vi)| x * vi).sum();
        let denom = 1.0 + xax;
        if !xax.is_finite()
            || !(0.0..=MAX_XAX).contains(&xax)
            || !denom.is_finite()
            || denom <= MIN_DENOM
            || !v.iter().all(|x| x.is_finite())
        {
            self.rejected += 1;
            return Ok(false);
        }

        let mut next_inv = vec![0.0; d * d];
        for i in 0..d {
            for j in i..d {
                let raw = 0.5 * (self.a_inv[i * d + j] + self.a_inv[j * d + i]);
                let updated = raw - (v[i] * v[j]) / denom;
                if !updated.is_finite() || updated.abs() > MAX_INV_DIAG {
                    self.rejected += 1;
                    return Ok(false);
                }
                if i == j && updated <= MIN_DIAG {
                    self.rejected += 1;
                    return Ok(false);
                }
                next_inv[i * d + j] = updated;
                next_inv[j * d + i] = updated;
            }
        }
        let next_b: Vec<f64> = self
            .b
            .iter()
            .zip(ctx.iter())
            .map(|(bi, xi)| bi + reward * xi)
            .collect();
        if next_b.iter().any(|x| !x.is_finite()) {
            self.rejected += 1;
            return Ok(false);
        }

        self.a_inv = next_inv;
        self.b = next_b;
        self.updates += 1;
        Ok(true)
    }
}

/// Manages one LinUCB arm per device ID with deterministic tie-breaking.
#[derive(Clone, Debug)]
pub struct LinUcbPolicy {
    dim: usize,
    alpha: f64,
    beta: f64,
    horizon_us: u64,
    arms: BTreeMap<DeviceId, LinUcbArm>,
}

impl LinUcbPolicy {
    pub fn new(feature_dim: usize, params: &PolicyParams) -> Result<Self, SchedulerError> {
        let dim = feature_dim.checked_add(3).ok_or_else(|| {
            SchedulerError::InvalidInput("linucb context dimension overflow".to_string())
        })?;
        let _ = LinUcbArm::new(dim, params.bandit_alpha, params.bandit_beta)?;
        if params.reward_horizon_us == 0 {
            return Err(SchedulerError::InvalidInput(
                "reward_horizon_us must be > 0".to_string(),
            ));
        }
        Ok(Self {
            dim,
            alpha: params.bandit_alpha,
            beta: params.bandit_beta,
            horizon_us: params.reward_horizon_us,
            arms: BTreeMap::new(),
        })
    }

    pub fn horizon_us(&self) -> u64 {
        self.horizon_us
    }

    /// Ensures an arm exists for `device_id` and scores `ctx`.
    pub fn score(&mut self, device_id: &DeviceId, ctx: &[f64]) -> Result<f64, SchedulerError> {
        if !self.arms.contains_key(device_id) {
            let arm = LinUcbArm::new(self.dim, self.alpha, self.beta)?;
            self.arms.insert(device_id.clone(), arm);
        }
        self.arms.get(device_id).expect("arm inserted").score(ctx)
    }

    /// Updates the arm chosen for a completed task using its stored context.
    pub fn update(
        &mut self,
        device_id: &DeviceId,
        ctx: &[f64],
        reward: f64,
    ) -> Result<bool, SchedulerError> {
        if !self.arms.contains_key(device_id) {
            let arm = LinUcbArm::new(self.dim, self.alpha, self.beta)?;
            self.arms.insert(device_id.clone(), arm);
        }
        self.arms
            .get_mut(device_id)
            .expect("arm inserted")
            .update(ctx, reward)
    }

    pub fn total_updates(&self) -> u64 {
        self.arms.values().map(LinUcbArm::updates).sum()
    }

    pub fn total_rejected(&self) -> u64 {
        self.arms.values().map(LinUcbArm::rejected).sum()
    }
}
