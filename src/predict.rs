//! Per-device-class recursive least squares (RLS) online runtime predictor.

use std::collections::BTreeMap;

use crate::domain::{DeviceKind, PolicyParams, SchedulerError};

const MAX_COV_DIAG: f64 = 1e18;
const MAX_NORM_SQ: f64 = 1e12;
const MIN_DENOM: f64 = 1e-12;
const MAX_PRED_US: f64 = 1e15;
const MAX_MODEL_DIM: usize = 128;

/// Dense-covariance RLS model maintained for a single device class.
#[derive(Clone, Debug)]
pub struct RlsModel {
    dim: usize,
    lambda: f64,
    theta: Vec<f64>,
    cov: Vec<f64>,
    updates: u64,
    rejected: u64,
}

impl RlsModel {
    /// Initializes `theta = 0` and `P_0 = (1 / alpha) * I`.
    pub fn new(dim: usize, alpha: f64, lambda: f64) -> Result<Self, SchedulerError> {
        if dim > MAX_MODEL_DIM {
            return Err(SchedulerError::InvalidInput(format!(
                "rls dimension {dim} exceeds limit {MAX_MODEL_DIM}"
            )));
        }
        let size = dim
            .checked_mul(dim)
            .ok_or_else(|| SchedulerError::InvalidInput("rls matrix size overflow".to_string()))?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(SchedulerError::InvalidInput(
                "rls alpha must be finite and > 0".to_string(),
            ));
        }
        if !lambda.is_finite() || lambda <= 0.0 || lambda > 1.0 {
            return Err(SchedulerError::InvalidInput(
                "rls lambda must be finite and in (0, 1]".to_string(),
            ));
        }
        let inv_alpha = 1.0 / alpha;
        if !inv_alpha.is_finite() || inv_alpha > MAX_COV_DIAG {
            return Err(SchedulerError::InvalidInput(
                "rls initial covariance exceeds numerical bounds".to_string(),
            ));
        }
        let mut cov = vec![0.0; size];
        for i in 0..dim {
            cov[i * dim + i] = inv_alpha;
        }
        Ok(Self {
            dim,
            lambda,
            theta: vec![0.0; dim],
            cov,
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

    pub fn theta(&self) -> &[f64] {
        &self.theta
    }

    pub fn cov(&self) -> &[f64] {
        &self.cov
    }

    fn validate_features(&self, features: &[f64]) -> Result<(), SchedulerError> {
        if features.len() != self.dim {
            return Err(SchedulerError::InvalidInput(format!(
                "expected feature dim {}, got {}",
                self.dim,
                features.len()
            )));
        }
        if features.iter().any(|v| !v.is_finite()) {
            return Err(SchedulerError::InvalidInput(
                "feature vector contains non-finite value".to_string(),
            ));
        }
        Ok(())
    }

    /// Predicts `max(1, ceil(x^T theta))` microseconds, using `fallback_us` during cold start.
    pub fn predict(&self, features: &[f64], fallback_us: u64) -> Result<u64, SchedulerError> {
        self.validate_features(features)?;
        if fallback_us == 0 {
            return Err(SchedulerError::InvalidInput(
                "fallback runtime estimate must be > 0".to_string(),
            ));
        }
        if self.updates == 0 || self.dim == 0 {
            return Ok(fallback_us);
        }
        let raw: f64 = self
            .theta
            .iter()
            .zip(features.iter())
            .map(|(w, x)| w * x)
            .sum();
        if !raw.is_finite() || raw > MAX_PRED_US {
            return Ok(fallback_us);
        }
        if raw <= 1.0 {
            Ok(1)
        } else {
            Ok(raw.ceil() as u64)
        }
    }

    /// Applies one completed observation update; returns `Ok(false)` if numerically rejected.
    pub fn update(&mut self, features: &[f64], actual_us: u64) -> Result<bool, SchedulerError> {
        self.validate_features(features)?;
        if actual_us == 0 {
            return Err(SchedulerError::InvalidInput(
                "observation actual_us must be > 0".to_string(),
            ));
        }
        if self.dim == 0 {
            return Ok(false);
        }
        let norm_sq: f64 = features.iter().map(|v| v * v).sum();
        if !norm_sq.is_finite() || norm_sq > MAX_NORM_SQ {
            self.rejected += 1;
            return Ok(false);
        }
        let d = self.dim;
        let mut px = vec![0.0; d];
        let mut xp = vec![0.0; d];
        for i in 0..d {
            let mut sum_px = 0.0;
            let mut sum_xp = 0.0;
            for (j, &feat_j) in features.iter().enumerate() {
                sum_px += self.cov[i * d + j] * feat_j;
                sum_xp += feat_j * self.cov[j * d + i];
            }
            px[i] = sum_px;
            xp[i] = sum_xp;
        }
        let xpx: f64 = features.iter().zip(px.iter()).map(|(x, p)| x * p).sum();
        let denom = self.lambda + xpx;
        if !denom.is_finite() || denom <= MIN_DENOM || !px.iter().all(|v| v.is_finite()) {
            self.rejected += 1;
            return Ok(false);
        }

        let k: Vec<f64> = px.iter().map(|v| v / denom).collect();
        let pred: f64 = self
            .theta
            .iter()
            .zip(features.iter())
            .map(|(w, x)| w * x)
            .sum();
        let err = (actual_us as f64) - pred;
        let theta_next: Vec<f64> = self
            .theta
            .iter()
            .zip(k.iter())
            .map(|(w, ki)| w + ki * err)
            .collect();
        if theta_next.iter().any(|v| !v.is_finite()) {
            self.rejected += 1;
            return Ok(false);
        }

        let mut cov_next = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                cov_next[i * d + j] = (self.cov[i * d + j] - k[i] * xp[j]) / self.lambda;
            }
        }
        // Symmetrize to reduce floating-point drift across updates.
        for i in 0..d {
            for j in i..d {
                let sym = 0.5 * (cov_next[i * d + j] + cov_next[j * d + i]);
                if !sym.is_finite() || sym.abs() > MAX_COV_DIAG {
                    self.rejected += 1;
                    return Ok(false);
                }
                if i == j && sym < -1e-9 {
                    self.rejected += 1;
                    return Ok(false);
                }
                let val = if i == j && sym < 0.0 { 0.0 } else { sym };
                cov_next[i * d + j] = val;
                cov_next[j * d + i] = val;
            }
        }

        self.theta = theta_next;
        self.cov = cov_next;
        self.updates += 1;
        Ok(true)
    }
}

/// Collection of independent RLS predictors partitioned by `DeviceKind`.
#[derive(Clone, Debug)]
pub struct RlsPredictor {
    dim: usize,
    alpha: f64,
    lambda: f64,
    models: BTreeMap<DeviceKind, RlsModel>,
}

impl RlsPredictor {
    pub fn new(dim: usize, params: &PolicyParams) -> Result<Self, SchedulerError> {
        // Validate parameters eagerly even before any model is instantiated.
        let _ = RlsModel::new(dim, params.rls_alpha, params.rls_lambda)?;
        Ok(Self {
            dim,
            alpha: params.rls_alpha,
            lambda: params.rls_lambda,
            models: BTreeMap::new(),
        })
    }

    pub fn predict(
        &self,
        kind: &DeviceKind,
        features: &[f64],
        fallback_us: u64,
    ) -> Result<u64, SchedulerError> {
        match self.models.get(kind) {
            Some(model) => model.predict(features, fallback_us),
            None => {
                if features.len() != self.dim {
                    return Err(SchedulerError::InvalidInput(format!(
                        "expected feature dim {}, got {}",
                        self.dim,
                        features.len()
                    )));
                }
                if features.iter().any(|v| !v.is_finite()) {
                    return Err(SchedulerError::InvalidInput(
                        "feature vector contains non-finite value".to_string(),
                    ));
                }
                if fallback_us == 0 {
                    return Err(SchedulerError::InvalidInput(
                        "fallback runtime estimate must be > 0".to_string(),
                    ));
                }
                Ok(fallback_us)
            }
        }
    }

    pub fn update(
        &mut self,
        kind: &DeviceKind,
        features: &[f64],
        actual_us: u64,
    ) -> Result<bool, SchedulerError> {
        if !self.models.contains_key(kind) {
            let model = RlsModel::new(self.dim, self.alpha, self.lambda)?;
            self.models.insert(kind.clone(), model);
        }
        self.models
            .get_mut(kind)
            .expect("model inserted")
            .update(features, actual_us)
    }

    pub fn total_updates(&self) -> u64 {
        self.models.values().map(RlsModel::updates).sum()
    }

    pub fn total_rejected(&self) -> u64 {
        self.models.values().map(RlsModel::rejected).sum()
    }
}
