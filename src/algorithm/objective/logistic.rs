use std::sync::Arc;

use super::objective::Objective;
use crate::infra::data::dataset::Dataset;
use crate::infra::math::vec_ops::{vec_dot, vec_scale_inplace, vec_scaled_add_inplace};
use crate::shared::numeric::{FeatureType, LabelType, ScalarType};

pub(crate) struct LogLoss {
    dataset: Arc<dyn Dataset>,
}

impl LogLoss {
    pub fn new(dataset: Arc<dyn Dataset>) -> Self {
        Self { dataset }
    }

    /// Compute loss for a single sample
    #[inline]
    fn evaluate(&self, y_pred: FeatureType, y_true: LabelType) -> ScalarType {
        let z = y_pred * y_true;
        if z > 18.0 {
            return (-z).exp();
        }
        if z < -18.0 {
            return -z;
        }
        return (-z).exp().ln_1p();
    }

    /// Compute gradient of loss
    #[inline]
    fn derivate(&self, y_pred: FeatureType, y_true: LabelType) -> ScalarType {
        let z = y_pred * y_true;
        if z > 18.0 {
            return (-z).exp() * (-y_true);
        }

        if z < -18.0 {
            return -y_true;
        }

        return -y_true / (z.exp() + 1.0);
    }
}

impl Objective for LogLoss {
    fn evaluate_with_gradient(&mut self, w: &[ScalarType], grad: &mut [ScalarType]) -> ScalarType {
        let n_samples = self.dataset.nrows();
        let n_features = self.dataset.ncols();
        let inv_n_samples = 1.0 as ScalarType / n_samples as ScalarType;

        let mut loss: ScalarType = 0.0;
        let mut row_buf: Vec<ScalarType> = vec![0.0; n_features];

        grad.fill(0.0);
        for i in 0..n_samples {
            // Get i-th row sample
            self.dataset.fill_x_row(i, &mut row_buf);

            // Compute h_hat = dot(x_i, w)
            let y_hat = vec_dot(&row_buf, w);

            // Get relative label
            let y_true = self.dataset.y_row(i);

            // acc_loss += loss
            loss += self.evaluate(y_hat, y_true);
            let dloss: ScalarType = self.derivate(y_hat, y_true);

            // grad += dloss * x
            vec_scaled_add_inplace(&row_buf, dloss, grad);
        }

        vec_scale_inplace(grad, inv_n_samples);

        return loss * inv_n_samples;
    }
}
