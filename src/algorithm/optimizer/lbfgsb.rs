use super::optimizer::Optimizer;

use crate::algorithm::linesearch::linesearch::LineSearch;
use crate::algorithm::loss::logistic::LogLoss;
use crate::algorithm::loss::loss::LossFunc;
use crate::infra::data::dataset::Dataset;
use crate::infra::math::bfgs_mat::LimitedMemBfgsMat;
use crate::infra::math::bounds::Bound;
use crate::shared::exception::{LbfgsError, LbfgsStatus};
use crate::shared::numeric::ScalarType;
use crate::shared::parameter::{LbfgsParams, LineSearchPolicy, LossType};

pub(crate) struct LBFGSB {
    lbfgs_params: LbfgsParams,
    x0: Vec<ScalarType>,
    w_opt: Vec<ScalarType>,
    loss_history: Vec<ScalarType>,
    lb: Option<Vec<ScalarType>>,
    ub: Option<Vec<ScalarType>>,
    callback: Option<Box<dyn Fn(&[ScalarType])>>,
}

impl LBFGSB {
    pub fn new(
        lbfgs_params: LbfgsParams,
        x0: Vec<ScalarType>,
        lb: Option<Vec<ScalarType>>,
        ub: Option<Vec<ScalarType>>,
    ) -> Self {
        Self {
            lbfgs_params,
            x0,
            lb,
            ub,
            w_opt: Vec::new(),
            loss_history: Vec::new(),
            callback: None,
        }
    }

    fn compute_proj_grad_norm(bounds: &[Bound], x: &[ScalarType], g: &[ScalarType]) -> ScalarType {
        let n = x.len();
        let mut norm: ScalarType = 0.0;

        for i in 0..n {
            let mut gi = g[i];
            let bound = &bounds[i];

            if gi < 0.0 {
                // Point moves upward, only consider upper bound
                // g_i=max(x_i-u_i, g_i)
                if let Some(upper) = bound.upper {
                    gi = (x[i] - upper).max(gi);
                }
            } else {
                // g_i=min(x_i-l_i, g_i)
                if let Some(lower) = bound.lower {
                    gi = (x[i] - lower).min(gi);
                }
            }
            // Compute infinity norm
            norm = norm.max(gi.abs());
        }
        norm
    }
}
