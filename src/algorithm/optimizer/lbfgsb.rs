use super::optimizer::Optimizer;

use crate::algorithm::linesearch::linesearch::LineSearch;
use crate::algorithm::loss::logistic::LogLoss;
use crate::algorithm::loss::loss::LossFunc;
use crate::infra::data::dataset::Dataset;
use crate::infra::math::bfgs_mat::LimitedMemBfgsMat;
use crate::infra::math::bounds::{Bound, BoundState, VariableState};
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

    fn project_initial_point_and_init_states(
        bounds: &[Bound],
        x: &mut [ScalarType],
        state: &mut [VariableState],
    ) -> BoundState {
        let n = x.len();
        let mut init_point_proj = false;
        let mut has_any_bounds = false;
        let mut all_vars_boxed = true;
        let mut at_bound_count = 0;

        //  Project the initial point onto the feasible set
        for i in 0..n {
            let bound = &bounds[i];

            if let Some(lower) = bound.lower {
                if x[i] <= lower {
                    if x[i] < lower {
                        x[i] = lower;
                        init_point_proj = true;
                    }
                    at_bound_count += 1;
                    continue;
                }
            }

            if let Some(upper) = bound.upper {
                if x[i] >= upper {
                    if x[i] > upper {
                        x[i] = upper;
                        init_point_proj = true;
                    }
                    at_bound_count += 1;
                }
            }
        }

        // Initialize per-variable states and bound flags
        for i in 0..n {
            let bound = &bounds[i];

            match (bound.lower, bound.upper) {
                (None, None) => {
                    all_vars_boxed = false;
                    state[i] = VariableState::FreeUnbounded;
                }
                (Some(_), None) | (None, Some(_)) => {
                    has_any_bounds = true;
                    all_vars_boxed = false;
                    state[i] = VariableState::FreeBounded;
                }
                (Some(lower), Some(upper)) => {
                    has_any_bounds = true;
                    state[i] = if upper - lower <= 0.0 {
                        VariableState::Fixed
                    } else {
                        VariableState::FreeBounded
                    }
                }
            }
        }

        BoundState {
            initial_point_projected: init_point_proj,
            has_any_bounds,
            all_vars_boxed,
            at_bound_count,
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
