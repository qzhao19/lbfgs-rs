use super::linesearch::{validate_search_params, LineSearch};

use crate::algorithm::objective::objective::Objective;
use crate::infra::math::vec_ops::{vec_dot, vec_scaled_add};
use crate::shared::exception::LbfgsError;
use crate::shared::numeric::{FeatureType, ScalarType};
use crate::shared::parameter::{LineSearchCondition, LineSearchParam, LineSearchPolicy};

pub(crate) struct BracketingLineSearch {
    /// Objective function
    objective: Box<dyn Objective>,

    /// Linesearch hyperparameters
    linesearch_params: LineSearchParam,
}

impl BracketingLineSearch {
    pub(crate) fn new(objective: Box<dyn Objective>, linesearch_params: LineSearchParam) -> Self {
        Self {
            objective,
            linesearch_params,
        }
    }
}

impl LineSearch for BracketingLineSearch {
    fn search(
        &mut self,
        xp: &[FeatureType],
        gp: &[FeatureType],
        d: &[FeatureType],
        x: &mut [FeatureType],
        g: &mut [FeatureType],
        fx: &mut ScalarType,
        stepsize: &mut ScalarType,
    ) -> Result<usize, LbfgsError> {
        // fx_init = loss at xp
        // dg_init = directional derivative along d at xp
        let fx_init = *fx;
        let dg_init = vec_dot(d, gp);

        validate_search_params(
            LineSearchPolicy::Bracketing,
            &self.linesearch_params,
            fx_init,
            dg_init,
            *stepsize,
        )?;

        let params = self.linesearch_params;
        let ftol = params.ftol;
        let wolfe = params.wolfe;
        let min_stepsize = params.min_stepsize;
        let max_stepsize = params.max_stepsize;
        let max_ls_iters = params.max_linesearch_iters;
        let condition = params.condition;

        let armijo_threshold = ftol * dg_init;
        let wolfe_threshold = wolfe * dg_init;

        // Bracketing interval
        let mut stepsize_lo = 0.0;
        let mut stepsize_hi = ScalarType::INFINITY;

        let mut count = 0usize;
        loop {
            // x_{k+1} = x_k + stepsize * d_k
            vec_scaled_add(d, xp, *stepsize, x);

            // Compute acc loss and gradient at the new X
            *fx = self.objective.evaluate_with_gradient(x, g);

            // Increment iteration
            count += 1;

            // Armijo / Wolfe condition logic
            if *fx > fx_init + *stepsize * armijo_threshold {
                // Armijo condition not satisfied: step too large, shrink upper bound
                stepsize_hi = *stepsize
            } else {
                if condition == LineSearchCondition::Armijo {
                    return Ok(count);
                }

                let dg = vec_dot(d, g);
                if dg < wolfe_threshold {
                    // Wolfe condition not satisfied: step too small, raise lower bound
                    stepsize_lo = *stepsize;
                } else {
                    if condition == LineSearchCondition::Wolfe {
                        return Ok(count);
                    }

                    // Check strong wolfe condition
                    if dg > -wolfe_threshold {
                        // Strong Wolfe not satisfied: step too large, shrink upper bound
                        stepsize_hi = *stepsize;
                    } else {
                        // Both Armijo and (strong) Wolfe satisfied
                        return Ok(count);
                    }
                }
            }

            if count >= max_ls_iters {
                return Err(LbfgsError::MaximumLineSearchIteration);
            }

            // Update step size: double while the upper bound is still +INF,
            // otherwise bisect the bracketing interval
            let step = if stepsize_hi.is_infinite() {
                2.0 * *stepsize
            } else {
                (stepsize_lo + stepsize_hi) * 0.5
            };

            // Bounds checks
            if step < min_stepsize {
                return Err(LbfgsError::MinimumStep);
            }
            if step > max_stepsize {
                return Err(LbfgsError::MaximumStep);
            }

            *stepsize = step;
        }
    }
}
