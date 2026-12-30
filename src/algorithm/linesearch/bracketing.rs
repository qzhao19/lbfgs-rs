use super::linesearch::LineSearch;

use crate::algorithm::objective::objective::Objective;
use crate::infra::math::vec_ops::{vec_dot, vec_scaled_add};
use crate::shared::exception::LbfgsError;
use crate::shared::numeric::{FeatureType, ScalarType};
use crate::shared::parameter::{LineSearchCondition, LineSearchParam};

pub(crate) struct BracketingLineSearch {
    /// Objective function
    pub objective: Box<dyn Objective>,

    /// Linesearch hyperparameters
    pub linesearch_params: LineSearchParam,
}

impl BracketingLineSearch {
    pub fn new(objective: Box<dyn Objective>, linesearch_params: LineSearchParam) -> Self {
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
        // step must be positive
        if *stepsize <= 0.0 {
            return Err(LbfgsError::InvalidParameters);
        }

        // fx_init = loss at xp;
        // dg_init = directional derivative along d at xp
        let fx_init = *fx;
        let dg_init = vec_dot(d, gp);

        // search direction must decrease the objective
        if dg_init > 0.0 {
            return Err(LbfgsError::IncreaseGradient);
        }

        // Tolerance threshold: the minimum descent
        let dg_test = self.linesearch_params.ftol * dg_init;

        // Bracketing interval [stepsize_lo, stepsize_hi]
        let mut stepsize_hi = ScalarType::INFINITY;
        let mut stepsize_lo = 0.0;

        let mut count = 0usize;
        loop {
            // x_{k+1} = x_k + stepsize * d_k
            vec_scaled_add(d, xp, *stepsize, x);

            // Compute acc loss and gradient at the new X
            *fx = self.objective.evaluate_with_gradient(x, g);

            // Increment iteration
            count += 1;

            // Armijo / Wolfe condition logic
            if *fx > fx_init + *stepsize * dg_test {
                // Armijo condition not satisfied: step too large, shrink upper bound
                stepsize_hi = *stepsize
            } else {
                if self.linesearch_params.condition == LineSearchCondition::Armijo {
                    return Ok(count);
                }

                let dg = vec_dot(d, g);
                if dg < self.linesearch_params.wolfe * dg_init {
                    // Wolfe condition not satisfied - step too small, raise lower bound
                    stepsize_lo = *stepsize;
                } else {
                    if self.linesearch_params.condition == LineSearchCondition::Wolfe {
                        return Ok(count);
                    }

                    // Check strong wolfe condition
                    if dg > -self.linesearch_params.wolfe * dg_init {
                        // Strong Wolfe not satisfied - step too large, shrink upper bound
                        stepsize_hi = *stepsize;
                    } else {
                        // Both Armijo and (strong) Wolfe satisfied
                        return Ok(count);
                    }
                }
            }

            // Bounds checks
            if *stepsize < self.linesearch_params.min_stepsize {
                return Err(LbfgsError::MinimumStep);
            }
            if *stepsize > self.linesearch_params.max_stepsize {
                return Err(LbfgsError::MaximumStep);
            }
            if count >= self.linesearch_params.max_linesearch_iters {
                return Err(LbfgsError::MaximumLineSearchIteration);
            }

            // Update step size: double while the upper bound is still +INF,
            // otherwise bisect the bracketing interval.
            *stepsize = if stepsize_hi.is_infinite() {
                2.0 * *stepsize
            } else {
                (stepsize_lo + stepsize_hi) * 0.5
            };
        }
    }
}
