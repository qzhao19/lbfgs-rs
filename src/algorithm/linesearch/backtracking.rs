use super::linesearch::{validate_search_params, LineSearch};

use crate::algorithm::objective::objective::Objective;
use crate::infra::math::vec_ops::{vec_dot, vec_scaled_add};
use crate::shared::exception::LbfgsError;
use crate::shared::numeric::{FeatureType, ScalarType};
use crate::shared::parameter::{LineSearchCondition, LineSearchParam, LineSearchPolicy};

pub(crate) struct BacktrackingLineSearch {
    /// Objective function
    objective: Box<dyn Objective>,

    /// Linesearch hyperparameters
    linesearch_params: LineSearchParam,
}

impl BacktrackingLineSearch {
    pub(crate) fn new(objective: Box<dyn Objective>, linesearch_params: LineSearchParam) -> Self {
        Self {
            objective,
            linesearch_params,
        }
    }
}

impl LineSearch for BacktrackingLineSearch {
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
            LineSearchPolicy::Backtracking,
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
        let dec_factor = params.dec_factor;
        let inc_factor = params.inc_factor;
        let condition = params.condition;

        let armijo_threshold = ftol * dg_init;
        let wolfe_threshold = wolfe * dg_init;

        let mut count: usize = 0;
        loop {
            // x_{k+1} = x_k + stepsize * d_k
            vec_scaled_add(d, xp, *stepsize, x);

            // Compute loss and gradient at the new x.
            *fx = self.objective.evaluate_with_gradient(x, g);

            count += 1;

            // Armijo / (strong) Wolfe condition logic
            let width: ScalarType = if *fx > fx_init + *stepsize * armijo_threshold {
                // If Armijo condition not satisfied
                dec_factor
            } else {
                if condition == LineSearchCondition::Armijo {
                    return Ok(count);
                }

                let dg = vec_dot(d, g);
                if dg < wolfe_threshold {
                    // Wolfe condition not satisfied: grow step
                    inc_factor
                } else {
                    if condition == LineSearchCondition::Wolfe {
                        return Ok(count);
                    }

                    if dg > -wolfe_threshold {
                        // Strong Wolfe not satisfied: shrink step
                        dec_factor
                    } else {
                        // Both Armijo and (strong) Wolfe satisfied
                        return Ok(count);
                    }
                }
            };

            if count >= max_ls_iters {
                return Err(LbfgsError::MaximumLineSearchIteration);
            }

            let next_stepsize = *stepsize * width;

            if !next_stepsize.is_finite() || next_stepsize > max_stepsize {
                return Err(LbfgsError::MaximumStep);
            }

            if next_stepsize < min_stepsize {
                return Err(LbfgsError::MinimumStep);
            }

            // Update step size for next iteration
            *stepsize = next_stepsize;
        }
    }
}
