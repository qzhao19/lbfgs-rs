use crate::shared::exception::LbfgsError;
use crate::shared::numeric::{FeatureType, ScalarType};
use crate::shared::parameter::{LineSearchCondition, LineSearchParam, LineSearchPolicy};

pub(crate) trait LineSearch {
    /// Perform a line search that finds a step length `α > 0`
    /// along the search direction `d`
    fn search(
        &mut self,
        xp: &[FeatureType],
        gp: &[FeatureType],
        d: &[FeatureType],
        x: &mut [FeatureType],
        g: &mut [FeatureType],
        fx: &mut ScalarType,
        stepsize: &mut ScalarType,
    ) -> Result<usize, LbfgsError>;
}

/// Validate parameters and the initial state shared by line-search methods
pub(super) fn validate_search_params(
    policy: LineSearchPolicy,
    params: &LineSearchParam,
    fx_init: ScalarType,
    dg_init: ScalarType,
    stepsize: ScalarType,
) -> Result<(), LbfgsError> {
    // Common parameter
    if !params.ftol.is_finite() || params.ftol <= 0.0 || params.ftol >= 1.0 {
        return Err(LbfgsError::InvalidParameters);
    }

    if !params.min_stepsize.is_finite() || params.min_stepsize < 0.0 {
        return Err(LbfgsError::InvalidMinStepsize);
    }

    if params.max_stepsize.is_nan() || params.max_stepsize < params.min_stepsize {
        return Err(LbfgsError::InvalidMaxStepsize);
    }

    if params.max_linesearch_iters == 0 {
        return Err(LbfgsError::InvalidMaxLineSearchIters);
    }

    let uses_wolfe = match policy {
        LineSearchPolicy::MoreThuente => true,
        LineSearchPolicy::Backtracking | LineSearchPolicy::Bracketing => {
            params.condition != LineSearchCondition::Armijo
        }
    };

    if uses_wolfe && (!params.wolfe.is_finite() || params.wolfe <= 0.0 || params.wolfe >= 1.0) {
        return Err(LbfgsError::InvalidWolfe);
    }

    match policy {
        LineSearchPolicy::Backtracking => {
            if !params.dec_factor.is_finite()
                || params.dec_factor <= 0.0
                || params.dec_factor >= 1.0
            {
                return Err(LbfgsError::InvalidDecFactor);
            }

            // Armijo-only backtracking never increases the step
            if params.condition != LineSearchCondition::Armijo
                && (!params.inc_factor.is_finite() || params.inc_factor <= 1.0)
            {
                return Err(LbfgsError::InvalidParameters);
            }
        }
        LineSearchPolicy::Bracketing => {}
        LineSearchPolicy::MoreThuente => {
            // 0 < ftol < 0.5 and ftol < wolfe < 1
            if params.ftol >= 0.5 {
                return Err(LbfgsError::InvalidParameters);
            }

            if params.wolfe <= params.ftol {
                return Err(LbfgsError::InvalidWolfe);
            }
        }
    }

    // Common initial-step validation
    if !stepsize.is_finite() || stepsize <= 0.0 {
        return Err(LbfgsError::InvalidParameters);
    }

    if stepsize < params.min_stepsize {
        return Err(LbfgsError::MinimumStep);
    }

    if stepsize > params.max_stepsize {
        return Err(LbfgsError::MaximumStep);
    }

    // Common objective and descent-direction validation
    if !fx_init.is_finite() || !dg_init.is_finite() {
        return Err(LbfgsError::InvalidFuncVal);
    }

    // This rejects a zero search direction
    if dg_init > 0.0 {
        return Err(LbfgsError::IncreaseGradient);
    }

    Ok(())
}
