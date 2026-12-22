use super::bounds::{Bound, VariableState};

use crate::infra::math::bfgs_mat::LimitedMemBfgsMat;
use crate::infra::math::vec_ops::vec_dot;
use crate::shared::numeric::ScalarType;

/// Generalized Cauchy point searcher.
pub(crate) struct CauchySearch {
    // Finite breakpoint values
    breakpoints: Vec<ScalarType>,

    // Indices of variables that have a finite breakpoin
    breakpoint_var_indices: Vec<usize>,

    // Variables with no finite breakpoint along the current
    // projected-gradient
    free_path_var_indices: Vec<usize>,

    direction: Vec<ScalarType>,
    w_transpose_d: Vec<ScalarType>,
    w: Vec<ScalarType>,
    v: Vec<ScalarType>,
}

impl CauchySearch {
    pub(crate) fn new(dim: usize, max_corrections: usize) -> Self {
        let compact_len = 2 * max_corrections;

        Self {
            breakpoints: vec![0.0; dim],
            breakpoint_var_indices: Vec::with_capacity(dim),
            free_path_var_indices: Vec::with_capacity(dim),
            direction: vec![0.0; dim],
            w_transpose_d: vec![0.0; compact_len],
            w: vec![0.0; compact_len],
            v: vec![0.0; compact_len],
        }
    }

    /// Compute the generalized Cauchy point
    pub(crate) fn generalized_cauchy_point(
        &mut self,
        bfgs: &LimitedMemBfgsMat<true>,
        bounds: &[Bound],
        x: &[ScalarType],
        g: &[ScalarType],
        proj_grad_norm: ScalarType,
        state: &mut [VariableState],
        xcp: &mut [ScalarType],
        c: &mut [ScalarType],
    ) {
        // 1: classify variables and construct breakpoint
        let path_bounded = self.initialize_breakpoints_and_states(bounds, x, g, state);

        // 2: sort variables by ascending breakpoint value
        self.sort_breakpoints();

        // 3: initialize quadratic-model derivatives
        let (fp, fpp, il, iu) = self.initialize_quadratic_derivatives_and_interval(bfgs);

        let delta_min = -fp / fpp;
        let delta = iu - il;

        
    }

    fn initialize_breakpoints_and_states(
        &mut self,
        bounds: &[Bound],
        x: &[ScalarType],
        g: &[ScalarType],
        state: &mut [VariableState],
    ) -> bool {
        let n = x.len();

        self.breakpoint_var_indices.clear();
        self.free_path_var_indices.clear();

        let mut path_bounded = true;

        for i in 0..n {
            let bound = &bounds[i];
            let neg_g = -g[i];

            // Check if the current variable x is on the boundary
            if !matches!(
                state[i],
                VariableState::Fixed | VariableState::FreeUnbounded
            ) {
                let at_lower = bound.lower.map_or(false, |lb| x[i] <= lb);
                let at_upper = bound.upper.map_or(false, |ub| x[i] >= ub);

                state[i] = VariableState::FreeBounded;
                if at_lower {
                    if neg_g <= 0.0 {
                        state[i] = VariableState::AtLowerBound;
                    }
                } else if at_upper {
                    if neg_g >= 0.0 {
                        state[i] = VariableState::AtUpperBound;
                    }
                } else if neg_g == 0.0 {
                    state[i] = VariableState::FreeZeroGradient;
                }
            }

            // Only FreeBounded and FreeUnbounded have nonzero direction
            if !matches!(
                state[i],
                VariableState::FreeBounded | VariableState::FreeUnbounded
            ) {
                self.direction[i] = 0.0;
                continue;
            }

            // Initialize direction: negative gradient
            self.direction[i] = neg_g;

            let breakpoint = if neg_g < 0.0 {
                bound.lower.map(|lb| (x[i] - lb) / (-neg_g))
            } else if neg_g > 0.0 {
                bound.upper.map(|ub| (ub - x[i]) / neg_g)
            } else {
                None
            };

            match breakpoint {
                Some(value) => {
                    // Store the breakpoint by variable index
                    self.breakpoints[i] = value;
                    self.breakpoint_var_indices.push(i);
                }
                None => {
                    self.free_path_var_indices.push(i);

                    if neg_g != 0.0 {
                        path_bounded = false;
                    }
                }
            }
        }

        path_bounded
    }

    fn sort_breakpoints(&mut self) {
        let breakpoints = &self.breakpoints;

        self.breakpoint_var_indices
            .sort_unstable_by(|&a, &b| breakpoints[a].total_cmp(&breakpoints[b]));
    }

    fn initialize_quadratic_derivatives_and_interval(
        &mut self,
        bfgs: &LimitedMemBfgsMat<true>,
    ) -> (ScalarType, ScalarType, ScalarType, ScalarType) {
        let ncorr = bfgs.num_corrections();
        let compact_len = 2 * ncorr;
        let theta = bfgs.theta();

        let direction = &self.direction;
        let p = &mut self.w_transpose_d[..compact_len];

        // p = W`d
        bfgs.apply_wtv(direction, p);

        // fp = -d`d
        let (fp, fpp) = {
            let fp = -vec_dot(direction, direction);

            // f'' = -theta * f' - p' * M^{-1} * p
            let fpp = if ncorr == 0 {
                -theta * fp
            } else {
                let mp = &mut self.v[..compact_len];

                // mp = M` * p
                bfgs.apply_mv(p, mp);

                // f'' = -theta * f' - p' * M` * p
                -theta * fp - vec_dot(p, mp)
            };

            (fp, fpp)
        };

        let il = 0.0 as ScalarType;
        let iu = self
            .breakpoint_var_indices
            .first()
            .map_or(ScalarType::INFINITY, |&index| self.breakpoints[index]);

        (fp, fpp, il, iu)
    }
}
