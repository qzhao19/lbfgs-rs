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
    ///
    /// c = W'(xcp - x0)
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
        let n = x.len();
        let ncorr = bfgs.num_corrections();
        let compact_len = 2 * ncorr;

        debug_assert_eq!(bounds.len(), n, "bounds length mismatch");
        debug_assert_eq!(g.len(), n, "gradient length mismatch");
        debug_assert_eq!(state.len(), n, "state length mismatch");
        debug_assert_eq!(xcp.len(), n, "xcp length mismatch");
        debug_assert!(c.len() >= compact_len, "compact c buffer is too small");

        // xcp = x, c = W`(xcp - x) = 0
        xcp.copy_from_slice(x);
        c.fill(0.0);

        // zero projected gradient => GCP = x
        if proj_grad_norm <= 0.0 {
            return;
        }

        // 1. classify variables and construct breakpoint
        let path_bounded = self.initialize_breakpoints_and_states(bounds, x, g, state);

        // 2. sort variables by ascending breakpoint value
        self.sort_breakpoints();

        let n_breakpoints = self.breakpoint_var_indices.len();

        // No finite breakpoint and no nonzero unbounded directio
        if n_breakpoints == 0 && path_bounded {
            return;
        }

        // 3. initialize quadratic-model derivatives
        let (mut fp, mut fpp, mut il, mut iu) =
            self.initialize_quadratic_derivatives_and_interval(bfgs);

        let theta = bfgs.theta();
        let mut delta_min = -fp / fpp;
        let mut next_breakpoint = 0usize;

        // 4.
        while next_breakpoint < n_breakpoints && delta_min >= iu - il {
            let delta = iu - il;

            if ncorr > 0 {
                // c = W`(xcp - x) <- c + delta * w_transpose_d
                for j in 0..compact_len {
                    c[j] += delta * self.w_transpose_d[j];
                }
            }

            // Collect how many coordinates will be active when we cross previous iu,
            // find the first breakpoint strictly greater than iu
            let active_start = next_breakpoint;
            let mut active_end = active_start + 1;
            while active_end < n_breakpoints {
                let coord = self.breakpoint_var_indices[active_end];
                if self.breakpoints[coord] > iu {
                    break;
                }
                active_end += 1;
            }

            if path_bounded && active_end == n_breakpoints {
                for pos in active_start..active_end {
                    let coord = self.breakpoint_var_indices[pos];
                    self.activate_variable(coord, bounds, x, state, xcp);
                }
                return;
            }

            fp += delta * fpp;

            for pos in active_start..active_end {
                let coord = self.breakpoint_var_indices[pos];

                let (direction_at_breakpoint, bound_displacement) =
                    self.activate_variable(coord, bounds, x, state, xcp);

                let grad_at_breakpoint = -direction_at_breakpoint;
                let grad_at_breakpoint_squared = grad_at_breakpoint * grad_at_breakpoint;

                if ncorr > 0 {
                    let w_at_breakpoint = &mut self.w[..compact_len];
                    let mw_at_breakpoint = &mut self.v[..compact_len];

                    // w = W'e_coord, mw_at_breakpoint = M*w = K^{-1}*w
                    bfgs.copy_w_b(coord, w_at_breakpoint);
                    bfgs.apply_mv(w_at_breakpoint, mw_at_breakpoint);

                    let mw_dot_c = vec_dot(&c[..compact_len], mw_at_breakpoint);
                    let mv_dot_p = vec_dot(&self.w_transpose_d[..compact_len], mw_at_breakpoint);
                    let mv_dot_w = vec_dot(w_at_breakpoint, mw_at_breakpoint);

                    
                }
            }
        }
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

    fn activate_variable(
        &mut self,
        coord: usize,
        bounds: &[Bound],
        x: &[ScalarType],
        state: &mut [VariableState],
        xcp: &mut [ScalarType],
    ) -> (ScalarType, ScalarType) {
        let direction = self.direction[coord];

        debug_assert!(
            direction != 0.0,
            "a coordinate with a finite breakpoint must have nonzero direction"
        );

        let bound_value = if direction > 0.0 {
            state[coord] = VariableState::AtUpperBound;
            bounds[coord]
                .upper
                .expect("finite upward breakpoint requires an upper bound")
        } else {
            state[coord] = VariableState::AtLowerBound;
            bounds[coord]
                .lower
                .expect("finite downward breakpoint requires a lower bound")
        };

        xcp[coord] = bound_value;
        self.direction[coord] = 0.0;

        (direction, bound_value - x[coord])
    }
}
