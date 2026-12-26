use super::bounds::{Bound, VariableState};
use super::breakpoint_min_heap::BreakpointMinHeap;

use crate::infra::math::bfgs_mat::LimitedMemBfgsMat;
use crate::infra::math::vec_ops::{vec_dot, vec_norm2, vec_scaled_add_inplace};
use crate::shared::numeric::ScalarType;

/// Generalized Cauchy point searcher.
pub(crate) struct CauchySearch {
    /// Construct min-heap of finite breakpoints
    bkpt_heap: BreakpointMinHeap,

    // /// Finite breakpoint values, indexed by variable coordinate
    // bkpts: Vec<ScalarType>,

    // /// Indices of variables that produce a finite breakpoint along the path
    // bkpt_var_indices: Vec<usize>,

    // /// Variables with no finite breakpoint along the current
    // /// projected-gradient
    // no_bkpt_var_indices: Vec<usize>,
    /// Cauchy search direction
    d: Vec<ScalarType>,

    /// Buffer for a row of W = [Y, theta * S]
    w: Vec<ScalarType>,

    /// Compact vector p = W^T * d
    w_t_d: Vec<ScalarType>,

    /// Buffer for compact matrix-vector products M * x, where x is
    /// either p = W^T * d or a row W^T * e_coord
    v: Vec<ScalarType>,
}

impl CauchySearch {
    pub(crate) fn new(dim: usize, max_corrections: usize) -> Self {
        let compact_len = 2 * max_corrections;

        Self {
            bkpt_heap: BreakpointMinHeap::new(dim),
            // bkpts: vec![0.0; dim],
            // bkpt_var_indices: Vec::with_capacity(dim),
            // no_bkpt_var_indices: Vec::with_capacity(dim),
            d: vec![0.0; dim],
            w: vec![0.0; compact_len],
            w_t_d: vec![0.0; compact_len],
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
        let path_bounded = self.initialize_bkpts_and_states(bounds, x, g, state);

        // No finite breakpoint and no nonzero unbounded directio
        let n_bkpts = self.bkpt_heap.len();
        if n_bkpts == 0 && path_bounded {
            return;
        }

        // 2. initialize quadratic-model derivatives
        let (mut fp, mut fpp, mut il, mut iu) =
            self.initialize_quadratic_derivatives_and_interval(bfgs);

        let theta = bfgs.theta();
        let mut delta_min = -fp / fpp;

        // let mut next_bkpt_pos = 0usize;

        // 4. Check whether the stationary point is outside the current interval
        while !self.bkpt_heap.is_empty() && delta_min >= iu - il {
            let delta = iu - il;

            if ncorr > 0 {
                // c = W`(xcp - x) <- c + delta * w_t_d
                vec_scaled_add_inplace(&self.w_t_d[..compact_len], delta, &mut c[..compact_len]);
            }

            // Collect how many coordinates will be active when we cross previous iu,
            // find the first breakpoint strictly greater than iu
            let active_start = next_bkpt_pos;
            let mut active_end = active_start + 1;
            while active_end < n_bkpts {
                let coord = self.bkpt_var_indices[active_end];
                if self.bkpts[coord] > iu {
                    break;
                }
                active_end += 1;
            }

            if path_bounded && active_end == n_bkpts {
                for pos in active_start..active_end {
                    let coord = self.bkpt_var_indices[pos];
                    let _ = self.activate_variable(coord, bounds, x, state, xcp);
                }
                return;
            }

            fp += delta * fpp;

            for pos in active_start..active_end {
                let coord = self.bkpt_var_indices[pos];

                let (d_at_bkpt, dx_to_bound) = self.activate_variable(coord, bounds, x, state, xcp);

                let g_at_bkpt = -d_at_bkpt;
                let gg_at_bkpt = g_at_bkpt * g_at_bkpt;

                if ncorr > 0 {
                    let w_at_bkpt = &mut self.w[..compact_len];
                    let mw_at_bkpt = &mut self.v[..compact_len];

                    // w = W'e_coord, mw_at_bkpt = M*w = K^{-1}*w
                    bfgs.copy_w_b(coord, w_at_bkpt);
                    bfgs.apply_mv(w_at_bkpt, mw_at_bkpt);

                    let mw_dot_c = vec_dot(&c[..compact_len], mw_at_bkpt);
                    let mw_dot_p = vec_dot(&self.w_t_d[..compact_len], mw_at_bkpt);
                    let mw_dot_w = vec_dot(w_at_bkpt, mw_at_bkpt);

                    fp += gg_at_bkpt + theta * g_at_bkpt * dx_to_bound - g_at_bkpt * mw_dot_c;
                    fpp -= theta * gg_at_bkpt + 2.0 * g_at_bkpt * mw_dot_p + gg_at_bkpt * mw_dot_w;

                    // d[coord] changed from -gact to zero.
                    vec_scaled_add_inplace(w_at_bkpt, g_at_bkpt, &mut self.w_t_d[..compact_len]);
                } else {
                    fp += gg_at_bkpt + theta * g_at_bkpt * dx_to_bound;
                    fpp -= theta * gg_at_bkpt;
                }
            }

            delta_min = -fp / fpp;

            il = iu;
            next_bkpt_pos = active_end;

            if next_bkpt_pos >= n_bkpts {
                // Only coordinates without finite breakpoints can remain.
                break;
            }

            iu = self.bkpts[self.bkpt_var_indices[next_bkpt_pos]];
        }

        let eps = ScalarType::EPSILON;
        if fpp < eps {
            delta_min = -fp / eps;
        }

        // Take the final step
        delta_min = delta_min.max(0.0);

        if ncorr > 0 {
            vec_scaled_add_inplace(&self.w_t_d[..compact_len], delta_min, &mut c[..compact_len]);
        }

        let tfinal = il + delta_min;

        // Coordinates without finite breakpoints
        for &coord in &self.no_bkpt_var_indices {
            xcp[coord] = x[coord] + tfinal * self.d[coord];
        }

        // Coordinates whose breakpoints have not been crossed
        for &coord in &self.bkpt_var_indices[next_bkpt_pos..] {
            xcp[coord] = x[coord] + tfinal * self.d[coord];
        }
    }

    fn initialize_bkpts_and_states(
        &mut self,
        bounds: &[Bound],
        x: &[ScalarType],
        g: &[ScalarType],
        state: &mut [VariableState],
    ) -> bool {
        let n = x.len();

        // self.bkpt_var_indices.clear();
        // self.no_bkpt_var_indices.clear();

        self.bkpt_heap.clear();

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
                self.d[i] = 0.0;
                continue;
            }

            // Initialize direction: negative gradient
            self.d[i] = neg_g;

            let bkpt = if neg_g < 0.0 {
                bound.lower.map(|lb| (x[i] - lb) / (-neg_g))
            } else if neg_g > 0.0 {
                bound.upper.map(|ub| (ub - x[i]) / neg_g)
            } else {
                None
            };

            match bkpt {
                Some(value) => {
                    // Store the breakpoint value by variable index
                    // self.bkpts[i] = value;
                    // self.bkpt_var_indices.push(i);
                    self.bkpt_heap.push(i, value);
                }
                None => {
                    // self.no_bkpt_var_indices.push(i);

                    if neg_g != 0.0 {
                        path_bounded = false;
                    }
                }
            }
        }

        path_bounded
    }

    // fn sort_bkpts(&mut self) {
    //     let bkpts = &self.bkpts;

    //     self.bkpt_var_indices
    //         .sort_unstable_by(|&a, &b| bkpts[a].total_cmp(&bkpts[b]));
    // }

    fn initialize_quadratic_derivatives_and_interval(
        &mut self,
        bfgs: &LimitedMemBfgsMat<true>,
    ) -> (ScalarType, ScalarType, ScalarType, ScalarType) {
        let ncorr = bfgs.num_corrections();
        let compact_len = 2 * ncorr;
        let theta = bfgs.theta();

        // p = W^T * d
        bfgs.apply_wtv(&self.d, &mut self.w_t_d[..compact_len]);

        // fp = -||d||^2
        let fp = -vec_norm2(&self.d, true);

        // fpp = -theta * fp - p^T * M * p
        let mut fpp = -theta * fp;

        if ncorr > 0 {
            let p = &self.w_t_d[..compact_len];
            let mp = &mut self.v[..compact_len];

            // K = M^{-1}, solving K * mp = p gives mp = M * p
            bfgs.apply_mv(p, mp);
            fpp -= vec_dot(p, mp);
        }

        let il = 0.0 as ScalarType;
        let iu = self
            .bkpt_heap
            .peek_min()
            .map_or(ScalarType::INFINITY, |bkpt| bkpt.value());

        (fp, fpp, il, iu)
    }

    /// Fix a coordinate at the bound reached by its breakpoint
    fn activate_variable(
        &mut self,
        coord: usize,
        bounds: &[Bound],
        x: &[ScalarType],
        state: &mut [VariableState],
        xcp: &mut [ScalarType],
    ) -> (ScalarType, ScalarType) {
        let d = self.d[coord];

        debug_assert!(
            d != 0.0,
            "a coordinate with a finite breakpoint must have nonzero direction"
        );

        let bound_value = if d > 0.0 {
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
        self.d[coord] = 0.0;

        (d, bound_value - x[coord])
    }
}
