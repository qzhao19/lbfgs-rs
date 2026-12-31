use super::breakpoint_min_heap::BreakpointMinHeap;
use super::matrix::LimitedMemBfgsMat;

use crate::infra::math::vec_ops::{vec_dot, vec_norm2, vec_scaled_add_inplace};
use crate::shared::exception::LbfgsError;
use crate::shared::numeric::ScalarType;

/// Box constraint for L-BFGS-B
#[derive(Clone, Debug)]
pub(crate) struct Bound {
    pub(crate) lower: Option<ScalarType>,
    pub(crate) upper: Option<ScalarType>,
}

impl Bound {
    /// Unconstrained `−∞ < x < +∞`
    #[inline]
    pub(crate) fn unbounded() -> Self {
        Self {
            lower: None,
            upper: None,
        }
    }

    /// `lb ≤ x`
    #[inline]
    pub(crate) fn lower(lb: ScalarType) -> Self {
        Self {
            lower: Some(lb),
            upper: None,
        }
    }

    /// `x ≤ ub`
    #[inline]
    pub(crate) fn upper(ub: ScalarType) -> Self {
        Self {
            lower: None,
            upper: Some(ub),
        }
    }

    /// `lb ≤ x ≤ ub`
    #[inline]
    pub(crate) fn both(lb: ScalarType, ub: ScalarType) -> Self {
        debug_assert!(lb <= ub, "Bound::both: lower ({}) > upper ({})", lb, ub);
        Self {
            lower: Some(lb),
            upper: Some(ub),
        }
    }
}

/// Bound state of one variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VariableState {
    FreeBounded,
    FreeUnbounded,
    FreeZeroGradient,
    AtLowerBound,
    AtUpperBound,
    Fixed,
}

/// Generalized Cauchy point searcher.
pub(crate) struct CauchySearch {
    /// Construct min-heap of finite breakpoints
    bkpt_heap: BreakpointMinHeap,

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
            d: vec![0.0; dim],
            w: vec![0.0; compact_len],
            w_t_d: vec![0.0; compact_len],
            v: vec![0.0; compact_len],
        }
    }

    #[cfg(test)]
    pub(crate) fn direction(&self) -> &[ScalarType] {
        &self.d
    }

    #[cfg(test)]
    pub(crate) fn breakpoint_heap_len(&self) -> usize {
        self.bkpt_heap.len()
    }

    /// Compute the generalized Cauchy point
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
    ) -> Result<(), LbfgsError> {
        let n = x.len();
        let theta = bfgs.theta();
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
            return Ok(());
        }

        // 1. classify variables and construct breakpoint
        let path_bounded = self.initialize_bkpts_and_states(bounds, x, g, state);

        // No finite breakpoint and no nonzero unbounded directio
        let n_bkpts = self.bkpt_heap.len();
        if n_bkpts == 0 && path_bounded {
            return Ok(());
        }

        // 2. initialize quadratic-model derivatives
        let (mut fp, mut fpp, mut il, mut iu) =
            self.initialize_quadratic_derivatives_and_interval(bfgs);

        let fpp_init = fpp;
        let fpp_floor = (fpp_init * ScalarType::EPSILON).max(ScalarType::MIN_POSITIVE);

        if !fpp_init.is_finite() || fpp_init <= 0.0 {
            return Err(LbfgsError::InvalidCurvature);
        }

        let mut delta_min = -fp / fpp;

        // 3. Check whether the stationary point is outside the current interval
        while !self.bkpt_heap.is_empty() && delta_min >= iu - il {
            let delta = iu - il;

            if ncorr > 0 {
                // c = W`(xcp - x) <- c += delta * p, where p = w_t_d
                vec_scaled_add_inplace(&self.w_t_d[..compact_len], delta, &mut c[..compact_len]);
            }

            // delta = 0 not change fp
            fp += fpp * delta;

            let curr_bkpt = self
                .bkpt_heap
                .pop_min()
                .expect("a nonempty breakpoint heap must yield a minimum");

            let coord = curr_bkpt.coord();

            let (d_at_bkpt, dx_to_bound) = self.activate_variable(coord, bounds, x, state, xcp);

            // Check all coordinates reached their bound
            if path_bounded && self.bkpt_heap.is_empty() {
                return Ok(());
            }

            let g_at_bkpt = -d_at_bkpt;
            let gg_at_bkpt = g_at_bkpt * g_at_bkpt;

            if ncorr > 0 {
                let w_at_bkpt = &mut self.w[..compact_len];
                let mw_at_bkpt = &mut self.v[..compact_len];

                // w = W'e_coord, mw_at_bkpt = M*w = K^{-1}*w
                bfgs.copy_w_b(coord, w_at_bkpt);
                bfgs.apply_mv(w_at_bkpt, mw_at_bkpt);

                let mw_dot_c = vec_dot(mw_at_bkpt, &c[..compact_len]);
                let mw_dot_p = vec_dot(mw_at_bkpt, &self.w_t_d[..compact_len]);
                let mw_dot_w = vec_dot(mw_at_bkpt, w_at_bkpt);

                // fp = g_i^2 + theta*g_i*z_i - g_i*(Mw_i)^T*c
                fp += gg_at_bkpt + theta * g_at_bkpt * dx_to_bound - g_at_bkpt * mw_dot_c;

                // fpp -= theta g_i^2 - 2g_i(Mw_i)^T*p - g_i^2*w_i^T*Mw_i
                fpp -= theta * gg_at_bkpt + 2.0 * g_at_bkpt * mw_dot_p + gg_at_bkpt * mw_dot_w;

                // p <- p + g_at_bkpt * W'e_coord
                vec_scaled_add_inplace(w_at_bkpt, g_at_bkpt, &mut self.w_t_d[..compact_len]);
            } else {
                fp += gg_at_bkpt + theta * g_at_bkpt * dx_to_bound;
                fpp -= theta * gg_at_bkpt;
            }

            if !fpp.is_finite() || fpp <= 0.0 {
                il = iu;
                delta_min = 0.0;
                break;
            }

            fpp = fpp.max(fpp_floor);
            delta_min = -fp / fpp;

            // Old right endpoint becomes the new left one
            il = iu;

            match self.bkpt_heap.peek_min() {
                Some(next) => iu = next.value(),
                None => break,
            }
        }

        // Take final step
        delta_min = delta_min.max(0.0);

        if ncorr > 0 {
            vec_scaled_add_inplace(&self.w_t_d[..compact_len], delta_min, &mut c[..compact_len]);
        }

        let tfinal = il + delta_min;

        // xcp <- xcp + tfinal*d for every coordinate
        vec_scaled_add_inplace(&self.d, tfinal, xcp);

        Ok(())
    }

    fn initialize_bkpts_and_states(
        &mut self,
        bounds: &[Bound],
        x: &[ScalarType],
        g: &[ScalarType],
        state: &mut [VariableState],
    ) -> bool {
        let n = x.len();
        let mut path_bounded = true;

        self.bkpt_heap.clear();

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
                    self.bkpt_heap.push(i, value);
                }
                None => {
                    if neg_g != 0.0 {
                        path_bounded = false;
                    }
                }
            }
        }

        path_bounded
    }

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

            // K = M^{-1}, solving K * mp = p, mp = M * p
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
