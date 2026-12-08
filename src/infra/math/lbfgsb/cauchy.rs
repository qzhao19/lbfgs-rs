use super::bounds::{Bound, VariableState};

use crate::infra::math::bfgs_mat::LimitedMemBfgsMat;
use crate::shared::numeric::ScalarType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PathSearchState {
    // Position of the smallest breakpoint in the breakpoint arrays
    min_breakpoint_pos: Option<usize>,
    // Whether the path is bounded along the current search direction
    path_bounded: bool,
}

/// Generalized Cauchy point searcher.
pub(crate) struct CauchySearch {
    // Finite breakpoint values
    breakpoints: Vec<ScalarType>,

    // Variable index associated with each breakpoint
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
        bfgs: &LimitedMemBfgsMat,
        bounds: &[Bound],
        x: &[ScalarType],
        g: &[ScalarType],
        proj_grad_norm: ScalarType,
        state: &mut [VariableState],
        xcp: &mut [ScalarType],
        c: &mut [ScalarType],
    ) {
        let breakpoint_summary = self.initialize_breakpoints_and_states(bounds, x, g, state);
    }

    fn initialize_breakpoints_and_states(
        &mut self,
        bounds: &[Bound],
        x: &[ScalarType],
        g: &[ScalarType],
        state: &mut [VariableState],
    ) -> PathSearchState {
        let n = x.len();

        self.breakpoint_var_indices.clear();
        self.free_path_var_indices.clear();

        let mut min_breakpoint_pos: Option<usize> = None;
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
                    let position = self.breakpoint_var_indices.len();

                    self.breakpoints[position] = value;
                    self.breakpoint_var_indices.push(i);

                    if min_breakpoint_pos.map_or(true, |min_pos| value < self.breakpoints[min_pos])
                    {
                        min_breakpoint_pos = Some(position);
                    }
                }
                None => {
                    self.free_path_var_indices.push(i);

                    if neg_g != 0.0 {
                        path_bounded = false;
                    }
                }
            }
        }

        PathSearchState {
            min_breakpoint_pos,
            path_bounded,
        }
    }
}
