use super::bounds::{Bound, VariableState};

use crate::infra::math::bfgs_mat::LimitedMemBfgsMat;
use crate::shared::numeric::ScalarType;

/// Buffers for the generalized Cauchy point search
struct CauchyWorkspace {
    breakpoints: Vec<ScalarType>,
    direction: Vec<ScalarType>,
    order: Vec<usize>,
    w_transpose_d: Vec<ScalarType>,
    w: Vec<ScalarType>,
    v: Vec<ScalarType>,
}

impl CauchyWorkspace {
    pub(crate) fn new(dim: usize, max_corrections: usize) -> Self {
        // Use maximum capacity
        let compact_len = 2 * max_corrections;

        Self {
            breakpoints: vec![0.0; dim],
            direction: vec![0.0; dim],
            order: vec![0; dim],
            w_transpose_d: vec![0.0; compact_len],
            w: vec![0.0; compact_len],
            v: vec![0.0; compact_len],
        }
    }
}

pub(crate) fn generalized_cauchy_point(
    bfgs: &LimitedMemBfgsMat,
    bounds: &[Bound],
    x: &[ScalarType],
    g: &[ScalarType],
    proj_grad_norm: ScalarType,
    state: &mut [VariableState],
    xcp: &mut [ScalarType],
    c: &mut [ScalarType],
    work: &mut CauchyWorkspace,
) {
    let n = x.len();

    let mut breakpoint_count = 0usize;
    let mut free_start = n;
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

            if at_lower && neg_g <= 0.0 {
                state[i] = VariableState::AtLowerBound;
            } else if at_upper && neg_g >= 0.0 {
                state[i] = VariableState::AtUpperBound;
            } else if neg_g == 0.0 {
                state[i] = VariableState::FreeZeroGradient;
            }
        }

        if !matches!(
            state[i],
            VariableState::FreeBounded | VariableState::FreeUnbounded
        ) {
            work.direction[i] = 0.0;
            continue;
        }

        work.direction[i] = neg_g;

        // Checkpoint exists only in the descent directon
        let breakpoint = if neg_g < 0.0 {
            bound.lower.map(|lb| (x[i] - lb) / (-neg_g))
        } else if neg_g > 0.0 {
            bound.upper.map(|ub| (ub - x[i]) / neg_g)
        } else {
            None
        };

        match breakpoint {
            Some(value) => {
                let position = breakpoint_count;

                //  Breakpoints and their coordinate indices
                work.breakpoints[position] = value;
                work.order[position] = i;

                if min_breakpoint_pos.map_or(true, |min_pos| value < work.breakpoints[min_pos]) {
                    min_breakpoint_pos = Some(position);
                }

                breakpoint_count += 1;
            }
            None => {
                // No boundary
                free_start -= 1;
                work.order[free_start] = i;

                if neg_g != 0.0 {
                    path_bounded = false;
                }
            }
        }
    }
}
