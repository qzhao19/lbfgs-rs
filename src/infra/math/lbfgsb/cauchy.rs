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
}
