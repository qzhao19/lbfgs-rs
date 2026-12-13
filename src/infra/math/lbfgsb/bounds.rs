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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BoundState {
    pub(crate) initial_point_projected: bool,
    pub(crate) has_any_bounds: bool,
    pub(crate) all_vars_boxed: bool,
    pub(crate) at_bound_count: usize,
}
