use crate::shared::numeric::ScalarType;

/// Box constraint for L-BFGS-B
#[derive(Clone, Debug)]
pub(crate) struct Bound {
    pub lower: Option<ScalarType>,
    pub upper: Option<ScalarType>,
}

impl Bound {
    /// Unconstrained `−∞ < x < +∞`
    #[inline]
    pub fn none() -> Self {
        Self {
            lower: None,
            upper: None,
        }
    }

    /// `lb ≤ x`
    #[inline]
    pub fn lower(lb: ScalarType) -> Self {
        Self {
            lower: Some(lb),
            upper: None,
        }
    }

    /// `x ≤ ub`
    #[inline]
    pub fn upper(ub: ScalarType) -> Self {
        Self {
            lower: None,
            upper: Some(ub),
        }
    }

    /// `lb ≤ x ≤ ub`
    #[inline]
    pub fn both(lb: ScalarType, ub: ScalarType) -> Self {
        debug_assert!(lb <= ub, "Bound::both: lower ({}) > upper ({})", lb, ub);
        Self {
            lower: Some(lb),
            upper: Some(ub),
        }
    }
}
