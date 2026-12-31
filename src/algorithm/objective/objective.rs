use crate::shared::numeric::ScalarType;

pub trait Objective {
    /// Evaluate the objective and its gradient
    fn evaluate_with_gradient(&mut self, w: &[ScalarType], grad: &mut [ScalarType]) -> ScalarType;
}
