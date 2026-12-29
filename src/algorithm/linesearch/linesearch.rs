use crate::shared::exception::LbfgsError;
use crate::shared::numeric::{FeatureType, ScalarType};

pub(crate) trait LineSearch {
    /// Perform a line search that finds a step length `α > 0`
    /// along the search direction `d`
    fn search(
        &mut self,
        xp: &[FeatureType],
        gp: &[FeatureType],
        d: &[FeatureType],
        x: &mut [FeatureType],
        g: &mut [FeatureType],
        fx: &mut ScalarType,
        stepsize: &mut ScalarType,
    ) -> Result<usize, LbfgsError>;
}
