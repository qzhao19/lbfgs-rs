use std::rc::Rc;
use std::sync::Arc;

use crate::shared::numeric::{FeatureType, LabelType};

/// Read-only view of a training dataset
pub trait Dataset {
    /// Number of samples
    fn nrows(&self) -> usize;

    /// Number of features per sampl
    fn ncols(&self) -> usize;

    // Fill `buffer` with the i‑th instance row
    fn fill_x_row(&self, i: usize, buf: &mut [FeatureType]);

    // Fill `buffer` with the j‑th feature col
    fn fill_x_col(&self, j: usize, buff: &mut [FeatureType]);

    // Return i-th index
    fn y_row(&self, i: usize) -> LabelType;
}

/// Single-threaded shared ownership of a dataset
pub type LocalDataset = Rc<dyn Dataset>;

/// A dataset that can be shared by parallel objective
pub type SharedDataset = Arc<dyn Dataset + Send + Sync>;
