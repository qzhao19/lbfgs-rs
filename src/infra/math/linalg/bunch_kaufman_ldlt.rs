use crate::shared::numeric::ScalarType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecompositionStatus {
    Successful,
    NotComputed,
    NumericalIssue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TriangularPart {
    Lower,
    Upper,
}

/// Bunch-Kaufman LDL^T factorization of a symmetric (indefinite) matrix
pub(crate) struct BunchKaufmanLdlt {
    order: usize,
    packed_lower_data: Vec<ScalarType>,

    // Start offset in packed_lower_data of each column
    column_offsets: Vec<usize>,

    // Block sizes of D in factorization order
    // Each entry is either 1 or 2
    pivot_block_size: Vec<usize>,

    // Permutation pairs: applying `swap(x[p], x[q])` in order gives
    swap_sequence: Vec<(usize, usize)>,

    is_factorized: bool,
    status: DecompositionStatus,
}

impl BunchKaufmanLdlt {
    /// Empty solver
    pub(crate) fn new() -> Self {
        Self {
            order: 0,
            packed_lower_data: Vec::new(),
            column_offsets: Vec::new(),
            pivot_block_size: Vec::new(),
            swap_sequence: Vec::new(),
            is_factorized: false,
            status: DecompositionStatus::NotComputed,
        }
    }

    /// A[i, j], i >= j
    #[inline]
    fn coeff(&self, i: usize, j: usize) -> ScalarType {
        self.packed_lower_data[self.column_offsets[j] + (i - j)]
    }

    /// A[i, i]
    #[inline]
    fn diag(&self, i: usize) -> ScalarType {
        self.packed_lower_data[self.column_offsets[i]]
    }

    /// Copy mat - shift*I into the packed lower buffer,
    /// `mat` is row-major: A[i, j] = mat[i * n + j
    fn pack_triangular_with_shift(
        &mut self,
        mat: &[ScalarType],
        uplo: TriangularPart,
        shift: ScalarType,
    ) {
        let n = self.order;
        match uplo {
            // read A[i, j] for i >= j directly
            TriangularPart::Lower => {
                for j in 0..n {
                    let begin = self.column_offsets[j];
                    for i in j..n {
                        self.packed_lower_data[begin + (i - j)] = mat[i * n + j];
                    }
                    self.packed_lower_data[begin] -= shift;
                }
            }
            // read A[i, j] for i <= j and store it as A[j, i] by symmetry
            TriangularPart::Upper => {
                for j in 0..n {
                    let begin = self.column_offsets[j];
                    for i in j..n {
                        self.packed_lower_data[begin + (i - j)] = mat[j * n + i];
                    }
                    self.packed_lower_data[begin] -= shift;
                }
            }
        }
    }
}
