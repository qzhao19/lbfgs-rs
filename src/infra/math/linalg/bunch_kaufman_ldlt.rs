use std::ptr::swap;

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

    // Internal buffer stores the packed lower triangle, column by column
    packed_lower_data: Vec<ScalarType>,

    // Start offset in packed_lower_data of each column
    column_offsets: Vec<usize>,

    // Sizes of the diagonal blocks of D, in factorization order
    // Each entry is either 1 or 2
    pivot_block_sizes: Vec<usize>,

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
            pivot_block_sizes: Vec::new(),
            swap_sequence: Vec::new(),
            is_factorized: false,
            status: DecompositionStatus::NotComputed,
        }
    }

    /// Return the packed index of A[i][j], where i >= j
    #[inline]
    fn coeff_index(&self, i: usize, j: usize) -> usize {
        self.column_offsets[j] + (i - j)
    }

    /// Return A[i, j], i >= j
    #[inline]
    fn coeff(&self, i: usize, j: usize) -> ScalarType {
        self.packed_lower_data[self.coeff_index(i, j)]
    }

    /// Return A[i, i]
    #[inline]
    fn diag(&self, i: usize) -> ScalarType {
        self.packed_lower_data[self.column_offsets[i]]
    }

    /// Copy mat - shift*I into the packed lower-triangle buffer
    /// `mat` is row-major: A[i, j] = mat[i * n + j]
    fn pack_triangular_with_shift(
        &mut self,
        mat: &[ScalarType],
        uplo: TriangularPart,
        shift: ScalarType,
    ) {
        let n = self.order;
        match uplo {
            // Lower matrix: A[i, j] for i >= j directly
            TriangularPart::Lower => {
                for j in 0..n {
                    let begin = self.column_offsets[j];
                    for i in j..n {
                        self.packed_lower_data[begin + (i - j)] = mat[i * n + j];
                    }
                    self.packed_lower_data[begin] -= shift;
                }
            }
            // Upper matrix: A[i, j] for i <= j and A[i][j] = A[j][i]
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

    /// Interchange rows/columns k and r in the active reduced matrix
    fn pivoting_1x1(&mut self, k: usize, r: usize) {
        if k == r {
            return;
        }
        let n = self.order;

        // A[k][k] <-> A[r][r]
        let kk = self.column_offsets[k];
        let rr = self.column_offsets[r];
        self.packed_lower_data.swap(kk, rr);

        // A[(r+1):n, k] <-> A[(r+1):n, r]
        for i in r + 1..n {
            let a = self.coeff_index(i, k);
            let b = self.coeff_index(i, r);
            self.packed_lower_data.swap(a, b);
        }

        // A[(k+1):(r-1), k] <-> A[r, (k+1):(r-1)]
        for j in k + 1..r {
            let a = self.coeff_index(j, k);
            let b = self.coeff_index(r, j);
            self.packed_lower_data.swap(a, b);
        }

        self.swap_sequence.push((k, r));
    }

    /// Apply the two symmetric interchanges required by a 2x2 pivot
    fn pivoting_2x2(&mut self, k: usize, r: usize, p: usize) {
        self.pivoting_1x1(k, p);
        self.pivoting_1x1(k + 1, r);

        // A[k+1][k] <-> A[r][k]
        let a = self.coeff_index(k + 1, k);
        let b = self.coeff_index(r, k);
        self.packed_lower_data.swap(a, b);
    }

    /// Interchange the already-computed L entries in columns `0..ncols`
    fn interchange_rows(&mut self, r1: usize, r2: usize, ncols: usize) {
        if r1 == r2 {
            return;
        }

        for j in 0..ncols {
            let a = self.coeff_index(r1, j);
            let b = self.coeff_index(r2, j);
            self.packed_lower_data.swap(a, b);
        }
    }

    /// Find the largest off-diagonal magnitude in column k of the reduced
    /// matrix and return `(lambda, row)`
    fn find_lambda(&self, k: usize) -> (ScalarType, usize) {
        debug_assert!(k + 1 < self.order);

        let begin = self.column_offsets[k];
        let end = self.column_offsets[k + 1];

        // Start with A[k+1][k]
        let mut row = k + 1;
        let mut lambda = self.packed_lower_data[begin + 1].abs();

        for i in begin + 2..end {
            let magnitude = self.packed_lower_data[i + 1].abs();

            if lambda < magnitude {
                lambda = magnitude;
                row = k + (i - begin);
            }
        }

        (lambda, row)
    }

    /// Find the largest off-diagonal magnitude in column r of the reduced
    /// matrix and return `(sigma, row)`
    fn find_sigma(&self, k: usize, r: usize) -> (ScalarType, usize) {
        debug_assert!(k < r && r < self.order);

        let mut row = k;
        let mut sigma = -1.0;

        // A[r+1][r], ..., A[n-1][r]
        if r + 1 < self.order {
            let (lambda, index) = self.find_lambda(r);
            sigma = lambda;
            row = index;
        }

        // A[k][r], ..., A[r-1][r] map to A[r][k], ..., A[r][r-1]
        for j in k..r {
            let magnitude = self.coeff(r, j).abs();

            if sigma < magnitude {
                sigma = magnitude;
                row = j;
            }
        }

        (sigma, row)
    }

    /// Select and apply a Bunch-Kaufman pivot
    fn select_and_apply_pivot(&mut self, k: usize, alpha: ScalarType) -> bool {
        let (lambda, r) = self.find_lambda(k);

        // If lambda == 0, no interchange is needed
        if lambda > 0.0 {
            let akk = self.diag(k).abs();

            // If |A[k, k]| >= alpha * lambda, no need to interchange
            if akk < lambda * alpha {
                let (sigma, _) = self.find_sigma(k, r);

                // If sigma * |A[k][k]| >= alpha * lambda^2, no need to interchange
                if sigma * akk < alpha * lambda * lambda {
                    if akk >= alpha * sigma {
                        // 1x1 pivot after interchanging k and r
                        self.pivoting_1x1(k, r);
                        self.interchange_rows(k, r, k);
                        return true;
                    }

                    // 2x2 interchange: p = k.
                    self.pivoting_2x2(k, r, k);
                    self.interchange_rows(k, k, k);
                    self.interchange_rows(k + 1, r, k);
                    return false;
                }
            }
        }

        true
    }

    /// Invert a symmetric 2x2 block in place
    ///
    /// Given `E = [[e11, e21], [e21, e22]]`,
    /// inv(E) = (1 / delta) * [[ e22, -e21],
    ///                         [-e21,  e11]]
    /// where `delta = e11 * e22 - e21 * e21`
    fn invert_symmetric_2x2_in_place(
        e11: &mut ScalarType,
        e21: &mut ScalarType,
        e22: &mut ScalarType,
    ) {
        let delta = *e11 * *e22 - *e21 * *e21;

        std::mem::swap(e11, e22);
        *e11 /= delta;
        *e22 /= delta;
        *e21 = -*e21 / delta;
    }

    /// Perform one Bunch–Kaufman elimination step using the 1x1 pivot at `A[k, k]`
    fn eliminate_1x1_pivot(&mut self, k: usize) -> DecompositionStatus {
        let akk = self.diag(k);

        if akk == 0.0 {
            return DecompositionStatus::NumericalIssue;
        }

        // D[k][k] <- 1 / A[k][k]
        self.packed_lower_data[self.column_offsets[k]] = 1.0 / akk;

        // l = L[k+1:n, k]
        let l_column_start = self.column_offsets[k] + 1;
        let l_column_length = self.order - k - 1;

        //  Schur complement update: B <- B - l * l' / akk
        for j in 0..l_column_length {
            let begin = self.column_offsets[k + 1 + j];
            let factor = self.packed_lower_data[l_column_start + j] / akk;

            for t in 0..(l_column_length - j) {
                self.packed_lower_data[begin + t] -=
                    factor * self.packed_lower_data[l_column_start + j + t];
            }
        }

        // Store L[k+1:n, k] = l / akk
        for t in 0..l_column_length {
            self.packed_lower_data[l_column_start + t] /= akk;
        }

        DecompositionStatus::Successful
    }

    /// Perform one Bunch–Kaufman elimination step using the 2x2 pivot
    fn eliminate_2x2_pivot(&mut self, k: usize) -> DecompositionStatus {
        DecompositionStatus::Successful
    }
}
