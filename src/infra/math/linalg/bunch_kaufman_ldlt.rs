use super::ldlt_solve::{solve_diagonal, solve_lower_triangular, solve_upper_triangular};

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
    pub(super) order: usize,

    // Internal buffer stores the packed lower triangle, column by column
    pub(super) packed_lower_data: Vec<ScalarType>,

    // Start offset in packed_lower_data of each column
    pub(super) column_offsets: Vec<usize>,

    // Sizes of the diagonal blocks of D, in factorization order
    // Each entry is either 1 or 2
    pub(super) pivot_block_sizes: Vec<usize>,

    // Permutation pairs: applying `swap(x[p], x[q])` in order gives
    pub(super) swap_sequence: Vec<(usize, usize)>,

    pub(super) is_factorized: bool,
    pub(super) status: DecompositionStatus,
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

    /// Factorize `mat - shift * I
    pub(crate) fn compute(
        &mut self,
        mat: &[ScalarType],
        n: usize,
        uplo: TriangularPart,
        shift: ScalarType,
    ) -> DecompositionStatus {
        assert_eq!(mat.len(), n * n, "BunchKaufmanLdlt: matrix must be square");

        self.order = n;
        self.is_factorized = false;
        self.status = DecompositionStatus::Successful;

        self.pivot_block_sizes.clear();
        self.swap_sequence.clear();

        // Initialize packed lower matrix data
        let packed_len = n * (n + 1) / 2;
        self.packed_lower_data.clear();
        self.packed_lower_data.resize(packed_len, 0.0);

        // Initialize column offset: offset(j) = j * (2 * n - j + 1) / 2
        self.column_offsets.clear();
        self.column_offsets
            .extend((0..n).map(|j| j * (2 * n - j + 1) / 2));

        self.pack_triangular_with_shift(mat, uplo, shift);

        // Bunch-Kaufman pivot threshold: (1.0 + sqrt(17.0)) / 8.0
        let alpha = ((1.0 + 17.0f64.sqrt()) / 8.0) as ScalarType;

        let mut k = 0usize;

        while k + 1 < n {
            let is_1x1 = self.select_and_apply_pivot(k, alpha);

            if is_1x1 {
                self.pivot_block_sizes.push(1);
                self.status = self.eliminate_1x1_pivot(k);
            } else {
                self.pivot_block_sizes.push(2);
                self.status = self.eliminate_2x2_pivot(k);

                k += 1;
            }

            if self.status != DecompositionStatus::Successful {
                break;
            }

            k += 1;
        }

        if self.status == DecompositionStatus::Successful && n > 0 && k == n - 1 {
            self.pivot_block_sizes.push(1);

            let akk = self.diag(k);
            if akk == 0.0 {
                self.status = DecompositionStatus::NumericalIssue;
            }

            // Store D^{-1}; this is also the value needed by later solves
            self.packed_lower_data[self.column_offsets[k]] = 1.0 / akk;
        }

        self.is_factorized = true;
        self.status
    }

    /// Solve `A * x = b` in place
    pub(crate) fn solve_inplace(&self, x: &mut [ScalarType]) {
        assert!(
            self.is_factorized,
            "BunchKaufmanLdlt: need to call compute() first"
        );
        assert_eq!(x.len(), self.order, "BunchKaufmanLdlt: rhs length mismatch");

        let n = self.order;
        if n == 0 {
            return;
        }

        // 1. Apply P to b, b = P*b
        for &(p, q) in &self.swap_sequence {
            x.swap(p, q);
        }

        // 2. Forward substitution: L*z = P*b
        solve_lower_triangular(
            &self.packed_lower_data,
            &self.column_offsets,
            &self.pivot_block_sizes,
            x,
        );
        // 3. Solve the block-diagonal system D*w = z
        solve_diagonal(
            &self.packed_lower_data,
            &self.column_offsets,
            &self.pivot_block_sizes,
            x,
        );

        // 4. Backward substitution: L'*y = w
        solve_upper_triangular(
            &self.packed_lower_data,
            &self.column_offsets,
            &self.pivot_block_sizes,
            x,
        );

        // 5. Apply P' to obtain the solution in the original coordinates
        for &(p, q) in self.swap_sequence.iter().rev() {
            x.swap(p, q);
        }
    }

    /// Solve `A * x = b` and return a newly allocated solution vector
    pub(crate) fn solve(&self, b: &[ScalarType]) -> Vec<ScalarType> {
        let mut x = b.to_vec();
        self.solve_inplace(&mut x);
        x
    }

    /// Construct a solver and factorize `mat - shift * I`
    pub(crate) fn factorize(
        mat: &[ScalarType],
        n: usize,
        uplo: TriangularPart,
        shift: ScalarType,
    ) -> (Self, DecompositionStatus) {
        let mut solver = Self::new();
        let status = solver.compute(mat, n, uplo, shift);
        (solver, status)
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
                    let start = self.column_offsets[j];
                    for i in j..n {
                        self.packed_lower_data[start + (i - j)] = mat[i * n + j];
                    }
                    self.packed_lower_data[start] -= shift;
                }
            }
            // Upper matrix: A[i, j] for i <= j and A[i][j] = A[j][i]
            TriangularPart::Upper => {
                for j in 0..n {
                    let start = self.column_offsets[j];
                    for i in j..n {
                        self.packed_lower_data[start + (i - j)] = mat[j * n + i];
                    }
                    self.packed_lower_data[start] -= shift;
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

        let start = self.column_offsets[k];
        let end = self.column_offsets[k + 1];

        // Start with A[k+1][k]
        let mut row = k + 1;
        let mut lambda = self.packed_lower_data[start + 1].abs();

        for i in start + 2..end {
            let magnitude = self.packed_lower_data[i].abs();

            if lambda < magnitude {
                lambda = magnitude;
                row = k + (i - start);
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
                    let arr = self.diag(r).abs();

                    // |A[r][r]| >= alpha * sigma, switch k and r
                    if arr >= alpha * sigma {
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
        // Packed offset of l in packed_lower_data
        let l_offset = self.column_offsets[k] + 1;

        // Dimension of the vector l
        let l_dim = self.order - k - 1;

        //  Schur complement update: B <- B - l * l' / akk
        for j in 0..l_dim {
            let schur_column_offset = self.column_offsets[k + 1 + j];
            let factor = self.packed_lower_data[l_offset + j] / akk;

            for t in 0..(l_dim - j) {
                self.packed_lower_data[schur_column_offset + t] -=
                    factor * self.packed_lower_data[l_offset + j + t];
            }
        }

        // Store L[k+1:n, k] = l / akk
        for t in 0..l_dim {
            self.packed_lower_data[l_offset + t] /= akk;
        }

        DecompositionStatus::Successful
    }

    /// Perform one Bunch–Kaufman elimination step using the 2x2 pivot
    fn eliminate_2x2_pivot(&mut self, k: usize) -> DecompositionStatus {
        // E = [e11 e21]
        //     [e21 e22]
        let i11 = self.coeff_index(k, k);
        let i21 = self.coeff_index(k + 1, k);
        let i22 = self.coeff_index(k + 1, k + 1);

        let mut e11 = self.packed_lower_data[i11];
        let mut e21 = self.packed_lower_data[i21];
        let mut e22 = self.packed_lower_data[i22];

        if e11 * e22 - e21 * e21 == 0.0 {
            return DecompositionStatus::NumericalIssue;
        }

        // in-place store D^{-1} in the diagonal bloc
        Self::invert_symmetric_2x2_in_place(&mut e11, &mut e21, &mut e22);
        self.packed_lower_data[i11] = e11;
        self.packed_lower_data[i21] = e21;
        self.packed_lower_data[i22] = e22;

        // Define l1 and l2: two columns of L below 2x2 pivot
        let l1_offset = self.column_offsets[k] + 2;
        let l2_offset = self.column_offsets[k + 1] + 1;
        let l_dim = self.order - k - 2;

        // X = l * inv(E)
        let mut x = vec![0.0; 2 * l_dim];

        for t in 0..l_dim {
            let l1 = self.packed_lower_data[l1_offset + t];
            let l2 = self.packed_lower_data[l2_offset + t];

            x[t] = l1 * e11 + l2 * e21;
            x[l_dim + t] = l1 * e21 + l2 * e22;
        }

        // B <- B - l * inv(E) * l' = B - X * l'
        for j in 0..l_dim {
            let schur_column_offset = self.column_offsets[k + 2 + j];
            let l1j = self.packed_lower_data[l1_offset + j];
            let l2j = self.packed_lower_data[l2_offset + j];

            for t in 0..(l_dim - j) {
                self.packed_lower_data[schur_column_offset + t] -=
                    x[j + t] * l1j + x[l_dim + j + t] * l2j;
            }
        }

        // Store the updated L columns.
        for t in 0..l_dim {
            self.packed_lower_data[l1_offset + t] = x[t];
            self.packed_lower_data[l2_offset + t] = x[l_dim + t];
        }

        DecompositionStatus::Successful
    }
}
