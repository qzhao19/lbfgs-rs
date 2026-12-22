use super::bunch_kaufman_ldlt::{BunchKaufmanLdlt, DecompositionStatus, TriangularPart};
use super::ldlt_solve::{solve_diagonal, solve_lower_triangular, solve_upper_triangular};
use crate::shared::numeric::ScalarType;

#[cfg(feature = "f64")]
const TOLERANCE: ScalarType = 1.0e-12;

#[cfg(feature = "f32")]
const TOLERANCE: ScalarType = 1.0e-4;

fn to_scalars(values: &[f64]) -> Vec<ScalarType> {
    values.iter().map(|&value| value as ScalarType).collect()
}

fn make_column_offsets(n: usize) -> Vec<usize> {
    (0..n).map(|j| j * (2 * n - j + 1) / 2).collect()
}

fn assert_vec_close(actual: &[ScalarType], expected: &[ScalarType]) {
    assert_eq!(actual.len(), expected.len());

    for (index, (&actual_value, &expected_value)) in actual.iter().zip(expected.iter()).enumerate()
    {
        let scale = actual_value.abs().max(expected_value.abs()).max(1.0);

        assert!(
            (actual_value - expected_value).abs() <= TOLERANCE * scale,
            "index {}: actual = {}, expected = {}, tolerance = {}",
            index,
            actual_value,
            expected_value,
            TOLERANCE * scale,
        );
    }
}

/// Convert an independently constructed dense L into the packed layout.
///
/// Diagonal slots and the sub-diagonal slot inside each 2x2 block are
/// deliberately left as NaN. These slots do not belong to the logical L
/// and must never be read by either triangular solver.
fn pack_dense_lower(
    dense_l: &[ScalarType],
    n: usize,
    block_sizes: &[usize],
) -> (Vec<ScalarType>, Vec<usize>) {
    assert_eq!(dense_l.len(), n * n);
    assert_eq!(block_sizes.iter().sum::<usize>(), n);

    // Validate the dense fixture independently of the packed layout.
    for i in 0..n {
        assert_eq!(dense_l[i * n + i], 1.0, "L must have a unit diagonal");

        for j in (i + 1)..n {
            assert_eq!(
                dense_l[i * n + j],
                0.0,
                "the dense fixture must be lower triangular"
            );
        }
    }

    let column_offsets = make_column_offsets(n);
    let mut packed = vec![f64::NAN as ScalarType; n * (n + 1) / 2];

    let mut pivot_start = 0usize;

    for &size in block_sizes {
        assert!(size == 1 || size == 2);

        // For a 1x1 block, storage begins at row pivot_start + 1.
        // For a 2x2 block, both columns begin at row pivot_start + 2.
        let first_stored_row = pivot_start + size;

        for column in pivot_start..first_stored_row {
            for row in first_stored_row..n {
                let packed_index = column_offsets[column] + (row - column);
                packed[packed_index] = dense_l[row * n + column];
            }
        }

        if size == 2 {
            // The diagonal block of L is the identity, so this entry is
            // logically zero and is not stored as an L coefficient.
            assert_eq!(
                dense_l[(pivot_start + 1) * n + pivot_start],
                0.0,
                "the sub-diagonal entry inside a 2x2 L block must be zero"
            );
        }

        pivot_start = first_stored_row;
    }

    (packed, column_offsets)
}

/// Independent dense row-major reference for y = L*x.
fn dense_lower_multiply(dense_l: &[ScalarType], n: usize, x: &[ScalarType]) -> Vec<ScalarType> {
    let mut y = vec![0.0; n];

    for i in 0..n {
        for j in 0..=i {
            y[i] += dense_l[i * n + j] * x[j];
        }
    }

    y
}

/// Independent dense row-major reference for y = L'*x.
fn dense_lower_transpose_multiply(
    dense_l: &[ScalarType],
    n: usize,
    x: &[ScalarType],
) -> Vec<ScalarType> {
    let mut y = vec![0.0; n];

    for i in 0..n {
        for j in i..n {
            y[i] += dense_l[j * n + i] * x[j];
        }
    }

    y
}

/// Check both solvers against an independent dense representation.
fn check_dense_case(
    n: usize,
    block_sizes: &[usize],
    dense_l_values: &[f64],
    expected_x_values: &[f64],
) {
    let dense_l = to_scalars(dense_l_values);
    let expected_x = to_scalars(expected_x_values);

    assert_eq!(dense_l.len(), n * n);
    assert_eq!(expected_x.len(), n);

    let (packed, column_offsets) = pack_dense_lower(&dense_l, n, block_sizes);

    // L*x = b
    let rhs = dense_lower_multiply(&dense_l, n, &expected_x);
    let mut actual_x = rhs;

    solve_lower_triangular(&packed, &column_offsets, block_sizes, &mut actual_x);

    assert_vec_close(&actual_x, &expected_x);

    // L'*x = b
    let rhs = dense_lower_transpose_multiply(&dense_l, n, &expected_x);
    let mut actual_x = rhs;

    solve_upper_triangular(&packed, &column_offsets, block_sizes, &mut actual_x);

    assert_vec_close(&actual_x, &expected_x);
}

fn check_diagonal_case(
    n: usize,
    block_sizes: &[usize],
    packed_values: &[f64],
    rhs_values: &[f64],
    expected_values: &[f64],
) {
    let packed = to_scalars(packed_values);
    let column_offsets = make_column_offsets(n);
    let mut rhs = to_scalars(rhs_values);

    assert_eq!(packed.len(), n * (n + 1) / 2);

    solve_diagonal(&packed, &column_offsets, block_sizes, &mut rhs);

    assert_vec_close(&rhs, &to_scalars(expected_values));
}

#[test]
fn all_1x1_blocks_have_known_answers() {
    // L = [ 1.0  0.0  0.0 ]
    //     [ 0.5  1.0  0.0 ]
    //     [-1.0  2.0  1.0 ]
    //
    // Packed columns:
    //   column 0: [NaN,  0.5, -1.0]
    //   column 1: [NaN,  2.0]
    //   column 2: [NaN]
    let packed = to_scalars(&[f64::NAN, 0.5, -1.0, f64::NAN, 2.0, f64::NAN]);
    let column_offsets = [0, 3, 5];
    let block_sizes = [1, 1, 1];

    // L * [2, 2, 2]' = [2, 3, 4]'
    let mut rhs = to_scalars(&[2.0, 3.0, 4.0]);
    solve_lower_triangular(&packed, &column_offsets, &block_sizes, &mut rhs);
    assert_vec_close(&rhs, &to_scalars(&[2.0, 2.0, 2.0]));

    // L' * [2, 2, 2]' = [1, 6, 2]'
    //
    // This also distinguishes backward substitution from forward
    // substitution: reusing solve_lower_triangular here cannot pass.
    let mut rhs = to_scalars(&[1.0, 6.0, 2.0]);
    solve_upper_triangular(&packed, &column_offsets, &block_sizes, &mut rhs);
    assert_vec_close(&rhs, &to_scalars(&[2.0, 2.0, 2.0]));
}

#[test]
fn empty_singleton_and_single_2x2_block() {
    // n = 0
    let mut rhs: Vec<ScalarType> = Vec::new();
    solve_lower_triangular(&[], &[], &[], &mut rhs);
    solve_upper_triangular(&[], &[], &[], &mut rhs);
    assert!(rhs.is_empty());

    // n = 1, one 1x1 block. The diagonal slot is poisoned.
    let packed = [f64::NAN as ScalarType];
    let column_offsets = [0];
    let block_sizes = [1];
    let mut rhs = to_scalars(&[3.5]);

    solve_lower_triangular(&packed, &column_offsets, &block_sizes, &mut rhs);
    solve_upper_triangular(&packed, &column_offsets, &block_sizes, &mut rhs);

    assert_vec_close(&rhs, &to_scalars(&[3.5]));

    // n = 2, one 2x2 block. L's diagonal block is the identity, and
    // there are no rows below it. All three packed slots are poisoned.
    let packed = [f64::NAN as ScalarType; 3];
    let column_offsets = [0, 2];
    let block_sizes = [2];
    let mut rhs = to_scalars(&[3.0, -2.0]);

    solve_lower_triangular(&packed, &column_offsets, &block_sizes, &mut rhs);
    solve_upper_triangular(&packed, &column_offsets, &block_sizes, &mut rhs);

    assert_vec_close(&rhs, &to_scalars(&[3.0, -2.0]));
}

#[test]
fn mixed_pivot_blocks_match_dense_references() {
    // Leading 2x2 block, followed by two 1x1 blocks.
    //
    // L = [ 1     0     0      0 ]
    //     [ 0     1     0      0 ]
    //     [ 0.5  -1     1      0 ]
    //     [ 2     0.25 -0.75   1 ]
    let leading_2x2 = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, -1.0, 1.0, 0.0, 2.0, 0.25, -0.75, 1.0,
    ];

    check_dense_case(4, &[2, 1, 1], &leading_2x2, &[1.0, -2.0, 0.5, 3.0]);

    // A zero right-hand side must produce a zero solution.
    check_dense_case(4, &[2, 1, 1], &leading_2x2, &[0.0; 4]);

    // A 2x2 block in the interior, followed by consecutive 1x1 blocks.
    //
    // L = [ 1     0     0      0    0 ]
    //     [ 0.5   1     0      0    0 ]
    //     [-1     0     1      0    0 ]
    //     [ 2     0.25 -0.75   1    0 ]
    //     [-1     1.5   0.5    2    1 ]
    check_dense_case(
        5,
        &[1, 2, 1, 1],
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.25,
            -0.75, 1.0, 0.0, -1.0, 1.5, 0.5, 2.0, 1.0,
        ],
        &[-2.0, 1.0, 3.0, 0.5, -1.0],
    );

    // Both leading and trailing 2x2 blocks, with a 1x1 block between them.
    // The trailing 2x2 block exercises the empty-suffix path in the
    // backward substitution.
    //
    // L = [ 1     0     0      0    0 ]
    //     [ 0     1     0      0    0 ]
    //     [ 0.5  -1     1      0    0 ]
    //     [ 2     0.25 -0.75   1    0 ]
    //     [-1     1.5   0.5    0    1 ]
    check_dense_case(
        5,
        &[2, 1, 2],
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, -1.0, 1.0, 0.0, 0.0, 2.0, 0.25,
            -0.75, 1.0, 0.0, -1.0, 1.5, 0.5, 0.0, 1.0,
        ],
        &[1.0, 2.0, -1.0, 0.5, -2.0],
    );

    // Three consecutive 2x2 blocks. This covers repeated block advances,
    // reverse block traversal, and empty trailing loops at the last block.
    //
    // L = [ 1     0     0      0     0    0 ]
    //     [ 0     1     0      0     0    0 ]
    //     [ 0.5  -1     1      0     0    0 ]
    //     [ 2     0.25  0      1     0    0 ]
    //     [-1     1.5  -0.75   0.5   1    0 ]
    //     [ 0.75 -2     1.25  -0.5   0    1 ]
    check_dense_case(
        6,
        &[2, 2, 2],
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, -1.0, 1.0, 0.0, 0.0,
            0.0, 2.0, 0.25, 0.0, 1.0, 0.0, 0.0, -1.0, 1.5, -0.75, 0.5, 1.0, 0.0, 0.75, -2.0, 1.25,
            -0.5, 0.0, 1.0,
        ],
        &[1.0, -2.0, 0.5, 3.0, -1.0, 2.0],
    );
}

#[test]
fn smallest_leading_and_trailing_2x2_blocks_match_dense_references() {
    // Smallest case with a leading 2x2 block followed by a 1x1 block.
    //
    // L = [ 1     0    0 ]
    //     [ 0     1    0 ]
    //     [ 0.75 -0.5  1 ]
    //
    // The packed sub-diagonal slot between rows 0 and 1 remains NaN,
    // while row 2 provides nonempty trailing work for both solvers.
    check_dense_case(
        3,
        &[2, 1],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.75, -0.5, 1.0],
        &[1.0, -2.0, 0.5],
    );

    // Smallest case with a 1x1 block followed by a trailing 2x2 block.
    //
    // L = [ 1    0  0 ]
    //     [ 0.5  1  0 ]
    //     [-1    0  1 ]
    //
    // L[2][1] = 0 because rows 1 and 2 form a 2x2 block. The backward
    // solver processes that block with an empty solved suffix.
    check_dense_case(
        3,
        &[1, 2],
        &[1.0, 0.0, 0.0, 0.5, 1.0, 0.0, -1.0, 0.0, 1.0],
        &[-1.0, 2.0, 0.75],
    );
}

#[test]
fn large_banded_mixed_blocks_match_dense_references() {
    const N: usize = 128;

    // [1, 2, 1] sums to 4. Repeating it 32 times gives exactly 128 rows
    // and exercises many 1x1/2x1/2x2 block transitions.
    let block_sizes: Vec<usize> = (0..32).flat_map(|_| [1usize, 2, 1]).collect();

    assert_eq!(block_sizes.iter().sum::<usize>(), N);

    // Construct an independent dense L in row-major form.
    //
    // Only the first two rows below each pivot block contain nonzero
    // coefficients. This keeps the manufactured system numerically tame:
    // the test targets long packed columns and block bookkeeping, not the
    // condition number of a dense triangular matrix.
    let mut dense_l = vec![0.0; N * N];

    for i in 0..N {
        dense_l[i * N + i] = 1.0;
    }

    let mut pivot_start = 0usize;

    for &size in &block_sizes {
        let first_stored_row = pivot_start + size;
        let stored_rows_end = (first_stored_row + 2).min(N);

        for column in pivot_start..first_stored_row {
            for row in first_stored_row..stored_rows_end {
                // Nonzero, exactly representable values in both f32 and f64.
                dense_l[row * N + column] = if (row + column) % 2 == 0 { 0.25 } else { -0.5 };
            }
        }

        pivot_start = first_stored_row;
    }

    // A deterministic, nonconstant solution containing positive, negative,
    // and zero entries.
    let expected_x: Vec<f64> = (0..N).map(|i| (i % 7) as f64 * 0.25 - 0.75).collect();

    // This independently constructs both right-hand sides:
    //   b = L  * expected_x
    //   b = L' * expected_x
    // and checks both packed triangular solvers.
    check_dense_case(N, &block_sizes, &dense_l, &expected_x);
}

#[test]
fn solve_diagonal_empty_and_singleton() {
    // n = 0: no blocks and no work.
    check_diagonal_case(0, &[], &[], &[], &[]);

    // n = 1, one 1x1 block:
    // D^{-1} = [0.25], z = [8], so w = [2].
    check_diagonal_case(1, &[1], &[0.25], &[8.0], &[2.0]);
}

#[test]
fn solve_diagonal_all_1x1_blocks() {
    // Three independent 1x1 blocks:
    //
    // D^{-1} = diag(2.0, -0.5, 4.0)
    // z       = [1.0, 2.0, 3.0]'
    // w       = [2.0, -1.0, 12.0]'
    //
    // Packed columns:
    //   column 0: [2.0,  NaN, NaN]
    //   column 1: [-0.5, NaN]
    //   column 2: [4.0]
    //
    // The NaN entries ensure that the diagonal solver does not read
    // off-diagonal L storage.
    check_diagonal_case(
        3,
        &[1, 1, 1],
        &[2.0, f64::NAN, f64::NAN, -0.5, f64::NAN, 4.0],
        &[1.0, 2.0, 3.0],
        &[2.0, -1.0, 12.0],
    );

    // A zero right-hand side remains zero.
    check_diagonal_case(
        3,
        &[1, 1, 1],
        &[2.0, f64::NAN, f64::NAN, -0.5, f64::NAN, 4.0],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
    );
}

#[test]
fn solve_diagonal_single_2x2_block() {
    // D^{-1} = [ 2  1 ]
    //          [ 1 -1 ]
    //
    // z = [3, 4]'
    //
    // w[0] = 2*3 + 1*4 = 10
    // w[1] = 1*3 - 1*4 = -1
    //
    // Packed layout: [d11, d21, d22].
    check_diagonal_case(2, &[2], &[2.0, 1.0, -1.0], &[3.0, 4.0], &[10.0, -1.0]);
}

#[test]
fn solve_diagonal_consecutive_2x2_blocks() {
    // Two consecutive 2x2 blocks:
    //
    // block (0, 1): D0^{-1} = [2  1]
    //                         [1  3]
    //
    // block (2, 3): D1^{-1} = [-1    0.5]
    //                         [ 0.5  4  ]
    //
    // z = [1, 2, 3, 4]'
    //
    // w[0] = 2*1 + 1*2       = 4
    // w[1] = 1*1 + 3*2       = 7
    // w[2] = -1*3 + 0.5*4    = -1
    // w[3] = 0.5*3 + 4*4     = 17.5
    //
    // Packed columns:
    //   column 0: [2,  1,   NaN, NaN]
    //   column 1: [3,  NaN, NaN]
    //   column 2: [-1, 0.5]
    //   column 3: [4]
    check_diagonal_case(
        4,
        &[2, 2],
        &[
            2.0,
            1.0,
            f64::NAN,
            f64::NAN,
            3.0,
            f64::NAN,
            f64::NAN,
            -1.0,
            0.5,
            4.0,
        ],
        &[1.0, 2.0, 3.0, 4.0],
        &[4.0, 7.0, -1.0, 17.5],
    );
}

#[test]
fn solve_diagonal_mixed_blocks_advance_pivot_start() {
    // Block pattern: [1, 2, 1, 1]
    //
    // D^{-1} consists of:
    //   [2] at index 0
    //   [ 1   0.5] at indices 1 and 2
    //   [ 0.5 -1  ]
    //   [-0.5] at index 3
    //   [4] at index 4
    //
    // z = [1, 2, 4, 3, -2]'
    //
    // w[0] = 2*1                  = 2
    // w[1] = 1*2 + 0.5*4          = 4
    // w[2] = 0.5*2 - 1*4          = -3
    // w[3] = -0.5*3               = -1.5
    // w[4] = 4*(-2)               = -8
    //
    // Packed columns:
    //   column 0: [2,  NaN, NaN, NaN]
    //   column 1: [1,  0.5, NaN, NaN]
    //   column 2: [-1, NaN, NaN]
    //   column 3: [-0.5, NaN]
    //   column 4: [4]
    check_diagonal_case(
        5,
        &[1, 2, 1, 1],
        &[
            2.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            1.0,
            0.5,
            f64::NAN,
            f64::NAN,
            -1.0,
            f64::NAN,
            f64::NAN,
            -0.5,
            f64::NAN,
            4.0,
        ],
        &[1.0, 2.0, 4.0, 3.0, -2.0],
        &[2.0, 4.0, -3.0, -1.5, -8.0],
    );
}

// BunchKaufmanLdlt test helpers and fixtures

fn bk_spd_2x2() -> Vec<f64> {
    vec![4.0, 1.0, 1.0, 3.0]
}

fn bk_swap_1x1_matrix() -> Vec<f64> {
    vec![0.25, 1.0, 1.0, 3.0]
}

fn bk_second_condition_matrix() -> Vec<f64> {
    vec![0.5, 1.0, 0.0, 1.0, 1.0, 2.0, 0.0, 2.0, 4.0]
}

fn bk_swap_2x2_matrix() -> Vec<f64> {
    vec![0.1, 1.0, 2.0, 1.0, 2.0, 0.0, 2.0, 0.0, 0.1]
}

fn bk_multiple_swaps_matrix() -> Vec<f64> {
    vec![0.1, 1.0, 2.0, 1.0, 0.3, 1.0, 2.0, 1.0, 4.0]
}

fn bk_consecutive_2x2_matrix() -> Vec<f64> {
    vec![
        4.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 1.0, //
        0.0, 0.0, 0.0, 1.0, 0.0,
    ]
}

/// Preserve only the requested triangle and poison every unused entry.
fn bk_triangle_input(dense: &[ScalarType], n: usize, uplo: TriangularPart) -> Vec<ScalarType> {
    assert_eq!(dense.len(), n * n);

    let mut input = vec![f64::NAN as ScalarType; n * n];

    for row in 0..n {
        for column in 0..n {
            let is_used = match uplo {
                TriangularPart::Lower => row >= column,
                TriangularPart::Upper => row <= column,
            };

            if is_used {
                input[row * n + column] = dense[row * n + column];
            }
        }
    }

    input
}

fn bk_factorize(
    matrix_values: &[f64],
    n: usize,
    uplo: TriangularPart,
    shift: ScalarType,
) -> (BunchKaufmanLdlt, DecompositionStatus) {
    let dense = to_scalars(matrix_values);
    let input = bk_triangle_input(&dense, n, uplo);
    BunchKaufmanLdlt::factorize(&input, n, uplo, shift)
}

fn bk_compute(
    solver: &mut BunchKaufmanLdlt,
    matrix_values: &[f64],
    n: usize,
    uplo: TriangularPart,
    shift: ScalarType,
) -> DecompositionStatus {
    let dense = to_scalars(matrix_values);
    let input = bk_triangle_input(&dense, n, uplo);
    solver.compute(&input, n, uplo, shift)
}

/// Independent dense row-major matrix-vector multiplication.
fn bk_dense_mat_vec(matrix: &[ScalarType], n: usize, vector: &[ScalarType]) -> Vec<ScalarType> {
    assert_eq!(matrix.len(), n * n);
    assert_eq!(vector.len(), n);

    let mut result = vec![0.0; n];

    for row in 0..n {
        for column in 0..n {
            result[row] += matrix[row * n + column] * vector[column];
        }
    }

    result
}

fn bk_dense_transpose_mat_vec(
    matrix: &[ScalarType],
    n: usize,
    vector: &[ScalarType],
) -> Vec<ScalarType> {
    assert_eq!(matrix.len(), n * n);
    assert_eq!(vector.len(), n);

    let mut result = vec![0.0; n];

    for row in 0..n {
        for column in 0..n {
            result[row] += matrix[column * n + row] * vector[column];
        }
    }

    result
}

fn bk_dense_multiply(left: &[ScalarType], right: &[ScalarType], n: usize) -> Vec<ScalarType> {
    assert_eq!(left.len(), n * n);
    assert_eq!(right.len(), n * n);

    let mut result = vec![0.0; n * n];

    for row in 0..n {
        for column in 0..n {
            for inner in 0..n {
                result[row * n + column] += left[row * n + inner] * right[inner * n + column];
            }
        }
    }

    result
}

/// Independently construct b = (A - shift*I)*x.
fn bk_rhs(
    dense: &[ScalarType],
    n: usize,
    shift: ScalarType,
    expected_x: &[ScalarType],
) -> Vec<ScalarType> {
    let mut rhs = bk_dense_mat_vec(dense, n, expected_x);

    for i in 0..n {
        rhs[i] -= shift * expected_x[i];
    }

    rhs
}

fn bk_norm(vector: &[ScalarType]) -> ScalarType {
    let mut squared_norm = 0.0;

    for &value in vector {
        assert!(value.is_finite(), "non-finite value in norm input");
        squared_norm += value * value;
    }

    squared_norm.sqrt()
}

fn bk_assert_relative_residual(
    dense: &[ScalarType],
    n: usize,
    shift: ScalarType,
    rhs: &[ScalarType],
    solution: &[ScalarType],
) {
    let actual_rhs = bk_rhs(dense, n, shift, solution);
    let residual: Vec<ScalarType> = actual_rhs
        .iter()
        .zip(rhs.iter())
        .map(|(&actual, &expected)| actual - expected)
        .collect();

    let mut matrix_norm: ScalarType = 0.0;

    for row in 0..n {
        let mut row_sum: ScalarType = 0.0;

        for column in 0..n {
            row_sum += dense[row * n + column].abs();
        }

        matrix_norm = matrix_norm.max(row_sum);
    }

    let residual_norm = bk_norm(&residual);
    let rhs_norm = bk_norm(rhs);
    let solution_norm = bk_norm(solution);

    let scale = (matrix_norm * solution_norm + shift.abs() * solution_norm + rhs_norm).max(1.0);

    assert!(
        residual_norm <= 32.0 * TOLERANCE * scale,
        "relative residual check failed: residual = {}, scale = {}, tolerance = {}",
        residual_norm,
        scale,
        32.0 * TOLERANCE * scale,
    );
}

fn bk_check_known_solution(
    matrix_values: &[f64],
    n: usize,
    uplo: TriangularPart,
    shift: ScalarType,
    expected_x_values: &[f64],
) -> BunchKaufmanLdlt {
    let dense = to_scalars(matrix_values);
    let expected_x = to_scalars(expected_x_values);
    let rhs = bk_rhs(&dense, n, shift, &expected_x);

    let (solver, status) = bk_factorize(matrix_values, n, uplo, shift);
    assert_eq!(status, DecompositionStatus::Successful);

    let actual_x = solver.solve(&rhs);
    assert_vec_close(&actual_x, &expected_x);
    bk_assert_relative_residual(&dense, n, shift, &rhs, &actual_x);

    solver
}

fn bk_permutation_matrix(swap_sequence: &[(usize, usize)], n: usize) -> Vec<ScalarType> {
    let mut permutation = vec![0.0; n * n];

    for i in 0..n {
        permutation[i * n + i] = 1.0;
    }

    // Applying S_k to a vector left-multiplies the accumulated permutation
    // by S_k. Therefore each new interchange swaps rows of the matrix.
    for &(p, q) in swap_sequence {
        for column in 0..n {
            permutation.swap(p * n + column, q * n + column);
        }
    }

    permutation
}

/// Reconstruct the logical L and D from the final packed representation.
fn bk_reconstruct_factors(
    solver: &BunchKaufmanLdlt,
    n: usize,
) -> (Vec<ScalarType>, Vec<ScalarType>) {
    assert_eq!(solver.pivot_block_sizes.iter().sum::<usize>(), n);

    let mut dense_l = vec![0.0; n * n];
    let mut dense_d = vec![0.0; n * n];

    for i in 0..n {
        dense_l[i * n + i] = 1.0;
    }

    let mut pivot_start = 0usize;

    for &size in &solver.pivot_block_sizes {
        match size {
            1 => {
                let diagonal_index = solver.column_offsets[pivot_start];
                let stored_inverse = solver.packed_lower_data[diagonal_index];

                dense_d[pivot_start * n + pivot_start] = 1.0 / stored_inverse;

                for row in (pivot_start + 1)..n {
                    let packed_index = solver.column_offsets[pivot_start] + (row - pivot_start);
                    dense_l[row * n + pivot_start] = solver.packed_lower_data[packed_index];
                }
            }
            2 => {
                let i11 = solver.column_offsets[pivot_start];
                let i21 = i11 + 1;
                let i22 = solver.column_offsets[pivot_start + 1];

                let inverse_11 = solver.packed_lower_data[i11];
                let inverse_21 = solver.packed_lower_data[i21];
                let inverse_22 = solver.packed_lower_data[i22];

                let determinant = inverse_11 * inverse_22 - inverse_21 * inverse_21;
                assert_ne!(determinant, 0.0);

                dense_d[pivot_start * n + pivot_start] = inverse_22 / determinant;
                dense_d[(pivot_start + 1) * n + pivot_start + 1] = inverse_11 / determinant;
                dense_d[(pivot_start + 1) * n + pivot_start] = -inverse_21 / determinant;
                dense_d[pivot_start * n + pivot_start + 1] = -inverse_21 / determinant;

                // The diagonal 2x2 block of L is implicitly the identity.
                // Stored entries below it are the two logical L columns.
                for row in (pivot_start + 2)..n {
                    let first_index = solver.column_offsets[pivot_start] + (row - pivot_start);
                    let second_index =
                        solver.column_offsets[pivot_start + 1] + (row - pivot_start - 1);

                    dense_l[row * n + pivot_start] = solver.packed_lower_data[first_index];
                    dense_l[row * n + pivot_start + 1] = solver.packed_lower_data[second_index];
                }
            }
            _ => panic!("invalid pivot block size {}", size),
        }

        pivot_start += size;
    }

    (dense_l, dense_d)
}

fn bk_dense_transpose(matrix: &[ScalarType], n: usize) -> Vec<ScalarType> {
    assert_eq!(matrix.len(), n * n);

    let mut transpose = vec![0.0; n * n];

    for row in 0..n {
        for column in 0..n {
            transpose[row * n + column] = matrix[column * n + row];
        }
    }

    transpose
}

fn bk_assert_factorization_identity(matrix_values: &[f64], n: usize, shift: ScalarType) {
    assert_eq!(matrix_values.len(), n * n);

    let (solver, status) = bk_factorize(matrix_values, n, TriangularPart::Lower, shift);
    assert_eq!(status, DecompositionStatus::Successful);

    // Form A_shifted = A - shift * I independently of the solver.
    let mut shifted_matrix = to_scalars(matrix_values);

    for i in 0..n {
        shifted_matrix[i * n + i] -= shift;
    }

    // Left-hand side: P * (A - shift*I) * P'.
    let permutation = bk_permutation_matrix(&solver.swap_sequence, n);
    let permutation_transpose = bk_dense_transpose(&permutation, n);

    let pa = bk_dense_multiply(&permutation, &shifted_matrix, n);
    let expected = bk_dense_multiply(&pa, &permutation_transpose, n);

    // Right-hand side: L * D * L'.
    let (dense_l, dense_d) = bk_reconstruct_factors(&solver, n);
    let dense_l_transpose = bk_dense_transpose(&dense_l, n);

    let ld = bk_dense_multiply(&dense_l, &dense_d, n);
    let actual = bk_dense_multiply(&ld, &dense_l_transpose, n);

    // Every entry is checked, rather than comparing only a single
    // solution vector or a scalar norm that could hide sign errors.
    assert_vec_close(&actual, &expected);
}

fn bk_real_scale_matrix(n: usize) -> Vec<f64> {
    assert_eq!(n % 5, 0);

    let mut matrix = vec![0.0; n * n];

    for base in (0..n).step_by(5) {
        // A moderate SPD 2x2 block.
        matrix[base * n + base] = 4.0;
        matrix[(base + 1) * n + base + 1] = 3.0;
        matrix[base * n + base + 1] = 1.0;
        matrix[(base + 1) * n + base] = 1.0;

        // An indefinite 2x2 block requiring a 2x2 pivot.
        matrix[(base + 2) * n + base + 3] = 1.0;
        matrix[(base + 3) * n + base + 2] = 1.0;

        // A negative 1x1 block.
        matrix[(base + 4) * n + base + 4] = -2.0;
    }

    matrix
}

fn bk_banded_indefinite_matrix(n: usize) -> Vec<f64> {
    assert_eq!(n % 4, 0);

    let mut matrix = vec![0.0; n * n];

    for base in (0..n).step_by(4) {
        matrix[base * n + base] = 4.0;
        matrix[(base + 1) * n + base + 1] = 3.0;
        matrix[base * n + base + 1] = 1.0;
        matrix[(base + 1) * n + base] = 1.0;

        matrix[(base + 2) * n + base + 3] = 1.0;
        matrix[(base + 3) * n + base + 2] = 1.0;
    }

    matrix
}

// A. Lifecycle and API

#[test]
fn bk_a1_new_solver_is_not_computed_and_cannot_solve() {
    let solver = BunchKaufmanLdlt::new();
    assert_eq!(solver.status, DecompositionStatus::NotComputed);

    let solve_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = solver.solve(&[]);
    }))
    .is_err();

    let solve_inplace_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut rhs: Vec<ScalarType> = Vec::new();
        solver.solve_inplace(&mut rhs);
    }))
    .is_err();

    assert!(solve_panicked);
    assert!(solve_inplace_panicked);
}

#[test]
fn bk_a2_factorize_matches_new_then_compute_on_success_and_failure() {
    let matrix = bk_spd_2x2();
    let dense = to_scalars(&matrix);
    let input = bk_triangle_input(&dense, 2, TriangularPart::Lower);

    let mut direct = BunchKaufmanLdlt::new();
    let direct_status = direct.compute(&input, 2, TriangularPart::Lower, 0.0);
    let (factorized, factorize_status) =
        BunchKaufmanLdlt::factorize(&input, 2, TriangularPart::Lower, 0.0);

    assert_eq!(direct_status, DecompositionStatus::Successful);
    assert_eq!(factorize_status, direct_status);
    assert_eq!(factorized.status, direct.status);
    assert_eq!(factorized.column_offsets, direct.column_offsets);
    assert_eq!(factorized.pivot_block_sizes, direct.pivot_block_sizes);
    assert_eq!(factorized.swap_sequence, direct.swap_sequence);
    assert_vec_close(&factorized.packed_lower_data, &direct.packed_lower_data);

    let rhs = to_scalars(&[1.0, 2.0]);
    assert_vec_close(&factorized.solve(&rhs), &direct.solve(&rhs));

    let failure_matrix = [0.0];
    let failure_dense = to_scalars(&failure_matrix);
    let failure_input = bk_triangle_input(&failure_dense, 1, TriangularPart::Lower);

    let mut direct_failure = BunchKaufmanLdlt::new();
    let direct_failure_status =
        direct_failure.compute(&failure_input, 1, TriangularPart::Lower, 0.0);
    let (factorized_failure, factorize_failure_status) =
        BunchKaufmanLdlt::factorize(&failure_input, 1, TriangularPart::Lower, 0.0);

    assert_eq!(direct_failure_status, DecompositionStatus::NumericalIssue);
    assert_eq!(factorize_failure_status, direct_failure_status);
    assert_eq!(factorized_failure.status, direct_failure.status);
    assert_eq!(
        factorized_failure.column_offsets,
        direct_failure.column_offsets
    );
    assert_eq!(
        factorized_failure.pivot_block_sizes,
        direct_failure.pivot_block_sizes
    );
    assert_eq!(
        factorized_failure.swap_sequence,
        direct_failure.swap_sequence
    );
    assert_eq!(
        factorized_failure.packed_lower_data.len(),
        direct_failure.packed_lower_data.len()
    );
}

#[test]
fn bk_a3_solve_preserves_rhs_and_matches_solve_inplace() {
    let matrix = bk_multiple_swaps_matrix();
    let dense = to_scalars(&matrix);
    let expected_x = to_scalars(&[1.0, 2.0, -1.0]);
    let rhs = bk_rhs(&dense, 3, 0.0, &expected_x);

    let (solver, status) = bk_factorize(&matrix, 3, TriangularPart::Lower, 0.0);
    assert_eq!(status, DecompositionStatus::Successful);

    let rhs_before = rhs.clone();
    let allocated_result = solver.solve(&rhs);
    assert_eq!(rhs, rhs_before);

    let mut inplace_rhs = rhs.clone();
    solver.solve_inplace(&mut inplace_rhs);

    assert_vec_close(&inplace_rhs, &allocated_result);
    assert_vec_close(&allocated_result, &expected_x);
}

#[test]
fn bk_a4_invalid_matrix_and_rhs_lengths_panic() {
    let mut solver = BunchKaufmanLdlt::new();
    let invalid_matrix = to_scalars(&[1.0, 0.0, 0.0]);

    let matrix_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = solver.compute(&invalid_matrix, 2, TriangularPart::Lower, 0.0);
    }))
    .is_err();

    assert!(matrix_panicked);

    let matrix = bk_spd_2x2();
    let (solver, status) = bk_factorize(&matrix, 2, TriangularPart::Lower, 0.0);
    assert_eq!(status, DecompositionStatus::Successful);

    let mut invalid_rhs = to_scalars(&[1.0]);
    let rhs_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        solver.solve_inplace(&mut invalid_rhs);
    }))
    .is_err();

    assert!(rhs_panicked);
}

#[test]
fn bk_a5_repeated_compute_clears_blocks_swaps_and_status() {
    // Complex multi-swap matrix -> 2x2 SPD.
    let mut solver = BunchKaufmanLdlt::new();
    let complex = bk_multiple_swaps_matrix();

    assert_eq!(
        bk_compute(&mut solver, &complex, 3, TriangularPart::Lower, 0.0),
        DecompositionStatus::Successful
    );
    assert_eq!(solver.swap_sequence, vec![(0, 2), (1, 2)]);

    let spd = bk_spd_2x2();
    let spd_dense = to_scalars(&spd);
    let spd_x = to_scalars(&[1.0 / 11.0, 7.0 / 11.0]);
    let spd_rhs = to_scalars(&[1.0, 2.0]);

    assert_eq!(
        bk_compute(&mut solver, &spd, 2, TriangularPart::Lower, 0.0),
        DecompositionStatus::Successful
    );
    assert_eq!(solver.pivot_block_sizes, vec![1, 1]);
    assert!(solver.swap_sequence.is_empty());
    assert_eq!(solver.column_offsets.len(), 2);
    assert_eq!(solver.packed_lower_data.len(), 3);
    assert_vec_close(&solver.solve(&spd_rhs), &spd_x);
    bk_assert_relative_residual(&spd_dense, 2, 0.0, &spd_rhs, &spd_x);

    // Singular -> invertible.
    let mut recovered = BunchKaufmanLdlt::new();

    assert_eq!(
        bk_compute(&mut recovered, &[0.0], 1, TriangularPart::Lower, 0.0),
        DecompositionStatus::NumericalIssue
    );
    assert_eq!(
        bk_compute(&mut recovered, &spd, 2, TriangularPart::Lower, 0.0),
        DecompositionStatus::Successful
    );
    assert!(recovered.swap_sequence.is_empty());
    assert_vec_close(&recovered.solve(&spd_rhs), &spd_x);

    // Invertible matrix with old swaps -> singular matrix.
    let mut becomes_singular = BunchKaufmanLdlt::new();

    assert_eq!(
        bk_compute(
            &mut becomes_singular,
            &complex,
            3,
            TriangularPart::Lower,
            0.0
        ),
        DecompositionStatus::Successful
    );
    assert!(!becomes_singular.swap_sequence.is_empty());

    let singular = [1.0, 1.0, 1.0, 1.0];

    assert_eq!(
        bk_compute(
            &mut becomes_singular,
            &singular,
            2,
            TriangularPart::Lower,
            0.0
        ),
        DecompositionStatus::NumericalIssue
    );
    assert_eq!(becomes_singular.pivot_block_sizes, vec![1, 1]);
    assert!(becomes_singular.swap_sequence.is_empty());
    assert_eq!(becomes_singular.column_offsets.len(), 2);
    assert_eq!(becomes_singular.packed_lower_data.len(), 3);
}

// B. Packed layout, uplo, and shift

#[test]
fn bk_b1_lower_and_upper_with_poisoned_unused_triangle_are_equivalent() {
    let matrix = bk_multiple_swaps_matrix();
    let expected_x = [1.0, 2.0, -1.0];

    let lower_solver = bk_check_known_solution(&matrix, 3, TriangularPart::Lower, 0.0, &expected_x);
    let upper_solver = bk_check_known_solution(&matrix, 3, TriangularPart::Upper, 0.0, &expected_x);

    assert_eq!(
        lower_solver.pivot_block_sizes,
        upper_solver.pivot_block_sizes
    );
    assert_eq!(lower_solver.swap_sequence, upper_solver.swap_sequence);
    assert_eq!(lower_solver.column_offsets, upper_solver.column_offsets);
    assert_vec_close(
        &lower_solver.packed_lower_data,
        &upper_solver.packed_lower_data,
    );
}

#[test]
fn bk_b2_positive_and_negative_shift_match_explicit_dense_shift() {
    let matrix = bk_spd_2x2();
    let dense = to_scalars(&matrix);
    let expected_x = to_scalars(&[2.0, -1.0]);

    for &shift_value in &[0.5, -0.75] {
        let shift = shift_value as ScalarType;

        let (shifted_solver, shifted_status) =
            bk_factorize(&matrix, 2, TriangularPart::Upper, shift);
        assert_eq!(shifted_status, DecompositionStatus::Successful);

        let mut explicitly_shifted_values = matrix.clone();

        for i in 0..2 {
            explicitly_shifted_values[i * 2 + i] -= shift_value;
        }

        let explicitly_shifted = to_scalars(&explicitly_shifted_values);
        let (explicit_solver, explicit_status) =
            bk_factorize(&explicitly_shifted_values, 2, TriangularPart::Lower, 0.0);
        assert_eq!(explicit_status, DecompositionStatus::Successful);

        assert_eq!(
            shifted_solver.pivot_block_sizes,
            explicit_solver.pivot_block_sizes
        );
        assert_eq!(shifted_solver.swap_sequence, explicit_solver.swap_sequence);
        assert_vec_close(
            &shifted_solver.packed_lower_data,
            &explicit_solver.packed_lower_data,
        );

        let shifted_rhs = bk_rhs(&dense, 2, shift, &expected_x);
        let explicit_rhs = bk_rhs(&explicitly_shifted, 2, 0.0, &expected_x);

        let shifted_solution = shifted_solver.solve(&shifted_rhs);
        let explicit_solution = explicit_solver.solve(&explicit_rhs);

        assert_vec_close(&shifted_solution, &expected_x);
        assert_vec_close(&explicit_solution, &expected_x);
        assert_vec_close(&shifted_solution, &explicit_solution);
    }
}

#[test]
fn bk_b3_shift_changes_singleton_solvability() {
    bk_check_known_solution(&[0.0], 1, TriangularPart::Lower, 1.0, &[2.0]);

    let (_, status) = bk_factorize(&[1.0], 1, TriangularPart::Lower, 1.0);
    assert_eq!(status, DecompositionStatus::NumericalIssue);
}

// C. Pivot selection and decomposition structure

#[test]
fn bk_c1_empty_matrix_succeeds_and_empty_solve_is_noop() {
    let (solver, status) = bk_factorize(&[], 0, TriangularPart::Lower, 0.0);
    assert_eq!(status, DecompositionStatus::Successful);
    assert!(solver.pivot_block_sizes.is_empty());
    assert!(solver.swap_sequence.is_empty());
    assert!(solver.column_offsets.is_empty());
    assert!(solver.packed_lower_data.is_empty());

    let result = solver.solve(&[]);
    assert!(result.is_empty());

    let mut rhs: Vec<ScalarType> = Vec::new();
    solver.solve_inplace(&mut rhs);
    assert!(rhs.is_empty());
}

#[test]
fn bk_c2_singleton_positive_negative_and_zero_diagonal() {
    bk_check_known_solution(&[2.0], 1, TriangularPart::Lower, 0.0, &[3.0]);
    bk_check_known_solution(&[-3.0], 1, TriangularPart::Lower, 0.0, &[-2.0]);

    let (solver, status) = bk_factorize(&[0.0], 1, TriangularPart::Lower, 0.0);
    assert_eq!(status, DecompositionStatus::NumericalIssue);
    assert_eq!(solver.pivot_block_sizes, vec![1]);
    assert!(solver.swap_sequence.is_empty());
}

#[test]
fn bk_c3_positive_definite_and_negative_definite_use_only_1x1_blocks() {
    let spd = bk_spd_2x2();
    let expected_x = to_scalars(&[1.0 / 11.0, 7.0 / 11.0]);

    let (spd_solver, spd_status) = bk_factorize(&spd, 2, TriangularPart::Lower, 0.0);
    assert_eq!(spd_status, DecompositionStatus::Successful);
    assert_eq!(spd_solver.pivot_block_sizes, vec![1, 1]);
    assert!(spd_solver.swap_sequence.is_empty());
    assert_vec_close(&spd_solver.solve(&to_scalars(&[1.0, 2.0])), &expected_x);

    let negative_definite = [-4.0, -1.0, -1.0, -3.0];
    let (negative_solver, negative_status) =
        bk_factorize(&negative_definite, 2, TriangularPart::Lower, 0.0);

    assert_eq!(negative_status, DecompositionStatus::Successful);
    assert_eq!(negative_solver.pivot_block_sizes, vec![1, 1]);
    assert!(negative_solver.swap_sequence.is_empty());
    assert_vec_close(
        &negative_solver.solve(&to_scalars(&[-1.0, -2.0])),
        &expected_x,
    );
}

#[test]
fn bk_c4_entire_matrix_is_one_2x2_block() {
    let matrix = [0.0, 1.0, 1.0, 0.0];
    let (solver, status) = bk_factorize(&matrix, 2, TriangularPart::Lower, 0.0);

    assert_eq!(status, DecompositionStatus::Successful);
    assert_eq!(solver.pivot_block_sizes, vec![2]);
    assert!(solver.swap_sequence.is_empty());
    assert_vec_close(
        &solver.solve(&to_scalars(&[3.0, 4.0])),
        &to_scalars(&[4.0, 3.0]),
    );
}

#[test]
fn bk_c5_standard_rule_selects_1x1_pivot_after_swap() {
    let solver = bk_check_known_solution(
        &bk_swap_1x1_matrix(),
        2,
        TriangularPart::Lower,
        0.0,
        &[2.0, -1.0],
    );

    assert_eq!(solver.pivot_block_sizes, vec![1, 1]);
    assert_eq!(solver.swap_sequence, vec![(0, 1)]);
}

#[test]
fn bk_c6_second_condition_selects_1x1_without_swap() {
    // At k=0: |akk| < alpha*lambda, but sigma*|akk| >= alpha*lambda^2.
    let solver = bk_check_known_solution(
        &bk_second_condition_matrix(),
        3,
        TriangularPart::Lower,
        0.0,
        &[1.0, -1.0, 2.0],
    );

    assert_eq!(solver.pivot_block_sizes, vec![1, 1, 1]);
    assert_eq!(solver.swap_sequence, vec![(1, 2)]);
}

#[test]
fn bk_c7_2x2_pivot_performs_actual_interchange() {
    let solver = bk_check_known_solution(
        &bk_swap_2x2_matrix(),
        3,
        TriangularPart::Lower,
        0.0,
        &[1.0, -2.0, 0.5],
    );

    assert_eq!(solver.pivot_block_sizes, vec![2, 1]);
    assert_eq!(solver.swap_sequence, vec![(1, 2)]);
}

#[test]
fn bk_c8_multiple_dependent_swaps_and_nonempty_l_interchange() {
    let solver = bk_check_known_solution(
        &bk_multiple_swaps_matrix(),
        3,
        TriangularPart::Lower,
        0.0,
        &[1.0, 2.0, -1.0],
    );

    assert_eq!(solver.pivot_block_sizes, vec![1, 1, 1]);
    assert_eq!(solver.swap_sequence, vec![(0, 2), (1, 2)]);
}

#[test]
fn bk_c9_consecutive_and_trailing_2x2_blocks() {
    let solver = bk_check_known_solution(
        &bk_consecutive_2x2_matrix(),
        5,
        TriangularPart::Lower,
        0.0,
        &[1.0, -2.0, 0.5, 3.0, -1.0],
    );

    assert_eq!(solver.pivot_block_sizes, vec![1, 2, 2]);
    assert!(solver.swap_sequence.is_empty());
}

#[test]
fn bk_c10_mixed_sign_diagonal_uses_1x1_blocks_without_swaps() {
    let matrix = [
        2.0, 0.0, 0.0, 0.0, //
        0.0, -3.0, 0.0, 0.0, //
        0.0, 0.0, 0.5, 0.0, //
        0.0, 0.0, 0.0, -4.0,
    ];

    let solver = bk_check_known_solution(
        &matrix,
        4,
        TriangularPart::Lower,
        0.0,
        &[1.0, -2.0, 3.0, 0.5],
    );

    assert_eq!(solver.pivot_block_sizes, vec![1, 1, 1, 1]);
    assert!(solver.swap_sequence.is_empty());
}

// D. Solve behavior and factor reuse

#[test]
fn bk_d1_one_factor_supports_zero_scaled_and_additional_rhs() {
    let matrix = bk_consecutive_2x2_matrix();
    let dense = to_scalars(&matrix);
    let expected_x = to_scalars(&[1.0, -2.0, 0.5, 3.0, -1.0]);

    let solver = bk_check_known_solution(
        &matrix,
        5,
        TriangularPart::Lower,
        0.0,
        &[1.0, -2.0, 0.5, 3.0, -1.0],
    );

    let zero_rhs = vec![0.0; 5];
    assert_vec_close(&solver.solve(&zero_rhs), &vec![0.0; 5]);

    let base_rhs = bk_rhs(&dense, 5, 0.0, &expected_x);
    let base_solution = solver.solve(&base_rhs);
    assert_vec_close(&base_solution, &expected_x);

    let multiplier = 2.5 as ScalarType;
    let scaled_rhs: Vec<ScalarType> = base_rhs.iter().map(|&value| multiplier * value).collect();
    let scaled_expected: Vec<ScalarType> =
        expected_x.iter().map(|&value| multiplier * value).collect();

    let scaled_solution = solver.solve(&scaled_rhs);
    assert_vec_close(&scaled_solution, &scaled_expected);
    bk_assert_relative_residual(&dense, 5, 0.0, &scaled_rhs, &scaled_solution);

    let second_expected = to_scalars(&[-2.0, 1.0, 3.0, -0.5, 2.0]);
    let second_rhs = bk_rhs(&dense, 5, 0.0, &second_expected);
    let second_solution = solver.solve(&second_rhs);
    assert_vec_close(&second_solution, &second_expected);
    bk_assert_relative_residual(&dense, 5, 0.0, &second_rhs, &second_solution);

    // Repeating an earlier RHS after other solves must give the same result.
    assert_vec_close(&solver.solve(&base_rhs), &base_solution);
}

#[test]
fn bk_d2_moderate_rhs_and_matrix_scaling() {
    let matrix = bk_swap_2x2_matrix();
    let dense = to_scalars(&matrix);
    let expected_x = to_scalars(&[1.0, -2.0, 0.5]);
    let base_rhs = bk_rhs(&dense, 3, 0.0, &expected_x);

    let solver = bk_check_known_solution(&matrix, 3, TriangularPart::Lower, 0.0, &[1.0, -2.0, 0.5]);

    for &scale in &[1.0e-3, 1.0e3] {
        let scale = scale as ScalarType;
        let scaled_rhs: Vec<ScalarType> = base_rhs.iter().map(|&value| scale * value).collect();
        let scaled_expected: Vec<ScalarType> =
            expected_x.iter().map(|&value| scale * value).collect();

        let solution = solver.solve(&scaled_rhs);
        assert_vec_close(&solution, &scaled_expected);
        bk_assert_relative_residual(&dense, 3, 0.0, &scaled_rhs, &solution);
    }

    for &scale in &[1.0e-3, 1.0e3] {
        let scaled_matrix: Vec<f64> = matrix.iter().map(|&value| scale * value).collect();

        bk_check_known_solution(
            &scaled_matrix,
            3,
            TriangularPart::Lower,
            0.0,
            &[1.0, -2.0, 0.5],
        );
    }
}

#[test]
fn bk_d3_repeated_solves_do_not_mutate_rhs_or_factor_state() {
    let matrix = bk_multiple_swaps_matrix();
    let dense = to_scalars(&matrix);

    let solver = bk_check_known_solution(&matrix, 3, TriangularPart::Lower, 0.0, &[1.0, 2.0, -1.0]);

    let first_expected = to_scalars(&[1.0, 2.0, -1.0]);
    let second_expected = to_scalars(&[-2.0, 0.5, 3.0]);
    let first_rhs = bk_rhs(&dense, 3, 0.0, &first_expected);
    let second_rhs = bk_rhs(&dense, 3, 0.0, &second_expected);

    let first_rhs_before = first_rhs.clone();
    let second_rhs_before = second_rhs.clone();
    let packed_before = solver.packed_lower_data.clone();
    let offsets_before = solver.column_offsets.clone();
    let blocks_before = solver.pivot_block_sizes.clone();
    let swaps_before = solver.swap_sequence.clone();

    let first_result = solver.solve(&first_rhs);
    let second_result = solver.solve(&second_rhs);
    let repeated_first_result = solver.solve(&first_rhs);

    assert_eq!(first_rhs, first_rhs_before);
    assert_eq!(second_rhs, second_rhs_before);
    assert_eq!(solver.packed_lower_data, packed_before);
    assert_eq!(solver.column_offsets, offsets_before);
    assert_eq!(solver.pivot_block_sizes, blocks_before);
    assert_eq!(solver.swap_sequence, swaps_before);

    assert_vec_close(&first_result, &first_expected);
    assert_vec_close(&second_result, &second_expected);
    assert_vec_close(&repeated_first_result, &first_result);
}

// E. White-box structural invariants

#[test]
fn bk_e1_successful_decomposition_metadata_invariants() {
    let (solver, status) = bk_factorize(&bk_swap_2x2_matrix(), 3, TriangularPart::Lower, 0.0);
    assert_eq!(status, DecompositionStatus::Successful);

    assert_eq!(solver.column_offsets.len(), 3);
    assert!(solver
        .column_offsets
        .windows(2)
        .all(|offsets| offsets[0] < offsets[1]));
    assert_eq!(solver.packed_lower_data.len(), 3 * 4 / 2);

    assert_eq!(solver.pivot_block_sizes.iter().sum::<usize>(), 3);
    assert!(solver
        .pivot_block_sizes
        .iter()
        .all(|&size| size == 1 || size == 2));

    for &(p, q) in &solver.swap_sequence {
        assert!(p < q);
        assert!(q < 3);
    }
}

#[test]
fn bk_e2_swap_sequence_matches_rebuilt_permutation_and_transpose() {
    let (solver, status) = bk_factorize(&bk_multiple_swaps_matrix(), 3, TriangularPart::Lower, 0.0);
    assert_eq!(status, DecompositionStatus::Successful);

    let permutation = bk_permutation_matrix(&solver.swap_sequence, 3);
    let vector = to_scalars(&[1.0, 2.0, 4.0]);

    let mut forward = vector.clone();
    for &(p, q) in &solver.swap_sequence {
        forward.swap(p, q);
    }

    let expected_px = bk_dense_mat_vec(&permutation, 3, &vector);
    assert_vec_close(&forward, &expected_px);

    let mut reverse = vector.clone();
    for &(p, q) in solver.swap_sequence.iter().rev() {
        reverse.swap(p, q);
    }

    let expected_ptx = bk_dense_transpose_mat_vec(&permutation, 3, &vector);
    assert_vec_close(&reverse, &expected_ptx);
}

#[test]
fn bk_e3_reconstructed_factors_satisfy_permuted_ldlt_identity() {
    // Multiple dependent 1x1 interchanges and nonempty previous-L swaps.
    bk_assert_factorization_identity(&bk_multiple_swaps_matrix(), 3, 0.0);

    // An actual interchange associated with a 2x2 pivot.
    bk_assert_factorization_identity(&bk_swap_2x2_matrix(), 3, 0.0);

    // Consecutive/trailing 2x2 blocks, with a nonzero diagonal shift.
    bk_assert_factorization_identity(&bk_consecutive_2x2_matrix(), 5, 0.5);
}

// F. Current failure paths

#[test]
fn bk_f1_initial_zero_pivot_returns_numerical_issue() {
    let zero_matrix = [0.0, 0.0, 0.0, 0.0];
    let (zero_solver, zero_status) = bk_factorize(&zero_matrix, 2, TriangularPart::Lower, 0.0);

    assert_eq!(zero_status, DecompositionStatus::NumericalIssue);
    assert_eq!(zero_solver.pivot_block_sizes, vec![1]);
    assert!(zero_solver.swap_sequence.is_empty());

    let initial_zero = [0.0, 0.0, 0.0, 1.0];
    let (initial_zero_solver, initial_zero_status) =
        bk_factorize(&initial_zero, 2, TriangularPart::Lower, 0.0);

    assert_eq!(initial_zero_status, DecompositionStatus::NumericalIssue);
    assert_eq!(initial_zero_solver.pivot_block_sizes, vec![1]);
    assert!(initial_zero_solver.swap_sequence.is_empty());
}

#[test]
fn bk_f2_trailing_zero_pivot_returns_numerical_issue() {
    let matrix = [1.0, 1.0, 1.0, 1.0];
    let (solver, status) = bk_factorize(&matrix, 2, TriangularPart::Lower, 0.0);

    assert_eq!(status, DecompositionStatus::NumericalIssue);
    assert_eq!(solver.pivot_block_sizes, vec![1, 1]);
    assert!(solver.swap_sequence.is_empty());
}

#[test]
fn bk_f3_compute_and_factorize_report_failure_and_solver_can_recover() {
    let failure_matrix = [0.0, 0.0, 0.0, 0.0];

    let mut solver = BunchKaufmanLdlt::new();
    let compute_status = bk_compute(&mut solver, &failure_matrix, 2, TriangularPart::Lower, 0.0);
    assert_eq!(compute_status, DecompositionStatus::NumericalIssue);

    let (factorized_failure, factorize_status) =
        bk_factorize(&failure_matrix, 2, TriangularPart::Lower, 0.0);
    assert_eq!(factorize_status, compute_status);
    assert_eq!(factorized_failure.status, solver.status);
    assert_eq!(
        factorized_failure.pivot_block_sizes,
        solver.pivot_block_sizes
    );
    assert_eq!(factorized_failure.swap_sequence, solver.swap_sequence);

    let spd = bk_spd_2x2();
    assert_eq!(
        bk_compute(&mut solver, &spd, 2, TriangularPart::Lower, 0.0),
        DecompositionStatus::Successful
    );

    assert_eq!(solver.status, DecompositionStatus::Successful);
    assert_eq!(solver.pivot_block_sizes, vec![1, 1]);
    assert!(solver.swap_sequence.is_empty());
    assert_vec_close(
        &solver.solve(&to_scalars(&[1.0, 2.0])),
        &to_scalars(&[1.0 / 11.0, 7.0 / 11.0]),
    );
}

// G. Realistic sizes

#[test]
fn bk_g1_realistic_20_and_40_variable_mixed_indefinite_systems() {
    for &n in &[20usize, 40usize] {
        let matrix = bk_real_scale_matrix(n);
        let dense = to_scalars(&matrix);

        let first_expected_values: Vec<f64> = (0..n).map(|i| (i % 9) as f64 * 0.25 - 1.0).collect();
        let second_expected_values: Vec<f64> = (0..n)
            .map(|i| ((i * 3) % 11) as f64 * 0.125 - 0.5)
            .collect();

        let second_expected = to_scalars(&second_expected_values);
        let second_rhs = bk_rhs(&dense, n, 0.0, &second_expected);

        for &uplo in &[TriangularPart::Lower, TriangularPart::Upper] {
            let solver = bk_check_known_solution(&matrix, n, uplo, 0.0, &first_expected_values);

            let second_solution = solver.solve(&second_rhs);
            assert_vec_close(&second_solution, &second_expected);
            bk_assert_relative_residual(&dense, n, 0.0, &second_rhs, &second_solution);
        }
    }
}

#[test]
fn bk_g2_banded_64_and_128_variable_systems() {
    for &n in &[64usize, 128usize] {
        let matrix = bk_banded_indefinite_matrix(n);
        let expected_x: Vec<f64> = (0..n).map(|i| (i % 13) as f64 * 0.125 - 0.75).collect();

        bk_check_known_solution(&matrix, n, TriangularPart::Lower, 0.0, &expected_x);
    }
}
