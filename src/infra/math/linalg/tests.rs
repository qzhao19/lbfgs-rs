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
