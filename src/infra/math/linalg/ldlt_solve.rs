use crate::shared::numeric::ScalarType;

/// Solve `Lx = b` in place (forward substitution) for the packed lower trianglar L
pub(crate) fn solve_lower_triangular(
    packed: &[ScalarType],
    column_offsets: &[usize],
    block_sizes: &[usize],
    b: &mut [ScalarType],
) {
    let n = column_offsets.len();
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(block_sizes.iter().sum::<usize>(), n);

    // First index of the current pivot block
    let mut pivot_start = 0usize;
    for &size in block_sizes {
        match size {
            1 => {
                // x_i = b_i - sum_{j<i} L[i][j] * x_j
                let x_start = b[pivot_start];
                let subdiag_offset = column_offsets[pivot_start] + 1;
                for t in 0..(n - pivot_start - 1) {
                    b[pivot_start + 1 + t] -= packed[subdiag_offset + t] * x_start;
                }
            }
            2 => {
                let x0 = b[pivot_start];
                let x1 = b[pivot_start + 1];
                let subdiag_offset0 = column_offsets[pivot_start] + 2;
                let subdiag_offset1 = column_offsets[pivot_start + 1] + 1;
                for t in 0..(n - pivot_start - 2) {
                    b[pivot_start + 2 + t] -=
                        packed[subdiag_offset0 + t] * x0 + packed[subdiag_offset1 + t] * x1;
                }
            }
            _ => unreachable!("pivot block size must be 1 or 2"),
        }
        pivot_start += size;
    }
}

/// Solve `L' x = b` in place (backward substitution) for the packed transposed lower factor L
pub(crate) fn solve_upper_triangular(
    packed: &[ScalarType],
    column_offsets: &[usize],
    block_sizes: &[usize],
    b: &mut [ScalarType],
) {
    let n = column_offsets.len();
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(block_sizes.iter().sum::<usize>(), n);

    let mut pivot_end = n;
    for &size in block_sizes.iter().rev() {
        let pivot_start = pivot_end - size;
        let solved_suffix_len = n - pivot_end;

        match size {
            1 => {
                // x[i] -= L[i+1..n, i]' * x[i+1..n]
                let subdiag_offset = column_offsets[pivot_start] + 1;
                let mut dot = 0.0;
                for t in 0..solved_suffix_len {
                    dot += packed[subdiag_offset + t] * b[pivot_end + t];
                }
                b[pivot_start] -= dot;
            }
            2 => {
                // x[i]   -= L[i+2..n, i]'   * x[i+2..n]
                // x[i+1] -= L[i+2..n, i+1]' * x[i+2..n]
                let subdiag_offset0 = column_offsets[pivot_start] + 2;
                let subdiag_offset1 = column_offsets[pivot_start + 1] + 1;

                let mut dot0 = 0.0;
                let mut dot1 = 0.0;
                for t in 0..solved_suffix_len {
                    let below = b[pivot_end + t];
                    dot0 += packed[subdiag_offset0 + t] * below;
                    dot1 += packed[subdiag_offset1 + t] * below;
                }

                b[pivot_start] -= dot0;
                b[pivot_start + 1] -= dot1;
            }
            _ => unreachable!("pivot block size must be 1 or 2"),
        }

        pivot_end = pivot_start;
    }
}

/// Solve the block-diagonal system `D w = z` in place
pub(crate) fn solve_diagonal(
    packed: &[ScalarType],
    column_offsets: &[usize],
    block_sizes: &[usize],
    b: &mut [ScalarType],
) {
    let n = column_offsets.len();
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(block_sizes.iter().sum::<usize>(), n);

    let mut pivot_start = 0usize;

    for &size in block_sizes {
        match size {
            1 => {
                b[pivot_start] *= packed[column_offsets[pivot_start]];
            }
            2 => {
                let d11 = packed[column_offsets[pivot_start]];
                let d21 = packed[column_offsets[pivot_start] + 1];
                let d22 = packed[column_offsets[pivot_start + 1]];

                let z0 = b[pivot_start];
                let z1 = b[pivot_start + 1];

                b[pivot_start] = d11 * z0 + d21 * z1;
                b[pivot_start + 1] = d21 * z0 + d22 * z1;
            }
            _ => unreachable!("pivot block size must be 1 or 2"),
        }

        pivot_start += size;
    }
}
