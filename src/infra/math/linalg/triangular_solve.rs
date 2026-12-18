use crate::shared::numeric::ScalarType;

/// Solve `Lx = b` in place (forward substitution) for the packed unit block-lower trianglar L
pub(crate) fn solve_lower_triangular(
    packed: &[ScalarType],
    column_offsets: &[usize],
    block_sizes: &[usize],
    b: &mut [ScalarType],
) {
    let n = column_offsets.len();
    debug_assert_eq!(b.len(), n);

    let mut block_start = 0usize;
    for &size in block_sizes {
        match size {
            1 => {
                let xi = b[block_start];
                let l_subdiag_offset = column_offsets[block_start] + 1;
                for t in 0..(n - block_start - 1) {
                    b[block_start + 1 + t] -= packed[l_subdiag_offset + t] * xi;
                }
            }
            2 => {
                let x0 = b[block_start];
                let x1 = b[block_start + 1];
                let l0_subdiag_offset = column_offsets[block_start] + 2;
                let l1_subdiag_offset = column_offsets[block_start + 1] + 1;
                for t in 0..(n - block_start - 2) {
                    b[block_start + 2 + t] -=
                        packed[l0_subdiag_offset + t] * x0 + packed[l1_subdiag_offset + t] * x1;
                }
            }
            _ => unreachable!("pivot block size must be 1 or 2"),
        }
        block_start += size;
    }
}

pub(crate) fn solve_upper_trianglar(
    packed: &[ScalarType],
    column_offsets: &[usize],
    block_sizes: &[usize],
    b: &mut [ScalarType],
) {
    let n = column_offsets.len();
    debug_assert_eq!(b.len(), n);

    
}
