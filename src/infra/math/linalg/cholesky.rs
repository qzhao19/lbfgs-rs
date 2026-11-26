use crate::infra::math::vec_ops::{vec_scale_inplace, vec_scaled_add_inplace};
use crate::shared::numeric::ScalarType;

/// Cholesky factorization `A = Rᵀ·R` with `R` upper triangular
pub(crate) fn cholesky_upper(a: &mut [ScalarType], m: usize, k: usize) -> bool {
    debug_assert!(k <= m);
    for i in 0..k {
        let pivot = a[i * m + i];
        if pivot <= 0.0 {
            return false;
        }
        let r = pivot.sqrt();
        a[i * m + i] = r;
        if i + 1 < k {
            // R(i, i+1..k) = A(i, i+1..k) / R(i,i)
            vec_scale_inplace(&mut a[i * m + (i + 1)..i * m + k], 1.0 / r);

            // Schur complement of the trailing block, row by row:
            // A(j, j..k) -= R(i,j)·R(i, j..k). split_at_mut separates row
            // i (inside `top`) from row j (head of `rest`)
            for j in (i + 1)..k {
                let r_ij = a[i * m + j];
                let (top, rest) = a.split_at_mut(j * m);
                vec_scaled_add_inplace(&top[i * m + j..i * m + k], -r_ij, &mut rest[j..k]);
            }
        }
    }
    true
}
