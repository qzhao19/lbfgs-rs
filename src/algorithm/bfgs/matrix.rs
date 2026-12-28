use crate::infra::math::bunch_kaufman_ldlt::{
    BunchKaufmanLdlt, DecompositionStatus, TriangularPart,
};
use crate::infra::math::vec_ops::{vec_dot, vec_scale_inplace, vec_scaled_add_inplace};
use crate::shared::numeric::ScalarType;

/// One slot of the limited-memory correction history: single (s, y) pair
/// - Displacement vector: `s = x_{k+1} - x_k`,
/// - Gradient difference: `y = g_{k+1} - g_k`
/// - Curvature scalar: `ys = s'y` its curvature scalar
#[derive(Clone, Debug)]
struct LimitedMemCorrHistory {
    s: Vec<ScalarType>,
    y: Vec<ScalarType>,
    ys: ScalarType,
}

impl LimitedMemCorrHistory {
    pub fn initialize(len: usize) -> Self {
        Self {
            s: vec![0.0; len],
            y: vec![0.0; len],
            ys: 0.0,
        }
    }
}

/// The limited-memory BFGS matrix:
///     - correction-pair ring buffer
///     - plus the compact-representation state required
pub(crate) struct LimitedMemBfgsMat<const LBFGSB: bool> {
    // Ring buffer of correction-pair slots
    history: Vec<LimitedMemCorrHistory>,

    // Ring-buffer capacity
    capacity: usize,

    // Dimension of every stored vector `s` and `y`
    dim: usize,

    // Index of the physical slot which the new correction pair
    // will be written on the next call to `add_correction`
    end: usize,

    // Number of currently stored correction pairs (`s`, `y`)
    num_corrections: usize,

    // Hessian scaling: B0 = theta * I
    theta: ScalarType,

    // Permuted compact matrix
    // M` = [-D          L'       ]
    //      [ L   theta * S' * S  ]
    compact_m_inv: Vec<ScalarType>,

    // BKLDLT factorization of compact_m.
    compact_m_solver: BunchKaufmanLdlt,
}

impl<const LBFGSB: bool> LimitedMemBfgsMat<LBFGSB> {
    pub(crate) fn new(capacity: usize, dim: usize) -> Self {
        let compact_len = if LBFGSB { 2 * capacity } else { 0 };
        let mut compact_m_inv = vec![0.0; compact_len * compact_len];

        for i in 0..compact_len {
            compact_m_inv[i * compact_len + i] = 1.0;
        }

        Self {
            history: std::iter::repeat_with(|| LimitedMemCorrHistory::initialize(dim))
                .take(capacity)
                .collect(),
            capacity,
            dim,
            end: 0,
            num_corrections: 0,
            theta: 1.0,
            compact_m_inv,
            compact_m_solver: BunchKaufmanLdlt::new(),
        }
    }

    /// Push one correction pair into the ring buffer, storing `ys = s'y`
    pub(crate) fn add_correction(&mut self, s: &[ScalarType], y: &[ScalarType]) {
        debug_assert_eq!(s.len(), self.dim, "s length mismatch");
        debug_assert_eq!(y.len(), self.dim, "y length mismatch");

        let loc = self.end;

        {
            let slot = &mut self.history[loc];
            slot.s.copy_from_slice(s);
            slot.y.copy_from_slice(y);
            slot.ys = vec_dot(s, y);
        }

        self.end = (self.end + 1) % self.capacity;
        if self.num_corrections < self.capacity {
            self.num_corrections += 1;
        }

        if LBFGSB {
            let ys = self.history[loc].ys;
            let yy = vec_dot(y, y);
            self.theta = yy / ys;

            self.update_compact_matrix(loc);
            self.factorize_compact_matrix();
        }
    }

    /// In-place two-loop recursion: `v <- H * v`
    ///
    /// Traverses the pairs newest → oldest using the write cursor `end`,
    /// with `H_0 = gamma*I`, `gamma = ys/y'y` of the most recent pair
    pub(crate) fn apply_hv(&self, d: &mut [ScalarType]) {
        let k = self.num_corrections;
        if k == 0 {
            return;
        }
        debug_assert_eq!(d.len(), self.dim, "direction vector length mismatch");

        let m = self.capacity;
        let mut alpha: Vec<ScalarType> = vec![0.0; m];

        // j: index for traversing history information
        let mut j = self.end;

        // Forward pass
        for _ in 0..k {
            // starting with the most recent history message
            j = (j + m - 1) % m;

            // alpha_{j} = s^{T}_{j} @ d_{j} * rho_{j}, rho_{j} = 1/ys
            alpha[j] = vec_dot(&self.history[j].s, d) / self.history[j].ys;

            // d_{i} = d_{i+1} - (alpha_{i} * y_{i})
            vec_scaled_add_inplace(&self.history[j].y, -alpha[j], d);
        }

        // H_0 = gamma * I, gamma = ys / yy
        let latest = (self.end + m - 1) % m;
        let ys = self.history[latest].ys;
        let yy = vec_dot(&self.history[latest].y, &self.history[latest].y);
        let gamma = ys / yy;
        vec_scale_inplace(d, gamma);

        // Backward pass
        for _ in 0..k {
            // beta_j = rho_{j} * y^{T}_{j} @ d_{j}, rho_{j} = 1/ys
            let beta = vec_dot(&self.history[j].y, d) / self.history[j].ys;

            // gamma_{i+1} = gamma_{i} + (alpha_{j} - beta_{j}) * s_{j}
            let coef = alpha[j] - beta;
            vec_scaled_add_inplace(&self.history[j].s, coef, d);

            // starting the earliest history information to traverse backward
            j = (j + 1) % m;
        }
    }

    /// Compute out = W' * v, where W = [Y, theta * S]
    /// p_j     = y_(j)' v
    /// p_{k+j} = θ s_(j)' v
    pub(crate) fn apply_wtv(&self, v: &[ScalarType], out: &mut [ScalarType]) {
        let k = self.num_corrections;
        debug_assert_eq!(v.len(), self.dim, "input vector length mismatch");
        debug_assert!(out.len() >= 2 * k, "compact output buffer is too small");

        if k == 0 {
            return;
        }

        for j in 0..k {
            let slot = &self.history[j];

            out[j] = vec_dot(&slot.y, v);
            out[j + k] = self.theta * vec_dot(&slot.s, v);
        }
    }

    /// Compute out = M * v = K^{-1} * v, where K = M^{-1}
    /// M is [(2*ncorr) x (2*ncorr)], v is [(2*ncorr) x 1]
    pub(crate) fn apply_mv(&self, v: &[ScalarType], out: &mut [ScalarType]) {
        let k = self.num_corrections;
        let m = self.capacity;
        let active_len = 2 * k;

        debug_assert_eq!(v.len(), active_len, "compact input length mismatch");
        debug_assert!(
            out.len() >= active_len,
            "compact output buffer is too small"
        );

        if k == 0 {
            return;
        }

        let mut vpadded = vec![0.0; 2 * m];
        // Put the active components into the physical slot
        vpadded[..k].copy_from_slice(&v[..k]);
        vpadded[m..(m + k)].copy_from_slice(&v[k..active_len]);

        // Solve K * x = v, where K = M^{-1}
        // x = K^{-1} * v = M * v
        self.compact_m_solver.solve_inplace(&mut vpadded);

        out[..k].copy_from_slice(&vpadded[..k]);
        out[k..active_len].copy_from_slice(&vpadded[m..(m + k)]);
    }

    /// Fill `out` with b-th row of W = [Y, theta * S].
    pub(crate) fn copy_w_b(&self, b: usize, out: &mut [ScalarType]) {
        let k = self.num_corrections;

        debug_assert!(b < self.dim, "row index out of bounds");
        debug_assert!(out.len() >= 2 * k, "compact output buffer is too small");

        for j in 0..k {
            let slot = &self.history[j];

            out[j] = slot.y[b];
            out[j + k] = self.theta * slot.s[b];
        }
    }

    #[inline]
    pub(crate) fn num_corrections(&self) -> usize {
        self.num_corrections
    }

    #[inline]
    pub(crate) fn theta(&self) -> ScalarType {
        self.theta
    }

    #[cfg(test)]
    pub(crate) fn set_theta_for_test(&mut self, theta: ScalarType) {
        debug_assert_eq!(
            self.num_corrections, 0,
            "set_theta_for_test requires an empty correction history"
        );
        debug_assert!(
            theta.is_finite() && theta > 0.0,
            "theta must be finite and positive"
        );

        self.theta = theta;
    }

    #[inline]
    fn head(&self) -> usize {
        (self.end + self.capacity - self.num_corrections) % self.capacity
    }

    /// Refresh the permuted compact matrix K = M^{-1}
    fn update_compact_matrix(&mut self, loc: usize) {
        let k = self.num_corrections;
        let m = self.capacity;
        let compact_len = 2 * m;

        // Copy -D
        // D = diag((s_0'y_0, ..., s_{ncorr-1}'y_{ncorr-1)
        let ys = self.history[loc].ys;
        self.compact_m_inv[loc * compact_len + loc] = -ys;

        // Update S`S
        for j in 0..k {
            let ss = vec_dot(&self.history[j].s, &self.history[loc].s);
            self.compact_m_inv[(m + loc) * compact_len + (m + j)] = ss;
            self.compact_m_inv[(m + j) * compact_len + (m + loc)] = ss;
        }

        // Update L
        // L = [          0                                     ]
        //     [  s[1]'y[0]             0                       ]
        //     [  s[2]'y[0]     s[2]'y[1]                       ]
        //     ...
        //     [s[m-1]'y[0] ... ... ... ... ... s[m-1]'y[m-2]  0]
        //
        // L_next = [        0                                   ]
        //          [s[2]'y[1]             0                     ]
        //          [s[3]'y[1]     s[3]'y[2]                     ]
        //          ...
        //          [s[m]'y[1] ... ... ... ... ... s[m]'y[m-1]  0]
        if k >= m {
            for i in m..compact_len {
                self.compact_m_inv[i * compact_len + loc] = 0.0;
            }
        }

        // Compute the row associated with the newly written s vector
        let mut yloc = (loc + m - 1) % m;
        for _ in 0..(k - 1) {
            let sy = vec_dot(&self.history[loc].s, &self.history[yloc].y);

            // Lower-left L block: row m+loc, column yloc
            self.compact_m_inv[(m + loc) * compact_len + yloc] = sy;
            yloc = (yloc + m - 1) % m;
        }
    }

    fn factorize_compact_matrix(&mut self) {
        let m = self.capacity;
        let compact_len = 2 * m;

        for r in m..compact_len {
            for c in m..compact_len {
                self.compact_m_inv[r * compact_len + c] /= self.theta;
            }
        }

        // Factorize K = M^{-1}
        let status = self.compact_m_solver.compute(
            &self.compact_m_inv,
            compact_len,
            TriangularPart::Lower,
            0.0,
        );

        for r in m..compact_len {
            for c in m..compact_len {
                self.compact_m_inv[r * compact_len + c] *= self.theta;
            }
        }

        assert_eq!(
            status,
            DecompositionStatus::Successful,
            "LimitedMemBfgsMat: BKLDLT factorization of K = M^-1 failed"
        );
    }
}
