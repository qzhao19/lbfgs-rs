use std::cmp::Ordering;

use super::breakpoint_min_heap::BreakpointMinHeap;
use super::cauchy::{Bound, CauchySearch, VariableState};
use super::matrix::LimitedMemBfgsMat;
use crate::shared::exception::LbfgsError;
use crate::shared::numeric::ScalarType;

fn scalar(value: f64) -> ScalarType {
    value as ScalarType
}

fn cauchy_tolerance() -> ScalarType {
    if cfg!(feature = "f32") {
        scalar(1e-5)
    } else {
        scalar(1e-10)
    }
}

fn assert_cauchy_close(actual: ScalarType, expected: ScalarType) {
    let tolerance = cauchy_tolerance();

    assert!(
        (actual - expected).abs() <= tolerance * (scalar(1.0) + actual.abs() + expected.abs()),
        "expected {}, got {}, tolerance={}",
        expected,
        actual,
        tolerance
    );
}

fn assert_cauchy_slice_close(actual: &[ScalarType], expected: &[ScalarType]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "slice length mismatch: actual={}, expected={}",
        actual.len(),
        expected.len()
    );

    for (i, (&actual_value, &expected_value)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual_value - expected_value).abs()
                <= cauchy_tolerance() * (scalar(1.0) + actual_value.abs() + expected_value.abs()),
            "slice mismatch at index {}: expected {}, got {}",
            i,
            expected_value,
            actual_value
        );
    }
}

/// Run one Cauchy search with nonzero initial xcp/c contents.
///
/// Nonzero initial c is required by G01 to verify that the zero-projected-
/// gradient path clears it before returning.
fn run_cauchy(
    search: &mut CauchySearch,
    bfgs: &LimitedMemBfgsMat<true>,
    bounds: &[Bound],
    x: &[ScalarType],
    g: &[ScalarType],
    proj_grad_norm: ScalarType,
    state: &mut [VariableState],
) -> (Vec<ScalarType>, Vec<ScalarType>) {
    let mut xcp = vec![scalar(99.0); x.len()];
    let mut c = vec![scalar(7.0); 2 * bfgs.num_corrections()];

    search
        .generalized_cauchy_point(bfgs, bounds, x, g, proj_grad_norm, state, &mut xcp, &mut c)
        .expect("test Cauchy model must have positive finite curvature");

    (xcp, c)
}

/// Run a one-dimensional, ncorr=0 case with a prescribed theta.
fn run_1d_cauchy(
    bound: Bound,
    x: f64,
    g: f64,
    theta: f64,
) -> (CauchySearch, Vec<ScalarType>, VariableState) {
    let x = [scalar(x)];
    let g = [scalar(g)];
    let theta = scalar(theta);
    let bounds = [bound];

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, 1);
    bfgs.set_theta_for_test(theta);

    let mut search = CauchySearch::new(1, 1);
    let mut state = [VariableState::FreeBounded];

    let (xcp, c) = run_cauchy(&mut search, &bfgs, &bounds, &x, &g, g[0].abs(), &mut state);

    assert!(c.is_empty(), "ncorr=0 must produce an empty compact c");

    (search, xcp, state[0])
}

struct DenseCauchyReference {
    xcp: Vec<ScalarType>,
    state: Vec<VariableState>,
    direction: Vec<ScalarType>,
}

/// Construct a one-correction compact model and independently expand it to
/// dense B = theta*I - W*M*W^T.
///
/// For one correction pair:
///
/// K = [-s^T*y, 0; 0, theta*s^T*s]
/// M = K^{-1} = diag(-1/(s^T*y), 1/(theta*s^T*s)).
fn one_pair_spd_model(
    s: &[ScalarType],
    y: &[ScalarType],
) -> (
    LimitedMemBfgsMat<true>,
    Vec<Vec<ScalarType>>,
    Vec<Vec<ScalarType>>,
) {
    let n = s.len();
    assert_eq!(y.len(), n);

    let ys = s
        .iter()
        .zip(y.iter())
        .map(|(&s_value, &y_value)| s_value * y_value)
        .sum::<ScalarType>();
    let yy = y.iter().map(|&value| value * value).sum::<ScalarType>();
    let ss = s.iter().map(|&value| value * value).sum::<ScalarType>();

    assert!(ys > scalar(0.0));
    assert!(yy > scalar(0.0));
    assert!(ss > scalar(0.0));

    let theta = yy / ys;

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, n);
    bfgs.add_correction(s, y);

    assert_eq!(bfgs.num_corrections(), 1);
    assert_cauchy_close(bfgs.theta(), theta);

    // W = [Y, theta*S].
    let mut w = vec![vec![scalar(0.0); 2]; n];
    for i in 0..n {
        w[i][0] = y[i];
        w[i][1] = theta * s[i];
    }

    let m00 = -scalar(1.0) / ys;
    let m11 = scalar(1.0) / (theta * ss);

    // Independently expand B = theta*I - W*M*W^T.
    let mut b = vec![vec![scalar(0.0); n]; n];

    for i in 0..n {
        for j in 0..n {
            let diagonal = if i == j { theta } else { scalar(0.0) };

            b[i][j] = diagonal - (w[i][0] * m00 * w[j][0] + w[i][1] * m11 * w[j][1]);
        }
    }

    (bfgs, w, b)
}

/// Independent dense-B piecewise reference for the G13-G16 fixtures.
///
/// Restrictions shared by those fixtures:
///
/// - x = 0;
/// - every initial direction d = -g is positive;
/// - each coordinate has either an upper bound or is completely unbounded;
/// - no coordinate is initially active.
///
/// Derivatives are recomputed directly from g + B*(xcp-x), rather than using
/// the compact fp/fpp/p recurrences used by production code.
fn dense_upper_bound_cauchy_reference(
    b: &[Vec<ScalarType>],
    g: &[ScalarType],
    upper: &[Option<ScalarType>],
) -> DenseCauchyReference {
    let n = g.len();
    assert_eq!(b.len(), n);
    assert_eq!(upper.len(), n);

    let mut xcp = vec![scalar(0.0); n];
    let mut direction = g.iter().map(|&value| -value).collect::<Vec<_>>();
    let mut state = upper
        .iter()
        .map(|bound| {
            if bound.is_some() {
                VariableState::FreeBounded
            } else {
                VariableState::FreeUnbounded
            }
        })
        .collect::<Vec<_>>();

    assert!(direction.iter().all(|&value| value > scalar(0.0)));

    let mut il = scalar(0.0);

    for _ in 0..=n {
        if direction.iter().all(|&value| value == scalar(0.0)) {
            return DenseCauchyReference {
                xcp,
                state,
                direction,
            };
        }

        // Current gradient of 0.5*xcp^T*B*xcp + g^T*xcp.
        let mut current_gradient = g.to_vec();

        for i in 0..n {
            assert_eq!(b[i].len(), n);

            for j in 0..n {
                current_gradient[i] += b[i][j] * xcp[j];
            }
        }

        let fp = current_gradient
            .iter()
            .zip(direction.iter())
            .map(|(&gradient, &direction)| gradient * direction)
            .sum::<ScalarType>();

        let mut fpp = scalar(0.0);
        for i in 0..n {
            let mut b_d = scalar(0.0);
            for j in 0..n {
                b_d += b[i][j] * direction[j];
            }
            fpp += direction[i] * b_d;
        }

        assert!(fp.is_finite());
        assert!(fpp.is_finite() && fpp > scalar(0.0));

        // Keep the raw stationary offset for the interval-crossing decision.
        let delta_min = -fp / fpp;

        let mut next_breakpoint: Option<ScalarType> = None;

        for i in 0..n {
            if direction[i] == scalar(0.0) {
                continue;
            }

            if let Some(upper_value) = upper[i] {
                // x=0 and direction>0, hence breakpoint=upper/direction.
                let breakpoint = upper_value / direction[i];

                if next_breakpoint.map_or(true, |current| {
                    breakpoint.total_cmp(&current) == Ordering::Less
                }) {
                    next_breakpoint = Some(breakpoint);
                }
            }
        }

        if let Some(iu) = next_breakpoint {
            let interval_width = iu - il;

            if delta_min >= interval_width {
                // Reach the breakpoint using the current dense-B segment.
                for i in 0..n {
                    xcp[i] += interval_width * direction[i];
                }

                // Activate the entire equal-breakpoint group. Production code
                // may process this group through several zero-length intervals.
                let mut activated_count = 0usize;

                for i in 0..n {
                    if direction[i] == scalar(0.0) {
                        continue;
                    }

                    if let Some(upper_value) = upper[i] {
                        let breakpoint = upper_value / direction[i];

                        if breakpoint.total_cmp(&iu) == Ordering::Equal {
                            xcp[i] = upper_value;
                            direction[i] = scalar(0.0);
                            state[i] = VariableState::AtUpperBound;
                            activated_count += 1;
                        }
                    }
                }

                assert!(activated_count > 0);
                il = iu;
                continue;
            }
        }

        // The stationary point lies inside the current segment, or no finite
        // breakpoint remains.
        let final_step = delta_min.max(scalar(0.0));

        for i in 0..n {
            xcp[i] += final_step * direction[i];
        }

        return DenseCauchyReference {
            xcp,
            state,
            direction,
        };
    }

    panic!("dense Cauchy reference failed to finish within n+1 segments");
}

/// Compute c = W^T*xcp for the G13-G16 fixtures, whose x is zero.
fn dense_w_transpose(w: &[Vec<ScalarType>], xcp: &[ScalarType]) -> Vec<ScalarType> {
    let compact_len = w[0].len();
    let mut result = vec![scalar(0.0); compact_len];

    for j in 0..compact_len {
        for i in 0..xcp.len() {
            result[j] += w[i][j] * xcp[i];
        }
    }

    result
}

fn upper_bound_constraints(upper: &[Option<ScalarType>]) -> Vec<Bound> {
    upper
        .iter()
        .map(|&upper_value| match upper_value {
            Some(value) => Bound::upper(value),
            None => Bound::unbounded(),
        })
        .collect()
}

fn upper_bound_states(upper: &[Option<ScalarType>]) -> Vec<VariableState> {
    upper
        .iter()
        .map(|bound| {
            if bound.is_some() {
                VariableState::FreeBounded
            } else {
                VariableState::FreeUnbounded
            }
        })
        .collect()
}

fn projected_norm(g: &[ScalarType]) -> ScalarType {
    g.iter()
        .map(|&value| value * value)
        .sum::<ScalarType>()
        .sqrt()
}

#[test]
fn breakpoint_heap_handles_a_single_entry_without_heapify() {
    let mut heap = BreakpointMinHeap::new(1);

    // Empty-heap state.
    assert_eq!(heap.len(), 0);
    assert!(heap.is_empty());
    assert!(heap.peek_min().is_none());
    assert!(heap.pop_min().is_none());
    assert_eq!(heap.pending_coords().count(), 0);
    assert!(!heap.is_heap_initialized());

    heap.push(0, scalar(2.0));

    assert_eq!(heap.len(), 1);
    assert!(!heap.is_empty());
    assert!(!heap.is_heap_initialized());

    // Peeking neither removes the entry nor builds a heap.
    let breakpoint = heap.peek_min().unwrap();
    assert_eq!(breakpoint.coord(), 0);
    assert_eq!(breakpoint.value(), scalar(2.0));
    assert_eq!(heap.len(), 1);
    assert!(!heap.is_heap_initialized());

    let breakpoint = heap.pop_min().unwrap();
    assert_eq!(breakpoint.coord(), 0);
    assert_eq!(breakpoint.value(), scalar(2.0));

    // No entries remain, so heap construction must not occur.
    assert!(heap.is_empty());
    assert_eq!(heap.len(), 0);
    assert!(heap.peek_min().is_none());
    assert!(heap.pop_min().is_none());
    assert_eq!(heap.pending_coords().count(), 0);
    assert!(!heap.is_heap_initialized());
}

#[test]
fn breakpoint_heap_defers_heap_construction() {
    let mut heap = BreakpointMinHeap::new(4);

    heap.push(0, scalar(3.0));
    heap.push(1, scalar(1.0));
    heap.push(2, scalar(2.0));

    assert_eq!(heap.len(), 3);
    assert!(!heap.is_heap_initialized());

    let first = heap.peek_min().unwrap();
    assert_eq!(first.coord(), 1);
    assert_eq!(first.value(), scalar(1.0));

    // Peeking the first minimum neither builds a heap nor removes an entry.
    assert!(!heap.is_heap_initialized());
    assert_eq!(heap.len(), 3);
    assert_eq!(heap.pending_coords().count(), 3);

    // Repeated peeking has the same result.
    let repeated = heap.peek_min().unwrap();
    assert_eq!(repeated.coord(), 1);
    assert_eq!(repeated.value(), scalar(1.0));
    assert_eq!(heap.len(), 3);

    let popped = heap.pop_min().unwrap();
    assert_eq!(popped.coord(), 1);
    assert_eq!(popped.value(), scalar(1.0));

    // Entries remain, so the first extraction triggers heap construction.
    assert!(heap.is_heap_initialized());
    assert_eq!(heap.len(), 2);
    assert_eq!(heap.pending_coords().count(), 2);

    // The initialized heap root is the next global minimum.
    let next = heap.peek_min().unwrap();
    assert_eq!(next.coord(), 2);
    assert_eq!(next.value(), scalar(2.0));
}

#[test]
fn breakpoint_heap_pops_in_nondecreasing_order() {
    // H03 uses distinct breakpoint values. Equal values are covered by H04.
    let values = [4.0, 1.0, 3.0, 0.0, 2.0, 8.0, 0.5, 6.0, 7.0, 5.0];

    let mut heap = BreakpointMinHeap::new(values.len());

    for (coord, &value) in values.iter().enumerate() {
        heap.push(coord, scalar(value));
    }

    let mut expected_values = values.iter().copied().map(scalar).collect::<Vec<_>>();
    expected_values.sort_by(|lhs, rhs| lhs.total_cmp(rhs));

    let mut popped_values = Vec::new();
    let mut popped_coords = Vec::new();
    let mut previous: Option<ScalarType> = None;

    while let Some(breakpoint) = heap.pop_min() {
        if let Some(previous_value) = previous {
            assert!(
                breakpoint.value().total_cmp(&previous_value) != Ordering::Less,
                "breakpoint values must be extracted in nondecreasing order"
            );
        }

        previous = Some(breakpoint.value());
        popped_values.push(breakpoint.value());
        popped_coords.push(breakpoint.coord());
    }

    assert_eq!(popped_values.len(), expected_values.len());

    for (actual, expected) in popped_values.iter().zip(expected_values.iter()) {
        assert_eq!(actual.total_cmp(expected), Ordering::Equal);
    }

    popped_coords.sort_unstable();
    assert_eq!(
        popped_coords,
        (0..values.len()).collect::<Vec<usize>>(),
        "every coordinate must be extracted exactly once"
    );

    assert!(heap.is_empty());
    assert_eq!(heap.len(), 0);
    assert!(heap.peek_min().is_none());
    assert!(heap.pop_min().is_none());
    assert_eq!(heap.pending_coords().count(), 0);
}

#[test]
fn breakpoint_heap_handles_equal_values_and_first_min_positions() {
    // "first": the first minimum is at position 0, with a duplicate minimum.
    //
    // "last": the first and only minimum is at the last position. Duplicate
    // non-minimum values retain additional equal-value coverage. A duplicate
    // minimum cannot also have its first occurrence at the last position.
    //
    // "middle": the first minimum is at position 2, followed by a duplicate.
    let cases = [
        ("first", vec![1.0, 2.0, 1.0, 3.0]),
        ("last", vec![2.0, 3.0, 2.0, 1.0]),
        ("middle", vec![4.0, 2.0, 1.0, 3.0, 1.0]),
    ];

    for (case_name, values) in cases {
        let mut heap = BreakpointMinHeap::new(values.len());

        for (coord, &value) in values.iter().enumerate() {
            heap.push(coord, scalar(value));
        }

        let global_min = values
            .iter()
            .copied()
            .map(scalar)
            .min_by(|lhs, rhs| lhs.total_cmp(rhs))
            .unwrap();

        // Strict Less during insertion preserves the first inserted entry
        // among breakpoint values with equal total order.
        let expected_first_coord = values
            .iter()
            .position(|&value| scalar(value).total_cmp(&global_min) == Ordering::Equal)
            .unwrap();

        let first = heap.peek_min().unwrap();
        assert_eq!(
            first.coord(),
            expected_first_coord,
            "case {}: incorrect first-minimum position",
            case_name
        );
        assert_eq!(first.value().total_cmp(&global_min), Ordering::Equal);

        let mut expected_values = values.iter().copied().map(scalar).collect::<Vec<_>>();
        expected_values.sort_by(|lhs, rhs| lhs.total_cmp(rhs));

        let mut popped_values = Vec::new();
        let mut popped_coords = Vec::new();
        let mut previous: Option<ScalarType> = None;

        while let Some(breakpoint) = heap.pop_min() {
            if let Some(previous_value) = previous {
                assert!(
                    breakpoint.value().total_cmp(&previous_value) != Ordering::Less,
                    "case {}: popped value is below the previous minimum",
                    case_name
                );
            }

            previous = Some(breakpoint.value());
            popped_values.push(breakpoint.value());
            popped_coords.push(breakpoint.coord());
        }

        // The first pop is the originally tracked minimum, including when its
        // position is the first, middle, or last index.
        assert_eq!(popped_coords[0], expected_first_coord);

        assert_eq!(popped_values.len(), expected_values.len());
        for (actual, expected) in popped_values.iter().zip(expected_values.iter()) {
            assert_eq!(
                actual.total_cmp(expected),
                Ordering::Equal,
                "case {}: incorrect extraction order",
                case_name
            );
        }

        // Swap-removal and subsequent heap operations must neither lose nor
        // duplicate coordinates.
        popped_coords.sort_unstable();
        assert_eq!(
            popped_coords,
            (0..values.len()).collect::<Vec<usize>>(),
            "case {}: coordinate set mismatch",
            case_name
        );

        assert!(heap.is_empty());
        assert_eq!(heap.pending_coords().count(), 0);
    }
}

#[test]
fn breakpoint_heap_preserves_remaining_coordinates() {
    let values = [4.0, 1.0, 3.0, 2.0, 5.0];
    let mut heap = BreakpointMinHeap::new(values.len());

    for (coord, &value) in values.iter().enumerate() {
        heap.push(coord, scalar(value));
    }

    let q = 2;
    let mut popped_coords = Vec::new();

    for _ in 0..q {
        popped_coords.push(heap.pop_min().unwrap().coord());
    }

    // The two smallest breakpoints are value=1/coord=1 and value=2/coord=3.
    assert_eq!(popped_coords, vec![1, 3]);

    let mut remaining: Vec<usize> = heap.pending_coords().collect();
    remaining.sort_unstable();

    // Iteration order is intentionally ignored; only the set matters.
    assert_eq!(remaining, vec![0, 2, 4]);
    assert_eq!(heap.len(), values.len() - q);
    assert_eq!(heap.pending_coords().count(), values.len() - q);

    for popped_coord in popped_coords {
        assert!(
            !remaining.contains(&popped_coord),
            "remaining coordinates contain already popped coordinate {}",
            popped_coord
        );
    }
}

#[test]
fn breakpoint_heap_clear_resets_lazy_state_and_reuses_storage() {
    let mut heap = BreakpointMinHeap::new(4);

    // First search: finish all extractions before clear.
    heap.push(0, scalar(3.0));
    heap.push(1, scalar(1.0));
    heap.push(2, scalar(2.0));

    let mut first_values = Vec::new();
    while let Some(breakpoint) = heap.pop_min() {
        first_values.push(breakpoint.value());
    }

    assert_eq!(first_values, vec![scalar(1.0), scalar(2.0), scalar(3.0)]);
    assert!(heap.is_empty());
    assert!(heap.is_heap_initialized());

    heap.clear();

    assert_eq!(heap.len(), 0);
    assert!(heap.is_empty());
    assert!(heap.peek_min().is_none());
    assert!(heap.pop_min().is_none());
    assert!(!heap.is_heap_initialized());
    assert_eq!(heap.pending_coords().count(), 0);

    // Reuse the same allocation with a different number of entries and a new
    // minimum. Neither the old minimum=1 nor the old heap layout may leak into
    // this search.
    let second_values = [6.0, 4.0, 5.0, 2.0];

    for (coord, &value) in second_values.iter().enumerate() {
        heap.push(coord, scalar(value));
    }

    assert_eq!(heap.len(), 4);
    assert!(!heap.is_heap_initialized());

    let first = heap.peek_min().unwrap();
    assert_eq!(first.coord(), 3);
    assert_eq!(first.value(), scalar(2.0));
    assert_eq!(heap.len(), 4);
    assert!(!heap.is_heap_initialized());

    let first = heap.pop_min().unwrap();
    assert_eq!(first.coord(), 3);
    assert_eq!(first.value(), scalar(2.0));
    assert!(heap.is_heap_initialized());

    let mut actual_values = vec![first.value()];
    let mut actual_coords = vec![first.coord()];

    while let Some(breakpoint) = heap.pop_min() {
        actual_values.push(breakpoint.value());
        actual_coords.push(breakpoint.coord());
    }

    assert_eq!(
        actual_values,
        vec![scalar(2.0), scalar(4.0), scalar(5.0), scalar(6.0)]
    );

    actual_coords.sort_unstable();
    assert_eq!(actual_coords, vec![0, 1, 2, 3]);

    assert!(heap.is_empty());
    assert_eq!(heap.pending_coords().count(), 0);
}

#[test]
fn g01_zero_projected_gradient_returns_without_breakpoint_initialization() {
    // s = y = [1, 1] gives theta=1 and B=I for this single correction pair.
    let s = [scalar(1.0), scalar(1.0)];
    let y = [scalar(1.0), scalar(1.0)];

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, 2);
    bfgs.add_correction(&s, &y)
        .expect("test correction pair must have positive curvature");

    let mut search = CauchySearch::new(2, 1);

    // Seed one pending breakpoint:
    //
    // d = [1, 1], B = I, hence t*=1. Coordinate 0 has breakpoint 2,
    // so the search finishes before extracting it.
    let seed_bounds = [Bound::upper(scalar(2.0)), Bound::unbounded()];
    let seed_x = [scalar(0.0), scalar(0.0)];
    let seed_g = [scalar(-1.0), scalar(-1.0)];
    let seed_direction = [scalar(1.0), scalar(1.0)];
    let mut seed_state = [VariableState::FreeBounded, VariableState::FreeUnbounded];

    let _ = run_cauchy(
        &mut search,
        &bfgs,
        &seed_bounds,
        &seed_x,
        &seed_g,
        scalar(1.0),
        &mut seed_state,
    );

    assert_eq!(search.breakpoint_heap_len(), 1);
    assert_cauchy_slice_close(search.direction(), &seed_direction);

    let x = [scalar(0.25), scalar(-0.5)];

    // Nonzero gradients ensure that an accidental initialization would
    // replace both the saved direction and breakpoint heap contents.
    let g = [scalar(50.0), scalar(-75.0)];

    for proj_grad_norm in [scalar(0.0), scalar(-1.0)] {
        let bounds = [
            Bound::both(scalar(-2.0), scalar(2.0)),
            Bound::both(scalar(-2.0), scalar(2.0)),
        ];
        let mut state = [VariableState::FreeBounded, VariableState::FreeBounded];
        let expected_state = state;

        let (xcp, c) = run_cauchy(
            &mut search,
            &bfgs,
            &bounds,
            &x,
            &g,
            proj_grad_norm,
            &mut state,
        );

        assert_cauchy_slice_close(&xcp, &x);
        assert_eq!(c, vec![scalar(0.0); 2]);
        assert_eq!(state, expected_state);

        // initialize_bkpts_and_states() was not entered.
        assert_eq!(search.breakpoint_heap_len(), 1);
        assert_cauchy_slice_close(search.direction(), &seed_direction);
    }
}

#[test]
fn g02_unbounded_without_corrections_uses_diagonal_analytic_solution() {
    let x = [scalar(0.2), scalar(-0.4), scalar(0.3)];
    let g = [scalar(-1.2), scalar(0.5), scalar(0.75)];
    let n = x.len();

    for theta_value in [0.5, 1.0, 4.0] {
        let theta = scalar(theta_value);

        let mut bfgs = LimitedMemBfgsMat::<true>::new(1, n);
        bfgs.set_theta_for_test(theta);

        let mut search = CauchySearch::new(n, 1);
        let bounds = vec![Bound::unbounded(); n];
        let mut state = vec![VariableState::FreeUnbounded; n];

        let (xcp, c) = run_cauchy(&mut search, &bfgs, &bounds, &x, &g, scalar(1.0), &mut state);

        // t* = 1/theta and d = -g.
        let expected_t = scalar(1.0) / theta;
        let mut expected_x = vec![scalar(0.0); n];
        let mut expected_d = vec![scalar(0.0); n];

        for i in 0..n {
            expected_d[i] = -g[i];
            expected_x[i] = x[i] + expected_t * expected_d[i];
        }

        assert_cauchy_slice_close(&xcp, &expected_x);
        assert_cauchy_slice_close(search.direction(), &expected_d);

        assert_eq!(state, vec![VariableState::FreeUnbounded; n]);
        assert!(c.is_empty());
        assert_eq!(search.breakpoint_heap_len(), 0);
        assert!(xcp.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn g03_unbounded_with_correction_matches_independent_compact_model() {
    let s = [scalar(1.0), scalar(1.0)];
    let y = [scalar(1.0), scalar(0.0)];

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, 2);
    bfgs.add_correction(&s, &y)
        .expect("test correction pair must have positive curvature");

    assert_eq!(bfgs.num_corrections(), 1);
    assert_cauchy_close(bfgs.theta(), scalar(1.0));

    let theta = bfgs.theta();

    // W = [Y, theta*S], stored here as a 2x2 row-major array.
    let w = [[y[0], theta * s[0]], [y[1], theta * s[1]]];

    // For one correction pair:
    //
    // K = [-s^T*y, 0; 0, theta*s^T*s] = [-1, 0; 0, 2]
    // M = K^{-1} = [-1, 0; 0, 1/2].
    let m = [[scalar(-1.0), scalar(0.0)], [scalar(0.0), scalar(0.5)]];

    // Independently form B = theta*I - W*M*W^T.
    let mut b = [[scalar(0.0); 2]; 2];

    for i in 0..2 {
        for j in 0..2 {
            let mut wmw = scalar(0.0);

            for a in 0..2 {
                for k in 0..2 {
                    wmw += w[i][a] * m[a][k] * w[j][k];
                }
            }

            let diagonal = if i == j { theta } else { scalar(0.0) };
            b[i][j] = diagonal - wmw;
        }
    }

    // Guard the independent construction itself.
    assert_cauchy_close(b[0][0], scalar(1.5));
    assert_cauchy_close(b[0][1], scalar(-0.5));
    assert_cauchy_close(b[1][0], scalar(-0.5));
    assert_cauchy_close(b[1][1], scalar(0.5));

    let x = [scalar(0.2), scalar(-0.3)];
    let g = [scalar(-1.5), scalar(0.5)];
    let d = [-g[0], -g[1]];

    let g_norm_squared = g[0] * g[0] + g[1] * g[1];

    let bg = [
        b[0][0] * g[0] + b[0][1] * g[1],
        b[1][0] * g[0] + b[1][1] * g[1],
    ];
    let g_bg = g[0] * bg[0] + g[1] * bg[1];

    assert!(g_bg > scalar(0.0));

    // t* = ||g||^2 / (g^T*B*g).
    let expected_t = g_norm_squared / g_bg;

    let expected_x = [x[0] + expected_t * d[0], x[1] + expected_t * d[1]];

    // Independent W^T*d.
    let w_t_d = [
        w[0][0] * d[0] + w[1][0] * d[1],
        w[0][1] * d[0] + w[1][1] * d[1],
    ];
    let expected_c = [expected_t * w_t_d[0], expected_t * w_t_d[1]];

    let bounds = [Bound::unbounded(), Bound::unbounded()];
    let mut state = [VariableState::FreeUnbounded, VariableState::FreeUnbounded];
    let mut search = CauchySearch::new(2, 1);

    let (xcp, c) = run_cauchy(&mut search, &bfgs, &bounds, &x, &g, scalar(1.0), &mut state);

    assert_cauchy_slice_close(&xcp, &expected_x);
    assert_cauchy_slice_close(&c, &expected_c);
    assert_cauchy_slice_close(search.direction(), &d);

    assert_eq!(state, [VariableState::FreeUnbounded; 2]);
    assert_eq!(search.breakpoint_heap_len(), 0);
    assert!(xcp.iter().all(|value| value.is_finite()));
    assert!(c.iter().all(|value| value.is_finite()));
}

#[test]
fn g04_lower_and_upper_bounds_are_activated_symmetrically() {
    // Lower-bound case:
    // x=0, lower=-1, g=1, theta=1/4.
    // d=-1, breakpoint=1, unconstrained stationary t*=4.
    let (lower_search, lower_xcp, lower_state) =
        run_1d_cauchy(Bound::lower(scalar(-1.0)), 0.0, 1.0, 0.25);

    assert_cauchy_close(lower_xcp[0], scalar(-1.0));
    assert_eq!(lower_state, VariableState::AtLowerBound);
    assert_cauchy_close(lower_search.direction()[0], scalar(0.0));
    assert_eq!(lower_search.breakpoint_heap_len(), 0);

    // Upper-bound mirror:
    // x=0, upper=1, g=-1, theta=1/4.
    // d=1, breakpoint=1, unconstrained stationary t*=4.
    let (upper_search, upper_xcp, upper_state) =
        run_1d_cauchy(Bound::upper(scalar(1.0)), 0.0, -1.0, 0.25);

    assert_cauchy_close(upper_xcp[0], scalar(1.0));
    assert_eq!(upper_state, VariableState::AtUpperBound);
    assert_cauchy_close(upper_search.direction()[0], scalar(0.0));
    assert_eq!(upper_search.breakpoint_heap_len(), 0);
}

#[test]
fn g05_single_sided_bound_does_not_stop_outward_motion() {
    // Only a lower bound exists, but d=1 moves upward.
    // No finite breakpoint is created; t*=1/theta=1/2.
    let (lower_search, lower_xcp, lower_state) =
        run_1d_cauchy(Bound::lower(scalar(-1.0)), 0.0, -1.0, 2.0);

    let expected_lower_x = scalar(0.5);

    assert_cauchy_close(lower_xcp[0], expected_lower_x);
    assert!(lower_xcp[0] >= scalar(-1.0));
    assert_eq!(lower_state, VariableState::FreeBounded);
    assert_eq!(lower_search.breakpoint_heap_len(), 0);
    assert_cauchy_close(lower_search.direction()[0], scalar(1.0));

    // Mirror: only an upper bound exists, but d=-1 moves downward.
    let (upper_search, upper_xcp, upper_state) =
        run_1d_cauchy(Bound::upper(scalar(1.0)), 0.0, 1.0, 2.0);

    let expected_upper_x = scalar(-0.5);

    assert_cauchy_close(upper_xcp[0], expected_upper_x);
    assert!(upper_xcp[0] <= scalar(1.0));
    assert_eq!(upper_state, VariableState::FreeBounded);
    assert_eq!(upper_search.breakpoint_heap_len(), 0);
    assert_cauchy_close(upper_search.direction()[0], scalar(-1.0));
}

#[test]
fn g06_initial_boundary_coordinate_moves_inward_without_activation() {
    // x=lower=0, upper=1, g=-1, theta=4.
    // d=1 points into the interval, t*=1/4, breakpoint=1.
    let (lower_search, lower_xcp, lower_state) =
        run_1d_cauchy(Bound::both(scalar(0.0), scalar(1.0)), 0.0, -1.0, 4.0);

    assert_cauchy_close(lower_xcp[0], scalar(0.25));
    assert_eq!(lower_state, VariableState::FreeBounded);
    assert_cauchy_close(lower_search.direction()[0], scalar(1.0));

    // The upper breakpoint has not been extracted.
    assert_eq!(lower_search.breakpoint_heap_len(), 1);

    // Mirror: x=upper=0, lower=-1, g=1, theta=4.
    // d=-1 points into the interval.
    let (upper_search, upper_xcp, upper_state) =
        run_1d_cauchy(Bound::both(scalar(-1.0), scalar(0.0)), 0.0, 1.0, 4.0);

    assert_cauchy_close(upper_xcp[0], scalar(-0.25));
    assert_eq!(upper_state, VariableState::FreeBounded);
    assert_cauchy_close(upper_search.direction()[0], scalar(-1.0));
    assert_eq!(upper_search.breakpoint_heap_len(), 1);
}

#[test]
fn g07_stationary_point_strictly_inside_first_interval() {
    // x=0, upper=1, g=-1, theta=4.
    //
    // d=1, t*=1/theta=1/4, breakpoint=1.
    // Since t* < breakpoint, the coordinate must not be activated.
    let (search, xcp, state) = run_1d_cauchy(Bound::upper(scalar(1.0)), 0.0, -1.0, 4.0);

    assert_cauchy_close(xcp[0], scalar(0.25));
    assert_eq!(state, VariableState::FreeBounded);

    // The breakpoint remains pending and the direction remains nonzero.
    assert_eq!(search.breakpoint_heap_len(), 1);
    assert_cauchy_close(search.direction()[0], scalar(1.0));
}

#[test]
fn g08_stationary_point_exactly_at_breakpoint_activates_coordinate() {
    // x=0, upper=1, g=-1, theta=1.
    //
    // d=1, t*=1 and breakpoint=1. Therefore the while condition exercises
    // delta_min >= iu - il through its equality branch.
    let (search, xcp, state) = run_1d_cauchy(Bound::upper(scalar(1.0)), 0.0, -1.0, 1.0);

    assert_cauchy_close(xcp[0], scalar(1.0));
    assert_eq!(state, VariableState::AtUpperBound);

    // Activation clears the direction and removes the only breakpoint.
    assert_cauchy_close(search.direction()[0], scalar(0.0));
    assert_eq!(search.breakpoint_heap_len(), 0);

    // xcp is exactly the bound; no additional final displacement is applied.
    assert_cauchy_close(xcp[0], Bound::upper(scalar(1.0)).upper.unwrap());
}

#[test]
fn g09_crosses_first_breakpoint_and_stops_in_middle_segment() {
    let x = [scalar(0.0), scalar(0.0)];
    let g = [scalar(-1.0), scalar(-1.0)];
    let bounds = [Bound::upper(scalar(1.0)), Bound::upper(scalar(3.0))];
    let theta = scalar(0.5);

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, 2);
    bfgs.set_theta_for_test(theta);

    let mut search = CauchySearch::new(2, 1);
    let mut state = [VariableState::FreeBounded, VariableState::FreeBounded];

    let (xcp, c) = run_cauchy(
        &mut search,
        &bfgs,
        &bounds,
        &x,
        &g,
        scalar(2.0_f64.sqrt()),
        &mut state,
    );

    // Initially:
    // fp=-2, fpp=1, delta_min=2, and the first breakpoint is t=1.
    //
    // After activating coordinate 0 at t=1:
    // fp=-1/2, fpp=1/2, so the next stationary offset is 1.
    // The final path parameter is therefore il + delta_min = 1 + 1 = 2,
    // strictly before coordinate 1's breakpoint at t=3.
    assert_cauchy_slice_close(&xcp, &[scalar(1.0), scalar(2.0)]);
    assert!(c.is_empty());

    assert_eq!(
        state,
        [VariableState::AtUpperBound, VariableState::FreeBounded]
    );
    assert_cauchy_slice_close(search.direction(), &[scalar(0.0), scalar(1.0)]);

    // Coordinate 1 has not reached its breakpoint and remains pending.
    assert_eq!(search.breakpoint_heap_len(), 1);
}

#[test]
fn g10_identical_breakpoints_activate_each_coordinate_exactly_once() {
    let x = [scalar(0.0), scalar(0.0)];
    let g = [scalar(-1.0), scalar(-1.0)];
    let bounds = [Bound::upper(scalar(1.0)), Bound::upper(scalar(1.0))];
    let theta = scalar(0.25);

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, 2);
    bfgs.set_theta_for_test(theta);

    let mut search = CauchySearch::new(2, 1);
    let mut state = [VariableState::FreeBounded, VariableState::FreeBounded];

    let (xcp, c) = run_cauchy(
        &mut search,
        &bfgs,
        &bounds,
        &x,
        &g,
        scalar(2.0_f64.sqrt()),
        &mut state,
    );

    // Both breakpoints are computed by identical operations and are therefore
    // bitwise equal. The initial stationary point t*=4 lies beyond them.
    //
    // After the first activation, the second equal breakpoint is processed in
    // a zero-length interval. No additional displacement or c update results
    // from that zero-length interval.
    assert_cauchy_slice_close(&xcp, &[scalar(1.0), scalar(1.0)]);
    assert!(c.is_empty());

    assert_eq!(
        state,
        [VariableState::AtUpperBound, VariableState::AtUpperBound]
    );
    assert_cauchy_slice_close(search.direction(), &[scalar(0.0), scalar(0.0)]);
    assert_eq!(search.breakpoint_heap_len(), 0);

    // Re-activating an already activated coordinate would also violate the
    // nonzero-direction debug assertion in activate_variable().
}

#[test]
fn g11_unbounded_direction_continues_after_finite_breakpoints_are_exhausted() {
    let x = [scalar(0.0), scalar(0.0)];
    let g = [scalar(-1.0), scalar(-1.0)];
    let bounds = [Bound::upper(scalar(1.0)), Bound::unbounded()];
    let theta = scalar(0.5);

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, 2);
    bfgs.set_theta_for_test(theta);

    let mut search = CauchySearch::new(2, 1);
    let mut state = [VariableState::FreeBounded, VariableState::FreeUnbounded];

    let (xcp, c) = run_cauchy(
        &mut search,
        &bfgs,
        &bounds,
        &x,
        &g,
        scalar(2.0_f64.sqrt()),
        &mut state,
    );

    // Coordinate 0 is fixed at t=1. Since coordinate 1 is completely
    // unbounded, path_bounded=false prevents the empty heap from causing an
    // early return.
    //
    // The remaining direction reaches its stationary point at final t=2.
    assert_cauchy_slice_close(&xcp, &[scalar(1.0), scalar(2.0)]);
    assert!(c.is_empty());

    assert_eq!(
        state,
        [VariableState::AtUpperBound, VariableState::FreeUnbounded]
    );
    assert_cauchy_slice_close(search.direction(), &[scalar(0.0), scalar(1.0)]);
    assert_eq!(search.breakpoint_heap_len(), 0);
}

#[test]
fn g12_mixed_fixed_zero_gradient_outward_and_moving_variables() {
    // Coordinate 0: fixed, with nonzero gradient to verify it cannot move.
    // Coordinate 1: interior bounded coordinate with zero gradient.
    // Coordinate 2: at its lower bound with g>0, so -g points outward.
    // Coordinate 3: completely unbounded with nonzero gradient.
    let x = [scalar(0.0), scalar(0.25), scalar(0.0), scalar(0.5)];
    let g = [scalar(-3.0), scalar(0.0), scalar(1.0), scalar(-2.0)];
    let bounds = [
        Bound::both(scalar(0.0), scalar(0.0)),
        Bound::both(scalar(-1.0), scalar(1.0)),
        Bound::both(scalar(0.0), scalar(2.0)),
        Bound::unbounded(),
    ];
    let theta = scalar(2.0);

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, 4);
    bfgs.set_theta_for_test(theta);

    let mut search = CauchySearch::new(4, 1);
    let mut state = [
        VariableState::Fixed,
        VariableState::FreeBounded,
        VariableState::FreeBounded,
        VariableState::FreeUnbounded,
    ];

    // Only coordinate 3 contributes to the projected gradient norm.
    let (xcp, c) = run_cauchy(&mut search, &bfgs, &bounds, &x, &g, scalar(2.0), &mut state);

    // Coordinate 3 has d=2 and t*=1/theta=1/2, hence:
    // xcp[3] = 0.5 + 0.5*2 = 1.5.
    assert_cauchy_slice_close(&xcp, &[scalar(0.0), scalar(0.25), scalar(0.0), scalar(1.5)]);
    assert!(c.is_empty());

    assert_eq!(
        state,
        [
            VariableState::Fixed,
            VariableState::FreeZeroGradient,
            VariableState::AtLowerBound,
            VariableState::FreeUnbounded,
        ]
    );

    assert_cauchy_slice_close(
        search.direction(),
        &[scalar(0.0), scalar(0.0), scalar(0.0), scalar(2.0)],
    );

    // None of these coordinates generates a finite breakpoint.
    assert_eq!(search.breakpoint_heap_len(), 0);
    assert!(xcp.iter().all(|value| value.is_finite()));
}

#[test]
fn g13_correction_multiple_breakpoints_stop_in_middle_segment() {
    // B = [[1.5, -0.5, 0],
    //      [-0.5, 0.5, 0],
    //      [0,    0,   1]]
    let s = [scalar(1.0), scalar(1.0), scalar(0.0)];
    let y = [scalar(1.0), scalar(0.0), scalar(0.0)];

    let (bfgs, w, b) = one_pair_spd_model(&s, &y);

    let x = vec![scalar(0.0); 3];
    let g = [scalar(-1.0), scalar(-1.0), scalar(-4.0)];
    let upper = [Some(scalar(0.5)), Some(scalar(0.75)), Some(scalar(10.0))];
    let bounds = upper_bound_constraints(&upper);
    let reference = dense_upper_bound_cauchy_reference(&b, &g, &upper);

    let mut search = CauchySearch::new(3, 1);
    let mut state = upper_bound_states(&upper);

    let (xcp, c) = run_cauchy(
        &mut search,
        &bfgs,
        &bounds,
        &x,
        &g,
        projected_norm(&g),
        &mut state,
    );

    // Dense segment calculations give:
    //
    // 1. Coordinate 0 activates at t=0.5.
    // 2. Coordinate 1 activates at t=0.75.
    // 3. The remaining direction stops at t=1.0, before breakpoint 10.
    let expected_xcp = [scalar(0.5), scalar(0.75), scalar(4.0)];
    let expected_c = [scalar(0.5), scalar(1.25)];

    assert_cauchy_slice_close(&reference.xcp, &expected_xcp);
    assert_cauchy_slice_close(&xcp, &reference.xcp);
    assert_cauchy_slice_close(&xcp, &expected_xcp);

    assert_eq!(
        state,
        [
            VariableState::AtUpperBound,
            VariableState::AtUpperBound,
            VariableState::FreeBounded,
        ]
    );
    assert_eq!(state.as_slice(), reference.state.as_slice());

    assert_cauchy_slice_close(search.direction(), &reference.direction);
    assert_cauchy_slice_close(search.direction(), &[scalar(0.0), scalar(0.0), scalar(4.0)]);

    // c = W^T*(xcp-x), with x=0.
    assert_cauchy_slice_close(&c, &expected_c);
    assert_cauchy_slice_close(&c, &dense_w_transpose(&w, &xcp));

    // Coordinate 2 remains pending.
    assert_eq!(search.breakpoint_heap_len(), 1);
}

#[test]
fn g14_correction_all_bounded_path_returns_at_final_kink() {
    // B = [[1.5, -0.5], [-0.5, 0.5]].
    let s = [scalar(1.0), scalar(1.0)];
    let y = [scalar(1.0), scalar(0.0)];

    let (bfgs, w, b) = one_pair_spd_model(&s, &y);

    let x = vec![scalar(0.0); 2];
    let g = [scalar(-1.0), scalar(-1.0)];
    let upper = [Some(scalar(0.25)), Some(scalar(0.5))];
    let bounds = upper_bound_constraints(&upper);
    let reference = dense_upper_bound_cauchy_reference(&b, &g, &upper);

    let mut search = CauchySearch::new(2, 1);
    let mut state = upper_bound_states(&upper);

    let (xcp, c) = run_cauchy(
        &mut search,
        &bfgs,
        &bounds,
        &x,
        &g,
        projected_norm(&g),
        &mut state,
    );

    // The initial stationary offset is 2, beyond the first breakpoint 0.25.
    // After the first activation, the next stationary offset is also 2,
    // beyond the remaining interval width 0.25. Both bounds are crossed.
    let expected_xcp = [scalar(0.25), scalar(0.5)];
    let expected_c = [scalar(0.25), scalar(0.75)];

    assert_cauchy_slice_close(&reference.xcp, &expected_xcp);
    assert_cauchy_slice_close(&xcp, &reference.xcp);
    assert_cauchy_slice_close(&xcp, &expected_xcp);

    assert_eq!(state, [VariableState::AtUpperBound; 2]);
    assert_eq!(state.as_slice(), reference.state.as_slice());

    // Early return preserves the bounds and clears both directions.
    assert_cauchy_slice_close(search.direction(), &[scalar(0.0), scalar(0.0)]);
    assert_eq!(search.breakpoint_heap_len(), 0);

    // No additional final displacement is needed, but c must already include
    // the full path displacement.
    assert_cauchy_slice_close(&c, &expected_c);
    assert_cauchy_slice_close(&c, &dense_w_transpose(&w, &xcp));
}

#[test]
fn g15_correction_equal_breakpoints_use_zero_length_interval_updates() {
    // B = [[1.5, -0.5, 0],
    //      [-0.5, 0.5, 0],
    //      [0,    0,   1]]
    let s = [scalar(1.0), scalar(1.0), scalar(0.0)];
    let y = [scalar(1.0), scalar(0.0), scalar(0.0)];

    let (bfgs, w, b) = one_pair_spd_model(&s, &y);

    let x = vec![scalar(0.0); 3];
    let g = [scalar(-1.0), scalar(-1.0), scalar(-1.0)];
    let upper = [Some(scalar(0.25)), Some(scalar(0.25)), Some(scalar(10.0))];
    let bounds = upper_bound_constraints(&upper);
    let reference = dense_upper_bound_cauchy_reference(&b, &g, &upper);

    let mut search = CauchySearch::new(3, 1);
    let mut state = upper_bound_states(&upper);

    let (xcp, c) = run_cauchy(
        &mut search,
        &bfgs,
        &bounds,
        &x,
        &g,
        projected_norm(&g),
        &mut state,
    );

    // The first two breakpoints are bitwise identical at t=0.25.
    //
    // After the first activation, the second coordinate is processed through
    // a zero-length interval. That interval does not increase c. After both
    // activations, dense-B derivatives give:
    //
    // fp=-0.75, fpp=1, delta_min=0.75.
    //
    // Therefore final t=0.25+0.75=1.0.
    let expected_xcp = [scalar(0.25), scalar(0.25), scalar(1.0)];
    let expected_c = [scalar(0.25), scalar(0.5)];

    assert_cauchy_slice_close(&reference.xcp, &expected_xcp);
    assert_cauchy_slice_close(&xcp, &reference.xcp);
    assert_cauchy_slice_close(&xcp, &expected_xcp);

    assert_eq!(
        state,
        [
            VariableState::AtUpperBound,
            VariableState::AtUpperBound,
            VariableState::FreeBounded,
        ]
    );
    assert_eq!(state.as_slice(), reference.state.as_slice());

    assert_cauchy_slice_close(search.direction(), &[scalar(0.0), scalar(0.0), scalar(1.0)]);
    assert_cauchy_slice_close(search.direction(), &reference.direction);

    assert_cauchy_slice_close(&c, &expected_c);
    assert_cauchy_slice_close(&c, &dense_w_transpose(&w, &xcp));

    // The third breakpoint remains pending.
    assert_eq!(search.breakpoint_heap_len(), 1);
}

#[test]
fn g16_correction_unbounded_tail_uses_post_activation_model() {
    // B = [[1.5, -0.5], [-0.5, 0.5]].
    let s = [scalar(1.0), scalar(1.0)];
    let y = [scalar(1.0), scalar(0.0)];

    let (bfgs, w, b) = one_pair_spd_model(&s, &y);

    let x = vec![scalar(0.0); 2];
    let g = [scalar(-1.0), scalar(-1.0)];
    let upper = [Some(scalar(0.25)), None];
    let bounds = upper_bound_constraints(&upper);
    let reference = dense_upper_bound_cauchy_reference(&b, &g, &upper);

    let mut search = CauchySearch::new(2, 1);
    let mut state = upper_bound_states(&upper);

    let (xcp, c) = run_cauchy(
        &mut search,
        &bfgs,
        &bounds,
        &x,
        &g,
        projected_norm(&g),
        &mut state,
    );

    // Coordinate 0 activates at t=0.25. The heap becomes empty, but the
    // unbounded coordinate prevents an early return.
    //
    // With d=[0,1], dense-B derivatives on the tail are:
    //
    // fp=-1, fpp=0.5, delta_min=2.
    //
    // Hence final t=0.25+2=2.25.
    let expected_xcp = [scalar(0.25), scalar(2.25)];
    let expected_c = [scalar(0.25), scalar(2.5)];

    assert_cauchy_slice_close(&reference.xcp, &expected_xcp);
    assert_cauchy_slice_close(&xcp, &reference.xcp);
    assert_cauchy_slice_close(&xcp, &expected_xcp);

    assert_eq!(
        state,
        [VariableState::AtUpperBound, VariableState::FreeUnbounded]
    );
    assert_eq!(state.as_slice(), reference.state.as_slice());

    assert_cauchy_slice_close(search.direction(), &[scalar(0.0), scalar(1.0)]);
    assert_cauchy_slice_close(search.direction(), &reference.direction);
    assert_eq!(search.breakpoint_heap_len(), 0);

    // This also verifies that the final c increment uses the post-activation p.
    assert_cauchy_slice_close(&c, &expected_c);
    assert_cauchy_slice_close(&c, &dense_w_transpose(&w, &xcp));
}

#[test]
fn g17_bfgs_rejects_invalid_curvature_before_mutating_history() {
    let s = [scalar(1.0), scalar(0.0)];
    let invalid_y = [
        [scalar(0.0), scalar(0.0)],
        [scalar(-1.0), scalar(0.0)],
        [ScalarType::NAN, scalar(0.0)],
    ];

    for y in invalid_y {
        let mut bfgs = LimitedMemBfgsMat::<true>::new(1, 2);

        assert_eq!(
            bfgs.add_correction(&s, &y),
            Err(LbfgsError::InvalidCurvature)
        );

        // Validation must happen before committing the correction pair.
        assert_eq!(bfgs.num_corrections(), 0);
        assert_cauchy_close(bfgs.theta(), scalar(1.0));
    }
}

/// Compare against the standalone Fortran reference in `ref/Cauchy.f`.
///
/// The fixture has B = theta*I (col=ncorr=0) and theta=1/2. Its three
/// breakpoints are 1/2, 3/4 and 3. The first two coordinates reach their
/// upper/lower bounds respectively. The search then stops in the middle
/// segment at t=2, before coordinate 2 reaches its upper bound. Coordinate
/// 3 is completely unbounded and coordinate 4 is fixed.
///
/// Regenerate the golden output from the repository root with:
///
/// ```text
/// gfortran -O0 -o cauchy_ref ref/Cauchy.f
/// ./cauchy_ref
/// ```
///
/// The reference run reports info=0 and nseg=3, with
/// xcp=[0.5,-0.75,2,2,2], d=[0,0,1,1,0], and
/// iwhere=[2,1,0,-1,3].
#[test]
fn g18_fortran_cauchy_golden_mixed_bounds_and_intermediate_stop() {
    let x = [
        scalar(0.0),
        scalar(0.0),
        scalar(0.0),
        scalar(0.0),
        scalar(2.0),
    ];
    let g = [
        scalar(-1.0),
        scalar(1.0),
        scalar(-1.0),
        scalar(-1.0),
        scalar(7.0),
    ];

    // Fortran nbd=[3,1,3,0,2] respectively means upper only, lower only,
    // upper only, unbounded, and l=u fixed.
    let bounds = [
        Bound::upper(scalar(0.5)),
        Bound::lower(scalar(-0.75)),
        Bound::upper(scalar(3.0)),
        Bound::unbounded(),
        Bound::both(scalar(2.0), scalar(2.0)),
    ];

    let mut bfgs = LimitedMemBfgsMat::<true>::new(1, x.len());
    bfgs.set_theta_for_test(scalar(0.5));
    assert_eq!(bfgs.num_corrections(), 0);

    let mut search = CauchySearch::new(x.len(), 1);
    let mut state = [
        VariableState::FreeBounded,
        VariableState::FreeBounded,
        VariableState::FreeBounded,
        VariableState::FreeUnbounded,
        VariableState::Fixed,
    ];

    // The Fortran driver obtains this value with projgr: it is the infinity
    // norm of the projected gradient, not the Euclidean norm of g.
    let (xcp, c) = run_cauchy(&mut search, &bfgs, &bounds, &x, &g, scalar(1.0), &mut state);

    // Golden output from ref/Cauchy.f (same double-precision input data).
    let expected_xcp = [
        scalar(0.5),
        scalar(-0.75),
        scalar(2.0),
        scalar(2.0),
        scalar(2.0),
    ];
    let expected_direction = [
        scalar(0.0),
        scalar(0.0),
        scalar(1.0),
        scalar(1.0),
        scalar(0.0),
    ];

    assert_cauchy_slice_close(&xcp, &expected_xcp);
    assert_cauchy_slice_close(search.direction(), &expected_direction);

    // Fortran iwhere=[2,1,0,-1,3].
    assert_eq!(
        state,
        [
            VariableState::AtUpperBound,
            VariableState::AtLowerBound,
            VariableState::FreeBounded,
            VariableState::FreeUnbounded,
            VariableState::Fixed,
        ]
    );

    // col=0 => c has length zero. Coordinate 2's breakpoint at t=3 remains
    // pending because the GCP is found at t=2.
    assert!(c.is_empty());
    assert_eq!(search.breakpoint_heap_len(), 1);

    // Independent sanity checks for the fixture's piecewise geometry.
    for (index, bound) in bounds.iter().enumerate() {
        if let Some(lower) = bound.lower {
            assert!(xcp[index] >= lower);
        }
        if let Some(upper) = bound.upper {
            assert!(xcp[index] <= upper);
        }
        assert!(xcp[index].is_finite());
    }
}
