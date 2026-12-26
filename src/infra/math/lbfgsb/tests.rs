use std::cmp::Ordering;

use super::breakpoint_min_heap::BreakpointMinHeap;
use crate::shared::numeric::ScalarType;

fn scalar(value: f64) -> ScalarType {
    value as ScalarType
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

    // Peeking the first minimum must not build the heap.
    assert!(!heap.is_heap_initialized());
    assert_eq!(heap.len(), 3);

    let popped = heap.pop_min().unwrap();
    assert_eq!(popped.coord(), 1);
    assert_eq!(popped.value(), scalar(1.0));

    // Entries remain, so the first extraction triggers heap construction.
    assert!(heap.is_heap_initialized());
    assert_eq!(heap.len(), 2);
}

#[test]
fn breakpoint_heap_pops_in_nondecreasing_order() {
    let values = [4.0, 1.0, 3.0, 1.0, 2.0, 8.0, 0.5, 2.0, 7.0, 6.0, 5.0];

    let mut heap = BreakpointMinHeap::new(values.len());

    for (coord, &value) in values.iter().enumerate() {
        heap.push(coord, scalar(value));
    }

    let mut previous = None;
    let mut popped_coords = Vec::new();

    while let Some(breakpoint) = heap.pop_min() {
        if let Some(previous_value) = previous {
            assert!(
                breakpoint.value().total_cmp(&previous_value) != Ordering::Less,
                "breakpoint values must be extracted in nondecreasing order"
            );
        }

        previous = Some(breakpoint.value());
        popped_coords.push(breakpoint.coord());
    }

    assert!(heap.is_empty());
    assert_eq!(heap.len(), 0);
    assert!(heap.peek_min().is_none());
    assert_eq!(heap.pop_min().map(|bp| bp.coord()), None);

    popped_coords.sort_unstable();
    assert_eq!(
        popped_coords,
        (0..values.len()).collect::<Vec<usize>>(),
        "every coordinate must be extracted exactly once"
    );
}

#[test]
fn breakpoint_heap_preserves_remaining_coordinates() {
    let mut heap = BreakpointMinHeap::new(4);

    heap.push(0, scalar(1.0));
    heap.push(1, scalar(4.0));
    heap.push(2, scalar(2.0));
    heap.push(3, scalar(3.0));

    let first = heap.pop_min().unwrap();
    assert_eq!(first.coord(), 0);

    let mut remaining: Vec<usize> = heap.pending_coords().collect();
    remaining.sort_unstable();

    assert_eq!(remaining, vec![1, 2, 3]);
    assert_eq!(heap.pending_coords().count(), heap.len());
}

#[test]
fn breakpoint_heap_handles_a_single_entry_without_heapify() {
    let mut heap = BreakpointMinHeap::new(1);

    heap.push(0, scalar(2.0));

    assert!(!heap.is_heap_initialized());

    let breakpoint = heap.pop_min().unwrap();
    assert_eq!(breakpoint.coord(), 0);
    assert_eq!(breakpoint.value(), scalar(2.0));

    assert!(heap.is_empty());
    assert!(!heap.is_heap_initialized());
    assert_eq!(heap.pending_coords().count(), 0);
}

#[test]
fn breakpoint_heap_clear_resets_lazy_state_and_reuses_storage() {
    let mut heap = BreakpointMinHeap::new(3);

    heap.push(0, scalar(1.0));
    heap.push(1, scalar(3.0));
    heap.push(2, scalar(2.0));

    let first = heap.pop_min().unwrap();
    assert_eq!(first.coord(), 0);
    assert!(heap.is_heap_initialized());

    heap.clear();

    assert_eq!(heap.len(), 0);
    assert!(heap.is_empty());
    assert!(heap.peek_min().is_none());
    assert!(!heap.is_heap_initialized());
    assert_eq!(heap.pending_coords().count(), 0);

    // Stale values and heap state from the previous search must not affect
    // the next search.
    heap.push(0, scalar(5.0));
    heap.push(1, scalar(4.0));
    heap.push(2, scalar(6.0));

    let first = heap.peek_min().unwrap();
    assert_eq!(first.coord(), 1);
    assert_eq!(first.value(), scalar(4.0));
    assert!(!heap.is_heap_initialized());
}
