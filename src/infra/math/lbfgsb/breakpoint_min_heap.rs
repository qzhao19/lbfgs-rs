use std::cmp::Ordering;

use crate::shared::numeric::ScalarType;

/// A breakpoint on the projected-gradient path.
#[derive(Debug, Copy, Clone)]
pub(crate) struct Breakpoint {
    coord: usize,
    value: ScalarType,
}

impl Breakpoint {
    #[inline]
    pub(crate) fn coord(&self) -> usize {
        self.coord
    }

    #[inline]
    pub(crate) fn value(&self) -> ScalarType {
        self.value
    }
}

#[derive(Debug)]
pub(crate) struct BreakpointMinHeap {
    /// Breakpoint values indexed by original variable coordinate
    values_by_coord: Vec<ScalarType>,

    /// Coordinates with finite breakpoints
    indices: Vec<usize>,

    /// Number of unprocessed entries in `indices`
    heap_len: usize,

    /// Position of the first minimum before heap construction
    first_min_pos: Option<usize>,

    /// Whether the active prefix currently forms a min-heap
    heap_initialized: bool,
}

impl BreakpointMinHeap {
    /// Create an empty heap
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            values_by_coord: vec![0.0; dim],
            indices: Vec::with_capacity(dim),
            heap_len: 0,
            first_min_pos: None,
            heap_initialized: false,
        }
    }

    /// Remove all entries
    pub(crate) fn clear(&mut self) {
        self.indices.clear();
        self.heap_len = 0;
        self.first_min_pos = None;
        self.heap_initialized = false;
    }

    /// Insert a finite breakpoint without maintaining the heap property
    pub(crate) fn push(&mut self, coord: usize, value: ScalarType) {
        debug_assert!(
            coord < self.values_by_coord.len(),
            "breakpoint coordinate {} exceeds dimension {}",
            coord,
            self.values_by_coord.len()
        );
        debug_assert_eq!(
            self.heap_len,
            self.indices.len(),
            "all breakpoints must be pushed before the first extraction"
        );
        debug_assert!(
            !self.heap_initialized,
            "cannot push into an active breakpoint heap; call clear first"
        );

        let new_pos = self.indices.len();

        let should_update_first_min = match self.first_min_pos {
            None => true,
            Some(min_pos) => {
                let min_value = self.values_by_coord[self.indices[min_pos]];
                value.total_cmp(&min_value) == Ordering::Less
            }
        };

        self.values_by_coord[coord] = value;
        self.indices.push(coord);
        self.heap_len += 1;

        if should_update_first_min {
            self.first_min_pos = Some(new_pos);
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.heap_len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.heap_len == 0
    }

    /// Return the current minimum without removing it
    pub(crate) fn peek_min(&self) -> Option<Breakpoint> {
        if self.heap_len == 0 {
            return None;
        }

        let pos = if self.heap_initialized {
            0
        } else {
            self.first_min_pos
                .expect("a nonempty, uninitialized breakpoint set must have a first minimum")
        };

        let coord = self.indices[pos];

        Some(Breakpoint {
            coord,
            value: self.values_by_coord[coord],
        })
    }

    /// Extract and return the current minimum breakpoint
    pub(crate) fn pop_min(&mut self) -> Option<Breakpoint> {
        let bkpt = self.peek_min()?;

        if self.heap_initialized {
            self.pop_heap_min();
        } else {
            self.pop_first_min();
        }

        Some(bkpt)
    }

    pub(crate) fn pending_coords(&self) -> impl Iterator<Item = usize> + '_ {
        self.indices[..self.heap_len].iter().copied()
    }

    #[cfg(test)]
    pub(crate) fn is_heap_initialized(&self) -> bool {
        self.heap_initialized
    }

    fn pop_first_min(&mut self) {
        debug_assert!(
            self.heap_len > 0,
            "cannot extract from an empty breakpoint set"
        );
        debug_assert!(
            !self.heap_initialized,
            "the first-minimum extraction path requires an unsorted prefix"
        );

        let min_pos = self
            .first_min_pos
            .take()
            .expect("first minimum must exist before the first extraction");

        let last = self.heap_len - 1;

        self.indices.swap(min_pos, last);
        self.heap_len = last;

        if self.heap_len > 0 {
            // Bottom-up heap construction
            for root in (0..self.heap_len / 2).rev() {
                self.sift_down(root);
            }
            self.heap_initialized = true;
        }
    }

    fn pop_heap_min(&mut self) {
        debug_assert!(
            self.heap_len > 0,
            "cannot pop from an empty breakpoint heap"
        );
        debug_assert!(
            self.heap_initialized,
            "heap extraction requires an initialized heap"
        );

        let last = self.heap_len - 1;

        self.indices.swap(0, last);
        self.heap_len = last;

        if self.heap_len > 0 {
            self.sift_down(0);
        }
    }

    fn sift_down(&mut self, mut root: usize) {
        loop {
            let left = 2 * root + 1;
            if left >= self.heap_len {
                break;
            }

            let right = left + 1;

            // Choose the child with the smaller breakpoint
            let child =
                if right < self.heap_len && self.compare_positions(right, left) == Ordering::Less {
                    right
                } else {
                    left
                };

            if self.compare_positions(root, child) != Ordering::Greater {
                break;
            }
            self.indices.swap(root, child);
            root = child;
        }
    }

    #[inline]
    fn compare_positions(&self, lhs: usize, rhs: usize) -> Ordering {
        let lhs_coord = self.indices[lhs];
        let rhs_coord = self.indices[rhs];

        self.values_by_coord[lhs_coord].total_cmp(&self.values_by_coord[rhs_coord])
    }
}
