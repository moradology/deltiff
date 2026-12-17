use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Zero-allocation verifier
// ---------------------------------------------------------------------------

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `System` while incrementing an atomic counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        // SAFETY: forwarded to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Run `rounds` timed executions with an optional un-timed `setup(&mut state)` before each round.
/// Asserts 0 heap allocations inside every timed execution and returns the median duration.
pub(super) fn measure_with_setup<T, R, S: FnMut(&mut T), F: FnMut(&mut T) -> R>(
    rounds: usize,
    state: &mut T,
    mut setup: S,
    mut f: F,
) -> Duration {
    // Warmup
    setup(state);
    let _ = black_box(f(state));

    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        setup(state);
        let before = ALLOC_COUNT.load(Ordering::Relaxed);
        let t0 = Instant::now();
        let acc = black_box(f(state));
        let dt = t0.elapsed();
        let after = ALLOC_COUNT.load(Ordering::Relaxed);
        black_box(acc);
        assert_eq!(
            after - before,
            0,
            "hot loop performed {} heap allocations (expected 0)",
            after - before
        );
        samples.push(dt);
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}

pub(super) fn gib_per_sec(bytes: usize, dt: Duration) -> f64 {
    let secs = dt.as_secs_f64();
    if secs == 0.0 {
        return 0.0;
    }
    (bytes as f64) / (1024.0 * 1024.0 * 1024.0) / secs
}
