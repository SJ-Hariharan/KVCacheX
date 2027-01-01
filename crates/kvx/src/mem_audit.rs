//! Exact byte-accurate heap allocator instrumentation for measuring actual memory consumption
//! per cached token (metadata + KV buffers + allocator overhead) with zero external dependencies.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Thin counting wrapper around [`System`] tracking exact live and peak Rust heap bytes.
pub struct CountingAlloc;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_add(n: usize) {
    let cur = LIVE_BYTES.fetch_add(n, Ordering::Relaxed) + n;
    let mut peak = PEAK_BYTES.load(Ordering::Relaxed);
    while cur > peak {
        match PEAK_BYTES.compare_exchange_weak(peak, cur, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => peak = actual,
        }
    }
}

#[inline]
fn record_sub(n: usize) {
    LIVE_BYTES.fetch_sub(n, Ordering::Relaxed);
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            record_add(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(layout);
        if !p.is_null() {
            record_add(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_sub(layout.size());
        System.dealloc(ptr, layout);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() {
            if new_size >= layout.size() {
                record_add(new_size - layout.size());
            } else {
                record_sub(layout.size() - new_size);
            }
        }
        p
    }
}

/// Current live Rust heap bytes tracked by [`CountingAlloc`].
#[inline]
pub fn live_bytes() -> usize {
    LIVE_BYTES.load(Ordering::SeqCst)
}

/// Resets peak tracking to current live bytes.
#[inline]
pub fn reset_peak() {
    PEAK_BYTES.store(LIVE_BYTES.load(Ordering::SeqCst), Ordering::SeqCst);
}

/// Peak live Rust heap bytes since the last [`reset_peak`].
#[inline]
pub fn peak_bytes() -> usize {
    PEAK_BYTES.load(Ordering::SeqCst)
}
