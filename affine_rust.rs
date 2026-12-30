#![deny(unsafe_op_in_unsafe_fn)]
//! Complex128 affine updates with real weights. Each complex number occupies
//! two adjacent f64s, so the same loop can handle both components.

use std::mem::{align_of, size_of, MaybeUninit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

const ERR_NULL: i32 = 1;
const ERR_ALIGN: i32 = 2;
const ERR_OVERFLOW: i32 = 3;
const ERR_OVERLAP: i32 = 4;
const ERR_PANIC: i32 = 5;

fn checked_range(start: usize, count: usize) -> Result<std::ops::Range<usize>, i32> {
    let bytes = count.checked_mul(size_of::<f64>()).ok_or(ERR_OVERFLOW)?;
    if bytes > isize::MAX as usize {
        return Err(ERR_OVERFLOW);
    }
    if bytes != 0 {
        if start == 0 {
            return Err(ERR_NULL);
        }
        if start % align_of::<f64>() != 0 {
            return Err(ERR_ALIGN);
        }
    }
    Ok(start..start.checked_add(bytes).ok_or(ERR_OVERFLOW)?)
}

fn validate(base: usize, coeffs: usize, delta: usize, out: usize,
            nparams: usize, nnz: usize) -> Result<(usize, usize), i32> {
    let n = nnz.checked_mul(2).ok_or(ERR_OVERFLOW)?;
    let size = n.checked_mul(nparams).ok_or(ERR_OVERFLOW)?;
    let dest = checked_range(out, n)?;
    for src in [checked_range(base, n)?, checked_range(coeffs, size)?,
                checked_range(delta, nparams)?] {
        if !src.is_empty() && !dest.is_empty() && src.start < dest.end && dest.start < src.end {
            return Err(ERR_OVERLAP);
        }
    }
    Ok((n, size))
}

fn assemble(base: &[f64], coeffs: &[f64], weights: &[f64], out: &mut [MaybeUninit<f64>]) {
    let n = base.len();
    // Specialize the common small cases for contiguous vectorized loads.
    match weights {
        [a] => {
            for i in 0..n {
                out[i].write(base[i] + a * coeffs[i]);
            }
        }
        [a, b] => {
            let (x, y) = coeffs.split_at(n);
            for i in 0..n {
                out[i].write(base[i] + (a * x[i] + b * y[i]));
            }
        }
        _ => {
            for i in 0..n {
                let mut value = 0.0;
                for (weight, row) in weights.iter().zip(coeffs.chunks_exact(n)) {
                    value += weight * row[i];
                }
                out[i].write(base[i] + value);
            }
        }
    }
}

/// Fill a complex128 output buffer with base + delta @ coeffs.
///
/// # Safety
/// The caller guarantees live contiguous buffers for nnz complex values each
/// in base and out, nparams * nnz complex coefficients, and nparams real
/// weights. Inputs must remain immutable and out exclusively writable during
/// the call. Empty buffers may be null.
#[no_mangle]
pub unsafe extern "C" fn affine_assemble_complex128(
    base: *const f64, coeffs: *const f64, delta: *const f64, out: *mut f64,
    nparams: usize, nnz: usize,
) -> i32 {
    let (n, size) = match validate(base as usize, coeffs as usize, delta as usize,
                                   out as usize, nparams, nnz) {
        Err(status) => return status,
        Ok((0, _)) => return 0,
        Ok(lengths) => lengths,
    };
    // validate checked sizes, alignment, nulls and disjointness from out.
    // np.empty does not promise initialized output bytes.
    let base = unsafe { slice::from_raw_parts(base, n) };
    let dest = unsafe { slice::from_raw_parts_mut(out.cast::<MaybeUninit<f64>>(), n) };
    let (rows, weights): (&[f64], &[f64]) = if nparams == 0 {
        (&[], &[])
    } else {
        unsafe { (slice::from_raw_parts(coeffs, size), slice::from_raw_parts(delta, nparams)) }
    };
    match catch_unwind(AssertUnwindSafe(|| assemble(base, rows, weights, dest))) {
        Ok(()) => 0,
        Err(_) => ERR_PANIC,
    }
}
