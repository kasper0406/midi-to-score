//! Native C ABI for iOS / Swift (`XCFramework`) integration.
//!
//! Strictly depends only on `score-domain`, `score-engine`, and `serde_json`
//! (never `pyo3`, `numpy`, or `score-baseline`).

#![allow(non_camel_case_types)]

use std::ffi::{c_void, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use score_domain::RuntimeConfig;
use score_engine::Engine;

pub const MTS_ABI_VERSION: u32 = 1;

pub const MTS_DTYPE_F32: u32 = 1;
pub const MTS_DTYPE_F64: u32 = 2;
pub const MTS_DTYPE_I32: u32 = 3;
pub const MTS_DTYPE_I64: u32 = 4;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MTS_Status {
    Ok = 0,
    InvalidArgument = 1,
    ConfigError = 2,
    NullPointer = 3,
    InternalPanic = -1,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_TensorView {
    pub data: *const c_void,
    pub byte_length: u64,
    pub dtype: u32,
    pub rank: u32,
    pub shape: [u64; 4],
    pub strides: [u64; 4],
}

impl Default for MTS_TensorView {
    fn default() -> Self {
        Self {
            data: ptr::null(),
            byte_length: 0,
            dtype: 0,
            rank: 0,
            shape: [0; 4],
            strides: [0; 4],
        }
    }
}

pub struct MTS_Engine {
    engine: Engine,
    last_error: Option<CString>,
}

pub struct MTS_Buffer {
    data: Vec<f32>,
    dtype: u32,
    rank: u32,
    shape: [u64; 4],
    strides: [u64; 4],
}

fn guard_ffi<F>(f: F) -> i32
where
    F: FnOnce() -> i32,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => MTS_Status::InternalPanic as i32,
    }
}

#[no_mangle]
pub extern "C" fn mts_abi_version() -> u32 {
    MTS_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn mts_engine_create(config_json: *const c_char, out_engine: *mut *mut MTS_Engine) -> i32 {
    guard_ffi(|| {
        if out_engine.is_null() {
            return MTS_Status::NullPointer as i32;
        }
        unsafe {
            *out_engine = ptr::null_mut();
        }
        let cfg = if config_json.is_null() {
            RuntimeConfig::default()
        } else {
            let c_str = unsafe { std::ffi::CStr::from_ptr(config_json) };
            let Ok(text) = c_str.to_str() else {
                return MTS_Status::InvalidArgument as i32;
            };
            if text.trim().is_empty() {
                RuntimeConfig::default()
            } else {
                let Ok(parsed) = serde_json::from_str::<RuntimeConfig>(text) else {
                    return MTS_Status::ConfigError as i32;
                };
                parsed
            }
        };
        let boxed = Box::new(MTS_Engine {
            engine: Engine::new(cfg),
            last_error: None,
        });
        unsafe {
            *out_engine = Box::into_raw(boxed);
        }
        MTS_Status::Ok as i32
    })
}

/// # Safety
/// `engine` must be null or a pointer returned by `mts_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mts_engine_destroy(engine: *mut MTS_Engine) {
    if !engine.is_null() {
        drop(unsafe { Box::from_raw(engine) });
    }
}

/// # Safety
/// `engine` must be a valid pointer returned by `mts_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mts_engine_schema_version(engine: *const MTS_Engine) -> u32 {
    if engine.is_null() {
        return 0;
    }
    unsafe { &*engine }.engine.schema_version()
}

/// # Safety
/// `engine` must be null or a valid pointer returned by `mts_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mts_engine_last_error(engine: *const MTS_Engine) -> *const c_char {
    if engine.is_null() {
        return ptr::null();
    }
    match &unsafe { &*engine }.last_error {
        Some(cstr) => cstr.as_ptr(),
        None => ptr::null(),
    }
}

/// Allocate an aligned f32 tensor buffer owned by Rust for zero-copy `MLMultiArray` leasing.
///
/// # Safety
/// `shape` must point to `rank` valid elements (`1 <= rank <= 4`), and `out_buf` must be writable.
#[no_mangle]
pub unsafe extern "C" fn mts_buffer_alloc_f32(
    rank: u32,
    shape: *const u64,
    out_buf: *mut *mut MTS_Buffer,
) -> i32 {
    guard_ffi(|| {
        if out_buf.is_null() || shape.is_null() || rank == 0 || rank > 4 {
            return MTS_Status::InvalidArgument as i32;
        }
        unsafe {
            *out_buf = ptr::null_mut();
        }
        let dims = unsafe { std::slice::from_raw_parts(shape, rank as usize) };
        let mut total_elems: usize = 1;
        let mut shape_arr = [0u64; 4];
        for (i, &d) in dims.iter().enumerate() {
            let Some(next) = total_elems.checked_mul(d as usize) else {
                return MTS_Status::InvalidArgument as i32;
            };
            total_elems = next;
            shape_arr[i] = d;
        }
        let Some(byte_len) = total_elems.checked_mul(std::mem::size_of::<f32>()) else {
            return MTS_Status::InvalidArgument as i32;
        };
        if byte_len > isize::MAX as usize {
            return MTS_Status::InvalidArgument as i32;
        }
        let mut strides_arr = [0u64; 4];
        let mut stride: u64 = 1;
        for i in (0..rank as usize).rev() {
            strides_arr[i] = stride;
            stride = stride.saturating_mul(shape_arr[i]);
        }
        let boxed = Box::new(MTS_Buffer {
            data: vec![0.0f32; total_elems],
            dtype: MTS_DTYPE_F32,
            rank,
            shape: shape_arr,
            strides: strides_arr,
        });
        unsafe {
            *out_buf = Box::into_raw(boxed);
        }
        MTS_Status::Ok as i32
    })
}

/// Return a borrowed view onto `buf`; valid until `mts_buffer_release(buf)`.
///
/// # Safety
/// `buf` and `out_view` must be non-null valid pointers.
#[no_mangle]
pub unsafe extern "C" fn mts_buffer_view(buf: *const MTS_Buffer, out_view: *mut MTS_TensorView) -> i32 {
    guard_ffi(|| {
        if buf.is_null() || out_view.is_null() {
            return MTS_Status::NullPointer as i32;
        }
        let b = unsafe { &*buf };
        unsafe {
            *out_view = MTS_TensorView {
                data: if b.data.is_empty() {
                    ptr::null()
                } else {
                    b.data.as_ptr() as *const c_void
                },
                byte_length: (b.data.len() * std::mem::size_of::<f32>()) as u64,
                dtype: b.dtype,
                rank: b.rank,
                shape: b.shape,
                strides: b.strides,
            };
        }
        MTS_Status::Ok as i32
    })
}

/// # Safety
/// `buf` must be null or a pointer returned by `mts_buffer_alloc_f32`.
#[no_mangle]
pub unsafe extern "C" fn mts_buffer_release(buf: *mut MTS_Buffer) {
    if !buf.is_null() {
        drop(unsafe { Box::from_raw(buf) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_skeleton_roundtrip_and_null_guards() {
        assert_eq!(mts_abi_version(), 1);
        assert_eq!(
            mts_engine_create(ptr::null(), ptr::null_mut()),
            MTS_Status::NullPointer as i32
        );

        let mut eng: *mut MTS_Engine = ptr::null_mut();
        assert_eq!(
            mts_engine_create(ptr::null(), &mut eng),
            MTS_Status::Ok as i32
        );
        assert!(!eng.is_null());
        unsafe {
            assert_eq!(mts_engine_schema_version(eng), RuntimeConfig::default().schema_version);
            assert!(mts_engine_last_error(eng).is_null());
            mts_engine_destroy(eng);
        }

        let mut buf: *mut MTS_Buffer = ptr::null_mut();
        let shape = [1u64, 512, 64];
        unsafe {
            assert_eq!(
                mts_buffer_alloc_f32(3, shape.as_ptr(), &mut buf),
                MTS_Status::Ok as i32
            );
            let mut view = MTS_TensorView::default();
            assert_eq!(mts_buffer_view(buf, &mut view), MTS_Status::Ok as i32);
            assert!(!view.data.is_null());
            assert_eq!((view.data as usize) % std::mem::align_of::<f32>(), 0);
            assert_eq!(view.byte_length, 1 * 512 * 64 * 4);
            assert_eq!(view.rank, 3);
            assert_eq!(view.strides, [512 * 64, 64, 1, 0]);
            mts_buffer_release(buf);
            assert_eq!(mts_buffer_view(ptr::null(), &mut view), MTS_Status::NullPointer as i32);
        }
    }
}
