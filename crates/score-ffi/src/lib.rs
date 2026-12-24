//! Native C ABI v1 for iOS / Swift (`XCFramework`) integration.
//!
//! Strictly depends only on `score-domain`, `score-engine`, `serde`, and `serde_json`
//! (never `pyo3`, `numpy`, or `score-baseline`).

#![allow(non_camel_case_types)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::Arc;

use score_domain::events::{NoteEvent, PedalInterval, TimeSignature};
use score_domain::grid::BeatGridV2;
use score_domain::locks::{
    ClefKind, KeyMode, LockKind, LockValue, NotationLock, NotationLockKind, UserOverrideLock,
};
use score_domain::score::Score;
use score_domain::vocabulary::{
    M1_STRIDE, M2_WINDOW_NOTES, NUM_DURATION_CLASSES, NUM_EVENT_CLASSES, NUM_IBI_BINS,
    NUM_IBI_BINS_55, NUM_ONSET_CLASSES, NUM_OTTAVA_CLASSES, NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
};
use score_domain::{OttavaRuntimeConfig, RuntimeConfig, ScoreError};
use score_engine::{
    clip_clef_ranges, clip_key_segments, get_simplify_config, ottava_config_from_runtime, parse_runtime_config_json,
    BeatLevelConfidence, CandidateRerankDiagnostic, ClefSegment, Engine, EngravingOptions, MeasureMapEntry,
    ModelKind, ModelOutputs, ModelRequest, NextAction, PipelineResult, RepeatConfig,
    RepeatMapPayload, RequestId, ResolvedNotationLock, RolledChordConfig, Session, SessionConfig, SessionMode,
};
use serde::{Deserialize, Serialize};

pub const MTS_ABI_VERSION: u32 = 1;
pub const MTS_MAX_TENSOR_RANK: u32 = 4;

pub const MTS_DTYPE_F32: u32 = 1;
pub const MTS_DTYPE_F64: u32 = 2;
pub const MTS_DTYPE_I32: u32 = 3;
pub const MTS_DTYPE_I64: u32 = 4;

pub const MTS_SESSION_MODE_FULL_SCORE: u32 = 0;
pub const MTS_SESSION_MODE_GRID_ONLY: u32 = 1;

pub const MTS_SIMPLIFY_NONE: u8 = 0;
pub const MTS_SIMPLIFY_CLEAN: u8 = 1;
pub const MTS_SIMPLIFY_EASY: u8 = 2;

pub const MTS_BEAT_METRE_AUTO: u8 = 0;
pub const MTS_BEAT_METRE_DISABLED: u8 = 1;
pub const MTS_BEAT_METRE_ENABLED: u8 = 2;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MTS_Status {
    Ok = 0,
    InvalidArgument = 1,
    ConfigError = 2,
    NullPointer = 3,
    StateError = 4,
    Cancelled = 5,
    InternalPanic = -1,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MTS_ModelKind {
    Model1 = 1,
    BeatMetre = 2,
    Model2Pass1 = 3,
    Model2Pass2 = 4,
    Model1Long = 5,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MTS_NextActionKind {
    RunModel = 1,
    Done = 2,
    Cancelled = 3,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MTS_LockKind {
    Downbeat = 1,
    Beat = 2,
    Grouping = 3,
    TempoScale = 4,
    WrittenTs = 5,
    KeyMajor = 6,
    KeyMinor = 7,
    ClefTreble = 8,
    ClefBass = 9,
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

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_InputTensor {
    pub name: *const c_char,
    pub view: MTS_TensorView,
    pub buffer: *mut MTS_Buffer,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_NamedTensorView {
    pub name: *const c_char,
    pub view: MTS_TensorView,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_ModelRequest {
    pub request_id: u64,
    pub model: u32,
    pub batch_size: u32,
    pub seq_len: u32,
    pub feature_dim: u32,
    pub input_count: u32,
    pub _reserved: u32,
    pub contract_key: *const c_char,
    pub inputs: *const MTS_InputTensor,
}

impl Default for MTS_ModelRequest {
    fn default() -> Self {
        Self {
            request_id: 0,
            model: 0,
            batch_size: 0,
            seq_len: 0,
            feature_dim: 0,
            input_count: 0,
            _reserved: 0,
            contract_key: ptr::null(),
            inputs: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_NextAction {
    pub kind: u32,
    pub _reserved: u32,
    pub request: MTS_ModelRequest,
    pub _internal: *mut c_void,
}

impl Default for MTS_NextAction {
    fn default() -> Self {
        Self {
            kind: 0,
            _reserved: 0,
            request: MTS_ModelRequest::default(),
            _internal: ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_NoteEvent {
    pub onset_sec: f64,
    pub offset_sec: f64,
    pub pitch: i32,
    pub velocity: i32,
    pub note_id: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_PedalInterval {
    pub onset_sec: f64,
    pub offset_sec: f64,
    pub value: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_UserLock {
    pub kind: u32,
    pub has_end_time: u8,
    pub has_int_value: u8,
    pub has_float_value: u8,
    pub _reserved: u8,
    pub time_sec: f64,
    pub end_time_sec: f64,
    pub int_value: i32,
    pub _pad: i32,
    pub float_value: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTS_SessionOptions {
    pub mode: u32,
    pub topk_rerank: u32,
    pub offset_semantics: f64,
    pub trim_silence: u8,
    pub engrave_musicxml: u8,
    pub simplify_mode: u8,
    pub has_beat_metre: u8,
    pub model1_batch_size: u32,
    pub beat_metre_batch_size: u32,
    pub model2_batch_size: u32,
    pub title: *const c_char,
    pub composer: *const c_char,
}

impl Default for MTS_SessionOptions {
    fn default() -> Self {
        Self {
            mode: MTS_SESSION_MODE_FULL_SCORE,
            topk_rerank: 1,
            offset_semantics: -1.0,
            trim_silence: 1,
            engrave_musicxml: 1,
            simplify_mode: MTS_SIMPLIFY_NONE,
            has_beat_metre: MTS_BEAT_METRE_AUTO,
            model1_batch_size: 8,
            beat_metre_batch_size: 4,
            model2_batch_size: 16,
            title: ptr::null(),
            composer: ptr::null(),
        }
    }
}

struct BufferInner {
    data: Arc<Vec<f32>>,
    dtype: u32,
    rank: u32,
    shape: [u64; 4],
    strides: [u64; 4],
}

pub struct MTS_Buffer {
    inner: Arc<BufferInner>,
}

struct ActionStorage {
    _contract_key: CString,
    _names: Vec<CString>,
    _inputs: Vec<MTS_InputTensor>,
}

pub struct MTS_Engine {
    engine: Engine,
    last_error: Option<CString>,
}

pub struct MTS_Session {
    config: RuntimeConfig,
    session: Session,
    last_error: Option<CString>,
}

pub struct MTS_Result {
    config: RuntimeConfig,
    pipeline_result: PipelineResult,
    musicxml_cstr: Option<CString>,
    score_json_cstr: CString,
    diagnostics_json_cstr: CString,
    last_error: Option<CString>,
}

#[derive(Serialize)]
struct ScoreMetadataJson<'a> {
    model2_decoded: bool,
    model2_two_pass: bool,
    scale_probs: Option<[f32; 3]>,
    num_segments: usize,
    metre_segments: &'a [(i32, i32, TimeSignature)],
    metre_qpb_segments: &'a [(i32, i32, f64)],
    pickup_quarters: f64,
    bar_start_quarters: &'a [f64],
    key_segments: &'a [(i32, i32, i32, String)],
    tempo_segments: &'a [(i32, i32, f64)],
    note_ottava_probs: Option<&'a HashMap<String, [f64; 3]>>,
    ottava_config: Option<&'a OttavaRuntimeConfig>,
    measure_map: &'a [MeasureMapEntry],
    beat_level_confidence: Option<&'a BeatLevelConfidence>,
    repeat_map: Option<&'a RepeatMapPayload>,
    trim_offset_sec: f64,
    /// User notation locks with resolved bars; omitted when none were given.
    #[serde(skip_serializing_if = "<[ResolvedNotationLock]>::is_empty")]
    notation_locks: &'a [ResolvedNotationLock],
    /// Per-staff clef-lock bar ranges (0-based half-open); omitted without clef locks.
    #[serde(skip_serializing_if = "Option::is_none")]
    clef_locks: Option<&'a BTreeMap<i32, Vec<ClefSegment>>>,
}

#[derive(Serialize)]
struct ScorePayloadJson<'a> {
    has_score: bool,
    trim_offset_sec: f64,
    grid_v2: &'a BeatGridV2,
    work_grid_v2: &'a BeatGridV2,
    score: Option<&'a Score>,
    metadata: ScoreMetadataJson<'a>,
}

#[derive(Serialize)]
struct DiagnosticsPayloadJson<'a> {
    requested_topk_rerank: usize,
    effective_topk_rerank: usize,
    rerank_executed: bool,
    rerank_method: &'a str,
    cand_kinds: &'a [String],
    trim_offset_sec: f64,
    rerank_diagnostics: Option<&'a [CandidateRerankDiagnostic]>,
    beat_level_confidence: Option<&'a BeatLevelConfidence>,
    measure_map: &'a [MeasureMapEntry],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReEngraveOptionsJson {
    #[serde(default)]
    simplify: Option<String>,
    #[serde(default)]
    max_bar_vel_diff: Option<f64>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    composer: Option<String>,
    #[serde(default)]
    ottava_config: Option<serde_json::Value>,
    #[serde(default)]
    repeat_config: Option<serde_json::Value>,
    #[serde(default)]
    arpeggio_config: Option<serde_json::Value>,
    #[serde(default)]
    simplify_config: Option<serde_json::Value>,
    #[serde(default)]
    detect_repeats: Option<bool>,
    #[serde(default)]
    include_notes: Option<bool>,
}

thread_local! {
    static LAST_GLOBAL_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn sanitize_c_string(msg: &str) -> CString {
    if !msg.as_bytes().contains(&0) {
        CString::new(msg).unwrap_or_else(|_| CString::new("error").unwrap())
    } else {
        let cleaned: String = msg.chars().map(|c| if c == '\0' { ' ' } else { c }).collect();
        CString::new(cleaned).unwrap_or_else(|_| CString::new("error").unwrap())
    }
}

fn set_global_error(msg: impl AsRef<str>) {
    let cs = sanitize_c_string(msg.as_ref());
    LAST_GLOBAL_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cs);
    });
}

fn clear_global_error() {
    LAST_GLOBAL_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn fail_with(slot: &mut Option<CString>, status: MTS_Status, msg: impl AsRef<str>) -> i32 {
    let cs = sanitize_c_string(msg.as_ref());
    set_global_error(msg.as_ref());
    *slot = Some(cs);
    status as i32
}

fn fail_global(status: MTS_Status, msg: impl AsRef<str>) -> i32 {
    set_global_error(msg.as_ref());
    status as i32
}

fn map_score_error_status(err: &ScoreError) -> MTS_Status {
    match err {
        ScoreError::ConfigError(_) => MTS_Status::ConfigError,
        ScoreError::InvalidArgument(_) | ScoreError::NumericError(_) => MTS_Status::InvalidArgument,
    }
}

fn guard_ffi<F>(f: F) -> i32
where
    F: FnOnce() -> i32,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => {
            set_global_error("internal Rust panic across FFI boundary");
            MTS_Status::InternalPanic as i32
        }
    }
}

fn guard_ffi_ptr<T, F>(f: F) -> *mut T
where
    F: FnOnce() -> *mut T,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(ptr) => ptr,
        Err(_) => {
            set_global_error("internal Rust panic across FFI boundary");
            ptr::null_mut()
        }
    }
}

fn guard_ffi_const_ptr<T, F>(f: F) -> *const T
where
    F: FnOnce() -> *const T,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(ptr) => ptr,
        Err(_) => ptr::null(),
    }
}

fn guard_ffi_u32<F>(f: F) -> u32
where
    F: FnOnce() -> u32,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
        Err(_) => 0,
    }
}

fn guard_ffi_void<F>(f: F)
where
    F: FnOnce(),
{
    let _ = catch_unwind(AssertUnwindSafe(f));
}

fn cstr_to_str<'a>(ptr: *const c_char, label: &str) -> Result<&'a str, (MTS_Status, String)> {
    if ptr.is_null() {
        return Err((MTS_Status::NullPointer, format!("{label} pointer is null")));
    }
    let cs = unsafe { CStr::from_ptr(ptr) };
    cs.to_str()
        .map_err(|_| (MTS_Status::InvalidArgument, format!("{label} is not valid UTF-8")))
}

fn opt_cstr_to_string(ptr: *const c_char, label: &str) -> Result<Option<String>, (MTS_Status, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = cstr_to_str(ptr, label)?;
    Ok(Some(s.to_string()))
}

fn alloc_buffer_from_f32_vec(
    data: Vec<f32>,
    shape: &[usize],
) -> Result<*mut MTS_Buffer, (MTS_Status, String)> {
    alloc_buffer_from_f32_arc(Arc::new(data), shape)
}

fn alloc_buffer_from_f32_arc(
    data: Arc<Vec<f32>>,
    shape: &[usize],
) -> Result<*mut MTS_Buffer, (MTS_Status, String)> {
    if shape.is_empty() || shape.len() > MTS_MAX_TENSOR_RANK as usize {
        return Err((
            MTS_Status::InvalidArgument,
            format!("invalid tensor rank {}", shape.len()),
        ));
    }
    let mut shape_arr = [0u64; 4];
    let mut total_elems: usize = 1;
    for (i, &d) in shape.iter().enumerate() {
        if d == 0 {
            return Err((
                MTS_Status::InvalidArgument,
                format!("shape[{i}] must be > 0"),
            ));
        }
        shape_arr[i] = d as u64;
        total_elems = total_elems.checked_mul(d).ok_or_else(|| {
            (
                MTS_Status::InvalidArgument,
                "tensor element count overflow".to_string(),
            )
        })?;
    }
    if data.len() != total_elems {
        return Err((
            MTS_Status::InvalidArgument,
            format!("buffer length {} != shape product {}", data.len(), total_elems),
        ));
    }
    let byte_len = total_elems.checked_mul(std::mem::size_of::<f32>()).ok_or_else(|| {
        (
            MTS_Status::InvalidArgument,
            "tensor byte length overflow".to_string(),
        )
    })?;
    if byte_len > isize::MAX as usize {
        return Err((
            MTS_Status::InvalidArgument,
            "tensor byte length exceeds isize::MAX".to_string(),
        ));
    }
    let mut strides_arr = [0u64; 4];
    let mut stride: u64 = 1;
    for i in (0..shape.len()).rev() {
        strides_arr[i] = stride;
        stride = stride.checked_mul(shape_arr[i]).ok_or_else(|| {
            (
                MTS_Status::InvalidArgument,
                "tensor stride overflow".to_string(),
            )
        })?;
    }
    let boxed = Box::new(MTS_Buffer {
        inner: Arc::new(BufferInner {
            data,
            dtype: MTS_DTYPE_F32,
            rank: shape.len() as u32,
            shape: shape_arr,
            strides: strides_arr,
        }),
    });
    Ok(Box::into_raw(boxed))
}

fn buffer_view_of(buf: &MTS_Buffer) -> MTS_TensorView {
    let b = &buf.inner;
    MTS_TensorView {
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
    }
}

fn build_input_tensor_arc(
    name: &str,
    data: Arc<Vec<f32>>,
    shape: &[usize],
) -> Result<(CString, MTS_InputTensor), (MTS_Status, String)> {
    let name_c = sanitize_c_string(name);
    let buf_ptr = alloc_buffer_from_f32_arc(data, shape)?;
    let view = buffer_view_of(unsafe { &*buf_ptr });
    let tensor = MTS_InputTensor {
        name: name_c.as_ptr(),
        view,
        buffer: buf_ptr,
    };
    Ok((name_c, tensor))
}

fn resolve_input_name<'a>(
    config: &'a RuntimeConfig,
    contract_key: &str,
    idx: usize,
    fallback: &'a str,
) -> &'a str {
    config
        .models
        .get(contract_key)
        .and_then(|c| c.input_names.get(idx))
        .map(String::as_str)
        .unwrap_or(fallback)
}

fn build_next_action_from_req(
    config: &RuntimeConfig,
    req: ModelRequest,
) -> Result<MTS_NextAction, (MTS_Status, String)> {
    let bs = req.batch_size;
    let sl = req.seq_len;
    let fd = req.feature_dim;

    let bs_u32 = u32::try_from(bs).map_err(|_| {
        (MTS_Status::InvalidArgument, "batch_size exceeds u32".to_string())
    })?;
    let sl_u32 = u32::try_from(sl).map_err(|_| {
        (MTS_Status::InvalidArgument, "seq_len exceeds u32".to_string())
    })?;
    let fd_u32 = u32::try_from(fd).map_err(|_| {
        (MTS_Status::InvalidArgument, "feature_dim exceeds u32".to_string())
    })?;

    let mut entries: Vec<(CString, MTS_InputTensor)> = Vec::with_capacity(7);
    let cleanup_entries = |items: &mut Vec<(CString, MTS_InputTensor)>| {
        for (_, t) in items.drain(..) {
            if !t.buffer.is_null() {
                drop(unsafe { Box::from_raw(t.buffer) });
            }
        }
    };

    let x_name = resolve_input_name(
        config,
        &req.contract_key,
        0,
        if req.model_kind == ModelKind::BeatMetre {
            "x_beats"
        } else {
            "x"
        },
    );
    match build_input_tensor_arc(x_name, req.x, &[bs, sl, fd]) {
        Ok(item) => entries.push(item),
        Err(e) => {
            cleanup_entries(&mut entries);
            return Err(e);
        }
    }

    let mask_name = resolve_input_name(config, &req.contract_key, 1, "valid_mask");
    match build_input_tensor_arc(mask_name, req.valid_mask, &[bs, sl]) {
        Ok(item) => entries.push(item),
        Err(e) => {
            cleanup_entries(&mut entries);
            return Err(e);
        }
    }

    let mut next_idx = 2usize;
    if let (Some(xg), Some(gm), Some(gt), Some(gd)) =
        (req.x_global, req.global_mask, req.global_tokens, req.global_dim)
    {
        let xg_name = resolve_input_name(config, &req.contract_key, next_idx, "x_global");
        match build_input_tensor_arc(xg_name, xg, &[bs, gt, gd]) {
            Ok(item) => entries.push(item),
            Err(e) => {
                cleanup_entries(&mut entries);
                return Err(e);
            }
        }
        next_idx += 1;
        let gm_name = resolve_input_name(config, &req.contract_key, next_idx, "global_mask");
        match build_input_tensor_arc(gm_name, gm, &[bs, gt]) {
            Ok(item) => entries.push(item),
            Err(e) => {
                cleanup_entries(&mut entries);
                return Err(e);
            }
        }
        next_idx += 1;
    }

    if let (Some(ef), Some(et), Some(em), Some(ev_tok), Some(ev_dim)) = (
        req.ev_feats,
        req.ev_times,
        req.ev_mask,
        req.event_tokens,
        req.event_dim,
    ) {
        let ef_name = resolve_input_name(config, &req.contract_key, next_idx, "ev_feats");
        match build_input_tensor_arc(ef_name, ef, &[bs, ev_tok, ev_dim]) {
            Ok(item) => entries.push(item),
            Err(e) => {
                cleanup_entries(&mut entries);
                return Err(e);
            }
        }
        next_idx += 1;
        let et_name = resolve_input_name(config, &req.contract_key, next_idx, "ev_times");
        match build_input_tensor_arc(et_name, et, &[bs, ev_tok]) {
            Ok(item) => entries.push(item),
            Err(e) => {
                cleanup_entries(&mut entries);
                return Err(e);
            }
        }
        next_idx += 1;
        let em_name = resolve_input_name(config, &req.contract_key, next_idx, "ev_mask");
        match build_input_tensor_arc(em_name, em, &[bs, ev_tok]) {
            Ok(item) => entries.push(item),
            Err(e) => {
                cleanup_entries(&mut entries);
                return Err(e);
            }
        }
    }

    let contract_c = sanitize_c_string(&req.contract_key);
    let mut names = Vec::with_capacity(entries.len());
    let mut inputs = Vec::with_capacity(entries.len());
    for (n, t) in entries {
        names.push(n);
        inputs.push(t);
    }
    let storage = Box::new(ActionStorage {
        _contract_key: contract_c,
        _names: names,
        _inputs: inputs,
    });
    let model_u32 = match req.model_kind {
        ModelKind::Model1 => MTS_ModelKind::Model1 as u32,
        ModelKind::BeatMetre => MTS_ModelKind::BeatMetre as u32,
        ModelKind::Model2Pass1 => MTS_ModelKind::Model2Pass1 as u32,
        ModelKind::Model2Pass2 => MTS_ModelKind::Model2Pass2 as u32,
        ModelKind::Model1Long => MTS_ModelKind::Model1Long as u32,
    };

    let req_c = MTS_ModelRequest {
        request_id: req.request_id.0,
        model: model_u32,
        batch_size: bs_u32,
        seq_len: sl_u32,
        feature_dim: fd_u32,
        input_count: storage._inputs.len() as u32,
        _reserved: 0,
        contract_key: storage._contract_key.as_ptr(),
        inputs: storage._inputs.as_ptr(),
    };
    let internal = Box::into_raw(storage) as *mut c_void;

    Ok(MTS_NextAction {
        kind: MTS_NextActionKind::RunModel as u32,
        _reserved: 0,
        request: req_c,
        _internal: internal,
    })
}

fn validate_and_extract_f32_tensor(
    view: &MTS_TensorView,
    name: &str,
    allowed_shapes: &[&[usize]],
) -> Result<Vec<f32>, (MTS_Status, String)> {
    if view.dtype != MTS_DTYPE_F32 {
        return Err((
            MTS_Status::InvalidArgument,
            format!(
                "output '{name}' has unsupported dtype {} (expected MTS_DTYPE_F32={})",
                view.dtype, MTS_DTYPE_F32
            ),
        ));
    }
    if view.rank == 0 || view.rank > MTS_MAX_TENSOR_RANK {
        return Err((
            MTS_Status::InvalidArgument,
            format!(
                "output '{name}' has invalid rank {} (expected 1..={})",
                view.rank, MTS_MAX_TENSOR_RANK
            ),
        ));
    }
    let rank = view.rank as usize;
    let mut dims = [0usize; 4];
    let mut strides = [0usize; 4];
    for i in 0..rank {
        let d = usize::try_from(view.shape[i]).map_err(|_| {
            (
                MTS_Status::InvalidArgument,
                format!("output '{name}' shape[{i}] overflows usize"),
            )
        })?;
        if d == 0 {
            return Err((
                MTS_Status::InvalidArgument,
                format!("output '{name}' shape[{i}] must be > 0"),
            ));
        }
        dims[i] = d;
        let s = usize::try_from(view.strides[i]).map_err(|_| {
            (
                MTS_Status::InvalidArgument,
                format!("output '{name}' strides[{i}] overflows usize"),
            )
        })?;
        if d > 1 && s == 0 {
            return Err((
                MTS_Status::InvalidArgument,
                format!("output '{name}' strides[{i}] must be >= 1 for dim={d}"),
            ));
        }
        strides[i] = s;
    }

    let shape_slice = &dims[..rank];
    if !allowed_shapes.contains(&shape_slice) {
        return Err((
            MTS_Status::InvalidArgument,
            format!(
                "output '{name}' shape {shape_slice:?} does not match expected {allowed_shapes:?}"
            ),
        ));
    }

    if view.data.is_null() {
        return Err((
            MTS_Status::NullPointer,
            format!("output '{name}' tensor view data pointer is null"),
        ));
    }
    if !(view.data as usize).is_multiple_of(std::mem::align_of::<f32>()) {
        return Err((
            MTS_Status::InvalidArgument,
            format!("output '{name}' data pointer is not 4-byte aligned for f32"),
        ));
    }

    let mut max_elem_offset: u64 = 0;
    for i in 0..rank {
        let span = (view.shape[i] - 1)
            .checked_mul(view.strides[i])
            .ok_or_else(|| {
                (
                    MTS_Status::InvalidArgument,
                    format!("output '{name}' stride*shape arithmetic overflow on axis {i}"),
                )
            })?;
        max_elem_offset = max_elem_offset.checked_add(span).ok_or_else(|| {
            (
                MTS_Status::InvalidArgument,
                format!("output '{name}' max element offset overflow"),
            )
        })?;
    }
    let min_elems_u64 = max_elem_offset.checked_add(1).ok_or_else(|| {
        (
            MTS_Status::InvalidArgument,
            format!("output '{name}' element span overflow"),
        )
    })?;
    let elem_size = std::mem::size_of::<f32>() as u64;
    let min_bytes_u64 = min_elems_u64.checked_mul(elem_size).ok_or_else(|| {
        (
            MTS_Status::InvalidArgument,
            format!("output '{name}' byte length overflow"),
        )
    })?;

    if min_bytes_u64 > (isize::MAX as u64) || view.byte_length > (isize::MAX as u64) {
        return Err((
            MTS_Status::InvalidArgument,
            format!("output '{name}' byte length exceeds isize::MAX"),
        ));
    }
    if view.byte_length < min_bytes_u64 {
        return Err((
            MTS_Status::InvalidArgument,
            format!(
                "output '{name}' byte_length {} < minimum required {} for strided span",
                view.byte_length, min_bytes_u64
            ),
        ));
    }

    let logical_elems = shape_slice.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            (
                MTS_Status::InvalidArgument,
                format!("output '{name}' logical element count overflow"),
            )
        })
    })?;
    let min_elems = usize::try_from(min_elems_u64).map_err(|_| {
        (
            MTS_Status::InvalidArgument,
            format!("output '{name}' min_elems overflows usize"),
        )
    })?;
    let src = unsafe { std::slice::from_raw_parts(view.data as *const f32, min_elems) };

    // Fast path: tightly packed C row-major layout (or trivial size-1 outer dimensions).
    let mut is_contiguous = true;
    let mut expected_stride = 1usize;
    for i in (0..rank).rev() {
        if dims[i] > 1 && strides[i] != expected_stride {
            is_contiguous = false;
            break;
        }
        expected_stride = expected_stride.saturating_mul(dims[i]);
    }
    if is_contiguous && min_elems >= logical_elems {
        return Ok(src[..logical_elems].to_vec());
    }

    // Strided copy (handles Core ML ANE/GPU row-padded or arbitrarily strided MLMultiArray outputs).
    let mut dst = Vec::with_capacity(logical_elems);
    match rank {
        1 => {
            let (d0, s0) = (dims[0], strides[0]);
            for i0 in 0..d0 {
                dst.push(src[i0 * s0]);
            }
        }
        2 => {
            let (d0, d1) = (dims[0], dims[1]);
            let (s0, s1) = (strides[0], strides[1]);
            for i0 in 0..d0 {
                let b0 = i0 * s0;
                if s1 == 1 {
                    dst.extend_from_slice(&src[b0..b0 + d1]);
                } else {
                    for i1 in 0..d1 {
                        dst.push(src[b0 + i1 * s1]);
                    }
                }
            }
        }
        3 => {
            let (d0, d1, d2) = (dims[0], dims[1], dims[2]);
            let (s0, s1, s2) = (strides[0], strides[1], strides[2]);
            for i0 in 0..d0 {
                let b0 = i0 * s0;
                for i1 in 0..d1 {
                    let b1 = b0 + i1 * s1;
                    if s2 == 1 {
                        dst.extend_from_slice(&src[b1..b1 + d2]);
                    } else {
                        for i2 in 0..d2 {
                            dst.push(src[b1 + i2 * s2]);
                        }
                    }
                }
            }
        }
        4 => {
            let (d0, d1, d2, d3) = (dims[0], dims[1], dims[2], dims[3]);
            let (s0, s1, s2, s3) = (strides[0], strides[1], strides[2], strides[3]);
            for i0 in 0..d0 {
                let b0 = i0 * s0;
                for i1 in 0..d1 {
                    let b1 = b0 + i1 * s1;
                    for i2 in 0..d2 {
                        let b2 = b1 + i2 * s2;
                        if s3 == 1 {
                            dst.extend_from_slice(&src[b2..b2 + d3]);
                        } else {
                            for i3 in 0..d3 {
                                dst.push(src[b2 + i3 * s3]);
                            }
                        }
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(dst)
}

fn parse_named_outputs<'a>(
    outputs: *const MTS_NamedTensorView,
    output_count: u32,
) -> Result<HashMap<&'a str, &'a MTS_TensorView>, (MTS_Status, String)> {
    if output_count > 0 && outputs.is_null() {
        return Err((
            MTS_Status::NullPointer,
            "outputs array pointer is null while output_count > 0".to_string(),
        ));
    }
    let slice = if output_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(outputs, output_count as usize) }
    };
    let mut map = HashMap::with_capacity(slice.len());
    for (idx, item) in slice.iter().enumerate() {
        let name = cstr_to_str(item.name, &format!("outputs[{idx}].name"))?;
        if name.is_empty() {
            return Err((
                MTS_Status::InvalidArgument,
                format!("outputs[{idx}].name must not be empty"),
            ));
        }
        if map.insert(name, &item.view).is_some() {
            return Err((
                MTS_Status::InvalidArgument,
                format!("duplicate output tensor '{name}'"),
            ));
        }
    }
    Ok(map)
}

fn require_tensor(
    map: &HashMap<&str, &MTS_TensorView>,
    name: &str,
    allowed_shapes: &[&[usize]],
) -> Result<Vec<f32>, (MTS_Status, String)> {
    let view = map.get(name).ok_or_else(|| {
        (
            MTS_Status::InvalidArgument,
            format!("missing required model output '{name}'"),
        )
    })?;
    validate_and_extract_f32_tensor(view, name, allowed_shapes)
}

fn build_model_outputs(
    session: &Session,
    pending: &ModelRequest,
    outputs_map: HashMap<&str, &MTS_TensorView>,
) -> Result<ModelOutputs, (MTS_Status, String)> {
    let b = pending.batch_size;
    let s = pending.seq_len;
    match pending.model_kind {
        ModelKind::Model1 | ModelKind::Model1Long => {
            let tw = s / M1_STRIDE;
            for k in outputs_map.keys() {
                if !matches!(
                    *k,
                    "event_logits"
                        | "ibi_logits"
                        | "phase_sc"
                        | "phase_logits"
                        | "subframe"
                        | "subbeat_logits"
                        | "grouping_logits"
                        | "written_ts_logits"
                        | "ts_change_logits"
                ) {
                    return Err((
                        MTS_Status::InvalidArgument,
                        format!("unexpected Model1 output '{k}'"),
                    ));
                }
            }
            if outputs_map.contains_key("phase_sc") && outputs_map.contains_key("phase_logits") {
                return Err((
                    MTS_Status::InvalidArgument,
                    "duplicate phase output ('phase_sc' and 'phase_logits')".to_string(),
                ));
            }
            let ev = require_tensor(&outputs_map, "event_logits", &[&[b, s, NUM_EVENT_CLASSES]])?;
            let ibi = if pending.model_kind == ModelKind::Model1Long {
                require_tensor(&outputs_map, "ibi_logits", &[&[b, s, NUM_IBI_BINS_55]])?
            } else {
                require_tensor(
                    &outputs_map,
                    "ibi_logits",
                    &[&[b, s, NUM_IBI_BINS], &[b, s, NUM_IBI_BINS_55]],
                )?
            };
            let ph_name = if outputs_map.contains_key("phase_sc") {
                "phase_sc"
            } else {
                "phase_logits"
            };
            let ph = require_tensor(&outputs_map, ph_name, &[&[b, s, 2]])?;
            let sf = require_tensor(&outputs_map, "subframe", &[&[b, s], &[b, s, 1]])?;
            let sb = match outputs_map.get("subbeat_logits") {
                Some(v) => Some(validate_and_extract_f32_tensor(
                    v,
                    "subbeat_logits",
                    &[&[b, s], &[b, s, 1]],
                )?),
                None => None,
            };
            let grp = require_tensor(
                &outputs_map,
                "grouping_logits",
                &[&[b, tw, NUM_PULSE_GROUPINGS]],
            )?;
            let wts = require_tensor(&outputs_map, "written_ts_logits", &[&[b, tw, NUM_WRITTEN_TS]])?;
            let chg = require_tensor(&outputs_map, "ts_change_logits", &[&[b, tw], &[b, tw, 1]])?;
            Ok(ModelOutputs::Model1 {
                event_logits: ev,
                ibi_logits: ibi,
                phase_sc: ph,
                subframe: sf,
                subbeat_logits: sb,
                grouping_logits: grp,
                written_ts_logits: wts,
                ts_change_logits: chg,
            })
        }
        ModelKind::BeatMetre => {
            for k in outputs_map.keys() {
                if !matches!(
                    *k,
                    "downbeat_logits"
                        | "grouping_logits"
                        | "written_ts_logits"
                        | "octave_logits"
                        | "phase_logits"
                ) {
                    return Err((
                        MTS_Status::InvalidArgument,
                        format!("unexpected BeatMetre output '{k}'"),
                    ));
                }
            }
            let db = require_tensor(&outputs_map, "downbeat_logits", &[&[b, s], &[b, s, 1]])?;
            let grp = require_tensor(
                &outputs_map,
                "grouping_logits",
                &[&[b, s, NUM_PULSE_GROUPINGS]],
            )?;
            let wts = require_tensor(&outputs_map, "written_ts_logits", &[&[b, s, NUM_WRITTEN_TS]])?;
            let oct = require_tensor(&outputs_map, "octave_logits", &[&[b, s, 3]])?;
            let phase_logits = if outputs_map.contains_key("phase_logits") {
                Some(require_tensor(&outputs_map, "phase_logits", &[&[b, s, 8]])?)
            } else {
                None
            };
            Ok(ModelOutputs::BeatMetre {
                downbeat_logits: db,
                grouping_logits: grp,
                written_ts_logits: wts,
                octave_logits: oct,
                phase_logits,
            })
        }
        ModelKind::Model2Pass1 => {
            for k in outputs_map.keys() {
                if !matches!(*k, "onset_logits" | "staff_logits" | "scale_logits" | "hidden") {
                    return Err((
                        MTS_Status::InvalidArgument,
                        format!("unexpected Model2Pass1 output '{k}'"),
                    ));
                }
            }
            let on = require_tensor(&outputs_map, "onset_logits", &[&[b, s, NUM_ONSET_CLASSES]])?;
            let stf = require_tensor(&outputs_map, "staff_logits", &[&[b, s, 2]])?;
            let scl = require_tensor(&outputs_map, "scale_logits", &[&[b, 3]])?;
            let dm = session.session_config().model2_d_model;
            let hidden = match outputs_map.get("hidden") {
                Some(v) => Some(validate_and_extract_f32_tensor(
                    v,
                    "hidden",
                    &[&[b, s, dm]],
                )?),
                None => None,
            };
            Ok(ModelOutputs::Model2Pass1 {
                onset_logits: on,
                staff_logits: stf,
                scale_logits: scl,
                hidden,
            })
        }
        ModelKind::Model2Pass2 => {
            for k in outputs_map.keys() {
                if !matches!(
                    *k,
                    "duration_logits" | "voice_logits" | "ottava_logits"
                ) {
                    return Err((
                        MTS_Status::InvalidArgument,
                        format!("unexpected Model2Pass2 output '{k}'"),
                    ));
                }
            }
            let v_dim = session.expected_pass2_voice_dim();
            let dur = require_tensor(
                &outputs_map,
                "duration_logits",
                &[&[b, M2_WINDOW_NOTES, NUM_DURATION_CLASSES]],
            )?;
            let vo = require_tensor(
                &outputs_map,
                "voice_logits",
                &[&[b, M2_WINDOW_NOTES, v_dim]],
            )?;
            let ott = match outputs_map.get("ottava_logits") {
                Some(v) => Some(validate_and_extract_f32_tensor(
                    v,
                    "ottava_logits",
                    &[&[b, M2_WINDOW_NOTES, NUM_OTTAVA_CLASSES]],
                )?),
                None => None,
            };
            Ok(ModelOutputs::Model2Pass2 {
                duration_logits: dur,
                voice_logits: vo,
                ottava_logits: ott,
            })
        }
    }
}

fn overlay_json_struct<T: Serialize + for<'de> Deserialize<'de>>(
    base: &T,
    patch: &serde_json::Value,
    label: &str,
) -> Result<T, (MTS_Status, String)> {
    let mut base_val = serde_json::to_value(base).map_err(|e| {
        (
            MTS_Status::InvalidArgument,
            format!("failed to serialize base {label}: {e}"),
        )
    })?;
    let base_obj = base_val.as_object_mut().ok_or_else(|| {
        (
            MTS_Status::InvalidArgument,
            format!("internal base {label} is not a JSON object"),
        )
    })?;
    let patch_obj = patch.as_object().ok_or_else(|| {
        (
            MTS_Status::InvalidArgument,
            format!("{label} must be a JSON object"),
        )
    })?;
    for (k, v) in patch_obj {
        if !base_obj.contains_key(k) {
            return Err((
                MTS_Status::InvalidArgument,
                format!("unknown field '{k}' in {label}"),
            ));
        }
        base_obj.insert(k.clone(), v.clone());
    }
    serde_json::from_value(base_val).map_err(|e| {
        (
            MTS_Status::InvalidArgument,
            format!("invalid {label}: {e}"),
        )
    })
}

/// Parse the shared engrave options. `with_layout` is true for `mts_result_engrave`, which also
/// accepts `include_notes` and always describes the layout.
/// Upper bound accepted for `simplify_config.max_voices_per_staff`.
const MAX_VOICES_PER_STAFF: usize = 64;

fn parse_re_engrave_options(
    result: &MTS_Result,
    options_json: *const c_char,
    with_layout: bool,
) -> Result<(EngravingOptions, Option<String>, Option<String>), (MTS_Status, String)> {
    let mut opts = EngravingOptions {
        ottava_config: result
            .pipeline_result
            .metadata
            .ottava_config
            .as_ref()
            .map(ottava_config_from_runtime)
            .or_else(|| Some(ottava_config_from_runtime(&result.config.ottava))),
        describe_layout: with_layout,
        ..EngravingOptions::default()
    };

    let Some(raw) = opt_cstr_to_string(options_json, "options_json")? else {
        return Ok((opts, None, None));
    };
    if raw.trim().is_empty() {
        return Ok((opts, None, None));
    }

    let value: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
        (
            MTS_Status::InvalidArgument,
            format!("invalid re-engrave options JSON: {e}"),
        )
    })?;
    // Only a JSON object (serde would also map a positional array onto the struct's fields).
    let Some(obj) = value.as_object() else {
        return Err((
            MTS_Status::InvalidArgument,
            "invalid re-engrave options JSON: expected an object".to_string(),
        ));
    };
    if !with_layout && obj.contains_key("include_notes") {
        return Err((
            MTS_Status::InvalidArgument,
            "include_notes is only accepted by mts_result_engrave".to_string(),
        ));
    }
    for key in ["detect_repeats", "include_notes"] {
        if obj.get(key).is_some_and(|v| v.is_null()) {
            return Err((
                MTS_Status::InvalidArgument,
                format!("{key} must be a boolean, got null"),
            ));
        }
    }
    if obj.get("detect_repeats") == Some(&serde_json::Value::Bool(false))
        && obj.contains_key("repeat_config")
    {
        return Err((
            MTS_Status::InvalidArgument,
            "detect_repeats=false cannot be combined with repeat_config".to_string(),
        ));
    }
/// Recursively reject duplicate object keys anywhere inside a JSON document.
fn reject_duplicate_json_keys(raw: &str) -> Result<(), String> {
    struct NoDupValue;
    impl<'de> serde::de::Deserialize<'de> for NoDupValue {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct NoDupVisitor;
            impl<'de> serde::de::Visitor<'de> for NoDupVisitor {
                type Value = NoDupValue;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("any valid JSON value without duplicate object keys")
                }
                fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_string<E>(self, _: String) -> Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_unit<E>(self) -> Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_none<E>(self) -> Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_some<D: serde::Deserializer<'de>>(
                    self,
                    d: D,
                ) -> Result<Self::Value, D::Error> {
                    NoDupValue::deserialize(d)
                }
                fn visit_seq<A: serde::de::SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> Result<Self::Value, A::Error> {
                    while seq.next_element::<NoDupValue>()?.is_some() {}
                    Ok(NoDupValue)
                }
                fn visit_map<A: serde::de::MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> Result<Self::Value, A::Error> {
                    let mut seen = std::collections::HashSet::new();
                    while let Some(key) = map.next_key::<String>()? {
                        if !seen.insert(key.clone()) {
                            return Err(serde::de::Error::custom(format!(
                                "duplicate field `{key}`"
                            )));
                        }
                        let _ = map.next_value::<NoDupValue>()?;
                    }
                    Ok(NoDupValue)
                }
            }
            deserializer.deserialize_any(NoDupVisitor)
        }
    }
    let mut de = serde_json::Deserializer::from_str(raw);
    <NoDupValue as serde::Deserialize>::deserialize(&mut de).map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    Ok(())
}

    // Recursively reject duplicate object keys anywhere inside the JSON document, because
    // nested config objects are deserialized through `serde_json::Value`.
    reject_duplicate_json_keys(&raw).map_err(|e| {
        (
            MTS_Status::InvalidArgument,
            format!("invalid re-engrave options JSON: {e}"),
        )
    })?;
    let parsed: ReEngraveOptionsJson = serde_json::from_str(&raw).map_err(|e| {
        (
            MTS_Status::InvalidArgument,
            format!("invalid re-engrave options JSON: {e}"),
        )
    })?;

    if let Some(s) = parsed.simplify {
        let norm = s.trim().to_ascii_lowercase();
        match norm.as_str() {
            "" | "none" => opts.simplify = None,
            "clean" | "easy" => opts.simplify = Some(norm),
            _ => {
                return Err((
                    MTS_Status::InvalidArgument,
                    format!("unsupported simplify mode '{s}'; expected 'clean', 'easy', or 'none'"),
                ));
            }
        }
    }
    if let Some(v) = parsed.max_bar_vel_diff {
        if !v.is_finite() || v < 0.0 {
            return Err((
                MTS_Status::InvalidArgument,
                format!("max_bar_vel_diff must be finite and >= 0, got {v}"),
            ));
        }
        opts.max_bar_vel_diff = v;
    }
    if let Some(ref patch) = parsed.ottava_config {
        let base_ott = opts.ottava_config.unwrap_or_default();
        let ott = overlay_json_struct(&base_ott, patch, "ottava_config")?;
        for (name, pitch) in [
            ("treble_min_pitch", ott.treble_min_pitch),
            ("treble_high_median", ott.treble_high_median),
            ("treble_high_peak", ott.treble_high_peak),
            ("bass_max_pitch", ott.bass_max_pitch),
            ("bass_low_median", ott.bass_low_median),
            ("bass_low_trough", ott.bass_low_trough),
        ] {
            if !(0..=127).contains(&pitch) {
                return Err((
                    MTS_Status::InvalidArgument,
                    format!("ottava_config.{name} must be a MIDI pitch 0..=127, got {pitch}"),
                ));
            }
        }
        opts.ottava_config = Some(ott);
    }
    if let Some(ref patch) = parsed.repeat_config {
        let base_rep = RepeatConfig::default();
        opts.custom_repeat_config = Some(overlay_json_struct(&base_rep, patch, "repeat_config")?);
    }
    if let Some(ref patch) = parsed.arpeggio_config {
        let base_arp = RolledChordConfig::default();
        opts.arpeggio_config = overlay_json_struct(&base_arp, patch, "arpeggio_config")?;
    }
    if let Some(ref patch) = parsed.simplify_config {
        let mode_str = patch
            .get("mode")
            .and_then(|v| v.as_str())
            .or(opts.simplify.as_deref())
            .unwrap_or("clean");
        let base_simp = get_simplify_config(mode_str).map_err(|e| {
            (MTS_Status::InvalidArgument, e.to_string())
        })?;
        let simp = overlay_json_struct(&base_simp, patch, "simplify_config")?;
        // The simplifier keeps one lane per allowed voice; far beyond any real voice count.
        if simp.max_voices_per_staff > MAX_VOICES_PER_STAFF {
            return Err((
                MTS_Status::InvalidArgument,
                format!(
                    "simplify_config.max_voices_per_staff must be at most {MAX_VOICES_PER_STAFF}, got {}",
                    simp.max_voices_per_staff
                ),
            ));
        }
        opts.simplify_config = Some(simp);
    }
    if let Some(detect) = parsed.detect_repeats {
        if !detect && opts.custom_repeat_config.is_some() {
            return Err((
                MTS_Status::InvalidArgument,
                "detect_repeats=false cannot be combined with repeat_config".to_string(),
            ));
        }
        opts.detect_repeats = detect;
    }
    if let Some(notes) = parsed.include_notes {
        if !with_layout {
            return Err((
                MTS_Status::InvalidArgument,
                "include_notes is only accepted by mts_result_engrave".to_string(),
            ));
        }
        opts.layout_notes = notes;
    }
    Ok((opts, parsed.title, parsed.composer))
}

/// Engrave `r`'s score with the parsed options (shared by both re-engrave entry points).
fn engrave_result(
    r: &MTS_Result,
    options_json: *const c_char,
    with_layout: bool,
) -> Result<score_engine::EngravedMusicXmlOutput, (MTS_Status, String)> {
    let Some(score_orig) = r.pipeline_result.score.as_ref() else {
        return Err((
            MTS_Status::StateError,
            "result has no decoded Score (GridOnly session)".to_string(),
        ));
    };
    let (opts, title_ovr, composer_ovr) = parse_re_engrave_options(r, options_json, with_layout)?;
    let mut score_use = score_orig.clone();
    if let Some(t) = title_ovr {
        score_use.title = t;
    }
    if let Some(c) = composer_ovr {
        score_use.composer = c;
    }
    let meta = r.pipeline_result.metadata.to_engraving_metadata();
    let eng = Engine::new(r.config.clone());
    eng.engrave_musicxml(&score_use, &meta, &opts)
        .map_err(|e| (map_score_error_status(&e), e.to_string()))
}

fn copy_borrowed_cstr(
    cstr: &CString,
    out_utf8: *mut *const c_char,
    out_len: *mut u64,
) -> i32 {
    unsafe {
        *out_utf8 = cstr.as_ptr();
        if !out_len.is_null() {
            *out_len = cstr.as_bytes().len() as u64;
        }
    }
    MTS_Status::Ok as i32
}

/// Return the C ABI version number (`1`).
#[no_mangle]
pub extern "C" fn mts_abi_version() -> u32 {
    guard_ffi_u32(|| MTS_ABI_VERSION)
}

/// Return the thread-local last error string (valid until the next `mts_*` call on this thread), or NULL.
#[no_mangle]
pub extern "C" fn mts_last_error_message() -> *const c_char {
    guard_ffi_const_ptr(|| {
        LAST_GLOBAL_ERROR.with(|slot| match &*slot.borrow() {
            Some(cstr) => cstr.as_ptr(),
            None => ptr::null(),
        })
    })
}

/// Create and validate an `MTS_Engine` from `config_json` (NULL or empty uses default v2 config).
///
/// # Safety
/// `out_engine` must be a valid non-null writable pointer; `config_json` must be NULL or valid NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn mts_engine_create(
    config_json: *const c_char,
    out_engine: *mut *mut MTS_Engine,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if out_engine.is_null() {
            return fail_global(MTS_Status::NullPointer, "out_engine pointer is null");
        }
        unsafe {
            *out_engine = ptr::null_mut();
        }
        let cfg = if config_json.is_null() {
            RuntimeConfig::default()
        } else {
            let text = match cstr_to_str(config_json, "config_json") {
                Ok(s) => s,
                Err((st, msg)) => return fail_global(st, msg),
            };
            if text.trim().is_empty() {
                RuntimeConfig::default()
            } else {
                match parse_runtime_config_json(text) {
                    Ok(c) => c,
                    Err(e) => return fail_global(MTS_Status::ConfigError, e.to_string()),
                }
            }
        };
        let eng = match Engine::try_new(cfg) {
            Ok(e) => e,
            Err(e) => return fail_global(MTS_Status::ConfigError, e.to_string()),
        };
        let boxed = Box::new(MTS_Engine {
            engine: eng,
            last_error: None,
        });
        unsafe {
            *out_engine = Box::into_raw(boxed);
        }
        MTS_Status::Ok as i32
    })
}

/// # Safety
/// `engine` must be NULL or a valid pointer returned by `mts_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mts_engine_destroy(engine: *mut MTS_Engine) {
    guard_ffi_void(|| {
        if !engine.is_null() {
            drop(unsafe { Box::from_raw(engine) });
        }
    });
}

/// # Safety
/// `engine` must be NULL or a valid pointer returned by `mts_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mts_engine_schema_version(engine: *const MTS_Engine) -> u32 {
    guard_ffi_u32(|| {
        if engine.is_null() {
            return 0;
        }
        unsafe { &*engine }.engine.schema_version()
    })
}

/// # Safety
/// `engine` must be NULL or a valid pointer returned by `mts_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mts_engine_last_error(engine: *const MTS_Engine) -> *const c_char {
    guard_ffi_const_ptr(|| {
        if engine.is_null() {
            return ptr::null();
        }
        match &unsafe { &*engine }.last_error {
            Some(cstr) => cstr.as_ptr(),
            None => ptr::null(),
        }
    })
}

/// Populate `out_options` with authoritative default session options.
///
/// # Safety
/// `out_options` must be a non-null writable pointer.
#[no_mangle]
pub unsafe extern "C" fn mts_session_options_default(out_options: *mut MTS_SessionOptions) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if out_options.is_null() {
            return fail_global(MTS_Status::NullPointer, "out_options pointer is null");
        }
        unsafe {
            *out_options = MTS_SessionOptions::default();
        }
        MTS_Status::Ok as i32
    })
}

/// Start a resumable scoring `MTS_Session` from raw MIDI note, pedal, and user-lock events.
///
/// # Safety
/// `engine` and `out_session` must be non-null; array pointers must match their counts when count > 0.
#[no_mangle]
pub unsafe extern "C" fn mts_session_from_events(
    engine: *const MTS_Engine,
    notes: *const MTS_NoteEvent,
    note_count: u32,
    pedals: *const MTS_PedalInterval,
    pedal_count: u32,
    locks: *const MTS_UserLock,
    lock_count: u32,
    options: *const MTS_SessionOptions,
    out_session: *mut *mut MTS_Session,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if out_session.is_null() {
            return fail_global(MTS_Status::NullPointer, "out_session pointer is null");
        }
        unsafe {
            *out_session = ptr::null_mut();
        }
        if engine.is_null() {
            return fail_global(MTS_Status::NullPointer, "engine pointer is null");
        }
        if note_count > 0 && notes.is_null() {
            return fail_global(
                MTS_Status::NullPointer,
                "notes pointer is null while note_count > 0",
            );
        }
        if pedal_count > 0 && pedals.is_null() {
            return fail_global(
                MTS_Status::NullPointer,
                "pedals pointer is null while pedal_count > 0",
            );
        }
        if lock_count > 0 && locks.is_null() {
            return fail_global(
                MTS_Status::NullPointer,
                "locks pointer is null while lock_count > 0",
            );
        }

        let eng_ref = &unsafe { &*engine }.engine;
        let mut eff_cfg = eng_ref.config.clone();

        let note_slice = if note_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(notes, note_count as usize) }
        };
        let mut note_vec = Vec::with_capacity(note_slice.len());
        for (i, n) in note_slice.iter().enumerate() {
            if !n.onset_sec.is_finite() || !n.offset_sec.is_finite() {
                return fail_global(
                    MTS_Status::InvalidArgument,
                    format!("notes[{i}] onset_sec/offset_sec must be finite"),
                );
            }
            let nid = match opt_cstr_to_string(n.note_id, &format!("notes[{i}].note_id")) {
                Ok(Some(s)) => s,
                Ok(None) => String::new(),
                Err((st, msg)) => return fail_global(st, msg),
            };
            note_vec.push(NoteEvent {
                onset_sec: n.onset_sec,
                offset_sec: n.offset_sec,
                pitch: n.pitch,
                velocity: n.velocity,
                note_id: nid,
            });
        }

        let pedal_slice = if pedal_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(pedals, pedal_count as usize) }
        };
        let mut pedal_vec = Vec::with_capacity(pedal_slice.len());
        for (i, p) in pedal_slice.iter().enumerate() {
            if !p.onset_sec.is_finite() || !p.offset_sec.is_finite() || !p.value.is_finite() {
                return fail_global(
                    MTS_Status::InvalidArgument,
                    format!("pedals[{i}] timestamps/value must be finite"),
                );
            }
            pedal_vec.push(PedalInterval {
                onset_sec: p.onset_sec,
                offset_sec: p.offset_sec,
                value: p.value,
            });
        }

        let lock_slice = if lock_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(locks, lock_count as usize) }
        };
        let mut lock_vec = Vec::with_capacity(lock_slice.len());
        let mut notation_lock_vec: Vec<NotationLock> = Vec::new();
        for (i, lk) in lock_slice.iter().enumerate() {
            // Notation locks (key / clef) never reach the rhythm pipeline: they are split off here.
            let notation_kind = match lk.kind {
                6 | 7 | 8 | 9 => Some(lk.kind),
                _ => None,
            };
            if let Some(nk) = notation_kind {
                if !lk.time_sec.is_finite() {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!("locks[{i}].time_sec must be finite"),
                    );
                }
                let end_time_sec = if lk.has_end_time != 0 {
                    if !lk.end_time_sec.is_finite() {
                        return fail_global(
                            MTS_Status::InvalidArgument,
                            format!("locks[{i}].end_time_sec must be finite"),
                        );
                    }
                    Some(lk.end_time_sec)
                } else {
                    None
                };
                if lk.has_int_value != 1 || lk.has_float_value != 0 {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!(
                            "locks[{i}] (kind {nk}) requires has_int_value == 1 and no float value"
                        ),
                    );
                }
                let v = lk.int_value;
                let kind = match nk {
                    6 | 7 => {
                        if !(-7..=7).contains(&v) {
                            return fail_global(
                                MTS_Status::InvalidArgument,
                                format!("locks[{i}] key fifths must be in -7..=7, got {v}"),
                            );
                        }
                        NotationLockKind::Key {
                            fifths: v,
                            mode: if nk == 6 { KeyMode::Major } else { KeyMode::Minor },
                        }
                    }
                    _ => {
                        if v != 1 && v != 2 {
                            return fail_global(
                                MTS_Status::InvalidArgument,
                                format!("locks[{i}] clef staff must be 1 or 2, got {v}"),
                            );
                        }
                        NotationLockKind::Clef {
                            staff: v as u8,
                            clef: if nk == 8 { ClefKind::Treble } else { ClefKind::Bass },
                        }
                    }
                };
                notation_lock_vec.push(NotationLock {
                    kind,
                    time_sec: lk.time_sec,
                    end_time_sec,
                });
                continue;
            }
            let kind = match lk.kind {
                1 => LockKind::Downbeat,
                2 => LockKind::Beat,
                3 => LockKind::Grouping,
                4 => LockKind::TempoScale,
                5 => LockKind::WrittenTs,
                other => {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!("locks[{i}] invalid kind {other}"),
                    );
                }
            };
            if !lk.time_sec.is_finite() {
                return fail_global(
                    MTS_Status::InvalidArgument,
                    format!("locks[{i}].time_sec must be finite"),
                );
            }
            let end_time_sec = if lk.has_end_time != 0 {
                if !lk.end_time_sec.is_finite() {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!("locks[{i}].end_time_sec must be finite"),
                    );
                }
                Some(lk.end_time_sec)
            } else {
                None
            };
            if lk.has_int_value != 0 && lk.has_float_value != 0 {
                return fail_global(
                    MTS_Status::InvalidArgument,
                    format!("locks[{i}] cannot set both has_int_value and has_float_value"),
                );
            }
            let value = if lk.has_int_value != 0 {
                LockValue::Int(lk.int_value)
            } else if lk.has_float_value != 0 {
                if !lk.float_value.is_finite() {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!("locks[{i}].float_value must be finite"),
                    );
                }
                LockValue::Float(lk.float_value)
            } else {
                LockValue::None
            };
            lock_vec.push(UserOverrideLock {
                kind,
                time_sec: lk.time_sec,
                end_time_sec,
                value,
            });
        }

        let mut scfg = SessionConfig::from_runtime_config(&eff_cfg);
        scfg.engrave_musicxml = true;
        scfg.notation_locks = notation_lock_vec;
        if !options.is_null() {
            let opt = unsafe { &*options };
            scfg.mode = match opt.mode {
                MTS_SESSION_MODE_FULL_SCORE => SessionMode::FullScore,
                MTS_SESSION_MODE_GRID_ONLY => SessionMode::GridOnly,
                other => {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!("invalid session mode {other}"),
                    );
                }
            };
            if opt.topk_rerank > 0 {
                scfg.topk_rerank = opt.topk_rerank as usize;
            }
            if !opt.offset_semantics.is_finite() {
                return fail_global(
                    MTS_Status::InvalidArgument,
                    "options.offset_semantics must be finite",
                );
            }
            if opt.offset_semantics >= 0.0 {
                if opt.offset_semantics > 1.0 {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!(
                            "options.offset_semantics must be in [0.0, 1.0] (or < 0 to inherit), got {}",
                            opt.offset_semantics
                        ),
                    );
                }
                eff_cfg.offset_semantics = opt.offset_semantics;
            }
            scfg.trim_silence = opt.trim_silence != 0;
            scfg.engrave_musicxml = opt.engrave_musicxml != 0;
            scfg.engraving_options.simplify = match opt.simplify_mode {
                MTS_SIMPLIFY_NONE => None,
                MTS_SIMPLIFY_CLEAN => Some("clean".to_string()),
                MTS_SIMPLIFY_EASY => Some("easy".to_string()),
                other => {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!("invalid options.simplify_mode {other}"),
                    );
                }
            };
            match opt.has_beat_metre {
                MTS_BEAT_METRE_AUTO => {}
                MTS_BEAT_METRE_DISABLED => scfg.has_beat_metre = false,
                MTS_BEAT_METRE_ENABLED => scfg.has_beat_metre = true,
                other => {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!("invalid options.has_beat_metre {other}"),
                    );
                }
            }
            if opt.model1_batch_size > 0 {
                scfg.model1_batch_size = opt.model1_batch_size as usize;
            }
            if opt.beat_metre_batch_size > 0 {
                scfg.beat_metre_batch_size = opt.beat_metre_batch_size as usize;
            }
            if opt.model2_batch_size > 0 {
                scfg.model2_batch_size = opt.model2_batch_size as usize;
            }
            scfg.title = match opt_cstr_to_string(opt.title, "options.title") {
                Ok(Some(s)) => s,
                Ok(None) => String::new(),
                Err((st, msg)) => return fail_global(st, msg),
            };
            scfg.composer = match opt_cstr_to_string(opt.composer, "options.composer") {
                Ok(Some(s)) => s,
                Ok(None) => String::new(),
                Err((st, msg)) => return fail_global(st, msg),
            };
        }

        let eff_eng = Engine::new(eff_cfg.clone());
        let sess_res = if scfg.mode == SessionMode::GridOnly {
            eff_eng.session_infer_grid(scfg, note_vec, pedal_vec, lock_vec)
        } else {
            eff_eng.session_from_events(scfg, note_vec, pedal_vec, lock_vec)
        };
        let sess = match sess_res {
            Ok(s) => s,
            Err(e) => return fail_global(map_score_error_status(&e), e.to_string()),
        };
        let boxed = Box::new(MTS_Session {
            config: eff_cfg,
            session: sess,
            last_error: None,
        });
        unsafe {
            *out_session = Box::into_raw(boxed);
        }
        MTS_Status::Ok as i32
    })
}

/// Query the next pending session action (`RunModel`, `Done`, or `Cancelled`).
///
/// Caller MUST release `out_action` with `mts_next_action_release` even on `Done`/`Cancelled`.
///
/// # Safety
/// `session` and `out_action` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn mts_session_next(
    session: *mut MTS_Session,
    out_action: *mut MTS_NextAction,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if session.is_null() {
            return fail_global(MTS_Status::NullPointer, "session pointer is null");
        }
        let s = unsafe { &mut *session };
        s.last_error = None;
        if out_action.is_null() {
            return fail_with(&mut s.last_error, MTS_Status::NullPointer, "out_action pointer is null");
        }
        unsafe {
            *out_action = MTS_NextAction::default();
        }
        match s.session.next() {
            Ok(NextAction::Done) => {
                unsafe {
                    (*out_action).kind = MTS_NextActionKind::Done as u32;
                }
                MTS_Status::Ok as i32
            }
            Ok(NextAction::Cancelled) => {
                unsafe {
                    (*out_action).kind = MTS_NextActionKind::Cancelled as u32;
                }
                MTS_Status::Ok as i32
            }
            Ok(NextAction::RunModel(req)) => match build_next_action_from_req(&s.config, req) {
                Ok(act) => {
                    unsafe {
                        *out_action = act;
                    }
                    MTS_Status::Ok as i32
                }
                Err((st, msg)) => fail_with(&mut s.last_error, st, msg),
            },
            Err(e) => fail_with(&mut s.last_error, map_score_error_status(&e), e.to_string()),
        }
    })
}

/// Release memory owned by an `MTS_NextAction` populated by `mts_session_next`.
///
/// # Safety
/// `action` must be NULL or a pointer to an `MTS_NextAction` populated by `mts_session_next`.
#[no_mangle]
pub unsafe extern "C" fn mts_next_action_release(action: *mut MTS_NextAction) {
    guard_ffi_void(|| {
        if action.is_null() {
            return;
        }
        let act = unsafe { &mut *action };
        if !act._internal.is_null() {
            let storage = unsafe { Box::from_raw(act._internal as *mut ActionStorage) };
            for inp in &storage._inputs {
                if !inp.buffer.is_null() {
                    drop(unsafe { Box::from_raw(inp.buffer) });
                }
            }
            drop(storage);
        }
        *act = MTS_NextAction::default();
    });
}

/// Submit validated model output tensors for `request_id` and advance the session state machine.
///
/// # Safety
/// `session` must be non-null; `outputs` must point to `output_count` valid elements when `output_count > 0`.
#[no_mangle]
pub unsafe extern "C" fn mts_session_submit(
    session: *mut MTS_Session,
    request_id: u64,
    outputs: *const MTS_NamedTensorView,
    output_count: u32,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if session.is_null() {
            return fail_global(MTS_Status::NullPointer, "session pointer is null");
        }
        let s = unsafe { &mut *session };
        s.last_error = None;

        let pending = match s.session.next() {
            Ok(NextAction::RunModel(req)) => req,
            Ok(NextAction::Done) => {
                return fail_with(
                    &mut s.last_error,
                    MTS_Status::StateError,
                    "cannot submit to a completed session",
                );
            }
            Ok(NextAction::Cancelled) => {
                return fail_with(
                    &mut s.last_error,
                    MTS_Status::Cancelled,
                    "cannot submit to a cancelled session",
                );
            }
            Err(e) => {
                return fail_with(&mut s.last_error, MTS_Status::StateError, e.to_string());
            }
        };

        if RequestId(request_id) != pending.request_id {
            return fail_with(
                &mut s.last_error,
                MTS_Status::InvalidArgument,
                format!(
                    "stale or mismatched request_id {} (expected {})",
                    request_id, pending.request_id.0
                ),
            );
        }

        let outputs_map = match parse_named_outputs(outputs, output_count) {
            Ok(m) => m,
            Err((st, msg)) => return fail_with(&mut s.last_error, st, msg),
        };
        let model_outputs = match build_model_outputs(&s.session, &pending, outputs_map) {
            Ok(mo) => mo,
            Err((st, msg)) => return fail_with(&mut s.last_error, st, msg),
        };

        if let Err(e) = s.session.submit(RequestId(request_id), model_outputs) {
            return fail_with(&mut s.last_error, map_score_error_status(&e), e.to_string());
        }
        MTS_Status::Ok as i32
    })
}

/// Cancel an active session permanently.
///
/// # Safety
/// `session` must be a valid non-null pointer returned by `mts_session_from_events`.
#[no_mangle]
pub unsafe extern "C" fn mts_session_cancel(session: *mut MTS_Session) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if session.is_null() {
            return fail_global(MTS_Status::NullPointer, "session pointer is null");
        }
        let s = unsafe { &mut *session };
        s.last_error = None;
        s.session.cancel();
        MTS_Status::Ok as i32
    })
}

/// Consume the completed session and construct an owned `MTS_Result`.
///
/// # Safety
/// `session` and `out_result` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn mts_session_take_result(
    session: *mut MTS_Session,
    out_result: *mut *mut MTS_Result,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if out_result.is_null() {
            if !session.is_null() {
                return fail_with(
                    &mut unsafe { &mut *session }.last_error,
                    MTS_Status::NullPointer,
                    "out_result pointer is null",
                );
            }
            return fail_global(MTS_Status::NullPointer, "out_result pointer is null");
        }
        unsafe {
            *out_result = ptr::null_mut();
        }
        if session.is_null() {
            return fail_global(MTS_Status::NullPointer, "session pointer is null");
        }
        let s = unsafe { &mut *session };
        s.last_error = None;

        match s.session.next() {
            Ok(NextAction::Cancelled) => {
                return fail_with(
                    &mut s.last_error,
                    MTS_Status::Cancelled,
                    "cannot take result from a cancelled session",
                );
            }
            Ok(NextAction::RunModel(_)) => {
                return fail_with(
                    &mut s.last_error,
                    MTS_Status::StateError,
                    "session has not finished yet",
                );
            }
            Ok(NextAction::Done) => {}
            Err(e) => {
                return fail_with(&mut s.last_error, MTS_Status::StateError, e.to_string());
            }
        }

        let res = match s.session.take_result() {
            Ok(r) => r,
            Err(e) => {
                return fail_with(&mut s.last_error, MTS_Status::StateError, e.to_string());
            }
        };

        let musicxml_cstr = res
            .musicxml_bytes
            .as_deref()
            .and_then(|bytes| CString::new(bytes).ok());

        // With notation locks, unbounded internal ranges (i32::MAX) are clipped to the printed
        // score extent (last measure of the unfolded layout) before they reach the public JSON.
        let (pub_key_segments, pub_clef_locks) = if res.metadata.notation_locks.is_empty() {
            (None, None)
        } else {
            let extent = res
                .metadata
                .measure_map
                .iter()
                .map(|e| e.measure)
                .max()
                .unwrap_or(res.grid_v2.downbeat_indices.len() as i32)
                .max(1);
            (
                Some(clip_key_segments(&res.metadata.key_segments, extent)),
                res.metadata
                    .clef_locks
                    .as_ref()
                    .map(|c| clip_clef_ranges(c, extent)),
            )
        };

        let score_payload = ScorePayloadJson {
            has_score: res.score.is_some(),
            trim_offset_sec: res.trim_offset_sec,
            grid_v2: &res.grid_v2,
            work_grid_v2: &res.work_grid_v2,
            score: res.score.as_ref(),
            metadata: ScoreMetadataJson {
                model2_decoded: res.metadata.model2_decoded,
                model2_two_pass: res.metadata.model2_two_pass,
                scale_probs: res.metadata.scale_probs,
                num_segments: res.metadata.num_segments,
                metre_segments: &res.metadata.metre_segments,
                metre_qpb_segments: &res.metadata.metre_qpb_segments,
                pickup_quarters: res.metadata.pickup_quarters,
                bar_start_quarters: &res.metadata.bar_start_quarters,
                key_segments: pub_key_segments
                    .as_deref()
                    .unwrap_or(&res.metadata.key_segments),
                tempo_segments: &res.metadata.tempo_segments,
                note_ottava_probs: res.metadata.note_ottava_probs.as_ref(),
                ottava_config: res.metadata.ottava_config.as_ref(),
                measure_map: &res.metadata.measure_map,
                beat_level_confidence: res.metadata.beat_level_confidence.as_ref(),
                repeat_map: res.metadata.repeat_map.as_ref(),
                trim_offset_sec: res.metadata.trim_offset_sec,
                notation_locks: &res.metadata.notation_locks,
                clef_locks: pub_clef_locks.as_ref().or(res.metadata.clef_locks.as_ref()),
            },
        };
        let score_json = match serde_json::to_string(&score_payload) {
            Ok(j) => sanitize_c_string(&j),
            Err(e) => {
                return fail_with(
                    &mut s.last_error,
                    MTS_Status::InvalidArgument,
                    format!("failed to serialize score JSON: {e}"),
                );
            }
        };

        let diag_payload = DiagnosticsPayloadJson {
            requested_topk_rerank: res.requested_topk_rerank,
            effective_topk_rerank: res.effective_topk_rerank,
            rerank_executed: res.rerank_executed,
            rerank_method: &res.rerank_method,
            cand_kinds: &res.cand_kinds,
            trim_offset_sec: res.trim_offset_sec,
            rerank_diagnostics: res.rerank_diagnostics.as_deref(),
            beat_level_confidence: res.metadata.beat_level_confidence.as_ref(),
            measure_map: &res.metadata.measure_map,
        };
        let diag_json = match serde_json::to_string(&diag_payload) {
            Ok(j) => sanitize_c_string(&j),
            Err(e) => {
                return fail_with(
                    &mut s.last_error,
                    MTS_Status::InvalidArgument,
                    format!("failed to serialize diagnostics JSON: {e}"),
                );
            }
        };

        let boxed = Box::new(MTS_Result {
            config: s.config.clone(),
            pipeline_result: res,
            musicxml_cstr,
            score_json_cstr: score_json,
            diagnostics_json_cstr: diag_json,
            last_error: None,
        });
        unsafe {
            *out_result = Box::into_raw(boxed);
        }
        MTS_Status::Ok as i32
    })
}

/// # Safety
/// `session` must be NULL or a valid pointer returned by `mts_session_from_events`.
#[no_mangle]
pub unsafe extern "C" fn mts_session_last_error(session: *const MTS_Session) -> *const c_char {
    guard_ffi_const_ptr(|| {
        if session.is_null() {
            return ptr::null();
        }
        match &unsafe { &*session }.last_error {
            Some(cstr) => cstr.as_ptr(),
            None => ptr::null(),
        }
    })
}

/// # Safety
/// `session` must be NULL or a valid pointer returned by `mts_session_from_events`.
#[no_mangle]
pub unsafe extern "C" fn mts_session_destroy(session: *mut MTS_Session) {
    guard_ffi_void(|| {
        if !session.is_null() {
            drop(unsafe { Box::from_raw(session) });
        }
    });
}

/// Return a borrowed UTF-8 pointer to the MusicXML generated with `result` (valid until `mts_result_destroy`).
///
/// # Safety
/// `result` and `out_utf8` must be valid non-null pointers; `out_len` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn mts_result_musicxml(
    result: *const MTS_Result,
    out_utf8: *mut *const c_char,
    out_len: *mut u64,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if !out_utf8.is_null() {
            unsafe {
                *out_utf8 = ptr::null();
            }
        }
        if !out_len.is_null() {
            unsafe {
                *out_len = 0;
            }
        }
        if result.is_null() || out_utf8.is_null() {
            return fail_global(MTS_Status::NullPointer, "result or out_utf8 pointer is null");
        }
        let r = unsafe { &*result };
        match &r.musicxml_cstr {
            Some(cstr) => copy_borrowed_cstr(cstr, out_utf8, out_len),
            None => fail_global(
                MTS_Status::StateError,
                "result does not contain pre-engraved MusicXML",
            ),
        }
    })
}

/// Return a borrowed UTF-8 pointer to the canonical score & beatgrid JSON (valid until `mts_result_destroy`).
///
/// # Safety
/// `result` and `out_utf8` must be valid non-null pointers; `out_len` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn mts_result_score_json(
    result: *const MTS_Result,
    out_utf8: *mut *const c_char,
    out_len: *mut u64,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if !out_utf8.is_null() {
            unsafe {
                *out_utf8 = ptr::null();
            }
        }
        if !out_len.is_null() {
            unsafe {
                *out_len = 0;
            }
        }
        if result.is_null() || out_utf8.is_null() {
            return fail_global(MTS_Status::NullPointer, "result or out_utf8 pointer is null");
        }
        let r = unsafe { &*result };
        copy_borrowed_cstr(&r.score_json_cstr, out_utf8, out_len)
    })
}

/// Return a borrowed UTF-8 pointer to rerank & confidence diagnostics JSON (valid until `mts_result_destroy`).
///
/// # Safety
/// `result` and `out_utf8` must be valid non-null pointers; `out_len` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn mts_result_diagnostics_json(
    result: *const MTS_Result,
    out_utf8: *mut *const c_char,
    out_len: *mut u64,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if !out_utf8.is_null() {
            unsafe {
                *out_utf8 = ptr::null();
            }
        }
        if !out_len.is_null() {
            unsafe {
                *out_len = 0;
            }
        }
        if result.is_null() || out_utf8.is_null() {
            return fail_global(MTS_Status::NullPointer, "result or out_utf8 pointer is null");
        }
        let r = unsafe { &*result };
        copy_borrowed_cstr(&r.diagnostics_json_cstr, out_utf8, out_len)
    })
}

/// Re-engrave an already decoded `MTS_Result` without re-running neural models.
///
/// Caller owns `*out_utf8` and MUST free it via `mts_string_free(*out_utf8)`.
///
/// # Safety
/// `result` and `out_utf8` must be valid non-null pointers; `options_json` and `out_len` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn mts_result_re_engrave_musicxml(
    result: *mut MTS_Result,
    options_json: *const c_char,
    out_utf8: *mut *mut c_char,
    out_len: *mut u64,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if !out_utf8.is_null() {
            unsafe {
                *out_utf8 = ptr::null_mut();
            }
        }
        if !out_len.is_null() {
            unsafe {
                *out_len = 0;
            }
        }
        if result.is_null() {
            return fail_global(MTS_Status::NullPointer, "result pointer is null");
        }
        let r = unsafe { &mut *result };
        r.last_error = None;
        if out_utf8.is_null() {
            return fail_with(&mut r.last_error, MTS_Status::NullPointer, "out_utf8 pointer is null");
        }

        let engraved = match engrave_result(r, options_json, false) {
            Ok(out) => out,
            Err((st, msg)) => return fail_with(&mut r.last_error, st, msg),
        };
        let len = engraved.xml_bytes.len() as u64;
        let cstr = match CString::new(engraved.xml_bytes) {
            Ok(c) => c,
            Err(e) => {
                return fail_with(
                    &mut r.last_error,
                    MTS_Status::InvalidArgument,
                    format!("MusicXML contains interior NUL byte: {e}"),
                );
            }
        };
        unsafe {
            *out_utf8 = cstr.into_raw();
            if !out_len.is_null() {
                *out_len = len;
            }
        }
        MTS_Status::Ok as i32
    })
}

/// Evidence for the metre of recording time `[start_sec, end_sec)`: written time signatures and
/// pulse groupings ranked by mean posterior, as an owned JSON string (`schema_version` 1).
///
/// Caller owns `*out_json` and MUST free it via `mts_string_free(*out_json)`.
///
/// # Safety
/// `result` and `out_json` must be valid non-null pointers; `out_len` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn mts_result_metre_evidence_json(
    result: *mut MTS_Result,
    start_sec: f64,
    end_sec: f64,
    out_json: *mut *mut c_char,
    out_len: *mut u64,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if !out_json.is_null() {
            unsafe {
                *out_json = ptr::null_mut();
            }
        }
        if !out_len.is_null() {
            unsafe {
                *out_len = 0;
            }
        }
        if result.is_null() {
            return fail_global(MTS_Status::NullPointer, "result pointer is null");
        }
        let r = unsafe { &mut *result };
        r.last_error = None;
        if out_json.is_null() {
            return fail_with(&mut r.last_error, MTS_Status::NullPointer, "out_json pointer is null");
        }

        let evidence = match score_engine::metre_evidence(&r.pipeline_result, start_sec, end_sec) {
            Ok(Some(ev)) => ev,
            Ok(None) => {
                return fail_with(
                    &mut r.last_error,
                    MTS_Status::StateError,
                    "result holds no metre outputs (no BeatMetre or Model 1 data)",
                );
            }
            Err(e) => {
                return fail_with(&mut r.last_error, map_score_error_status(&e), e.to_string());
            }
        };
        let bytes = match serde_json::to_vec(&evidence) {
            Ok(b) => b,
            Err(e) => {
                return fail_with(
                    &mut r.last_error,
                    MTS_Status::InvalidArgument,
                    format!("failed to serialize metre evidence: {e}"),
                );
            }
        };
        let len = bytes.len() as u64;
        let cstr = match CString::new(bytes) {
            Ok(c) => c,
            Err(e) => {
                return fail_with(
                    &mut r.last_error,
                    MTS_Status::InvalidArgument,
                    format!("metre evidence JSON contains interior NUL byte: {e}"),
                );
            }
        };
        unsafe {
            *out_json = cstr.into_raw();
            if !out_len.is_null() {
                *out_len = len;
            }
        }
        MTS_Status::Ok as i32
    })
}

/// Engrave like `mts_result_re_engrave_musicxml` and also describe the engraving: printed
/// measures with their recording times, clefs, this rendition's measure and repeat maps, and
/// (with `"include_notes": true`) the source note of every written note. Both outputs are owned
/// and must be freed with `mts_string_free`; on failure both are NULL.
///
/// # Safety
/// `result` must be a valid result handle; `options_json` NULL or a NUL-terminated UTF-8 string;
/// `out_musicxml` and `out_layout_json` valid pointers; the length pointers NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn mts_result_engrave(
    result: *mut MTS_Result,
    options_json: *const c_char,
    out_musicxml: *mut *mut c_char,
    out_musicxml_len: *mut u64,
    out_layout_json: *mut *mut c_char,
    out_layout_len: *mut u64,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        unsafe {
            if !out_musicxml.is_null() {
                *out_musicxml = ptr::null_mut();
            }
            if !out_musicxml_len.is_null() {
                *out_musicxml_len = 0;
            }
            if !out_layout_json.is_null() {
                *out_layout_json = ptr::null_mut();
            }
            if !out_layout_len.is_null() {
                *out_layout_len = 0;
            }
        }
        if result.is_null() {
            return fail_global(MTS_Status::NullPointer, "result pointer is null");
        }
        let r = unsafe { &mut *result };
        r.last_error = None;
        if out_musicxml.is_null() || out_layout_json.is_null() {
            return fail_with(
                &mut r.last_error,
                MTS_Status::NullPointer,
                "out_musicxml and out_layout_json must not be null",
            );
        }
        // Every output location the caller supplied must be distinct (no overlapping storage).
        let spans: Vec<(usize, usize)> = [
            (out_musicxml as usize, std::mem::size_of::<*mut c_char>()),
            (out_layout_json as usize, std::mem::size_of::<*mut c_char>()),
            (out_musicxml_len as usize, std::mem::size_of::<u64>()),
            (out_layout_len as usize, std::mem::size_of::<u64>()),
        ]
        .into_iter()
        .filter(|&(addr, _)| addr != 0)
        .collect();
        let overlapping = spans.iter().enumerate().any(|(i, &(a, la))| {
            spans[i + 1..]
                .iter()
                .any(|&(b, lb)| a < b.saturating_add(lb) && b < a.saturating_add(la))
        });
        if overlapping {
            return fail_with(
                &mut r.last_error,
                MTS_Status::InvalidArgument,
                "the musicxml and layout outputs must be different pointers",
            );
        }

        let engraved = match engrave_result(r, options_json, true) {
            Ok(out) => out,
            Err((st, msg)) => return fail_with(&mut r.last_error, st, msg),
        };
        let Some(layout) = engraved.layout else {
            return fail_with(
                &mut r.last_error,
                MTS_Status::StateError,
                "engraving returned no layout",
            );
        };
        let layout_json = match serde_json::to_string(&layout) {
            Ok(s) => s,
            Err(e) => {
                return fail_with(
                    &mut r.last_error,
                    MTS_Status::InvalidArgument,
                    format!("failed to serialize layout JSON: {e}"),
                );
            }
        };
        let xml_len = engraved.xml_bytes.len() as u64;
        let layout_len = layout_json.len() as u64;
        // Build both strings before handing either out.
        let (xml_c, layout_c) = match (CString::new(engraved.xml_bytes), CString::new(layout_json)) {
            (Ok(x), Ok(l)) => (x, l),
            _ => {
                return fail_with(
                    &mut r.last_error,
                    MTS_Status::InvalidArgument,
                    "output contains an interior NUL byte",
                );
            }
        };
        unsafe {
            *out_musicxml = xml_c.into_raw();
            *out_layout_json = layout_c.into_raw();
            if !out_musicxml_len.is_null() {
                *out_musicxml_len = xml_len;
            }
            if !out_layout_len.is_null() {
                *out_layout_len = layout_len;
            }
        }
        MTS_Status::Ok as i32
    })
}

/// # Safety
/// `result` must be NULL or a valid pointer returned by `mts_session_take_result`.
#[no_mangle]
pub unsafe extern "C" fn mts_result_last_error(result: *const MTS_Result) -> *const c_char {
    guard_ffi_const_ptr(|| {
        if result.is_null() {
            return ptr::null();
        }
        match &unsafe { &*result }.last_error {
            Some(cstr) => cstr.as_ptr(),
            None => ptr::null(),
        }
    })
}

/// # Safety
/// `result` must be NULL or a valid pointer returned by `mts_session_take_result`.
#[no_mangle]
pub unsafe extern "C" fn mts_result_destroy(result: *mut MTS_Result) {
    guard_ffi_void(|| {
        if !result.is_null() {
            drop(unsafe { Box::from_raw(result) });
        }
    });
}

/// Allocate an aligned f32 tensor buffer owned by Rust for zero-copy `MLMultiArray` leasing.
///
/// # Safety
/// `shape` must point to `rank` valid positive elements (`1 <= rank <= 4`), and `out_buf` must be writable.
#[no_mangle]
pub unsafe extern "C" fn mts_buffer_alloc_f32(
    rank: u32,
    shape: *const u64,
    out_buf: *mut *mut MTS_Buffer,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if out_buf.is_null() {
            return fail_global(MTS_Status::NullPointer, "out_buf pointer is null");
        }
        unsafe {
            *out_buf = ptr::null_mut();
        }
        if shape.is_null() {
            return fail_global(MTS_Status::NullPointer, "shape pointer is null");
        }
        if rank == 0 || rank > MTS_MAX_TENSOR_RANK {
            return fail_global(
                MTS_Status::InvalidArgument,
                format!("invalid rank {rank} (expected 1..={MTS_MAX_TENSOR_RANK})"),
            );
        }
        let dims = unsafe { std::slice::from_raw_parts(shape, rank as usize) };
        let mut shape_usize = Vec::with_capacity(rank as usize);
        let mut total_elems: usize = 1;
        for (i, &d) in dims.iter().enumerate() {
            if d == 0 {
                return fail_global(
                    MTS_Status::InvalidArgument,
                    format!("shape[{i}] must be > 0"),
                );
            }
            let du = match usize::try_from(d) {
                Ok(v) => v,
                Err(_) => {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        format!("shape[{i}] overflows usize"),
                    );
                }
            };
            total_elems = match total_elems.checked_mul(du) {
                Some(n) => n,
                None => {
                    return fail_global(
                        MTS_Status::InvalidArgument,
                        "buffer element count overflow",
                    );
                }
            };
            shape_usize.push(du);
        }
        let byte_len = match total_elems.checked_mul(std::mem::size_of::<f32>()) {
            Some(b) => b,
            None => {
                return fail_global(MTS_Status::InvalidArgument, "buffer byte length overflow");
            }
        };
        if byte_len > isize::MAX as usize {
            return fail_global(
                MTS_Status::InvalidArgument,
                "buffer byte length exceeds isize::MAX",
            );
        }
        match alloc_buffer_from_f32_vec(vec![0.0_f32; total_elems], &shape_usize) {
            Ok(ptr) => {
                unsafe {
                    *out_buf = ptr;
                }
                MTS_Status::Ok as i32
            }
            Err((st, msg)) => fail_global(st, msg),
        }
    })
}

/// Retain an independent lease handle on `buf` (increments internal atomic refcount).
/// Caller must release the returned handle with `mts_buffer_release`.
///
/// # Safety
/// `buf` must be NULL or a valid pointer to an `MTS_Buffer`.
#[no_mangle]
pub unsafe extern "C" fn mts_buffer_retain(buf: *const MTS_Buffer) -> *mut MTS_Buffer {
    guard_ffi_ptr(|| {
        if buf.is_null() {
            return ptr::null_mut();
        }
        let b = unsafe { &*buf };
        Box::into_raw(Box::new(MTS_Buffer {
            inner: Arc::clone(&b.inner),
        }))
    })
}

/// Return a borrowed view onto `buf`; valid until `mts_buffer_release(buf)`.
///
/// # Safety
/// `buf` and `out_view` must be non-null valid pointers.
#[no_mangle]
pub unsafe extern "C" fn mts_buffer_view(
    buf: *const MTS_Buffer,
    out_view: *mut MTS_TensorView,
) -> i32 {
    guard_ffi(|| {
        clear_global_error();
        if buf.is_null() || out_view.is_null() {
            return fail_global(MTS_Status::NullPointer, "buf or out_view pointer is null");
        }
        let b = unsafe { &*buf };
        unsafe {
            *out_view = buffer_view_of(b);
        }
        MTS_Status::Ok as i32
    })
}

/// Return a mutable pointer to `buf`'s f32 data ONLY when uniquely owned (refcount == 1), else NULL.
///
/// # Safety
/// `buf` must be NULL or a valid pointer to an `MTS_Buffer`.
#[no_mangle]
pub unsafe extern "C" fn mts_buffer_data_mut(buf: *mut MTS_Buffer) -> *mut c_void {
    guard_ffi_ptr(|| {
        if buf.is_null() {
            return ptr::null_mut();
        }
        let b = unsafe { &mut *buf };
        match Arc::get_mut(&mut b.inner).and_then(|inner| Arc::get_mut(&mut inner.data)) {
            Some(vec) if !vec.is_empty() => vec.as_mut_ptr() as *mut c_void,
            _ => ptr::null_mut(),
        }
    })
}

/// # Safety
/// `buf` must be NULL or a pointer returned by `mts_buffer_alloc_f32`, `mts_buffer_retain`, or `mts_session_next`.
#[no_mangle]
pub unsafe extern "C" fn mts_buffer_release(buf: *mut MTS_Buffer) {
    guard_ffi_void(|| {
        if !buf.is_null() {
            drop(unsafe { Box::from_raw(buf) });
        }
    });
}

/// Free an owned UTF-8 string returned by `mts_result_re_engrave_musicxml`,
/// `mts_result_engrave` (either of its strings), or `mts_result_metre_evidence_json`.
///
/// # Safety
/// `utf8_str` must be NULL or an owned string returned by one of those functions, not yet freed.
#[no_mangle]
pub unsafe extern "C" fn mts_string_free(utf8_str: *mut c_char) {
    guard_ffi_void(|| {
        if !utf8_str.is_null() {
            drop(unsafe { CString::from_raw(utf8_str) });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    fn make_c_notes() -> (Vec<CString>, Vec<MTS_NoteEvent>, Vec<MTS_PedalInterval>) {
        let mut ids = Vec::with_capacity(24);
        for i in 0..24 {
            ids.push(CString::new(format!("c_{i}")).unwrap());
        }
        let mut notes = Vec::with_capacity(24);
        for (i, id_cs) in ids.iter().enumerate() {
            let t = 1.0 + (i as f64) * 0.5;
            notes.push(MTS_NoteEvent {
                onset_sec: t,
                offset_sec: t + 0.45,
                pitch: if i % 2 == 0 { 60 } else { 48 },
                velocity: 82,
                note_id: id_cs.as_ptr(),
            });
        }
        let pedals = vec![MTS_PedalInterval {
            onset_sec: 1.0,
            offset_sec: 5.0,
            value: 1.0,
        }];
        (ids, notes, pedals)
    }

    fn make_dummy_outputs(
        model: u32,
        bs: usize,
        sl: usize,
        strided: bool,
    ) -> (Vec<CString>, Vec<Vec<f32>>, Vec<MTS_NamedTensorView>) {
        let mut names = Vec::new();
        let mut bufs: Vec<Vec<f32>> = Vec::new();
        let mut specs: Vec<([u64; 4], [u64; 4], u32)> = Vec::new();

        let push_tensor = |names: &mut Vec<CString>,
                           bufs: &mut Vec<Vec<f32>>,
                           specs: &mut Vec<([u64; 4], [u64; 4], u32)>,
                           name: &str,
                           shape: &[usize],
                           logical: Vec<f32>| {
            names.push(CString::new(name).unwrap());
            let r = shape.len();
            let mut sh = [0u64; 4];
            let mut st = [0u64; 4];
            for (i, &d) in shape.iter().enumerate() {
                sh[i] = d as u64;
            }
            if strided && r == 3 {
                // Row-pad inner stride to demonstrate non-contiguous MLMultiArray support
                let pad_d2 = shape[2] + 3;
                st[2] = 1;
                st[1] = pad_d2 as u64;
                st[0] = (shape[1] * pad_d2) as u64;
                let mut padded = vec![-999.0_f32; shape[0] * shape[1] * pad_d2];
                for i0 in 0..shape[0] {
                    for i1 in 0..shape[1] {
                        for i2 in 0..shape[2] {
                            padded[(i0 * shape[1] + i1) * pad_d2 + i2] =
                                logical[(i0 * shape[1] + i1) * shape[2] + i2];
                        }
                    }
                }
                bufs.push(padded);
            } else if strided && r == 2 {
                let pad_d1 = shape[1] + 2;
                st[1] = 1;
                st[0] = pad_d1 as u64;
                let mut padded = vec![-999.0_f32; shape[0] * pad_d1];
                for i0 in 0..shape[0] {
                    for i1 in 0..shape[1] {
                        padded[i0 * pad_d1 + i1] = logical[i0 * shape[1] + i1];
                    }
                }
                bufs.push(padded);
            } else {
                let mut stride = 1u64;
                for i in (0..r).rev() {
                    st[i] = stride;
                    stride *= sh[i];
                }
                bufs.push(logical);
            }
            specs.push((sh, st, r as u32));
        };

        if model == MTS_ModelKind::Model1 as u32 {
            let tw = sl / 2;
            let mut ev = vec![0.0_f32; bs * sl * NUM_EVENT_CLASSES];
            for b in 0..bs {
                for f in (0..sl).step_by(25) {
                    let idx = (b * sl + f) * NUM_EVENT_CLASSES;
                    if (f / 25) % 4 == 0 {
                        ev[idx + 2] = 6.0;
                    } else {
                        ev[idx + 1] = 6.0;
                    }
                }
            }
            let mut ibi = vec![-6.0_f32; bs * sl * NUM_IBI_BINS];
            for b in 0..bs {
                for f in 0..sl {
                    ibi[(b * sl + f) * NUM_IBI_BINS + 20] = 6.0;
                }
            }
            let mut grp = vec![-4.0_f32; bs * tw * NUM_PULSE_GROUPINGS];
            for b in 0..bs {
                for t in 0..tw {
                    grp[(b * tw + t) * NUM_PULSE_GROUPINGS + 2] = 4.0;
                }
            }
            let mut wts = vec![-4.0_f32; bs * tw * NUM_WRITTEN_TS];
            for b in 0..bs {
                for t in 0..tw {
                    wts[(b * tw + t) * NUM_WRITTEN_TS] = 4.0;
                }
            }
            push_tensor(&mut names, &mut bufs, &mut specs, "event_logits", &[bs, sl, NUM_EVENT_CLASSES], ev);
            push_tensor(&mut names, &mut bufs, &mut specs, "ibi_logits", &[bs, sl, NUM_IBI_BINS], ibi);
            push_tensor(&mut names, &mut bufs, &mut specs, "phase_sc", &[bs, sl, 2], vec![0.0; bs * sl * 2]);
            push_tensor(&mut names, &mut bufs, &mut specs, "subframe", &[bs, sl], vec![0.0; bs * sl]);
            push_tensor(&mut names, &mut bufs, &mut specs, "subbeat_logits", &[bs, sl], vec![0.0; bs * sl]);
            push_tensor(&mut names, &mut bufs, &mut specs, "grouping_logits", &[bs, tw, NUM_PULSE_GROUPINGS], grp);
            push_tensor(&mut names, &mut bufs, &mut specs, "written_ts_logits", &[bs, tw, NUM_WRITTEN_TS], wts);
            push_tensor(&mut names, &mut bufs, &mut specs, "ts_change_logits", &[bs, tw], vec![-5.0; bs * tw]);
        } else if model == MTS_ModelKind::BeatMetre as u32 {
            let mut db = vec![-4.0_f32; bs * sl];
            for b in 0..bs {
                for i in (0..sl).step_by(4) {
                    db[b * sl + i] = 4.0;
                }
            }
            let mut oct = vec![-4.0_f32; bs * sl * 3];
            for b in 0..bs {
                for i in 0..sl {
                    oct[(b * sl + i) * 3 + 1] = 4.0;
                }
            }
            push_tensor(&mut names, &mut bufs, &mut specs, "downbeat_logits", &[bs, sl], db);
            push_tensor(&mut names, &mut bufs, &mut specs, "grouping_logits", &[bs, sl, NUM_PULSE_GROUPINGS], vec![0.0; bs * sl * NUM_PULSE_GROUPINGS]);
            push_tensor(&mut names, &mut bufs, &mut specs, "written_ts_logits", &[bs, sl, NUM_WRITTEN_TS], vec![0.0; bs * sl * NUM_WRITTEN_TS]);
            push_tensor(&mut names, &mut bufs, &mut specs, "octave_logits", &[bs, sl, 3], oct);
        } else if model == MTS_ModelKind::Model2Pass1 as u32 {
            let mut on = vec![-4.0_f32; bs * M2_WINDOW_NOTES * NUM_ONSET_CLASSES];
            for b in 0..bs {
                for n in 0..M2_WINDOW_NOTES {
                    on[(b * M2_WINDOW_NOTES + n) * NUM_ONSET_CLASSES + 13] = 4.0;
                }
            }
            let mut sc = vec![0.0_f32; bs * 3];
            for b in 0..bs {
                sc[b * 3 + 1] = 5.0;
            }
            push_tensor(&mut names, &mut bufs, &mut specs, "onset_logits", &[bs, M2_WINDOW_NOTES, NUM_ONSET_CLASSES], on);
            push_tensor(&mut names, &mut bufs, &mut specs, "staff_logits", &[bs, M2_WINDOW_NOTES, 2], vec![0.0; bs * M2_WINDOW_NOTES * 2]);
            push_tensor(&mut names, &mut bufs, &mut specs, "scale_logits", &[bs, 3], sc);
        } else {
            let mut dur = vec![-4.0_f32; bs * M2_WINDOW_NOTES * NUM_DURATION_CLASSES];
            for b in 0..bs {
                for n in 0..M2_WINDOW_NOTES {
                    dur[(b * M2_WINDOW_NOTES + n) * NUM_DURATION_CLASSES + 7] = 4.0;
                }
            }
            let v_dim = M2_WINDOW_NOTES + 2;
            push_tensor(&mut names, &mut bufs, &mut specs, "duration_logits", &[bs, M2_WINDOW_NOTES, NUM_DURATION_CLASSES], dur);
            push_tensor(&mut names, &mut bufs, &mut specs, "voice_logits", &[bs, M2_WINDOW_NOTES, v_dim], vec![0.0; bs * M2_WINDOW_NOTES * v_dim]);
            push_tensor(&mut names, &mut bufs, &mut specs, "ottava_logits", &[bs, M2_WINDOW_NOTES, NUM_OTTAVA_CLASSES], vec![0.0; bs * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES]);
        }

        let mut views = Vec::with_capacity(names.len());
        for i in 0..names.len() {
            views.push(MTS_NamedTensorView {
                name: names[i].as_ptr(),
                view: MTS_TensorView {
                    data: bufs[i].as_ptr() as *const c_void,
                    byte_length: (bufs[i].len() * 4) as u64,
                    dtype: MTS_DTYPE_F32,
                    rank: specs[i].2,
                    shape: specs[i].0,
                    strides: specs[i].1,
                },
            });
        }
        (names, bufs, views)
    }

    #[test]
    fn full_c_abi_lifecycle_strided_submit_reengrave_and_error_guards() {
        assert_eq!(mts_abi_version(), 1);
        unsafe {
            assert_eq!(
                mts_engine_create(ptr::null(), ptr::null_mut()),
                MTS_Status::NullPointer as i32
            );
            let bad_cfg = CString::new(r#"{"schema_version": 1}"#).unwrap();
            let mut bad_eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(
                mts_engine_create(bad_cfg.as_ptr(), &mut bad_eng),
                MTS_Status::ConfigError as i32
            );
            assert!(bad_eng.is_null());
            assert!(!mts_last_error_message().is_null());

            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(
                mts_engine_create(ptr::null(), &mut eng),
                MTS_Status::Ok as i32
            );
            assert!(!eng.is_null());
            assert_eq!(mts_engine_schema_version(eng), 2);
            assert!(mts_engine_last_error(eng).is_null());

            let (_ids, notes, pedals) = make_c_notes();
            let mut opts = MTS_SessionOptions::default();
            assert_eq!(mts_session_options_default(&mut opts), MTS_Status::Ok as i32);
            let title = CString::new("FFI Smoke").unwrap();
            opts.title = title.as_ptr();
            opts.topk_rerank = 2;

            let mut sess: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    pedals.as_ptr(),
                    pedals.len() as u32,
                    ptr::null(),
                    0,
                    &opts,
                    &mut sess,
                ),
                MTS_Status::Ok as i32
            );
            assert!(!sess.is_null());

            // Buffer retain/release & checked arithmetic tests
            let mut buf: *mut MTS_Buffer = ptr::null_mut();
            let shape = [1u64, 512, 64];
            assert_eq!(
                mts_buffer_alloc_f32(3, shape.as_ptr(), &mut buf),
                MTS_Status::Ok as i32
            );
            assert!(!mts_buffer_data_mut(buf).is_null());
            let retained = mts_buffer_retain(buf);
            assert!(!retained.is_null());
            assert!(mts_buffer_data_mut(buf).is_null()); // aliased!
            let mut view = MTS_TensorView::default();
            assert_eq!(mts_buffer_view(retained, &mut view), MTS_Status::Ok as i32);
            assert_eq!(view.strides, [512 * 64, 64, 1, 0]);
            mts_buffer_release(buf);
            mts_buffer_release(retained);

            let overflow_shape = [u64::MAX, 4];
            assert_eq!(
                mts_buffer_alloc_f32(2, overflow_shape.as_ptr(), &mut buf),
                MTS_Status::InvalidArgument as i32
            );

            // Drive session with strided outputs & validate error paths
            let mut tested_bad_submit = false;
            loop {
                let mut act = MTS_NextAction::default();
                assert_eq!(mts_session_next(sess, &mut act), MTS_Status::Ok as i32);
                if act.kind == MTS_NextActionKind::Done as u32 {
                    mts_next_action_release(&mut act);
                    break;
                }
                assert_eq!(act.kind, MTS_NextActionKind::RunModel as u32);
                assert!(act.request.input_count >= 2);
                let first_inp = &*act.request.inputs;
                let lease = mts_buffer_retain(first_inp.buffer);
                assert!(!lease.is_null());

                let (_n, _b, mut views) = make_dummy_outputs(
                    act.request.model,
                    act.request.batch_size as usize,
                    act.request.seq_len as usize,
                    true,
                );
                if !tested_bad_submit {
                    tested_bad_submit = true;
                    // Wrong dtype rejected while preserving pending_request
                    views[0].view.dtype = MTS_DTYPE_F64;
                    assert_eq!(
                        mts_session_submit(
                            sess,
                            act.request.request_id,
                            views.as_ptr(),
                            views.len() as u32,
                        ),
                        MTS_Status::InvalidArgument as i32
                    );
                    assert!(!mts_session_last_error(sess).is_null());
                    views[0].view.dtype = MTS_DTYPE_F32;

                    // Stale request_id rejected
                    assert_eq!(
                        mts_session_submit(
                            sess,
                            act.request.request_id + 99,
                            views.as_ptr(),
                            views.len() as u32,
                        ),
                        MTS_Status::InvalidArgument as i32
                    );

                    // Undersized byte_length rejected
                    let orig_bl = views[0].view.byte_length;
                    views[0].view.byte_length = 4;
                    assert_eq!(
                        mts_session_submit(
                            sess,
                            act.request.request_id,
                            views.as_ptr(),
                            views.len() as u32,
                        ),
                        MTS_Status::InvalidArgument as i32
                    );
                    views[0].view.byte_length = orig_bl;
                }

                let rc = mts_session_submit(
                    sess,
                    act.request.request_id,
                    views.as_ptr(),
                    views.len() as u32,
                );
                assert_eq!(
                    rc,
                    MTS_Status::Ok as i32,
                    "submit failed: {:?}",
                    CStr::from_ptr(mts_session_last_error(sess))
                );
                mts_next_action_release(&mut act);
                // Lease remains valid even after mts_next_action_release!
                let mut leased_view = MTS_TensorView::default();
                assert_eq!(mts_buffer_view(lease, &mut leased_view), MTS_Status::Ok as i32);
                assert!(!leased_view.data.is_null());
                mts_buffer_release(lease);
            }

            let mut res: *mut MTS_Result = ptr::null_mut();
            assert_eq!(mts_session_take_result(sess, &mut res), MTS_Status::Ok as i32);
            assert!(!res.is_null());

            let mut xml_ptr: *const c_char = ptr::null();
            let mut xml_len: u64 = 0;
            assert_eq!(
                mts_result_musicxml(res, &mut xml_ptr, &mut xml_len),
                MTS_Status::Ok as i32
            );
            let xml_str = CStr::from_ptr(xml_ptr).to_str().unwrap();
            assert_eq!(xml_str.len() as u64, xml_len);
            assert!(xml_str.contains("<work-title>FFI Smoke</work-title>"));

            let mut score_ptr: *const c_char = ptr::null();
            assert_eq!(
                mts_result_score_json(res, &mut score_ptr, ptr::null_mut()),
                MTS_Status::Ok as i32
            );
            assert!(CStr::from_ptr(score_ptr).to_str().unwrap().contains("\"has_score\":true"));

            let mut diag_ptr: *const c_char = ptr::null();
            assert_eq!(
                mts_result_diagnostics_json(res, &mut diag_ptr, ptr::null_mut()),
                MTS_Status::Ok as i32
            );
            assert!(CStr::from_ptr(diag_ptr).to_str().unwrap().contains("\"rerank_method\""));

            let re_opts = CString::new(r#"{"simplify":"easy","title":"Easy FFI"}"#).unwrap();
            let mut re_xml: *mut c_char = ptr::null_mut();
            let mut re_len: u64 = 0;
            assert_eq!(
                mts_result_re_engrave_musicxml(res, re_opts.as_ptr(), &mut re_xml, &mut re_len),
                MTS_Status::Ok as i32
            );
            let re_str = CStr::from_ptr(re_xml).to_str().unwrap();
            assert_eq!(re_str.len() as u64, re_len);
            assert!(re_str.contains("<work-title>Easy FFI</work-title>"));

            // Engrave with layout: identical MusicXML, plus a layout describing it.
            let lay_opts =
                CString::new(r#"{"simplify":"easy","title":"Easy FFI","include_notes":true}"#).unwrap();
            let (mut lx, mut lx_len, mut lj, mut lj_len) =
                (ptr::null_mut::<c_char>(), 0u64, ptr::null_mut::<c_char>(), 0u64);
            assert_eq!(
                mts_result_engrave(res, lay_opts.as_ptr(), &mut lx, &mut lx_len, &mut lj, &mut lj_len),
                MTS_Status::Ok as i32
            );
            let lx_str = CStr::from_ptr(lx).to_str().unwrap();
            assert_eq!(lx_str, re_str);
            assert_eq!(lx_len, re_len);
            let lj_str = CStr::from_ptr(lj).to_str().unwrap();
            assert_eq!(lj_str.len() as u64, lj_len);
            let layout: serde_json::Value = serde_json::from_str(lj_str).unwrap();
            assert_eq!(layout["schema_version"], 1);
            assert_eq!(layout["divisions"], 24);
            let printed = layout["printed_measures"].as_array().unwrap();
            assert_eq!(printed.len(), lx_str.matches("<measure ").count());
            let rows = layout["notes"].as_array().unwrap();
            let pitched = lx_str.matches("<note").count() - lx_str.matches("<rest").count();
            assert_eq!(rows.len(), pitched);
            assert!(rows.iter().all(|r| r["note_id"].is_string()));
            assert!(printed.iter().all(|m| !m["passes"].as_array().unwrap().is_empty()));
            mts_string_free(lx);
            mts_string_free(lj);
            mts_string_free(re_xml);

            // Without include_notes the layout has no note rows.
            let (mut lx, mut lj) = (ptr::null_mut::<c_char>(), ptr::null_mut::<c_char>());
            assert_eq!(
                mts_result_engrave(res, ptr::null(), &mut lx, ptr::null_mut(), &mut lj, ptr::null_mut()),
                MTS_Status::Ok as i32
            );
            let layout: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(lj).to_str().unwrap()).unwrap();
            assert!(layout.get("notes").is_none());
            mts_string_free(lx);
            mts_string_free(lj);

            // detect_repeats=false is the engraving no repeat qualifies for.
            let off = CString::new(r#"{"detect_repeats":false}"#).unwrap();
            let never = CString::new(r#"{"repeat_config":{"min_bars":9999}}"#).unwrap();
            let (mut a, mut b) = (ptr::null_mut::<c_char>(), ptr::null_mut::<c_char>());
            assert_eq!(
                mts_result_re_engrave_musicxml(res, off.as_ptr(), &mut a, ptr::null_mut()),
                MTS_Status::Ok as i32
            );
            assert_eq!(
                mts_result_re_engrave_musicxml(res, never.as_ptr(), &mut b, ptr::null_mut()),
                MTS_Status::Ok as i32
            );
            assert_eq!(CStr::from_ptr(a), CStr::from_ptr(b));
            mts_string_free(a);
            mts_string_free(b);

            // Extreme repeat thresholds are accepted and neither overflow nor stall detection.
            for extreme in [
                r#"{"repeat_config":{"min_bars":1073741824}}"#,
                r#"{"repeat_config":{"min_bars":18446744073709551615}}"#,
                r#"{"repeat_config":{"min_bars":1,"max_volta_bars":18446744073709551615}}"#,
            ] {
                let o = CString::new(extreme).unwrap();
                let (mut lx, mut lj) = (ptr::null_mut::<c_char>(), ptr::null_mut::<c_char>());
                let t0 = std::time::Instant::now();
                assert_eq!(
                    mts_result_engrave(res, o.as_ptr(), &mut lx, ptr::null_mut(), &mut lj, ptr::null_mut()),
                    MTS_Status::Ok as i32,
                    "{extreme}"
                );
                assert!(t0.elapsed().as_secs() < 10, "{extreme}");
                mts_string_free(lx);
                mts_string_free(lj);
            }

            // Contradictory or misplaced options, and null outputs, fail with both outputs NULL.
            for bad in [
                r#"{"detect_repeats":false,"repeat_config":{"min_bars":8}}"#,
                r#"{"detect_repeats":"no"}"#,
                r#"[null,null,null,null,null,null,null,null,false,true]"#,
                r#""easy""#,
                r#"{"simplify_config":{"max_voices_per_staff":65}}"#,
                r#"{"simplify":"clean","simplify":"easy"}"#,
                r#"{"repeat_config":{"min_bars":4},"repeat_config":{"min_bars":5}}"#,
                r#"{"detect_repeats":false,"repeat_config":null}"#,
                r#"{"detect_repeats":null}"#,
                r#"{"include_notes":null}"#,
                r#"{"ottava_config":{"min_notes":1,"treble_min_pitch":-2147483648}}"#,
                r#"{"ottava_config":{"min_notes":1,"bass_max_pitch":2147483647}}"#,
                r#"{"simplify_config":{"max_voices_per_staff":18446744073709551615}}"#,
            ] {
                let o = CString::new(bad).unwrap();
                let (mut lx, mut lj) = (1usize as *mut c_char, 1usize as *mut c_char);
                assert_eq!(
                    mts_result_engrave(res, o.as_ptr(), &mut lx, ptr::null_mut(), &mut lj, ptr::null_mut()),
                    MTS_Status::InvalidArgument as i32,
                    "{bad}"
                );
                assert!(lx.is_null() && lj.is_null());
                assert!(!mts_result_last_error(res).is_null());
            }
            for notes_on_plain in [
                r#"{"include_notes":true}"#,
                r#"{"include_notes":null}"#,
                "[]",
                r#"{"simplify":"clean","simplify":"easy"}"#,
                r#"{"ottava_config":{"min_notes":1,"treble_min_pitch":-2147483648}}"#,
            ] {
                let notes_on_plain = CString::new(notes_on_plain).unwrap();
                let mut px = ptr::null_mut::<c_char>();
                assert_eq!(
                    mts_result_re_engrave_musicxml(res, notes_on_plain.as_ptr(), &mut px, ptr::null_mut()),
                    MTS_Status::InvalidArgument as i32
                );
                assert!(px.is_null());
            }
            // The largest accepted voice count still engraves.
            let many_voices = CString::new(r#"{"simplify_config":{"max_voices_per_staff":64}}"#).unwrap();
            let mut px = ptr::null_mut::<c_char>();
            assert_eq!(
                mts_result_re_engrave_musicxml(res, many_voices.as_ptr(), &mut px, ptr::null_mut()),
                MTS_Status::Ok as i32
            );
            mts_string_free(px);
            let mut lx = 1usize as *mut c_char;
            assert_eq!(
                mts_result_engrave(res, ptr::null(), &mut lx, ptr::null_mut(), ptr::null_mut(), ptr::null_mut()),
                MTS_Status::NullPointer as i32
            );
            assert!(lx.is_null());
            let mut same = ptr::null_mut::<c_char>();
            let same_p: *mut *mut c_char = &mut same;
            assert_eq!(
                mts_result_engrave(res, ptr::null(), same_p, ptr::null_mut(), same_p, ptr::null_mut()),
                MTS_Status::InvalidArgument as i32
            );
            assert!(same.is_null());
            let (mut lx, mut lj, mut shared_len) =
                (1usize as *mut c_char, 1usize as *mut c_char, 7u64);
            let len_p: *mut u64 = &mut shared_len;
            assert_eq!(
                mts_result_engrave(res, ptr::null(), &mut lx, len_p, &mut lj, len_p),
                MTS_Status::InvalidArgument as i32
            );
            assert!(lx.is_null() && lj.is_null());
            assert_eq!(shared_len, 0);
            // A length pointer sharing storage with a string output.
            let mut slot: u64 = 0;
            let slot_p: *mut u64 = &mut slot;
            let mut lj = 1usize as *mut c_char;
            assert_eq!(
                mts_result_engrave(res, ptr::null(), slot_p as *mut *mut c_char, ptr::null_mut(), &mut lj, slot_p),
                MTS_Status::InvalidArgument as i32
            );
            assert!(lj.is_null());
            assert_eq!(slot, 0);

            // Invalid re-engrave JSON sets result last error cleanly
            let bad_re = CString::new(r#"{"simplify":"bogus"}"#).unwrap();
            let mut bad_xml: *mut c_char = ptr::null_mut();
            assert_eq!(
                mts_result_re_engrave_musicxml(res, bad_re.as_ptr(), &mut bad_xml, ptr::null_mut()),
                MTS_Status::InvalidArgument as i32
            );
            assert!(bad_xml.is_null());
            assert!(!mts_result_last_error(res).is_null());

            // Metre evidence: final BeatMetre outputs (uniform dummy logits -> uniform posteriors).
            // Notes span 1.0..12.5 s of recording time.
            let mut ev_json: *mut c_char = ptr::null_mut();
            let mut ev_len: u64 = 0;
            assert_eq!(
                mts_result_metre_evidence_json(res, 0.0, 1000.0, &mut ev_json, &mut ev_len),
                MTS_Status::Ok as i32
            );
            assert!(mts_result_last_error(res).is_null());
            let ev_str = CStr::from_ptr(ev_json).to_str().unwrap().to_string();
            assert_eq!(ev_str.len() as u64, ev_len);
            mts_string_free(ev_json);
            let ev: serde_json::Value = serde_json::from_str(&ev_str).unwrap();
            assert_eq!(ev["schema_version"], 1);
            assert_eq!(ev["source"], "beat_metre");
            assert_eq!(ev["sample_unit"], "beat");
            assert!(ev["sample_count"].as_u64().unwrap() > 0);
            assert_eq!(ev["start_sec"], 0.0);
            assert_eq!(ev["end_sec"], 1000.0);
            for (key, n) in [("written_ts", NUM_WRITTEN_TS), ("pulse_grouping", NUM_PULSE_GROUPINGS)] {
                let list = ev[key].as_array().unwrap();
                assert_eq!(list.len(), n);
                let sum: f64 = list.iter().map(|c| c["probability"].as_f64().unwrap()).sum();
                assert!((sum - 1.0).abs() < 1e-4, "{key} probabilities sum to {sum}");
                assert!(list[0]["label"].is_string());
            }

            // Empty range is OK with zero samples.
            assert_eq!(
                mts_result_metre_evidence_json(res, 5000.0, 6000.0, &mut ev_json, &mut ev_len),
                MTS_Status::Ok as i32
            );
            let ev0: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(ev_json).to_str().unwrap()).unwrap();
            mts_string_free(ev_json);
            assert_eq!(ev0["sample_count"], 0);
            assert!(ev0["written_ts"].as_array().unwrap().is_empty());
            assert!(ev0["pulse_grouping"].as_array().unwrap().is_empty());

            // Invalid ranges and NULL pointers null the outputs and set the right status.
            for (s0, e0) in [(1.0, 1.0), (2.0, 1.0), (f64::NAN, 1.0), (0.0, f64::INFINITY)] {
                ev_json = 0x1 as *mut c_char;
                ev_len = 99;
                assert_eq!(
                    mts_result_metre_evidence_json(res, s0, e0, &mut ev_json, &mut ev_len),
                    MTS_Status::InvalidArgument as i32
                );
                assert!(ev_json.is_null());
                assert_eq!(ev_len, 0);
                assert!(!mts_result_last_error(res).is_null());
            }
            ev_json = 0x1 as *mut c_char;
            assert_eq!(
                mts_result_metre_evidence_json(ptr::null_mut(), 0.0, 1.0, &mut ev_json, &mut ev_len),
                MTS_Status::NullPointer as i32
            );
            assert!(ev_json.is_null());
            // A previous range error is replaced by the NULL-output error on the result.
            assert_eq!(
                mts_result_metre_evidence_json(res, 2.0, 1.0, &mut ev_json, &mut ev_len),
                MTS_Status::InvalidArgument as i32
            );
            assert!(CStr::from_ptr(mts_result_last_error(res)).to_str().unwrap().contains("range"));
            assert_eq!(
                mts_result_metre_evidence_json(res, 0.0, 1.0, ptr::null_mut(), &mut ev_len),
                MTS_Status::NullPointer as i32
            );
            assert!(CStr::from_ptr(mts_result_last_error(res))
                .to_str()
                .unwrap()
                .contains("out_json"));
            assert_eq!(
                mts_result_metre_evidence_json(res, 0.0, 1.0, &mut ev_json, ptr::null_mut()),
                MTS_Status::Ok as i32
            );
            mts_string_free(ev_json);

            // Non-finite model outputs in the selected samples are an error, never `null` JSON.
            (*res).pipeline_result.final_bm.as_mut().unwrap().written_ts_probs[0] = f32::NAN;
            ev_json = 0x1 as *mut c_char;
            ev_len = 99;
            assert_eq!(
                mts_result_metre_evidence_json(res, 0.0, 1000.0, &mut ev_json, &mut ev_len),
                MTS_Status::InvalidArgument as i32
            );
            assert!(ev_json.is_null());
            assert_eq!(ev_len, 0);
            assert!(CStr::from_ptr(mts_result_last_error(res))
                .to_str()
                .unwrap()
                .contains("non-finite"));

            mts_result_destroy(res);
            mts_session_destroy(sess);

            // Cancellation flow
            let mut sess_c: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    pedals.as_ptr(),
                    pedals.len() as u32,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &mut sess_c,
                ),
                MTS_Status::Ok as i32
            );
            assert_eq!(mts_session_cancel(sess_c), MTS_Status::Ok as i32);
            let mut act_c = MTS_NextAction::default();
            assert_eq!(mts_session_next(sess_c, &mut act_c), MTS_Status::Ok as i32);
            assert_eq!(act_c.kind, MTS_NextActionKind::Cancelled as u32);
            mts_next_action_release(&mut act_c);
            let mut res_c: *mut MTS_Result = ptr::null_mut();
            assert_eq!(
                mts_session_take_result(sess_c, &mut res_c),
                MTS_Status::Cancelled as i32
            );
            assert!(res_c.is_null());
            mts_session_destroy(sess_c);

            mts_engine_destroy(eng);
        }
    }

    #[test]
    fn metre_evidence_falls_back_to_model1_when_beat_metre_disabled() {
        unsafe {
            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(mts_engine_create(ptr::null(), &mut eng), MTS_Status::Ok as i32);
            let (_ids, notes, pedals) = make_c_notes();
            let mut opts = MTS_SessionOptions::default();
            assert_eq!(mts_session_options_default(&mut opts), MTS_Status::Ok as i32);
            opts.mode = MTS_SESSION_MODE_GRID_ONLY;
            opts.has_beat_metre = MTS_BEAT_METRE_DISABLED;
            opts.engrave_musicxml = 0;
            let mut sess: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    pedals.as_ptr(),
                    pedals.len() as u32,
                    ptr::null(),
                    0,
                    &opts,
                    &mut sess,
                ),
                MTS_Status::Ok as i32
            );
            loop {
                let mut act = MTS_NextAction::default();
                assert_eq!(mts_session_next(sess, &mut act), MTS_Status::Ok as i32);
                if act.kind == MTS_NextActionKind::Done as u32 {
                    mts_next_action_release(&mut act);
                    break;
                }
                assert_ne!(act.request.model, MTS_ModelKind::BeatMetre as u32);
                let (_n, _b, views) = make_dummy_outputs(
                    act.request.model,
                    act.request.batch_size as usize,
                    act.request.seq_len as usize,
                    false,
                );
                assert_eq!(
                    mts_session_submit(
                        sess,
                        act.request.request_id,
                        views.as_ptr(),
                        views.len() as u32
                    ),
                    MTS_Status::Ok as i32
                );
                mts_next_action_release(&mut act);
            }
            let mut res: *mut MTS_Result = ptr::null_mut();
            assert_eq!(mts_session_take_result(sess, &mut res), MTS_Status::Ok as i32);

            let mut json: *mut c_char = ptr::null_mut();
            assert_eq!(
                mts_result_metre_evidence_json(res, 0.0, 1000.0, &mut json, ptr::null_mut()),
                MTS_Status::Ok as i32
            );
            let ev: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
            mts_string_free(json);
            assert_eq!(ev["source"], "model1");
            assert_eq!(ev["sample_unit"], "token_25hz");
            assert!(ev["sample_count"].as_u64().unwrap() > 0);
            // Dummy Model 1 logits favour written-TS class 0 ("4/4") and grouping 2 ("4-sim").
            assert_eq!(ev["written_ts"][0]["label"], "4/4");
            assert_eq!(ev["pulse_grouping"][0]["label"], "4-sim");
            let sum: f64 = ev["written_ts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c["probability"].as_f64().unwrap())
                .sum();
            assert!((sum - 1.0).abs() < 1e-4);

            mts_result_destroy(res);
            mts_session_destroy(sess);
            mts_engine_destroy(eng);
        }
    }

    #[test]
    fn metre_evidence_without_any_source_is_a_state_error() {
        unsafe {
            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(mts_engine_create(ptr::null(), &mut eng), MTS_Status::Ok as i32);
            let mut opts = MTS_SessionOptions::default();
            assert_eq!(mts_session_options_default(&mut opts), MTS_Status::Ok as i32);
            opts.engrave_musicxml = 0;
            let mut sess: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    &opts,
                    &mut sess,
                ),
                MTS_Status::Ok as i32
            );
            let mut act = MTS_NextAction::default();
            assert_eq!(mts_session_next(sess, &mut act), MTS_Status::Ok as i32);
            assert_eq!(act.kind, MTS_NextActionKind::Done as u32);
            mts_next_action_release(&mut act);
            let mut res: *mut MTS_Result = ptr::null_mut();
            assert_eq!(mts_session_take_result(sess, &mut res), MTS_Status::Ok as i32);

            let mut json: *mut c_char = 0x1 as *mut c_char;
            let mut len: u64 = 99;
            assert_eq!(
                mts_result_metre_evidence_json(res, 0.0, 10.0, &mut json, &mut len),
                MTS_Status::StateError as i32
            );
            assert!(json.is_null());
            assert_eq!(len, 0);
            assert!(CStr::from_ptr(mts_result_last_error(res))
                .to_str()
                .unwrap()
                .contains("no metre outputs"));

            mts_result_destroy(res);
            mts_session_destroy(sess);
            mts_engine_destroy(eng);
        }
    }

    fn ulock(kind: u32, t0: f64, t1: Option<f64>, int_value: Option<i32>) -> MTS_UserLock {
        MTS_UserLock {
            kind,
            has_end_time: t1.is_some() as u8,
            has_int_value: int_value.is_some() as u8,
            has_float_value: 0,
            _reserved: 0,
            time_sec: t0,
            end_time_sec: t1.unwrap_or(0.0),
            int_value: int_value.unwrap_or(0),
            _pad: 0,
            float_value: 0.0,
        }
    }

    /// Run a session with `locks` to completion and return `(musicxml, score_json, result)`.
    unsafe fn run_ffi_session(
        eng: *const MTS_Engine,
        locks: &[MTS_UserLock],
        long_tail: bool,
    ) -> (String, String, *mut MTS_Result) {
        let (_ids, notes, pedals) = make_c_notes();
        let mut sess: *mut MTS_Session = ptr::null_mut();
        let rc = mts_session_from_events(
            eng,
            notes.as_ptr(),
            notes.len() as u32,
            pedals.as_ptr(),
            pedals.len() as u32,
            if locks.is_empty() { ptr::null() } else { locks.as_ptr() },
            locks.len() as u32,
            ptr::null(),
            &mut sess,
        );
        assert_eq!(rc, MTS_Status::Ok as i32);
        loop {
            let mut act = MTS_NextAction::default();
            assert_eq!(mts_session_next(sess, &mut act), MTS_Status::Ok as i32);
            if act.kind == MTS_NextActionKind::Done as u32 {
                mts_next_action_release(&mut act);
                break;
            }
            let (_n, mut bufs, views) = make_dummy_outputs(
                act.request.model,
                act.request.batch_size as usize,
                act.request.seq_len as usize,
                false,
            );
            if long_tail && act.request.model == MTS_ModelKind::Model2Pass2 as u32 {
                // last note (index 23) becomes a breve (class 23 = 8 quarters): the score prints
                // measures past the last detected downbeat
                bufs[0][23 * NUM_DURATION_CLASSES + 7] = -4.0;
                bufs[0][23 * NUM_DURATION_CLASSES + 23] = 4.0;
            }
            assert_eq!(
                mts_session_submit(sess, act.request.request_id, views.as_ptr(), views.len() as u32),
                MTS_Status::Ok as i32
            );
            mts_next_action_release(&mut act);
        }
        let mut res: *mut MTS_Result = ptr::null_mut();
        assert_eq!(mts_session_take_result(sess, &mut res), MTS_Status::Ok as i32);
        mts_session_destroy(sess);
        let mut xml_ptr: *const c_char = ptr::null();
        assert_eq!(
            mts_result_musicxml(res, &mut xml_ptr, ptr::null_mut()),
            MTS_Status::Ok as i32
        );
        let xml = CStr::from_ptr(xml_ptr).to_str().unwrap().to_string();
        let mut sj: *const c_char = ptr::null();
        assert_eq!(mts_result_score_json(res, &mut sj, ptr::null_mut()), MTS_Status::Ok as i32);
        (xml, CStr::from_ptr(sj).to_str().unwrap().to_string(), res)
    }

    unsafe fn re_engrave(res: *mut MTS_Result, opts_json: &str) -> String {
        let o = CString::new(opts_json).unwrap();
        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            mts_result_re_engrave_musicxml(res, o.as_ptr(), &mut out, ptr::null_mut()),
            MTS_Status::Ok as i32
        );
        let s = CStr::from_ptr(out).to_str().unwrap().to_string();
        mts_string_free(out);
        s
    }

    fn measure_text(xml: &str, n: i32) -> &str {
        let tag = format!("<measure number=\"{n}\">");
        let start = xml.find(&tag).unwrap();
        let rest = &xml[start + tag.len()..];
        &rest[..rest.find("<measure number=").unwrap_or(rest.len())]
    }

    #[test]
    fn notation_locks_validation_and_end_to_end_through_the_c_abi() {
        const KEY_MAJOR: u32 = MTS_LockKind::KeyMajor as u32;
        const KEY_MINOR: u32 = MTS_LockKind::KeyMinor as u32;
        const CLEF_TREBLE: u32 = MTS_LockKind::ClefTreble as u32;
        const CLEF_BASS: u32 = MTS_LockKind::ClefBass as u32;
        assert_eq!((KEY_MAJOR, KEY_MINOR, CLEF_TREBLE, CLEF_BASS), (6, 7, 8, 9));
        unsafe {
            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(mts_engine_create(ptr::null(), &mut eng), MTS_Status::Ok as i32);
            let (_ids, notes, pedals) = make_c_notes();

            // --- validation: every rejection is MTS_STATUS_INVALID_ARGUMENT and leaves out_session NULL
            let bad_cases: Vec<(&str, Vec<MTS_UserLock>)> = vec![
                ("key fifths too large", vec![ulock(KEY_MAJOR, 0.0, None, Some(8))]),
                ("key fifths too small", vec![ulock(KEY_MINOR, 0.0, None, Some(-8))]),
                ("staff 0", vec![ulock(CLEF_BASS, 0.0, None, Some(0))]),
                ("staff 3", vec![ulock(CLEF_TREBLE, 0.0, None, Some(3))]),
                ("no int value", vec![ulock(KEY_MAJOR, 0.0, None, None)]),
                ("has_int_value must be exactly 1", {
                    let mut l = ulock(KEY_MAJOR, 0.0, None, Some(1));
                    l.has_int_value = 2;
                    vec![l]
                }),
                ("float value set", {
                    let mut l = ulock(KEY_MAJOR, 0.0, None, Some(1));
                    l.has_float_value = 1;
                    vec![l]
                }),
                ("end == start", vec![ulock(CLEF_BASS, 2.0, Some(2.0), Some(1))]),
                ("end < start", vec![ulock(CLEF_BASS, 2.0, Some(1.0), Some(1))]),
                ("non-finite time", vec![ulock(KEY_MAJOR, f64::NAN, None, Some(1))]),
                ("non-finite end", vec![ulock(KEY_MAJOR, 0.0, Some(f64::INFINITY), Some(1))]),
                (
                    "conflicting key overlap",
                    vec![
                        ulock(KEY_MAJOR, 0.0, Some(5.0), Some(1)),
                        ulock(KEY_MINOR, 4.0, None, Some(1)),
                    ],
                ),
                (
                    "conflicting clef overlap on one staff",
                    vec![
                        ulock(CLEF_BASS, 0.0, Some(5.0), Some(2)),
                        ulock(CLEF_TREBLE, 1.0, Some(2.0), Some(2)),
                    ],
                ),
            ];
            for (name, locks) in &bad_cases {
                let mut sess: *mut MTS_Session = ptr::null_mut();
                let rc = mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    pedals.as_ptr(),
                    pedals.len() as u32,
                    locks.as_ptr(),
                    locks.len() as u32,
                    ptr::null(),
                    &mut sess,
                );
                assert_eq!(rc, MTS_Status::InvalidArgument as i32, "{name}");
                assert!(sess.is_null(), "{name}");
                assert!(!mts_last_error_message().is_null(), "{name}");
            }
            // unknown kinds stay rejected
            let mut sess: *mut MTS_Session = ptr::null_mut();
            let unk = [ulock(10, 0.0, None, Some(1))];
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    pedals.as_ptr(),
                    pedals.len() as u32,
                    unk.as_ptr(),
                    1,
                    ptr::null(),
                    &mut sess,
                ),
                MTS_Status::InvalidArgument as i32
            );

            // --- default output has no notation fields
            let (plain_xml, plain_json, plain_res) = run_ffi_session(eng, &[], false);
            assert!(!plain_json.contains("notation_locks"));
            assert!(!plain_json.contains("clef_locks"));
            mts_result_destroy(plain_res);

            // --- key + clef locks (identical overlap and distinct staves are accepted)
            let locks = [
                ulock(KEY_MAJOR, 4.0, Some(8.0), Some(-5)),
                ulock(CLEF_TREBLE, 4.0, Some(8.0), Some(2)),
                ulock(CLEF_TREBLE, 5.0, Some(7.0), Some(2)),
                ulock(CLEF_BASS, 100.0, None, Some(1)),
            ];
            let (xml, json, res) = run_ffi_session(eng, &locks, false);
            assert!(json.contains(
                r#""notation_locks":[{"kind":"key_major","fifths":-5,"time_sec":4.0,"end_time_sec":8.0,"start_bar":2,"end_bar":4}"#
            ), "{json}");
            assert!(json.contains(r#"{"kind":"clef_bass","staff":1,"time_sec":100.0,"no_bars":true}"#));
            assert!(json.contains(r#""clef_locks":{"2":[{"start_bar":2,"end_bar":4,"clef":"treble"}]}"#));
            assert_ne!(xml, plain_xml);
            assert!(measure_text(&xml, 3).contains("<fifths>-5</fifths>"));
            assert!(measure_text(&xml, 3).contains("<clef number=\"2\">\n          <sign>G</sign>"));
            assert!(measure_text(&xml, 5).contains("<clef number=\"2\">\n          <sign>F</sign>"));

            // --- every later re-engraving honours the pins
            for re_opts in [
                r#"{}"#,
                r#"{"simplify":"easy"}"#,
                r#"{"simplify":"clean"}"#,
                r#"{"repeat_config":{"min_bars":4}}"#,
            ] {
                let re = re_engrave(res, re_opts);
                assert!(measure_text(&re, 3).contains("<fifths>-5</fifths>"), "{re_opts}");
                assert!(
                    measure_text(&re, 3).contains("<clef number=\"2\">\n          <sign>G</sign>"),
                    "{re_opts}"
                );
                assert!(
                    measure_text(&re, 5).contains("<clef number=\"2\">\n          <sign>F</sign>"),
                    "{re_opts}"
                );
            }
            mts_result_destroy(res);

            // --- a notation lock mixed with rhythm locks: both kinds are accepted together
            let mixed = [
                ulock(MTS_LockKind::Downbeat as u32, 0.65, None, None),
                ulock(KEY_MINOR, 0.0, Some(3.0), Some(2)),
            ];
            let (mxml, _mjson, mres) = run_ffi_session(eng, &mixed, false);
            assert!(measure_text(&mxml, 1).contains("<mode>minor</mode>"));
            mts_result_destroy(mres);
            mts_engine_destroy(eng);
        }
    }

    #[test]
    fn notation_lock_json_is_finite_and_reaches_sustained_tail_through_the_c_abi() {
        unsafe {
            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(mts_engine_create(ptr::null(), &mut eng), MTS_Status::Ok as i32);
            let (_x, plain_json, plain) = run_ffi_session(eng, &[], true);
            let pj: serde_json::Value = serde_json::from_str(&plain_json).unwrap();
            let n_down = pj["grid_v2"]["downbeat_indices"].as_array().unwrap().len() as i64;
            let extent = pj["metadata"]["measure_map"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e["measure"].as_i64().unwrap())
                .max()
                .unwrap();
            assert!(extent > n_down, "sustained note adds measures: {extent} vs {n_down}");
            let start = |m: i64| {
                pj["metadata"]["measure_map"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|e| e["measure"].as_i64() == Some(m))
                    .unwrap()["start_sec"]
                    .as_f64()
                    .unwrap()
            };
            mts_result_destroy(plain);

            // open-ended key + clef locks that begin in a trailing measure, plus a bounded lock
            let t_trail = start(n_down + 1) - 0.3;
            let locks = [
                ulock(MTS_LockKind::KeyMinor as u32, t_trail, None, Some(-3)),
                ulock(MTS_LockKind::ClefTreble as u32, 0.0, None, Some(2)),
                ulock(MTS_LockKind::ClefBass as u32, 0.0, Some(start(2) - 0.3), Some(1)),
            ];
            let (xml, json, res) = run_ffi_session(eng, &locks, true);
            assert!(!json.contains("2147483647"), "{json}");
            let j: serde_json::Value = serde_json::from_str(&json).unwrap();
            let nl = j["metadata"]["notation_locks"].as_array().unwrap();
            assert_eq!(nl[0]["start_bar"], n_down);
            assert_eq!(nl[0]["end_bar"], extent);
            let ks = j["metadata"]["key_segments"].as_array().unwrap();
            let last = ks.last().unwrap();
            assert_eq!((last[0].as_i64(), last[1].as_i64()), (Some(n_down), Some(extent)));
            assert_eq!((last[2].as_i64(), last[3].as_str()), (Some(-3), Some("minor")));
            let cl = &j["metadata"]["clef_locks"]["2"];
            assert_eq!(cl[0]["start_bar"], 0);
            assert_eq!(cl[0]["end_bar"], extent);
            let first_locked = (n_down + 1) as i32;
            assert!(measure_text(&xml, first_locked).contains("<fifths>-3</fifths>"));
            assert!(measure_text(&xml, first_locked).contains("<mode>minor</mode>"));
            for m in (first_locked + 1)..=(extent as i32) {
                assert!(!measure_text(&xml, m).contains("<key>"), "key re-declared in m{m}");
            }
            // the sustained-tail measures are still pinned in re-engravings
            let re = re_engrave(res, r#"{"simplify":"easy"}"#);
            assert!(measure_text(&re, (n_down + 1) as i32).contains("<fifths>-3</fifths>"));
            mts_result_destroy(res);
            mts_engine_destroy(eng);
        }
    }

    #[test]
    fn v1_0_0_session_runs_model1_long_and_55_bin_ibi_via_c_abi() {
        unsafe {
            let cfg_json = CString::new(score_engine::default_runtime_config_v1_json().unwrap()).unwrap();
            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(mts_engine_create(cfg_json.as_ptr(), &mut eng), MTS_Status::Ok as i32);

            let notes: Vec<MTS_NoteEvent> = (0..16)
                .map(|i| MTS_NoteEvent {
                    onset_sec: 0.5 * i as f64,
                    offset_sec: 0.5 * i as f64 + 0.45,
                    pitch: 60 + (i % 7),
                    velocity: 80,
                    note_id: ptr::null(),
                })
                .collect();
            let mut sess: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &mut sess
                ),
                MTS_Status::Ok as i32
            );

            let mut saw_m1_long = false;
            let mut saw_m1_v13 = false;
            loop {
                let mut action: MTS_NextAction = std::mem::zeroed();
                assert_eq!(mts_session_next(sess, &mut action), MTS_Status::Ok as i32);
                if action.kind == MTS_NextActionKind::Done as u32 {
                    mts_next_action_release(&mut action);
                    break;
                }
                assert_eq!(action.kind, MTS_NextActionKind::RunModel as u32);
                assert!(!action.request.contract_key.is_null());
                let model = action.request.model;
                let bs = action.request.batch_size as usize;
                let sl = action.request.seq_len as usize;
                let req_id = action.request.request_id;
                let in_cnt = action.request.input_count;
                let ckey = CStr::from_ptr(action.request.contract_key).to_str().unwrap().to_string();

                let mut owned_vecs: Vec<(CString, Vec<f32>, Vec<u64>)> = Vec::new();
                if model == MTS_ModelKind::Model1Long as u32 {
                    saw_m1_long = true;
                    assert_eq!(in_cnt, 5);
                    assert!(ckey.starts_with("model1_long_beat_tracker:"));
                } else if model == MTS_ModelKind::Model1 as u32 {
                    saw_m1_v13 = true;
                    assert_eq!(in_cnt, 7);
                }

                if model == MTS_ModelKind::Model1Long as u32 || model == MTS_ModelKind::Model1 as u32 {
                    let tw = sl / 2;
                    let mut ev = vec![0.0_f32; bs * sl * 3];
                    let mut ibi = vec![-6.0_f32; bs * sl * 55];
                    for b in 0..bs {
                        for f in (0..sl).step_by(25) {
                            ev[(b * sl + f) * 3 + if (f / 25) % 4 == 0 { 2 } else { 1 }] = 6.0;
                        }
                        for f in 0..sl {
                            ibi[(b * sl + f) * 55 + 20] = 6.0;
                        }
                    }
                    owned_vecs.push((CString::new("event_logits").unwrap(), ev, vec![bs as u64, sl as u64, 3]));
                    owned_vecs.push((CString::new("ibi_logits").unwrap(), ibi, vec![bs as u64, sl as u64, 55]));
                    owned_vecs.push((CString::new("phase_sc").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("subframe").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("subbeat_logits").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), vec![0.0; bs * tw * 10], vec![bs as u64, tw as u64, 10]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), vec![0.0; bs * tw * 18], vec![bs as u64, tw as u64, 18]));
                    owned_vecs.push((CString::new("ts_change_logits").unwrap(), vec![-5.0; bs * tw], vec![bs as u64, tw as u64]));
                } else if model == MTS_ModelKind::BeatMetre as u32 {
                    owned_vecs.push((CString::new("downbeat_logits").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), vec![0.0; bs * sl * 10], vec![bs as u64, sl as u64, 10]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), vec![0.0; bs * sl * 18], vec![bs as u64, sl as u64, 18]));
                    owned_vecs.push((CString::new("octave_logits").unwrap(), vec![0.0; bs * sl * 3], vec![bs as u64, sl as u64, 3]));
                } else if model == MTS_ModelKind::Model2Pass1 as u32 {
                    owned_vecs.push((CString::new("onset_logits").unwrap(), vec![0.0; bs * sl * 29], vec![bs as u64, sl as u64, 29]));
                    owned_vecs.push((CString::new("staff_logits").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("scale_logits").unwrap(), vec![0.0; bs * 3], vec![bs as u64, 3]));
                } else {
                    owned_vecs.push((CString::new("duration_logits").unwrap(), vec![0.0; bs * sl * 25], vec![bs as u64, sl as u64, 25]));
                    owned_vecs.push((CString::new("voice_logits").unwrap(), vec![0.0; bs * sl * 514], vec![bs as u64, sl as u64, 514]));
                    owned_vecs.push((CString::new("ottava_logits").unwrap(), vec![0.0; bs * sl * 3], vec![bs as u64, sl as u64, 3]));
                }

                let views: Vec<MTS_NamedTensorView> = owned_vecs
                    .iter()
                    .map(|(name, data, shape)| {
                        let mut sh = [0u64; 4];
                        let mut st = [0u64; 4];
                        let r = shape.len();
                        let mut prod = 1u64;
                        for ax in (0..r).rev() {
                            sh[ax] = shape[ax];
                            st[ax] = prod;
                            prod *= shape[ax];
                        }
                        MTS_NamedTensorView {
                            name: name.as_ptr(),
                            view: MTS_TensorView {
                                data: data.as_ptr() as *const c_void,
                                byte_length: (data.len() * std::mem::size_of::<f32>()) as u64,
                                dtype: MTS_DTYPE_F32,
                                rank: r as u32,
                                shape: sh,
                                strides: st,
                            },
                        }
                    })
                    .collect();

                let rc = mts_session_submit(sess, req_id, views.as_ptr(), views.len() as u32);
                assert_eq!(rc, MTS_Status::Ok as i32);
                mts_next_action_release(&mut action);
            }

            assert!(saw_m1_long);
            assert!(saw_m1_v13);
            let mut res: *mut MTS_Result = ptr::null_mut();
            assert_eq!(mts_session_take_result(sess, &mut res), MTS_Status::Ok as i32);
            mts_result_destroy(res);
            mts_session_destroy(sess);
            mts_engine_destroy(eng);
        }
    }

    #[test]
    fn v1_1_0_standalone_model1_long_session_skips_model1_via_c_abi() {
        unsafe {
            let cfg_json =
                CString::new(score_engine::default_runtime_config_v1_1_json().unwrap()).unwrap();
            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(mts_engine_create(cfg_json.as_ptr(), &mut eng), MTS_Status::Ok as i32);

            let notes: Vec<MTS_NoteEvent> = (0..16)
                .map(|i| MTS_NoteEvent {
                    onset_sec: 0.5 * i as f64,
                    offset_sec: 0.5 * i as f64 + 0.45,
                    pitch: 60 + (i % 7),
                    velocity: 80,
                    note_id: ptr::null(),
                })
                .collect();
            let mut sess: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &mut sess
                ),
                MTS_Status::Ok as i32
            );

            let mut saw_m1_long = false;
            loop {
                let mut action: MTS_NextAction = std::mem::zeroed();
                assert_eq!(mts_session_next(sess, &mut action), MTS_Status::Ok as i32);
                if action.kind == MTS_NextActionKind::Done as u32 {
                    mts_next_action_release(&mut action);
                    break;
                }
                assert_eq!(action.kind, MTS_NextActionKind::RunModel as u32);
                assert!(!action.request.contract_key.is_null());
                let model = action.request.model;
                let bs = action.request.batch_size as usize;
                let sl = action.request.seq_len as usize;
                let req_id = action.request.request_id;
                let in_cnt = action.request.input_count;
                let ckey = CStr::from_ptr(action.request.contract_key)
                    .to_str()
                    .unwrap()
                    .to_string();

                let mut owned_vecs: Vec<(CString, Vec<f32>, Vec<u64>)> = Vec::new();
                if model == MTS_ModelKind::Model1Long as u32 {
                    saw_m1_long = true;
                    assert_eq!(in_cnt, 5);
                    assert!(ckey.starts_with("model1_long_beat_tracker:"));
                    let tw = sl / 2;
                    let mut ev = vec![0.0_f32; bs * sl * 3];
                    let mut ibi = vec![-6.0_f32; bs * sl * 55];
                    for b in 0..bs {
                        for f in (0..sl).step_by(25) {
                            ev[(b * sl + f) * 3 + if (f / 25) % 4 == 0 { 2 } else { 1 }] = 6.0;
                        }
                        for f in 0..sl {
                            ibi[(b * sl + f) * 55 + 20] = 6.0;
                        }
                    }
                    owned_vecs.push((CString::new("event_logits").unwrap(), ev, vec![bs as u64, sl as u64, 3]));
                    owned_vecs.push((CString::new("ibi_logits").unwrap(), ibi, vec![bs as u64, sl as u64, 55]));
                    owned_vecs.push((CString::new("phase_sc").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("subframe").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("subbeat_logits").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), vec![0.0; bs * tw * 10], vec![bs as u64, tw as u64, 10]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), vec![0.0; bs * tw * 18], vec![bs as u64, tw as u64, 18]));
                    owned_vecs.push((CString::new("ts_change_logits").unwrap(), vec![-5.0; bs * tw], vec![bs as u64, tw as u64]));
                } else if model == MTS_ModelKind::Model1 as u32 {
                    panic!("standalone v1.1.0 must never request Model1");
                } else if model == MTS_ModelKind::BeatMetre as u32 {
                    owned_vecs.push((CString::new("downbeat_logits").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), vec![0.0; bs * sl * 10], vec![bs as u64, sl as u64, 10]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), vec![0.0; bs * sl * 18], vec![bs as u64, sl as u64, 18]));
                    owned_vecs.push((CString::new("octave_logits").unwrap(), vec![0.0; bs * sl * 3], vec![bs as u64, sl as u64, 3]));
                } else if model == MTS_ModelKind::Model2Pass1 as u32 {
                    owned_vecs.push((CString::new("onset_logits").unwrap(), vec![0.0; bs * sl * 29], vec![bs as u64, sl as u64, 29]));
                    owned_vecs.push((CString::new("staff_logits").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("scale_logits").unwrap(), vec![0.0; bs * 3], vec![bs as u64, 3]));
                } else if model == MTS_ModelKind::Model2Pass2 as u32 {
                    owned_vecs.push((CString::new("duration_logits").unwrap(), vec![0.0; bs * sl * 25], vec![bs as u64, sl as u64, 25]));
                    owned_vecs.push((CString::new("voice_logits").unwrap(), vec![0.0; bs * sl * 514], vec![bs as u64, sl as u64, 514]));
                    owned_vecs.push((CString::new("ottava_logits").unwrap(), vec![0.0; bs * sl * 3], vec![bs as u64, sl as u64, 3]));
                } else {
                    panic!("unexpected model kind {model}");
                }

                let views: Vec<MTS_NamedTensorView> = owned_vecs
                    .iter()
                    .map(|(name, data, shape)| {
                        let mut sh = [0u64; 4];
                        let mut st = [0u64; 4];
                        let r = shape.len();
                        let mut prod = 1u64;
                        for ax in (0..r).rev() {
                            sh[ax] = shape[ax];
                            st[ax] = prod;
                            prod *= shape[ax];
                        }
                        MTS_NamedTensorView {
                            name: name.as_ptr(),
                            view: MTS_TensorView {
                                data: data.as_ptr() as *const c_void,
                                byte_length: (data.len() * std::mem::size_of::<f32>()) as u64,
                                dtype: MTS_DTYPE_F32,
                                rank: r as u32,
                                shape: sh,
                                strides: st,
                            },
                        }
                    })
                    .collect();

                let rc = mts_session_submit(sess, req_id, views.as_ptr(), views.len() as u32);
                assert_eq!(rc, MTS_Status::Ok as i32);
                mts_next_action_release(&mut action);
            }

            assert!(saw_m1_long);
            let mut res: *mut MTS_Result = ptr::null_mut();
            assert_eq!(mts_session_take_result(sess, &mut res), MTS_Status::Ok as i32);
            mts_result_destroy(res);
            mts_session_destroy(sess);
            mts_engine_destroy(eng);
        }
    }

    #[test]
    fn v1_2_0_standalone_model1_long_dn_selector_via_c_abi() {
        unsafe {
            let cfg_json =
                CString::new(score_engine::default_runtime_config_v1_2_json().unwrap()).unwrap();
            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(mts_engine_create(cfg_json.as_ptr(), &mut eng), MTS_Status::Ok as i32);

            let notes: Vec<MTS_NoteEvent> = (0..16)
                .map(|i| MTS_NoteEvent {
                    onset_sec: 0.5 * i as f64,
                    offset_sec: 0.5 * i as f64 + 0.45,
                    pitch: 60 + (i % 7),
                    velocity: 80,
                    note_id: ptr::null(),
                })
                .collect();
            let mut sess: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &mut sess
                ),
                MTS_Status::Ok as i32
            );

            let mut saw_m1_long = false;
            let mut saw_bm = 0usize;
            loop {
                let mut action: MTS_NextAction = std::mem::zeroed();
                assert_eq!(mts_session_next(sess, &mut action), MTS_Status::Ok as i32);
                if action.kind == MTS_NextActionKind::Done as u32 {
                    mts_next_action_release(&mut action);
                    break;
                }
                assert_eq!(action.kind, MTS_NextActionKind::RunModel as u32);
                assert!(!action.request.contract_key.is_null());
                let model = action.request.model;
                let bs = action.request.batch_size as usize;
                let sl = action.request.seq_len as usize;
                let req_id = action.request.request_id;
                let in_cnt = action.request.input_count;
                let ckey = CStr::from_ptr(action.request.contract_key)
                    .to_str()
                    .unwrap()
                    .to_string();

                let mut owned_vecs: Vec<(CString, Vec<f32>, Vec<u64>)> = Vec::new();
                if model == MTS_ModelKind::Model1Long as u32 {
                    saw_m1_long = true;
                    assert_eq!(in_cnt, 5);
                    assert!(ckey.starts_with("model1_long_beat_tracker:"));
                    let tw = sl / 2;
                    let mut ev = vec![0.0_f32; bs * sl * 3];
                    let mut ibi = vec![-6.0_f32; bs * sl * 55];
                    for b in 0..bs {
                        for f in (0..sl).step_by(25) {
                            ev[(b * sl + f) * 3 + if (f / 25) % 4 == 0 { 2 } else { 1 }] = 6.0;
                        }
                        for f in 0..sl {
                            ibi[(b * sl + f) * 55 + 20] = 6.0;
                        }
                    }
                    let mut grp = vec![-4.0_f32; bs * tw * 10];
                    let mut wts = vec![-4.0_f32; bs * tw * 18];
                    for b in 0..bs {
                        for t in 0..tw {
                            grp[(b * tw + t) * 10 + 2] = 4.0;
                            wts[(b * tw + t) * 18] = 4.0;
                        }
                    }
                    owned_vecs.push((CString::new("event_logits").unwrap(), ev, vec![bs as u64, sl as u64, 3]));
                    owned_vecs.push((CString::new("ibi_logits").unwrap(), ibi, vec![bs as u64, sl as u64, 55]));
                    owned_vecs.push((CString::new("phase_sc").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("subframe").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("subbeat_logits").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), grp, vec![bs as u64, tw as u64, 10]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), wts, vec![bs as u64, tw as u64, 18]));
                    owned_vecs.push((CString::new("ts_change_logits").unwrap(), vec![-5.0; bs * tw], vec![bs as u64, tw as u64]));
                } else if model == MTS_ModelKind::Model1 as u32 {
                    panic!("standalone v1.2.0 must never request Model1");
                } else if model == MTS_ModelKind::BeatMetre as u32 {
                    saw_bm += 1;
                    let mut db = vec![-4.0_f32; bs * sl];
                    let mut oct = vec![-4.0_f32; bs * sl * 3];
                    for b in 0..bs {
                        for i in (0..sl).step_by(4) {
                            db[b * sl + i] = 4.0;
                        }
                        for i in 0..sl {
                            oct[(b * sl + i) * 3 + 1] = 4.0;
                        }
                    }
                    owned_vecs.push((CString::new("downbeat_logits").unwrap(), db, vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), vec![0.0; bs * sl * 10], vec![bs as u64, sl as u64, 10]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), vec![0.0; bs * sl * 18], vec![bs as u64, sl as u64, 18]));
                    owned_vecs.push((CString::new("octave_logits").unwrap(), oct, vec![bs as u64, sl as u64, 3]));
                } else if model == MTS_ModelKind::Model2Pass1 as u32 {
                    let mut on = vec![-4.0_f32; bs * sl * 29];
                    let mut sc = vec![0.0_f32; bs * 3];
                    for b in 0..bs {
                        for n in 0..sl {
                            on[(b * sl + n) * 29 + 13] = 4.0;
                        }
                        sc[b * 3 + 1] = 5.0;
                    }
                    owned_vecs.push((CString::new("onset_logits").unwrap(), on, vec![bs as u64, sl as u64, 29]));
                    owned_vecs.push((CString::new("staff_logits").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("scale_logits").unwrap(), sc, vec![bs as u64, 3]));
                } else if model == MTS_ModelKind::Model2Pass2 as u32 {
                    let mut dur = vec![-4.0_f32; bs * sl * 25];
                    for b in 0..bs {
                        for n in 0..sl {
                            dur[(b * sl + n) * 25 + 7] = 4.0;
                        }
                    }
                    owned_vecs.push((CString::new("duration_logits").unwrap(), dur, vec![bs as u64, sl as u64, 25]));
                    owned_vecs.push((CString::new("voice_logits").unwrap(), vec![0.0; bs * sl * 514], vec![bs as u64, sl as u64, 514]));
                    owned_vecs.push((CString::new("ottava_logits").unwrap(), vec![0.0; bs * sl * 3], vec![bs as u64, sl as u64, 3]));
                } else {
                    panic!("unexpected model kind {model}");
                }

                let views: Vec<MTS_NamedTensorView> = owned_vecs
                    .iter()
                    .map(|(name, data, shape)| {
                        let mut sh = [0u64; 4];
                        let mut st = [0u64; 4];
                        let r = shape.len();
                        let mut prod = 1u64;
                        for ax in (0..r).rev() {
                            sh[ax] = shape[ax];
                            st[ax] = prod;
                            prod *= shape[ax];
                        }
                        MTS_NamedTensorView {
                            name: name.as_ptr(),
                            view: MTS_TensorView {
                                data: data.as_ptr() as *const c_void,
                                byte_length: (data.len() * std::mem::size_of::<f32>()) as u64,
                                dtype: MTS_DTYPE_F32,
                                rank: r as u32,
                                shape: sh,
                                strides: st,
                            },
                        }
                    })
                    .collect();

                let rc = mts_session_submit(sess, req_id, views.as_ptr(), views.len() as u32);
                assert_eq!(rc, MTS_Status::Ok as i32);
                mts_next_action_release(&mut action);
            }

            assert!(saw_m1_long);
            assert_eq!(saw_bm, 2, "clean single-tempo piece skips 2nd BM pass via dedup_same");
            let mut res: *mut MTS_Result = ptr::null_mut();
            assert_eq!(mts_session_take_result(sess, &mut res), MTS_Status::Ok as i32);
            let mut score_ptr: *const c_char = ptr::null();
            let mut score_len: u64 = 0;
            assert_eq!(mts_result_score_json(res, &mut score_ptr, &mut score_len), MTS_Status::Ok as i32);
            let score_json = std::str::from_utf8(std::slice::from_raw_parts(score_ptr as *const u8, score_len as usize)).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(score_json).unwrap();
            assert_eq!(parsed["work_grid_v2"]["debug"]["dn_selector_ran"].as_f64(), Some(1.0));
            assert_eq!(parsed["work_grid_v2"]["debug"]["dn_selector_mlp_ran"].as_f64(), Some(0.0));
            assert_eq!(parsed["work_grid_v2"]["debug"]["dn_selector_dedup_skip"].as_f64(), Some(1.0));
            mts_result_destroy(res);
            mts_session_destroy(sess);
            mts_engine_destroy(eng);
        }
    }

    #[test]
    fn v2_0_0_standalone_model1_long_phase_logits_via_c_abi() {
        unsafe {
            let cfg_json =
                CString::new(score_engine::default_runtime_config_v2_json().unwrap()).unwrap();
            let mut eng: *mut MTS_Engine = ptr::null_mut();
            assert_eq!(mts_engine_create(cfg_json.as_ptr(), &mut eng), MTS_Status::Ok as i32);

            let notes: Vec<MTS_NoteEvent> = (0..16)
                .map(|i| MTS_NoteEvent {
                    onset_sec: 0.5 * i as f64,
                    offset_sec: 0.5 * i as f64 + 0.45,
                    pitch: 60 + (i % 7),
                    velocity: 80,
                    note_id: ptr::null(),
                })
                .collect();
            let mut sess: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &mut sess
                ),
                MTS_Status::Ok as i32
            );

            let mut saw_m1_long = false;
            let mut saw_bm = 0usize;
            let mut saw_p2_102 = false;
            loop {
                let mut action: MTS_NextAction = std::mem::zeroed();
                assert_eq!(mts_session_next(sess, &mut action), MTS_Status::Ok as i32);
                if action.kind == MTS_NextActionKind::Done as u32 {
                    mts_next_action_release(&mut action);
                    break;
                }
                assert_eq!(action.kind, MTS_NextActionKind::RunModel as u32);
                let model = action.request.model;
                let bs = action.request.batch_size as usize;
                let sl = action.request.seq_len as usize;
                let req_id = action.request.request_id;
                let fdim = action.request.feature_dim as usize;
                let mut owned_vecs: Vec<(CString, Vec<f32>, Vec<u64>)> = Vec::new();
                if model == MTS_ModelKind::Model1Long as u32 {
                    saw_m1_long = true;
                    let tw = sl / 2;
                    let mut ev = vec![0.0_f32; bs * sl * 3];
                    let mut ibi = vec![-6.0_f32; bs * sl * 55];
                    for b in 0..bs {
                        for f in (0..sl).step_by(25) {
                            ev[(b * sl + f) * 3 + if (f / 25) % 4 == 0 { 2 } else { 1 }] = 6.0;
                        }
                        for f in 0..sl {
                            ibi[(b * sl + f) * 55 + 20] = 6.0;
                        }
                    }
                    let mut grp = vec![-4.0_f32; bs * tw * 10];
                    let mut wts = vec![-4.0_f32; bs * tw * 18];
                    for b in 0..bs {
                        for t in 0..tw {
                            grp[(b * tw + t) * 10 + 2] = 4.0;
                            wts[(b * tw + t) * 18] = 4.0;
                        }
                    }
                    owned_vecs.push((CString::new("event_logits").unwrap(), ev, vec![bs as u64, sl as u64, 3]));
                    owned_vecs.push((CString::new("ibi_logits").unwrap(), ibi, vec![bs as u64, sl as u64, 55]));
                    owned_vecs.push((CString::new("phase_sc").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("subframe").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("subbeat_logits").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), grp, vec![bs as u64, tw as u64, 10]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), wts, vec![bs as u64, tw as u64, 18]));
                    owned_vecs.push((CString::new("ts_change_logits").unwrap(), vec![-5.0; bs * tw], vec![bs as u64, tw as u64]));
                } else if model == MTS_ModelKind::Model1 as u32 {
                    panic!("standalone v2.0.0 must never request Model1");
                } else if model == MTS_ModelKind::BeatMetre as u32 {
                    saw_bm += 1;
                    let mut db = vec![-4.0_f32; bs * sl];
                    let mut oct = vec![-4.0_f32; bs * sl * 3];
                    let mut ph = vec![-4.0_f32; bs * sl * 8];
                    for b in 0..bs {
                        for i in (0..sl).step_by(4) {
                            db[b * sl + i] = 4.0;
                        }
                        for i in 0..sl {
                            oct[(b * sl + i) * 3 + 1] = 4.0;
                            ph[(b * sl + i) * 8 + (i % 4)] = 4.0;
                        }
                    }
                    owned_vecs.push((CString::new("downbeat_logits").unwrap(), db, vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), vec![0.0; bs * sl * 10], vec![bs as u64, sl as u64, 10]));
                    owned_vecs.push((CString::new("octave_logits").unwrap(), oct, vec![bs as u64, sl as u64, 3]));
                    owned_vecs.push((CString::new("phase_logits").unwrap(), ph, vec![bs as u64, sl as u64, 8]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), vec![0.0; bs * sl * 18], vec![bs as u64, sl as u64, 18]));
                } else if model == MTS_ModelKind::Model2Pass1 as u32 {
                    let mut on = vec![-4.0_f32; bs * sl * 29];
                    let mut sc = vec![0.0_f32; bs * 3];
                    for b in 0..bs {
                        for n in 0..sl {
                            on[(b * sl + n) * 29 + 13] = 4.0;
                        }
                        sc[b * 3 + 1] = 5.0;
                    }
                    owned_vecs.push((CString::new("onset_logits").unwrap(), on, vec![bs as u64, sl as u64, 29]));
                    owned_vecs.push((CString::new("staff_logits").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("scale_logits").unwrap(), sc, vec![bs as u64, 3]));
                } else if model == MTS_ModelKind::Model2Pass2 as u32 {
                    assert_eq!(fdim, 102, "v2.0.0 Pass 2 must take 102 dims");
                    saw_p2_102 = true;
                    let mut dur = vec![-4.0_f32; bs * sl * 25];
                    for b in 0..bs {
                        for n in 0..sl {
                            dur[(b * sl + n) * 25 + 7] = 4.0;
                        }
                    }
                    owned_vecs.push((CString::new("duration_logits").unwrap(), dur, vec![bs as u64, sl as u64, 25]));
                    owned_vecs.push((CString::new("ottava_logits").unwrap(), vec![0.0; bs * sl * 3], vec![bs as u64, sl as u64, 3]));
                    owned_vecs.push((CString::new("voice_logits").unwrap(), vec![0.0; bs * sl * 514], vec![bs as u64, sl as u64, 514]));
                } else {
                    panic!("unexpected model kind {model}");
                }

                let views: Vec<MTS_NamedTensorView> = owned_vecs
                    .iter()
                    .map(|(name, data, shape)| {
                        let mut sh = [0u64; 4];
                        let mut st = [0u64; 4];
                        let r = shape.len();
                        let mut prod = 1u64;
                        for ax in (0..r).rev() {
                            sh[ax] = shape[ax];
                            st[ax] = prod;
                            prod *= shape[ax];
                        }
                        MTS_NamedTensorView {
                            name: name.as_ptr(),
                            view: MTS_TensorView {
                                data: data.as_ptr() as *const c_void,
                                byte_length: (data.len() * std::mem::size_of::<f32>()) as u64,
                                dtype: MTS_DTYPE_F32,
                                rank: r as u32,
                                shape: sh,
                                strides: st,
                            },
                        }
                    })
                    .collect();

                let rc = mts_session_submit(sess, req_id, views.as_ptr(), views.len() as u32);
                assert_eq!(rc, MTS_Status::Ok as i32);
                mts_next_action_release(&mut action);
            }

            assert!(saw_m1_long);
            assert!(saw_p2_102);
            assert!(saw_bm >= 1);
            let mut res: *mut MTS_Result = ptr::null_mut();
            assert_eq!(mts_session_take_result(sess, &mut res), MTS_Status::Ok as i32);
            mts_result_destroy(res);
            mts_session_destroy(sess);

            // Verify C ABI rejects missing phase_logits and missing ottava_logits on v2.0.0
            let mut sess2: *mut MTS_Session = ptr::null_mut();
            assert_eq!(
                mts_session_from_events(
                    eng,
                    notes.as_ptr(),
                    notes.len() as u32,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &mut sess2
                ),
                MTS_Status::Ok as i32
            );
            let mut checked_bm_err = false;
            let mut checked_p2_err = false;
            loop {
                let mut action: MTS_NextAction = std::mem::zeroed();
                assert_eq!(mts_session_next(sess2, &mut action), MTS_Status::Ok as i32);
                if action.kind == MTS_NextActionKind::Done as u32 {
                    mts_next_action_release(&mut action);
                    break;
                }
                let model = action.request.model;
                let bs = action.request.batch_size as usize;
                let sl = action.request.seq_len as usize;
                let req_id = action.request.request_id;
                let mut owned_vecs: Vec<(CString, Vec<f32>, Vec<u64>)> = Vec::new();
                if model == MTS_ModelKind::Model1Long as u32 {
                    let tw = sl / 2;
                    let mut ev = vec![0.0_f32; bs * sl * 3];
                    let mut ibi = vec![-6.0_f32; bs * sl * 55];
                    for b in 0..bs {
                        for f in (0..sl).step_by(25) {
                            ev[(b * sl + f) * 3 + if (f / 25) % 4 == 0 { 2 } else { 1 }] = 6.0;
                        }
                        for f in 0..sl {
                            ibi[(b * sl + f) * 55 + 20] = 6.0;
                        }
                    }
                    owned_vecs.push((CString::new("event_logits").unwrap(), ev, vec![bs as u64, sl as u64, 3]));
                    owned_vecs.push((CString::new("ibi_logits").unwrap(), ibi, vec![bs as u64, sl as u64, 55]));
                    owned_vecs.push((CString::new("phase_sc").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("subframe").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("subbeat_logits").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), vec![0.0; bs * tw * 10], vec![bs as u64, tw as u64, 10]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), vec![0.0; bs * tw * 18], vec![bs as u64, tw as u64, 18]));
                    owned_vecs.push((CString::new("ts_change_logits").unwrap(), vec![-5.0; bs * tw], vec![bs as u64, tw as u64]));
                } else if model == MTS_ModelKind::BeatMetre as u32 {
                    owned_vecs.push((CString::new("downbeat_logits").unwrap(), vec![0.0; bs * sl], vec![bs as u64, sl as u64]));
                    owned_vecs.push((CString::new("grouping_logits").unwrap(), vec![0.0; bs * sl * 10], vec![bs as u64, sl as u64, 10]));
                    owned_vecs.push((CString::new("octave_logits").unwrap(), vec![0.0; bs * sl * 3], vec![bs as u64, sl as u64, 3]));
                    owned_vecs.push((CString::new("written_ts_logits").unwrap(), vec![0.0; bs * sl * 18], vec![bs as u64, sl as u64, 18]));
                    if !checked_bm_err {
                        checked_bm_err = true;
                        let bad_views: Vec<MTS_NamedTensorView> = owned_vecs.iter().map(|(name, data, shape)| {
                            let mut sh = [0u64; 4]; let mut st = [0u64; 4]; let r = shape.len(); let mut prod = 1u64;
                            for ax in (0..r).rev() { sh[ax] = shape[ax]; st[ax] = prod; prod *= shape[ax]; }
                            MTS_NamedTensorView { name: name.as_ptr(), view: MTS_TensorView { data: data.as_ptr() as *const c_void, byte_length: (data.len() * 4) as u64, dtype: MTS_DTYPE_F32, rank: r as u32, shape: sh, strides: st } }
                        }).collect();
                        assert_eq!(mts_session_submit(sess2, req_id, bad_views.as_ptr(), bad_views.len() as u32), MTS_Status::InvalidArgument as i32);
                    }
                    owned_vecs.push((CString::new("phase_logits").unwrap(), vec![0.0; bs * sl * 8], vec![bs as u64, sl as u64, 8]));
                } else if model == MTS_ModelKind::Model2Pass1 as u32 {
                    owned_vecs.push((CString::new("onset_logits").unwrap(), vec![0.0; bs * sl * 29], vec![bs as u64, sl as u64, 29]));
                    owned_vecs.push((CString::new("staff_logits").unwrap(), vec![0.0; bs * sl * 2], vec![bs as u64, sl as u64, 2]));
                    owned_vecs.push((CString::new("scale_logits").unwrap(), vec![0.0; bs * 3], vec![bs as u64, 3]));
                } else if model == MTS_ModelKind::Model2Pass2 as u32 {
                    owned_vecs.push((CString::new("duration_logits").unwrap(), vec![0.0; bs * sl * 25], vec![bs as u64, sl as u64, 25]));
                    owned_vecs.push((CString::new("voice_logits").unwrap(), vec![0.0; bs * sl * 514], vec![bs as u64, sl as u64, 514]));
                    if !checked_p2_err {
                        checked_p2_err = true;
                        let bad_views: Vec<MTS_NamedTensorView> = owned_vecs.iter().map(|(name, data, shape)| {
                            let mut sh = [0u64; 4]; let mut st = [0u64; 4]; let r = shape.len(); let mut prod = 1u64;
                            for ax in (0..r).rev() { sh[ax] = shape[ax]; st[ax] = prod; prod *= shape[ax]; }
                            MTS_NamedTensorView { name: name.as_ptr(), view: MTS_TensorView { data: data.as_ptr() as *const c_void, byte_length: (data.len() * 4) as u64, dtype: MTS_DTYPE_F32, rank: r as u32, shape: sh, strides: st } }
                        }).collect();
                        assert_eq!(mts_session_submit(sess2, req_id, bad_views.as_ptr(), bad_views.len() as u32), MTS_Status::InvalidArgument as i32);
                    }
                    owned_vecs.push((CString::new("ottava_logits").unwrap(), vec![0.0; bs * sl * 3], vec![bs as u64, sl as u64, 3]));
                }
                let views: Vec<MTS_NamedTensorView> = owned_vecs.iter().map(|(name, data, shape)| {
                    let mut sh = [0u64; 4]; let mut st = [0u64; 4]; let r = shape.len(); let mut prod = 1u64;
                    for ax in (0..r).rev() { sh[ax] = shape[ax]; st[ax] = prod; prod *= shape[ax]; }
                    MTS_NamedTensorView { name: name.as_ptr(), view: MTS_TensorView { data: data.as_ptr() as *const c_void, byte_length: (data.len() * 4) as u64, dtype: MTS_DTYPE_F32, rank: r as u32, shape: sh, strides: st } }
                }).collect();
                assert_eq!(mts_session_submit(sess2, req_id, views.as_ptr(), views.len() as u32), MTS_Status::Ok as i32);
                mts_next_action_release(&mut action);
            }
            assert!(checked_bm_err && checked_p2_err);
            mts_session_destroy(sess2);
            mts_engine_destroy(eng);
        }
    }
}
