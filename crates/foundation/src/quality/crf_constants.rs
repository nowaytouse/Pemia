//! CRF Constants Module
//!
//! Unified CRF (Constant Rate Factor) range constants for all video encoders.
//! Unified CRF constants definition to avoid duplication across multiple files.

pub const HEVC_CRF_MIN: f64 = crate::constants::HEVC_CRF_MIN_F64;

pub const HEVC_CRF_MAX: f64 = crate::constants::HEVC_CRF_MAX_F64;

pub const HEVC_CRF_DEFAULT: f64 = crate::constants::HEVC_CRF_DEFAULT_F64;

pub const HEVC_CRF_VISUALLY_LOSSLESS: f64 = crate::constants::HEVC_CRF_VISUALLY_LOSSLESS_F64;

pub const HEVC_CRF_PRACTICAL_MAX: f64 = crate::constants::HEVC_CRF_PRACTICAL_MAX_F64;

pub const AV1_CRF_MIN: f64 = crate::constants::AV1_CRF_MIN_F64;

pub const AV1_CRF_MAX: f64 = crate::constants::AV1_CRF_MAX_F64;

pub const AV1_CRF_DEFAULT: f64 = crate::constants::AV1_CRF_DEFAULT_F64;

pub const AV1_CRF_VISUALLY_LOSSLESS: f64 = crate::constants::AV1_CRF_VISUALLY_LOSSLESS_F64;

pub const AV1_CRF_PRACTICAL_MAX: f64 = crate::constants::AV1_CRF_PRACTICAL_MAX_F64;

pub const VP9_CRF_MIN: f64 = crate::constants::VP9_CRF_MIN_F64;

pub const VP9_CRF_MAX: f64 = crate::constants::VP9_CRF_MAX_F64;

pub const VP9_CRF_DEFAULT: f64 = crate::constants::VP9_CRF_DEFAULT_F64;

pub const X264_CRF_MIN: f64 = crate::constants::X264_CRF_MIN_F64;

pub const X264_CRF_MAX: f64 = crate::constants::X264_CRF_MAX_F64;

pub const X264_CRF_DEFAULT: f64 = crate::constants::X264_CRF_DEFAULT_F64;

pub const CRF_CACHE_KEY_MULTIPLIER: f64 = crate::constants::CRF_CACHE_KEY_MULTIPLIER;

pub const CRF_CACHE_MAX_VALID: f64 = crate::constants::CRF_CACHE_MAX_VALID;

pub const NORMAL_MAX_ITERATIONS: u32 = crate::constants::NORMAL_MAX_ITERATIONS;

pub const EMERGENCY_MAX_ITERATIONS: u32 = crate::constants::EMERGENCY_MAX_ITERATIONS;
