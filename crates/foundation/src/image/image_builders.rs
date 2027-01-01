//! Type-safe builders for imaging tools (`ImageMagick`, `webpmux`, `gifski`,
//! `avifenc`, `sips`, `exiftool`).

use crate::builder_base::ToolBuilder;
use crate::constants;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Decode all AVIF sample-transform layers without reducing integer precision.
pub fn avif_decode_preserving_samples_command(
    input: &Path,
    output: &Path,
) -> crate::unified_error::Result<Command> {
    let executable =
        crate::common_utils::resolve_tool_path(constants::TOOL_AVIFDEC).ok_or_else(|| {
            crate::unified_error::ImgQualityError::tool_not_found(constants::TOOL_AVIFDEC)
        })?;
    let mut command = Command::new(executable);
    command
        .args(["--sato", "--depth", "16", "--"])
        .arg(input)
        .arg(output);
    Ok(command)
}

/// Builder for constructing `magick` (`ImageMagick`) commands.
#[derive(Debug, Default)]
pub struct MagickBuilder {
    base: crate::builder_base::BaseBuilder,
    strip: bool,
    depth: Option<u8>,
    colorspace: Option<String>,
    defines: Vec<(String, String)>,
    sets: Vec<(String, String)>,
    use_stdout: bool,
    format: Option<String>,
}

impl MagickBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn check_available() -> bool {
        Self::default().check_available()
    }

    pub const fn strip(&mut self, enabled: bool) -> &mut Self {
        self.strip = enabled;
        self
    }

    pub const fn depth(&mut self, depth: u8) -> &mut Self {
        self.depth = Some(depth);
        self
    }

    pub fn colorspace<S: AsRef<str>>(&mut self, colorspace: S) -> &mut Self {
        self.colorspace = Some(colorspace.as_ref().to_string());
        self
    }

    pub fn define<K, V>(&mut self, key: K, value: V) -> &mut Self
    where
        K: AsRef<str>,
        V: AsRef<str>,
    {
        self.defines
            .push((key.as_ref().to_string(), value.as_ref().to_string()));
        self
    }

    pub fn set<K, V>(&mut self, key: K, value: V) -> &mut Self
    where
        K: AsRef<str>,
        V: AsRef<str>,
    {
        self.sets
            .push((key.as_ref().to_string(), value.as_ref().to_string()));
        self
    }

    pub const fn use_stdout(&mut self, enabled: bool) -> &mut Self {
        self.use_stdout = enabled;
        self
    }

    pub fn format<S: AsRef<str>>(&mut self, format: S) -> &mut Self {
        self.format = Some(format.as_ref().to_string());
        self
    }
}

crate::impl_base_builder_accessors_full!(MagickBuilder);

// ImageMagick 7 expands escapes after "--". Preserve native separators as
// literal backslashes without changing IM6 or interpreting the path as text.
#[cfg(windows)]
fn magick7_separators(path: &std::ffi::OsStr) -> std::ffi::OsString {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    let mut escaped = Vec::with_capacity(path.len());
    for unit in path.encode_wide() {
        if unit == u16::from(b'\\') {
            escaped.push(unit);
        }
        escaped.push(unit);
    }
    std::ffi::OsString::from_wide(&escaped)
}

impl ToolBuilder for MagickBuilder {
    fn get_command_name(&self) -> &str {
        constants::TOOL_MAGICK
    }

    fn get_resolved_command(&self) -> Command {
        let path = crate::media_conversion_gate::delivery_imagemagick_cli_path_or_default();
        Command::new(path)
    }

    fn check_available(&self) -> bool {
        crate::common_utils::resolve_imagemagick_cli().is_some()
    }

    /// Construct the `std::process::Command`.
    fn build(&self) -> Command {
        let mut cmd = self.get_resolved_command();
        let uses_magick7 = crate::common_utils::imagemagick_uses_magick7();

        if let Some(input) = self.base.inputs.first() {
            let safe_input = crate::path_safety::magick_safe_path(input);
            if uses_magick7 {
                #[cfg(windows)]
                let safe_input = magick7_separators(&safe_input);
                cmd.arg("--").arg(safe_input);
            } else {
                cmd.arg(safe_input);
            }
        }

        self.base.apply_to_command(&mut cmd);

        if self.strip {
            cmd.arg(constants::MAGICK_ARG_STRIP);
        }

        for (k, v) in &self.defines {
            cmd.arg(constants::MAGICK_ARG_DEFINE)
                .arg(format!("{k}={v}"));
        }

        for (k, v) in &self.sets {
            cmd.arg(constants::MAGICK_ARG_SET).arg(k).arg(v);
        }

        if let Some(cs) = &self.colorspace {
            cmd.arg(constants::MAGICK_ARG_COLORSPACE).arg(cs);
        }

        if let Some(d) = self.depth {
            cmd.arg(constants::MAGICK_ARG_DEPTH).arg(d.to_string());
        }

        if let Some(fmt) = &self.format {
            cmd.arg(constants::MAGICK_ARG_FORMAT).arg(fmt);
        }

        if self.use_stdout {
            if !self
                .base
                .extra_args
                .iter()
                .any(|a| a.as_encoded_bytes().ends_with(b":-"))
            {
                cmd.arg("png:-");
            }
            cmd.stdin(Stdio::null()); // Default for IM piped
            cmd.stdout(Stdio::piped());
        } else {
            self.base.apply_output(&mut cmd, None);
        }

        cmd
    }
}

/// Builder for constructing `identify` (`ImageMagick`) commands.
#[derive(Debug, Default)]
pub struct IdentifyBuilder {
    base: crate::builder_base::BaseBuilder,
    format: Option<String>,
    use_magick: bool, // toggle between 'magick identify' and 'identify'
    verbose: bool,
}

impl IdentifyBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn check_available() -> bool {
        Self::default().check_available()
    }

    pub fn format<S: AsRef<str>>(&mut self, format: S) -> &mut Self {
        self.format = Some(format.as_ref().to_string());
        self
    }

    pub const fn use_magick(&mut self, enabled: bool) -> &mut Self {
        self.use_magick = enabled;
        self
    }

    /// Enables verbose output.
    pub const fn verbose(&mut self, enabled: bool) -> &mut Self {
        self.verbose = enabled;
        self
    }
}

crate::impl_base_builder_accessors!(IdentifyBuilder);

impl ToolBuilder for IdentifyBuilder {
    fn get_command_name(&self) -> &str {
        if self.use_magick {
            constants::TOOL_MAGICK
        } else {
            constants::TOOL_IDENTIFY
        }
    }

    fn get_check_args(&self) -> &[&str] {
        if self.use_magick {
            &[constants::MAGICK_ARG_IDENTIFY, constants::ARG_VERSION]
        } else {
            &[constants::ARG_VERSION]
        }
    }

    fn build(&self) -> Command {
        let mut cmd = self.get_resolved_command();
        if self.use_magick {
            cmd.arg(constants::MAGICK_ARG_IDENTIFY);
        }

        if let Some(fmt) = &self.format {
            cmd.arg(constants::MAGICK_ARG_FORMAT).arg(fmt);
        }

        if self.verbose {
            cmd.arg(constants::FFMPEG_ARG_VERBOSE);
        }

        self.base.apply_to_command(&mut cmd);
        self.base.apply_first_input(&mut cmd, None);

        cmd
    }

    fn check_available(&self) -> bool {
        let name = self.get_command_name();
        let command = if crate::common_utils::media_tool_binding_applies(name) {
            crate::common_utils::resolve_tool_path(name).map(Command::new)
        } else {
            Some(self.get_resolved_command())
        };
        if let Some(mut command) = command {
            match command.args(self.get_check_args()).output() {
                Ok(output) if output.status.success() => return true,
                Ok(output) => crate::media_conversion_gate::delivery_jxl_batch_audit(
                    "magick_availability_probe",
                    format!("{name} availability probe exited with {}", output.status),
                ),
                Err(error) => crate::media_conversion_gate::delivery_jxl_batch_audit(
                    "magick_availability_probe",
                    format!("failed to run {name} availability probe: {error}"),
                ),
            }
        }
        if self.use_magick {
            return false;
        }
        let mut fallback = Self::new();
        fallback.use_magick(true);
        ToolBuilder::check_available(&fallback)
    }
}

/// Builder for constructing `webpmux` commands.
#[derive(Debug, Default)]
pub struct WebpmuxBuilder {
    base: crate::builder_base::BaseBuilder,
    frames: Vec<(PathBuf, u32, i32, i32, bool)>, // (path, duration, x, y, blend)
    loop_count: Option<u32>,
    bgcolor: Option<String>,
    info: bool,
    get_frame: Option<u32>,
}

impl WebpmuxBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn check_available() -> bool {
        Self::default().check_available()
    }

    pub const fn info(&mut self, enabled: bool) -> &mut Self {
        self.info = enabled;
        self
    }

    pub const fn get_frame(&mut self, index: u32) -> &mut Self {
        self.get_frame = Some(index);
        self
    }

    pub fn add_frame<P: AsRef<Path>>(
        &mut self,
        path: P,
        duration: u32,
        x: i32,
        y: i32,
        blend: bool,
    ) -> &mut Self {
        self.frames
            .push((path.as_ref().to_path_buf(), duration, x, y, blend));
        self
    }

    pub const fn loop_count(&mut self, count: u32) -> &mut Self {
        self.loop_count = Some(count);
        self
    }

    pub fn bgcolor<S: AsRef<str>>(&mut self, color: S) -> &mut Self {
        self.bgcolor = Some(color.as_ref().to_string());
        self
    }
}

crate::impl_base_builder_accessors_full!(WebpmuxBuilder);

impl ToolBuilder for WebpmuxBuilder {
    fn get_command_name(&self) -> &str {
        constants::TOOL_WEBPMUX
    }

    /// Construct the `std::process::Command`.
    fn build(&self) -> Command {
        let mut cmd = self.get_resolved_command();

        if self.info {
            cmd.arg(constants::WEBPMUX_ARG_INFO);
        }

        if let Some(i) = self.get_frame {
            cmd.arg(constants::WEBPMUX_ARG_GET)
                .arg(constants::WEBPMUX_ARG_FRAME)
                .arg(i.to_string());
        }

        self.base.apply_to_command(&mut cmd);
        self.base.apply_first_input(&mut cmd, None);

        for (path, dur, x, y, blend) in &self.frames {
            let blend_str = if *blend { "+b" } else { "-b" };
            cmd.arg("-frame")
                .arg(crate::safe_path_arg(path))
                .arg(format!("+{dur}+{x}+{y}+{blend_str}"));
        }

        if let Some(count) = self.loop_count {
            cmd.arg(constants::WEBPMUX_ARG_LOOP).arg(count.to_string());
        }

        if let Some(bg) = &self.bgcolor {
            cmd.arg(constants::WEBPMUX_ARG_BGCOLOR).arg(bg);
        }

        self.base
            .apply_output(&mut cmd, Some(constants::WEBPMUX_ARG_OUTPUT));

        cmd
    }
}

/// Builder for constructing `gifski` commands.
#[derive(Debug, Default)]
pub struct GifskiBuilder {
    base: crate::builder_base::BaseBuilder,
    fps: Option<f32>,
    quality: Option<u8>,
    motion_quality: Option<u8>,
    lossy_quality: Option<u8>,
    width: Option<u32>,
    height: Option<u32>,
    repeat: Option<u32>,
    fast: bool,
}

impl GifskiBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn check_available() -> bool {
        Self::default().check_available()
    }

    pub const fn fps(&mut self, fps: f32) -> &mut Self {
        self.fps = Some(fps);
        self
    }

    pub const fn quality(&mut self, quality: u8) -> &mut Self {
        self.quality = Some(quality);
        self
    }

    pub const fn motion_quality(&mut self, quality: u8) -> &mut Self {
        self.motion_quality = Some(quality);
        self
    }

    pub const fn lossy_quality(&mut self, quality: u8) -> &mut Self {
        self.lossy_quality = Some(quality);
        self
    }

    pub const fn dimensions(&mut self, width: u32, height: u32) -> &mut Self {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    pub const fn repeat(&mut self, repeat: u32) -> &mut Self {
        self.repeat = Some(repeat);
        self
    }

    pub const fn fast(&mut self, enabled: bool) -> &mut Self {
        self.fast = enabled;
        self
    }
}

crate::impl_base_builder_accessors_full!(GifskiBuilder);

impl ToolBuilder for GifskiBuilder {
    fn get_command_name(&self) -> &str {
        constants::TOOL_GIFSKI
    }

    /// Construct the `std::process::Command`.
    fn build(&self) -> Command {
        let mut cmd = self.get_resolved_command();

        if let Some(fps) = self.fps {
            cmd.arg(constants::GIFSKI_ARG_FPS).arg(format!("{fps:.3}"));
        }

        if let Some(q) = self.quality {
            cmd.arg(constants::GIFSKI_ARG_QUALITY).arg(q.to_string());
        }

        if let Some(q) = self.motion_quality {
            cmd.arg(constants::GIFSKI_ARG_MOTION_QUALITY)
                .arg(q.to_string());
        }

        if let Some(q) = self.lossy_quality {
            cmd.arg(constants::GIFSKI_ARG_LOSSY_QUALITY)
                .arg(q.to_string());
        }

        if let (Some(w), Some(h)) = (self.width, self.height) {
            cmd.arg(constants::GIFSKI_ARG_WIDTH)
                .arg(w.to_string())
                .arg(constants::GIFSKI_ARG_HEIGHT)
                .arg(h.to_string());
        }

        if let Some(r) = self.repeat {
            cmd.arg(constants::GIFSKI_ARG_REPEAT).arg(r.to_string());
        }

        if self.fast {
            cmd.arg(constants::GIFSKI_ARG_FAST);
        }

        self.base.apply_to_command(&mut cmd);
        self.base
            .apply_output(&mut cmd, Some(constants::GIFSKI_ARG_OUTPUT));
        self.base.apply_all_inputs(&mut cmd, None);

        cmd
    }
}

/// Builder for constructing `avifenc` commands.
///
/// Uses the unified quality API (`-q`/`--qcolor`, 0-100 where 100=lossless)
/// introduced in avifenc ≥1.2.0. The legacy `--min`/`--max` (0-63) flags are
/// no longer emitted.
const AVIFENC_FLAG_LOSSLESS: u8 = 1 << 0;
const AVIFENC_FLAG_IGNORE_EXIF: u8 = 1 << 1;
const AVIFENC_FLAG_IGNORE_XMP: u8 = 1 << 2;
const AVIFENC_FLAG_IGNORE_ICC: u8 = 1 << 3;

#[derive(Debug, Default)]
pub struct AvifencBuilder {
    base: crate::builder_base::BaseBuilder,
    /// Color quality: 0-100, 100 = lossless. Maps to `-q`.
    quality: Option<u8>,
    /// Alpha quality: 0-100, 100 = lossless. Maps to `--qalpha`.
    quality_alpha: Option<u8>,
    flags: u8,
    speed: Option<u8>,
    threads: Option<String>,
    depth: Option<u8>,
    yuv: Option<String>,
    cicp: Option<String>,
}

impl AvifencBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn check_available() -> bool {
        Self::default().check_available()
    }

    pub const fn speed(&mut self, speed: u8) -> &mut Self {
        self.speed = Some(speed);
        self
    }

    /// Set color quality (0-100, 100 = lossless). Emits `-q`.
    pub const fn quality(&mut self, quality: u8) -> &mut Self {
        self.quality = Some(quality);
        self
    }

    /// Set alpha channel quality (0-100, 100 = lossless). Emits `--qalpha`.
    pub const fn quality_alpha(&mut self, quality: u8) -> &mut Self {
        self.quality_alpha = Some(quality);
        self
    }

    pub const fn lossless(&mut self, enabled: bool) -> &mut Self {
        self.set_flag(AVIFENC_FLAG_LOSSLESS, enabled);
        self
    }

    pub fn jobs(&mut self, jobs: &str) -> &mut Self {
        self.threads = Some(jobs.to_string());
        self
    }

    pub const fn depth(&mut self, depth: u8) -> &mut Self {
        self.depth = Some(depth);
        self
    }

    pub fn yuv<S: AsRef<str>>(&mut self, yuv: S) -> &mut Self {
        self.yuv = Some(yuv.as_ref().to_string());
        self
    }

    pub fn cicp<S: AsRef<str>>(&mut self, cicp: S) -> &mut Self {
        self.cicp = Some(cicp.as_ref().to_string());
        self
    }

    /// Ignore embedded Exif metadata from the input image.
    pub const fn ignore_exif(&mut self, enabled: bool) -> &mut Self {
        self.set_flag(AVIFENC_FLAG_IGNORE_EXIF, enabled);
        self
    }

    /// Ignore embedded XMP metadata from the input image.
    pub const fn ignore_xmp(&mut self, enabled: bool) -> &mut Self {
        self.set_flag(AVIFENC_FLAG_IGNORE_XMP, enabled);
        self
    }

    /// Ignore embedded color profile / ICC profile from the input image.
    pub const fn ignore_icc(&mut self, enabled: bool) -> &mut Self {
        self.set_flag(AVIFENC_FLAG_IGNORE_ICC, enabled);
        self
    }

    const fn set_flag(&mut self, flag: u8, enabled: bool) {
        if enabled {
            self.flags |= flag;
        } else {
            self.flags &= !flag;
        }
    }

    const fn has_flag(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }
}

crate::impl_base_builder_accessors_full!(AvifencBuilder);

impl ToolBuilder for AvifencBuilder {
    fn get_command_name(&self) -> &str {
        constants::TOOL_AVIFENC
    }

    fn build(&self) -> Command {
        let mut cmd = self.get_resolved_command();

        if self.has_flag(AVIFENC_FLAG_LOSSLESS) {
            cmd.arg(constants::AVIFENC_ARG_LOSSLESS);
        }

        if let Some(s) = self.speed {
            cmd.arg(constants::AVIFENC_ARG_SPEED).arg(s.to_string());
        }

        if let Some(j) = &self.threads {
            cmd.arg(constants::AVIFENC_ARG_JOBS).arg(j);
        }

        // Unified quality API: -q (color) and --qalpha (alpha).
        if let Some(q) = self.quality {
            cmd.arg(constants::AVIFENC_ARG_QUALITY).arg(q.to_string());
        }

        if let Some(qa) = self.quality_alpha {
            cmd.arg(constants::AVIFENC_ARG_QUALITY_ALPHA)
                .arg(qa.to_string());
        }

        if let Some(d) = self.depth {
            cmd.arg(constants::AVIFENC_ARG_DEPTH).arg(d.to_string());
        }

        if let Some(yuv) = &self.yuv {
            cmd.arg(constants::AVIFENC_ARG_YUV).arg(yuv);
        }

        if let Some(cicp) = &self.cicp {
            cmd.arg(constants::AVIFENC_ARG_CICP).arg(cicp);
        }

        if self.has_flag(AVIFENC_FLAG_IGNORE_EXIF) {
            cmd.arg(constants::AVIFENC_ARG_IGNORE_EXIF);
        }

        if self.has_flag(AVIFENC_FLAG_IGNORE_XMP) {
            cmd.arg(constants::AVIFENC_ARG_IGNORE_XMP);
        }

        if self.has_flag(AVIFENC_FLAG_IGNORE_ICC) {
            cmd.arg(constants::AVIFENC_ARG_IGNORE_ICC);
        }

        self.base.apply_to_command(&mut cmd);
        self.base.apply_first_input(&mut cmd, None);
        self.base.apply_output(&mut cmd, None);

        cmd
    }
}

/// Builder for constructing `sips` commands (macOS only).
#[derive(Debug, Default)]
pub struct SipsBuilder {
    base: crate::builder_base::BaseBuilder,
    format: Option<String>,
    quality: Option<u32>,
}

impl SipsBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn check_available() -> bool {
        Self::default().check_available()
    }

    pub fn format<S: AsRef<str>>(&mut self, format: S) -> &mut Self {
        self.format = Some(format.as_ref().to_string());
        self
    }

    /// Sets the output image quality (1-100).
    /// Values outside this range will be clamped to prevent sips errors.
    pub fn quality(&mut self, q: u32) -> &mut Self {
        self.quality = Some(q.clamp(1, 100));
        self
    }
}

crate::impl_base_builder_accessors_full!(SipsBuilder);

impl ToolBuilder for SipsBuilder {
    fn get_command_name(&self) -> &str {
        constants::TOOL_SIPS
    }

    fn get_check_args(&self) -> &[&str] {
        &[constants::ARG_V]
    }

    fn build(&self) -> Command {
        let mut cmd = self.get_resolved_command();

        if let Some(fmt) = &self.format {
            cmd.arg(constants::SIPS_ARG_S)
                .arg(constants::SIPS_ARG_FORMAT)
                .arg(fmt);
        }

        if let Some(q) = self.quality {
            cmd.arg(constants::SIPS_ARG_S)
                .arg(constants::SIPS_ARG_FORMAT_OPTIONS)
                .arg(q.to_string());
        }

        self.base.apply_to_command(&mut cmd);
        self.base.apply_first_input(&mut cmd, None);
        self.base
            .apply_output(&mut cmd, Some(constants::SIPS_ARG_OUT));

        cmd
    }

    fn check_available(&self) -> bool {
        if crate::common_utils::media_tool_binding_applies(self.get_command_name())
            && crate::common_utils::resolve_tool_path(self.get_command_name()).is_none()
        {
            return false;
        }
        #[cfg(target_os = "macos")]
        {
            match self.get_resolved_command().arg(constants::ARG_V).output() {
                Ok(output) => output.status.success(),
                Err(err) => {
                    crate::media_conversion_gate::delivery_jxl_batch_audit(
                        "sips_availability_probe",
                        format!("failed to run sips availability probe: {err}"),
                    );
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }
}

/// Builder for constructing `exiftool` commands.
#[derive(Debug, Default)]
pub struct ExiftoolBuilder {
    base: crate::builder_base::BaseBuilder,
    pub(crate) schema: Option<tempfile::NamedTempFile>,
    overwrite_original: bool,
    use_stdin: bool,
}

impl ExiftoolBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn check_available() -> bool {
        Self::default().check_available()
    }

    pub fn tags_from_file<P: AsRef<Path>>(&mut self, path: P) -> &mut Self {
        self.arg(constants::EXIFTOOL_ARG_TAGS_FROM_FILE);
        self.arg(crate::path_safety::exiftool_source_path(path.as_ref()));
        self
    }

    pub const fn overwrite_original(&mut self) -> &mut Self {
        self.overwrite_original = true;
        self
    }

    pub fn extract_icc_profile(&mut self) -> &mut Self {
        self.arg(constants::EXIFTOOL_ARG_ICC_PROFILE)
            .arg(constants::EXIFTOOL_ARG_B);
        self
    }

    pub const fn use_stdin(&mut self) -> &mut Self {
        self.use_stdin = true;
        self
    }

    /// Strips all metadata tags from the file.
    /// Equivalent to `exiftool -all=`.
    pub fn strip_all(&mut self) -> &mut Self {
        self.arg(constants::EXIFTOOL_ARG_ALL);
        self
    }

    /// Preserves file modification date/time.
    /// Equivalent to `exiftool -P`.
    pub fn preserve_date(&mut self) -> &mut Self {
        self.arg(constants::EXIFTOOL_ARG_P);
        self
    }

    /// Allows processing of 'unsafe' tags.
    /// Equivalent to `exiftool -unsafe`.
    pub fn unsafe_tags(&mut self) -> &mut Self {
        self.arg(constants::EXIFTOOL_ARG_UNSAFE);
        self
    }

    fn command_prefix(&self) -> Command {
        let mut cmd = self.get_resolved_command();
        if let Some(schema) = &self.schema {
            cmd.arg("-config").arg(schema.path());
        }
        if self.overwrite_original {
            cmd.arg(constants::EXIFTOOL_ARG_OVERWRITE_ORIGINAL);
        }

        cmd
    }

    pub(crate) fn file_command(&self) -> std::io::Result<Command> {
        let [input] = self.base.inputs.as_slice() else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "expected one ExifTool input",
            ));
        };
        let filename = crate::safe_path_arg(input);
        self.paths_command(std::iter::once(std::path::Path::new(&filename)))
    }

    /// File arguments have already passed the caller's shielding rules.
    /// On Windows a legacy code page can corrupt argv before `ExifTool` parses
    /// -charset. Use a UTF-8 argument file over stdin, also for paired audits.
    pub(crate) fn paths_command<'a>(
        &'a self,
        paths: impl Iterator<Item = &'a std::path::Path>,
    ) -> std::io::Result<Command> {
        self.paths_command_with_prefix(self.command_prefix(), paths)
    }

    /// Keep caller-selected tool and configuration arguments ahead of the
    /// file arguments, including an explicit empty MOV configuration.
    pub(crate) fn paths_command_with_prefix<'a>(
        &'a self,
        mut command: Command,
        paths: impl Iterator<Item = &'a Path>,
    ) -> std::io::Result<Command> {
        // This path only accepts explicit file operands. A piped image needs
        // the streaming builder, not an ignored pipe or an argument file.
        if self.use_stdin {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cannot use image stdin for an ExifTool file command",
            ));
        }
        #[cfg(not(windows))]
        {
            self.base.apply_to_command(&mut command);
            command.args(paths);
        }
        #[cfg(windows)]
        {
            use std::io::{Seek, Write};
            let invalid = || {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "ambiguous ExifTool file arguments",
                )
            };
            // -config has to stay first on the command line. Never let a
            // lossy conversion select a different configuration file.
            if command
                .get_args()
                .any(|arg| !arg.as_encoded_bytes().is_ascii())
            {
                return Err(invalid());
            }
            let mut arguments = tempfile::tempfile()?;
            for arg in self
                .base
                .extra_args
                .iter()
                .map(std::ffi::OsString::as_os_str)
                .chain(paths.map(std::path::Path::as_os_str))
            {
                let value = arg.to_str().ok_or_else(invalid)?;
                // Empty, trimmed and comment lines would silently change the
                // argument sequence. Reject line breaks inside any argument.
                if value.is_empty()
                    || value.trim() != value
                    || value.starts_with('#')
                    || value.contains(['\r', '\n', '\0'])
                {
                    return Err(invalid());
                }
                writeln!(arguments, "{value}")?;
            }
            arguments.rewind()?;
            command
                .args(["-charset", "filename=UTF8", "-@", "-"])
                .stdin(arguments);
        }
        Ok(command)
    }
}

crate::impl_base_builder_accessors!(ExiftoolBuilder);

impl ToolBuilder for ExiftoolBuilder {
    fn get_command_name(&self) -> &str {
        constants::TOOL_EXIFTOOL
    }

    fn get_check_args(&self) -> &[&str] {
        &[constants::ARG_VER]
    }

    fn build(&self) -> Command {
        let mut cmd = self.command_prefix();
        self.base.apply_to_command(&mut cmd);
        self.base.apply_first_input(&mut cmd, None);

        if self.use_stdin {
            cmd.stdin(std::process::Stdio::piped());
        }

        cmd
    }
}

/// Builder for constructing `dwebp` commands.
#[derive(Debug, Default)]
pub struct DwebpBuilder {
    base: crate::builder_base::BaseBuilder,
}

impl DwebpBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn check_available() -> bool {
        Self::default().check_available()
    }
}

crate::impl_base_builder_accessors_full!(DwebpBuilder);

impl ToolBuilder for DwebpBuilder {
    fn get_command_name(&self) -> &str {
        constants::TOOL_DWEBP
    }

    fn build(&self) -> Command {
        let mut cmd = self.get_resolved_command();

        self.base.apply_first_input(&mut cmd, None);
        self.base.apply_to_command(&mut cmd);
        self.base
            .apply_output(&mut cmd, Some(constants::WEBPMUX_ARG_OUTPUT));

        cmd
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn magick7_preserves_windows_separators_and_percent_literals() {
        let path = Path::new(r"folder one\图像%%f.bmp");
        let safe = crate::path_safety::magick_safe_path(path);
        assert_eq!(magick7_separators(&safe), r"./folder one\\图像%%%%f.bmp");
        let unc = std::ffi::OsStr::new(r"\\?\D:\tmp\test.bmp");
        assert_eq!(magick7_separators(unc), r"\\\\?\\D:\\tmp\\test.bmp");
    }

    #[test]
    fn test_magick_builder() {
        let mut builder = MagickBuilder::new();
        builder
            .input(Path::new("in.png"))
            .output(Path::new("out.jpg"))
            .strip(true)
            .depth(8)
            .colorspace("sRGB")
            .define("jpeg:extent", "500kb")
            .set("comment", "test");

        let cmd = builder.build();
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();

        if crate::common_utils::imagemagick_uses_magick7() {
            assert!(
                args.contains(&"--"),
                "IM7 magick uses -- before input paths"
            );
        } else {
            assert!(
                !args.contains(&"--"),
                "IM6 convert must not use magick-style -- separator"
            );
        }
        assert!(args.contains(&"-strip"));
        assert!(args.contains(&"-depth"));
        assert!(args.contains(&"8"));
        assert!(args.contains(&"colorspace"));
        assert!(args.contains(&"sRGB"));
        assert!(args.contains(&"-define"));
        assert!(args.contains(&"jpeg:extent=500kb"));
        assert!(args.contains(&"-set"));
        assert!(args.contains(&"comment"));
        assert!(args.contains(&"test"));
    }

    #[test]
    fn test_webpmux_builder() {
        let mut builder = WebpmuxBuilder::new();
        builder
            .input(Path::new("in.webp"))
            .output(Path::new("out.webp"))
            .add_frame(Path::new("f1.webp"), 100, 0, 0, true)
            .loop_count(0)
            .bgcolor("white")
            .info(true);

        let cmd = builder.build();
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();

        assert!(args.contains(&"-info"));
        assert!(args.contains(&"-frame"));
        assert!(args.contains(&"f1.webp") || args.iter().any(|a| a.contains("f1.webp")));
        assert!(args.contains(&"-loop"));
        assert!(args.contains(&"0"));
        assert!(args.contains(&"-bgcolor"));
        assert!(args.contains(&"white"));
        assert!(args.contains(&"-o"));
    }

    #[test]
    fn test_gifski_builder() {
        let mut builder = GifskiBuilder::new();
        builder
            .input(Path::new("frame*.png"))
            .output(Path::new("out.gif"))
            .fps(24.0)
            .quality(90)
            .dimensions(1280, 720)
            .repeat(0)
            .fast(true);

        let cmd = builder.build();
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();

        assert!(args.contains(&"--fps"));
        assert!(args.contains(&"24.000"));
        assert!(args.contains(&"--quality"));
        assert!(args.contains(&"90"));
        assert!(args.contains(&"--width"));
        assert!(args.contains(&"1280"));
        assert!(args.contains(&"--height"));
        assert!(args.contains(&"720"));
        assert!(args.contains(&"--repeat"));
        assert!(args.contains(&"0"));
        assert!(args.contains(&"--fast"));
        assert!(args.contains(&"--output"));
    }

    #[test]
    fn test_avifenc_builder() {
        let mut builder = AvifencBuilder::new();
        builder
            .input(Path::new("in.png"))
            .output(Path::new("out.avif"))
            .lossless(true)
            .speed(6)
            .jobs("all")
            .quality(70)
            .depth(10)
            .ignore_exif(true)
            .ignore_xmp(true)
            .ignore_icc(true);

        let cmd = builder.build();
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();

        assert!(args.contains(&"--lossless"));
        assert!(args.contains(&"--speed"));
        assert!(args.contains(&"6"));
        assert!(args.contains(&"-j"));
        assert!(args.contains(&"all"));
        assert!(args.contains(&"-q"));
        assert!(args.contains(&"70"));
        assert!(!args.contains(&"--min"));
        assert!(!args.contains(&"--max"));
        assert!(args.contains(&"--depth"));
        assert!(args.contains(&"10"));
        assert!(args.contains(&"--ignore-exif"));
        assert!(args.contains(&"--ignore-xmp"));
        assert!(args.contains(&"--ignore-icc"));
    }

    #[test]
    fn exiftool_source_path_copies_the_literal_file_not_a_filename_template() -> anyhow::Result<()>
    {
        if !ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let dest = dir.path().join("result.jpg");
        let src = dir.path().join("a%20b%f%3F%%.jpg");
        image::RgbImage::new(8, 8).save(&src)?;
        std::fs::copy(&src, &dest)?;
        let mut write = ExiftoolBuilder::new();
        write
            .arg("-Artist=fixture")
            .overwrite_original()
            .input(&src);
        assert!(write.build().output()?.status.success());
        let mut copy = ExiftoolBuilder::new();
        copy.tags_from_file(&src)
            .arg("-Artist")
            .overwrite_original()
            .input(&dest);
        assert!(copy.build().output()?.status.success());
        let mut read = ExiftoolBuilder::new();
        read.arg("-b").arg("-Artist").input(&dest);
        assert_eq!(read.build().output()?.stdout, b"fixture");
        Ok(())
    }

    #[test]
    fn exiftool_file_commands_reject_an_ambiguous_stdin_source() {
        let mut builder = ExiftoolBuilder::new();
        builder.input(Path::new("fixture.jpg"));
        assert!(builder.file_command().is_ok());
        builder.use_stdin();
        assert_eq!(
            builder.file_command().unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn test_exiftool_builder() {
        let mut builder = ExiftoolBuilder::new();
        builder
            .input(Path::new("img.jpg"))
            .tags_from_file(Path::new("src.jpg"))
            .overwrite_original()
            .preserve_date();

        let cmd = builder.build();
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();

        assert!(args.contains(&"-tagsfromfile"));
        assert!(args.contains(&"-overwrite_original"));
        assert!(args.contains(&"-P"));
    }
}
