//! Layered Photoshop originals never pass through a flattened pixel encoder.
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

fn malformed() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Invalid or incomplete PSD structure",
    )
}

struct Layout {
    resource_start: u64,
    resource_len: u32,
    timeline: bool,
    embedded_xmp: Option<(u64, u64)>,
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_be_bytes(buf))
}

fn inspect(file: &mut std::fs::File) -> io::Result<Layout> {
    let size = file.metadata()?.len();
    let mut header = [0; 26];
    file.read_exact(&mut header)?;
    let channels = u64::from(u16::from_be_bytes([header[12], header[13]]));
    let height = u64::from(u32::from_be_bytes(
        header[14..18].try_into().map_err(|_| malformed())?,
    ));
    let width = u64::from(u32::from_be_bytes(
        header[18..22].try_into().map_err(|_| malformed())?,
    ));
    let depth = u64::from(u16::from_be_bytes([header[22], header[23]]));
    let mode = u16::from_be_bytes([header[24], header[25]]);
    if &header[..12] != b"8BPS\0\x01\0\0\0\0\0\0"
        || !(1..=56).contains(&channels)
        || !(1..=30000).contains(&width)
        || !(1..=30000).contains(&height)
        || !matches!(depth, 1 | 8 | 16 | 32)
        || !matches!(mode,0..=4|7..=9)
        || (matches!(mode, 3 | 9) && channels < 3)
        || (mode == 4 && channels < 4)
        || (mode == 0) != (depth == 1)
    {
        return Err(malformed());
    }
    let color_len = read_u32(file)?;
    let resource_start = file.seek(SeekFrom::Current(i64::from(color_len)))?;
    let resource_len = read_u32(file)?;
    let end = resource_start + 4 + u64::from(resource_len);
    if end > size {
        return Err(malformed());
    }
    let mut layout = Layout {
        resource_start,
        resource_len,
        timeline: false,
        embedded_xmp: None,
    };
    let mut cursor = resource_start + 4;
    while cursor < end {
        let mut head = [0; 7];
        file.read_exact(&mut head)?;
        if &head[..4] != b"8BIM" {
            return Err(malformed());
        }
        let id = u16::from_be_bytes([head[4], head[5]]);
        layout.timeline |= matches!(id, 1075 | 1078);
        let name = u64::from(head[6]) | 1;
        file.seek(SeekFrom::Start(cursor + 7 + name))?;
        let length = u64::from(read_u32(file)?);
        if id == 1060
            && layout
                .embedded_xmp
                .replace((cursor + 11 + name, length))
                .is_some()
        {
            return Err(io::Error::other(
                "Multiple PSD XMP resources. Original retained",
            ));
        }
        cursor += 11 + name + length + (length & 1);
        if cursor > end {
            return Err(malformed());
        }
        file.seek(SeekFrom::Start(cursor))?;
    }
    let layers = read_u32(file)?;
    file.seek(SeekFrom::Current(i64::from(layers)))?;
    let mut method = [0; 2];
    file.read_exact(&mut method)?;
    let rows = channels * height;
    let remaining = size
        .checked_sub(file.stream_position()?)
        .ok_or_else(malformed)?;
    match u16::from_be_bytes(method) {
        0 if remaining == rows * (width * depth).div_ceil(8) => (),
        1 if remaining > 2 * rows => {
            let mut table = vec![0; usize::try_from(2 * rows).map_err(|_| malformed())?];
            file.read_exact(&mut table)?;
            let total = table.as_chunks::<2>().0.iter().try_fold(2 * rows, |n, b| {
                let len = u16::from_be_bytes(*b);
                (len >= 2).then_some(n + u64::from(len))
            });
            if total != Some(remaining) {
                return Err(malformed());
            }
        }
        2 | 3 if remaining >= 6 => (),
        _ => return Err(malformed()),
    }
    Ok(layout)
}

pub(super) fn static_original(path: &Path) -> io::Result<bool> {
    Ok(!inspect(&mut crate::io_utils::open_regular_nofollow(path)?)?.timeline)
}

// Reproduce the exact resource insertion before cleanup. Keep the layer and
// composite sections opaque and never overwrite a document's existing XMP.
pub(super) fn with_sidecar(
    source: &Path,
    sidecar: &Path,
    original: &str,
    xmp: &str,
    output: Option<&Path>,
) -> io::Result<blake3::Hash> {
    let mut input = crate::io_utils::open_regular_nofollow(source)?;
    let layout = inspect(&mut input)?;
    if layout.timeline {
        return Err(io::Error::other(
            "PSD has a timeline. Both originals retained",
        ));
    }
    let mut sidecar_file = crate::io_utils::open_regular_nofollow(sidecar)?;
    let length = crate::metadata::validate_xmp_preview_document(&mut sidecar_file, sidecar)?;
    let mut packet = Vec::new();
    sidecar_file.take(length).read_to_end(&mut packet)?;
    let packet_hash = blake3::hash(&packet);
    if packet_hash.to_hex().as_str() != xmp
        || packet.contains(&0)
        || std::str::from_utf8(&packet).is_err()
    {
        return Err(io::Error::other(
            "PSD XMP is not UTF-8 or changed after inspection",
        ));
    }
    if let Some(reason) = super::special_media::xmp_reason(&packet) {
        return Err(io::Error::other(reason));
    }
    if let Some((offset, size)) = layout.embedded_xmp {
        input.seek(SeekFrom::Start(offset))?;
        if size != length
            || blake3::Hasher::new()
                .update_reader((&mut input).take(size))?
                .finalize()
                != packet_hash
        {
            return Err(io::Error::other(
                "Embedded PSD XMP differs from its sidecar. Both originals retained",
            ));
        }
    }
    input.rewind()?;
    let mut target = output.map(std::fs::File::create_new).transpose()?;
    let mut source_hash = blake3::Hasher::new();
    let mut result = blake3::Hasher::new();
    let mut emit = |data: &[u8]| -> io::Result<()> {
        result.update(data);
        if let Some(file) = &mut target {
            file.write_all(data)?;
        }
        Ok(())
    };
    let mut buffer = vec![0; 64 * 1024];
    let mut copy = |input: &mut std::fs::File,
                    count: u64,
                    show: &mut dyn FnMut(&[u8]) -> io::Result<()>|
     -> io::Result<()> {
        let mut reader = input.take(count);
        loop {
            let n = reader.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            source_hash.update(&buffer[..n]);
            show(&buffer[..n])?;
        }
        if reader.limit() != 0 {
            return Err(malformed());
        }
        Ok(())
    };
    if layout.embedded_xmp.is_none() {
        let len = u32::try_from(packet.len()).map_err(|_| malformed())?;
        let new_len = layout
            .resource_len
            .checked_add(12 + len + len % 2)
            .ok_or_else(malformed)?;
        copy(&mut input, layout.resource_start, &mut emit)?;
        copy(&mut input, 4, &mut |_| Ok(()))?;
        emit(&new_len.to_be_bytes())?;
        copy(&mut input, u64::from(layout.resource_len), &mut emit)?;
        emit(b"8BIM\x04\x24\0\0")?;
        emit(&len.to_be_bytes())?;
        emit(&packet)?;
        if len % 2 != 0 {
            emit(&[0])?;
        }
    }
    let rest = input
        .metadata()?
        .len()
        .checked_sub(input.stream_position()?)
        .ok_or_else(malformed)?;
    copy(&mut input, rest, &mut emit)?;
    if source_hash.finalize().to_hex().as_str() != original {
        return Err(io::Error::other("PSD changed after admission"));
    }
    Ok(result.finalize())
}
