//! Inspect `QuickTime` structures not represented by a flattened decoder timeline.
//! Seek over media and sample tables. Read only headers and short fixed fields.
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

const EDIT: &str = "Movie edits, offsets or rate changes cannot be verified. Original retained";
const FRAGMENT: &str = "Fragmented movie or segment index cannot be verified. Original retained";
const VIEWS: &str = "Movie contains stereo views, projections or linked layers. Original retained";
const INVALID: &str =
    "Movie container is incomplete or exceeds verification limits. Original retained";

pub(super) fn inspect(
    path: &Path,
    sample: Option<std::ops::Range<u64>>,
) -> io::Result<Option<&'static str>> {
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    let len = file.metadata()?.len();
    walk(&mut file, 0, len, *b"root", &mut 32768, sample)
}

fn simple_edit(payload: &[u8]) -> bool {
    if payload.get(1..8) != Some(&[0, 0, 0, 0, 0, 0, 1]) {
        return false;
    }
    // One unit-rate media edit is normal for B-frame delay and AAC priming.
    // A negative media time inserts an empty edit. Reject dwell, reverse,
    // repeated or multiple edits, including a second list in the same track.
    let (time, rate) = match (payload.first(), payload.len()) {
        (Some(0), 20) => (12, 16),
        (Some(1), 28) => (16, 24),
        _ => return false,
    };
    payload[8..time].iter().any(|&v| v != 0)
        && payload[time] < 128
        && payload[rate..] == [0, 1, 0, 0]
}

fn walk<R: Read + Seek>(
    file: &mut R,
    mut pos: u64,
    end: u64,
    parent: [u8; 4],
    budget: &mut u32,
    mut sample: Option<std::ops::Range<u64>>,
) -> io::Result<Option<&'static str>> {
    let mut edit = false;
    while pos < end {
        if end - pos < 8 || *budget == 0 {
            return Ok(Some(INVALID));
        }
        *budget -= 1;
        file.seek(SeekFrom::Start(pos))?;
        let mut word = [0; 4];
        let mut tag = [0; 4];
        file.read_exact(&mut word)?;
        file.read_exact(&mut tag)?;
        let (size, header) = match u32::from_be_bytes(word) {
            0 => (end - pos, 8),
            1 if end - pos >= 16 => {
                let mut wide = [0; 8];
                file.read_exact(&mut wide)?;
                (u64::from_be_bytes(wide), 16)
            }
            n => (u64::from(n), 8),
        };
        if size < header || size > end - pos {
            return Ok(Some(INVALID));
        }
        let body = pos + header;
        pos += size;
        // Explicit parent-child pairs also bound recursion depth.
        let skip = match (&parent, &tag) {
            (b"root", b"mdat") => {
                if sample
                    .as_ref()
                    .is_some_and(|s| body <= s.start && s.end <= pos)
                {
                    sample = None;
                }
                continue;
            }
            (b"root", b"moof" | b"sidx" | b"styp") | (b"moov", b"mvex") => {
                return Ok(Some(FRAGMENT));
            }
            (b"root", b"moov")
            | (b"moov", b"trak")
            | (b"trak", b"mdia" | b"tref")
            | (b"mdia", b"minf")
            | (b"minf", b"stbl") => 0,
            (b"trak", b"edts") => {
                if edit {
                    return Ok(Some(EDIT));
                }
                edit = true;
                0
            }
            (b"edts", b"elst") => {
                let mut bytes = [0; 28];
                let len = if pos - body == 20 {
                    20
                } else if pos - body == 28 {
                    28
                } else {
                    return Ok(Some(EDIT));
                };
                file.read_exact(&mut bytes[..len])?;
                if edit || !simple_edit(&bytes[..len]) {
                    return Ok(Some(EDIT));
                }
                edit = true;
                continue;
            }
            (b"tref", b"auxl" | b"vdep" | b"dpnd" | b"cdsc" | b"scal") => return Ok(Some(VIEWS)),
            (b"stbl", b"stsd") => 8,
            (
                b"stsd",
                b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" | b"av01" | b"vp09"
                | b"mp4v",
            ) => 78,
            (_, b"vexu" | b"sv3d" | b"st3d" | b"povd" | b"proj" | b"lhvC" | b"mvcC" | b"auxi") => {
                return Ok(Some(VIEWS));
            }
            _ => continue,
        };
        if pos - body < skip {
            return Ok(Some(INVALID));
        }
        if let Some(reason) = walk(file, body + skip, pos, tag, budget, None)? {
            return Ok(Some(reason));
        }
    }
    if sample.is_some() {
        return Ok(Some(INVALID));
    }
    Ok((parent == *b"edts" && !edit).then_some(EDIT))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(tag: &[u8], data: &[u8]) -> Vec<u8> {
        assert_eq!(tag.len(), 4);
        [
            &u32::try_from(data.len() + 8).unwrap().to_be_bytes()[..],
            tag,
            data,
        ]
        .concat()
    }

    fn check(bytes: &[u8]) -> Option<&'static str> {
        walk(
            &mut io::Cursor::new(bytes),
            0,
            u64::try_from(bytes.len()).unwrap(),
            *b"root",
            &mut 128,
            None,
        )
        .unwrap()
    }

    #[test]
    fn aac_correction_must_be_entirely_inside_media_data() -> io::Result<()> {
        let mut file = tempfile::NamedTempFile::new()?;
        io::Write::write_all(&mut file, &atom(b"mdat", &[0x12, 0x10]))?;
        assert_eq!(inspect(file.path(), Some(8..10))?, None);
        assert_eq!(inspect(file.path(), Some(7..9))?, Some(INVALID));
        assert_eq!(inspect(file.path(), Some(9..11))?, Some(INVALID));
        Ok(())
    }

    #[test]
    fn accepts_priming_but_retains_empty_dwell_repeated_and_fragmented_edits() {
        for (version, len, time) in [(0, 20, 12), (1, 28, 16)] {
            let mut list = vec![0; len];
            list[0] = version;
            list[7] = 1;
            list[time - 1] = 24;
            list[len - 6] = 4;
            list[len - 3] = 1;
            let edits = |bytes: &[u8]| atom(b"moov", &atom(b"trak", &atom(b"edts", bytes)));
            let entry = atom(b"elst", &list);
            assert_eq!(check(&edits(&entry)), None);
            assert_eq!(check(&edits(&entry.repeat(2))), Some(EDIT));
            for (key, val) in [(7, 2), (time, 255), (len - 3, 0), (len - 3, 2)] {
                let mut changed = list.clone();
                changed[key] = val;
                assert_eq!(check(&edits(&atom(b"elst", &changed))), Some(EDIT));
            }
        }
        assert_eq!(check(&atom(b"moof", &[])), Some(FRAGMENT));
        assert_eq!(check(&atom(b"mdat", &atom(b"moof", &[]))), None);
        assert_eq!(check(&[0, 0, 0, 1, 1, 1, 1, 1]), Some(INVALID));
    }

    #[test]
    fn spatial_extensions_only_in_sample_description() {
        let mut bytes = atom(b"vexu", &atom(b"eyes", &[]));
        assert_eq!(check(&atom(b"mdat", &bytes)), None);
        for (tag, skip) in [
            (b"hvc1", 78),
            (b"stsd", 8),
            (b"stbl", 0),
            (b"minf", 0),
            (b"mdia", 0),
            (b"trak", 0),
            (b"moov", 0),
        ] {
            bytes = atom(tag, &[vec![0; skip], bytes].concat());
        }
        assert_eq!(check(&bytes), Some(VIEWS));
    }
}
