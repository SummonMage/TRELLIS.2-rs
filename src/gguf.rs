//! GGUF v3 tensor directory and lazy tensor reads.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

struct Reader {
    file: BufReader<File>,
    size: u64,
}

impl Reader {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn skip(&mut self, bytes: u64) -> io::Result<()> {
        let end = self
            .file
            .stream_position()?
            .checked_add(bytes)
            .filter(|end| *end <= self.size)
            .ok_or_else(|| invalid("GGUF field extends past EOF"))?;
        self.file.seek(SeekFrom::Start(end))?;
        Ok(())
    }

    fn name(&mut self) -> io::Result<String> {
        let len = self.u64()?;
        if len > 65_536 {
            return Err(invalid("GGUF name is too long"));
        }
        let mut bytes = vec![0; len as usize];
        self.file.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| invalid("GGUF name is not UTF-8"))
    }

    fn scalar_size(kind: u32) -> Option<u64> {
        match kind {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }

    fn skip_value(&mut self, kind: u32) -> io::Result<()> {
        if let Some(size) = Self::scalar_size(kind) {
            return self.skip(size);
        }
        match kind {
            8 => {
                let len = self.u64()?;
                self.skip(len)
            }
            9 => {
                let element = self.u32()?;
                let count = self.u64()?;
                if let Some(size) = Self::scalar_size(element) {
                    self.skip(
                        count
                            .checked_mul(size)
                            .ok_or_else(|| invalid("GGUF array size overflow"))?,
                    )
                } else if element == 8 {
                    for _ in 0..count {
                        self.skip_value(8)?;
                    }
                    Ok(())
                } else {
                    Err(invalid("unsupported GGUF metadata array type"))
                }
            }
            _ => Err(invalid("unknown GGUF metadata type")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    F16,
    Q4_0,
    Other(u32),
}

#[derive(Debug)]
pub struct Tensor {
    /// GGUF order: the innermost (contiguous) dimension comes first.
    pub dims: Vec<u64>,
    pub kind: Kind,
    offset: u64,
    len: Option<u64>,
}

pub struct Gguf {
    reader: Reader,
    tensors: BTreeMap<String, Tensor>,
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut reader = Reader {
            file: BufReader::new(file),
            size,
        };
        if &reader.bytes::<4>()? != b"GGUF" || reader.u32()? != 3 {
            return Err(invalid("expected little-endian GGUF version 3"));
        }
        let tensor_count = reader.u64()?;
        let metadata_count = reader.u64()?;
        let mut alignment = 32;
        for _ in 0..metadata_count {
            let name = reader.name()?;
            let kind = reader.u32()?;
            if name == "general.alignment" {
                if kind != 4 {
                    return Err(invalid("GGUF alignment is not uint32"));
                }
                alignment = u64::from(reader.u32()?);
                if alignment < 8 || !alignment.is_power_of_two() {
                    return Err(invalid("invalid GGUF alignment"));
                }
            } else {
                reader.skip_value(kind)?;
            }
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = reader.name()?;
            let rank = reader.u32()?;
            if !(1..=4).contains(&rank) {
                return Err(invalid("invalid GGUF tensor rank"));
            }
            let dims = (0..rank)
                .map(|_| reader.u64())
                .collect::<io::Result<Vec<_>>>()?;
            let elements = dims
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d))
                .filter(|n| *n != 0)
                .ok_or_else(|| invalid("invalid GGUF tensor dimensions"))?;
            let kind = match reader.u32()? {
                0 => Kind::F32,
                1 => Kind::F16,
                2 => Kind::Q4_0,
                n => Kind::Other(n),
            };
            let len = match kind {
                Kind::F32 => Some(elements.checked_mul(4)),
                Kind::F16 => Some(elements.checked_mul(2)),
                Kind::Q4_0 if dims[0] % 32 == 0 => Some((elements / 32).checked_mul(18)),
                Kind::Q4_0 => return Err(invalid("Q4_0 rows must be a multiple of 32")),
                Kind::Other(_) => None,
            };
            let len = len
                .map(|len| len.ok_or_else(|| invalid("GGUF tensor byte length overflow")))
                .transpose()?;
            let offset = reader.u64()?;
            if offset % alignment != 0 {
                return Err(invalid("misaligned GGUF tensor offset"));
            }
            if tensors
                .insert(
                    name,
                    Tensor {
                        dims,
                        kind,
                        offset,
                        len,
                    },
                )
                .is_some()
            {
                return Err(invalid("duplicate GGUF tensor name"));
            }
        }
        let data = reader
            .file
            .stream_position()?
            .checked_add(alignment - 1)
            .ok_or_else(|| invalid("GGUF data offset overflow"))?
            & !(alignment - 1);
        for tensor in tensors.values_mut() {
            tensor.offset = data
                .checked_add(tensor.offset)
                .filter(|offset| *offset <= size)
                .ok_or_else(|| invalid("GGUF tensor offset extends past EOF"))?;
            if tensor.len.is_some_and(|len| len > size - tensor.offset) {
                return Err(invalid("GGUF tensor extends past EOF"));
            }
        }
        Ok(Self { reader, tensors })
    }

    pub fn tensors(&self) -> &BTreeMap<String, Tensor> {
        &self.tensors
    }

    pub fn read_tensor(&mut self, name: &str) -> io::Result<Vec<u8>> {
        let tensor = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("no GGUF tensor {name:?}"))
        })?;
        let len = tensor
            .len
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| invalid("unsupported GGUF tensor type or length"))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(io::Error::other)?;
        bytes.resize(len, 0);
        self.reader.file.seek(SeekFrom::Start(tensor.offset))?;
        self.reader.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}
