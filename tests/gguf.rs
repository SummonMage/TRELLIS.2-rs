use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use trellis2::gguf::{Gguf, Kind};

struct File(PathBuf);

impl File {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "trellis-gguf-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = fs::File::create_new(&path).unwrap();
        std::io::Write::write_all(&mut file, bytes).unwrap();
        Self(path)
    }
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}

fn fixture(weight_offset: u64) -> Vec<u8> {
    let mut b = Vec::from(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(2u64.to_le_bytes()); // tensors
    b.extend(2u64.to_le_bytes()); // metadata
    string(&mut b, "general.alignment");
    b.extend(4u32.to_le_bytes()); // uint32
    b.extend(64u32.to_le_bytes());
    string(&mut b, "test.names");
    b.extend(9u32.to_le_bytes()); // array
    b.extend(8u32.to_le_bytes()); // string
    b.extend(2u64.to_le_bytes());
    string(&mut b, "first");
    string(&mut b, "second");
    string(&mut b, "x.weight");
    b.extend(2u32.to_le_bytes());
    b.extend(32u64.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(2u32.to_le_bytes()); // Q4_0
    b.extend(weight_offset.to_le_bytes());
    string(&mut b, "x.bias");
    b.extend(1u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(0u32.to_le_bytes()); // F32
    b.extend(64u64.to_le_bytes());
    b.resize(b.len().next_multiple_of(64), 0);
    b.extend([0x53; 18]);
    b.extend([0; 64 - 18]);
    b.extend(3.5f32.to_le_bytes());
    b
}

#[test]
fn aligned_directory_and_lazy_payloads() {
    let file = File::new(&fixture(0));
    let mut model = Gguf::open(&file.0).unwrap();
    assert_eq!(model.tensors()["x.weight"].dims, [32, 1]);
    assert_eq!(model.tensors()["x.weight"].kind, Kind::Q4_0);
    assert_eq!(model.read_tensor("x.bias").unwrap(), 3.5f32.to_le_bytes());
    assert_eq!(model.read_tensor("x.weight").unwrap(), [0x53; 18]);
    assert_eq!(
        model.read_tensor("missing").unwrap_err().kind(),
        std::io::ErrorKind::NotFound
    );
}

#[test]
fn rejects_invalid_offsets_and_truncated_payload() {
    for b in [fixture(1), fixture(u64::MAX - 63), {
        let mut b = fixture(0);
        b.pop();
        b
    }] {
        let file = File::new(&b);
        assert!(Gguf::open(&file.0).is_err());
    }
}
