//! Deterministic, synthetic weights for exercising the CLI in both formats.

use std::fs;
use std::io;
use std::path::Path;

const DIM: usize = 2;
const SEQ_LEN: usize = 8;
const VOCAB_SIZE: usize = 264;

fn push_f32s(bytes: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        bytes.extend(value.to_le_bytes());
    }
}

fn push_q80(bytes: &mut Vec<u8>, values: &[i8], scale: f32) {
    bytes.extend(values.iter().map(|&value| value as u8));
    // Groups of two values, with one scale per row.
    for _ in values.chunks_exact(DIM) {
        bytes.extend(scale.to_le_bytes());
    }
}

fn header(vocab_size: i32) -> [i32; 7] {
    [DIM as i32, DIM as i32, 1, 1, 1, vocab_size, SEQ_LEN as i32]
}

fn fp32(embedding: &[i8], classifier: &[i8]) -> Vec<u8> {
    let mut bytes: Vec<u8> = header(-(VOCAB_SIZE as i32))
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    for &value in embedding {
        bytes.extend((f32::from(value) * 32.0).to_le_bytes());
    }
    push_f32s(&mut bytes, &[1.0; DIM]); // rms_att
    push_f32s(&mut bytes, &[0.0; 4 * DIM * DIM]); // wq, wk, wv, wo
    push_f32s(&mut bytes, &[1.0; DIM]); // rms_ffn
    push_f32s(&mut bytes, &[0.0; 3 * DIM * DIM]); // w1, w2, w3
    push_f32s(&mut bytes, &[1.0; DIM]); // rms_final
    push_f32s(&mut bytes, &[0.0; SEQ_LEN * DIM]); // legacy RoPE tables
    for &value in classifier {
        bytes.extend(f32::from(value).to_le_bytes());
    }
    bytes
}

fn q80(embedding: &[i8], classifier: &[i8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend(0x616b_3432u32.to_le_bytes());
    bytes.extend(2i32.to_le_bytes());
    bytes.extend(
        header(VOCAB_SIZE as i32)
            .into_iter()
            .flat_map(i32::to_le_bytes),
    );
    bytes.push(0); // untied classifier
    bytes.extend((DIM as i32).to_le_bytes()); // group size
    bytes.resize(256, 0);

    push_f32s(&mut bytes, &[1.0; 3 * DIM]); // rms_att, rms_ffn, rms_final
    push_q80(&mut bytes, embedding, 32.0);
    for _ in 0..7 {
        push_q80(&mut bytes, &[0; DIM * DIM], 0.0); // wq .. w3
    }
    push_q80(&mut bytes, classifier, 1.0);
    bytes
}

fn tokenizer() -> Vec<u8> {
    let mut pieces = vec!["<unk>".to_owned(), "<s>".to_owned(), "</s>".to_owned()];
    pieces.extend((0..=255).map(|byte| format!("<0x{byte:02X}>")));
    pieces.extend([" ", "a", " a", "!", "e"].map(str::to_owned));
    assert_eq!(pieces.len(), VOCAB_SIZE);

    let mut bytes = 6i32.to_le_bytes().to_vec(); // maximum piece length
    for piece in pieces {
        bytes.extend(0.0f32.to_le_bytes()); // score
        bytes.extend((piece.len() as i32).to_le_bytes());
        bytes.extend(piece.as_bytes());
    }
    bytes
}

pub fn write(dir: &Path) -> io::Result<()> {
    let mut embedding = [1; VOCAB_SIZE * DIM];
    let mut classifier = [0; VOCAB_SIZE * DIM];
    // The attention and FFN projections are zero. Final RMSNorm maps the
    // embedding coordinates from +/-32 to +/-1, so the classifier determines
    // the transitions: default -> ! -> BOS, and e -> EOS -> ! -> BOS.
    embedding[262 * DIM..][..DIM].copy_from_slice(&[1, -1]); // !
    embedding[263 * DIM..][..DIM].copy_from_slice(&[-1, 1]); // e
    classifier[DIM..2 * DIM].copy_from_slice(&[1, -1]); // BOS
    classifier[2 * DIM..3 * DIM].copy_from_slice(&[-1, 1]); // EOS
    classifier[262 * DIM..][..DIM].copy_from_slice(&[1, 1]); // !

    fs::create_dir_all(dir)?;
    fs::write(dir.join("tiny-fp32.bin"), fp32(&embedding, &classifier))?;
    fs::write(dir.join("tiny-q80.bin"), q80(&embedding, &classifier))?;
    fs::write(dir.join("tokenizer.bin"), tokenizer())
}
