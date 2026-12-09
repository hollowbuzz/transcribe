import assert from "node:assert/strict";
import test from "node:test";

import { buildSlaneyMelFilterbank, extractLogMel } from "../js/features.js";
import { CohereTokenizer } from "../js/tokenizer.js";
import { encodeWav, resampleLinear, splitAudioIntoChunks } from "../js/audio.js";
import { DECODER_START_ID, SAMPLE_RATE } from "../js/config.js";

test("buildSlaneyMelFilterbank produces [128, 257] normalized non-negative triangles", () => {
  const fb = buildSlaneyMelFilterbank();
  assert.equal(fb.length, 128 * 257);
  let nonZero = 0;
  for (let i = 0; i < fb.length; i++) {
    assert.ok(Number.isFinite(fb[i]), "filter weight must be finite");
    assert.ok(fb[i] >= 0, "filter weight must be non-negative");
    if (fb[i] > 0) nonZero++;
  }
  // Slaney triangles are narrow; roughly 450-650 nonzero weights out of 32,896
  assert.ok(nonZero > 400 && nonZero < 900, `unexpected nonzero count: ${nonZero}`);
});

test("extractLogMel computes standardized [frames, 128] features", () => {
  // 1 second of 440 Hz sine wave + subtle modulation
  const audio = new Float32Array(SAMPLE_RATE);
  for (let i = 0; i < audio.length; i++) {
    audio[i] = 0.4 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE) * (0.5 + 0.5 * (i / SAMPLE_RATE));
  }

  const { data, frames } = extractLogMel(audio);
  assert.equal(frames, 100);
  assert.equal(data.length, frames * 128);

  // Check per-bin mean is ~0
  for (let m = 0; m < 128; m++) {
    let mean = 0;
    for (let f = 0; f < frames; f++) {
      const v = data[f * 128 + m];
      assert.ok(Number.isFinite(v), "mel feature must be finite");
      mean += v;
    }
    mean /= frames;
    assert.ok(Math.abs(mean) < 1e-4, `bin ${m} mean was ${mean}`);
  }
});

test("CohereTokenizer builds prompts, detects language, and decodes SentencePiece + byte fallback", () => {
  const mockJson = {
    model: {
      vocab: {
        "<unk>": 0,
        "<|endoftext|>": 3,
        "<|startoftranscript|>": 4,
        "<|pnc|>": 5,
        "<|startofcontext|>": 7,
        "<|en|>": 62,
        "<|verbatim|>": 221,
        "<|clean|>": 222,
        "▁Hello": 300,
        ",": 301,
        "▁world": 302,
        "<0xE2>": 303,
        "<0x80>": 304,
        "<0x94>": 305,
        "▁": DECODER_START_ID,
      },
    },
    added_tokens: [
      { id: 0, content: "<unk>", special: true },
      { id: 3, content: "<|endoftext|>", special: true },
      { id: 4, content: "<|startoftranscript|>", special: true },
      { id: 5, content: "<|pnc|>", special: true },
      { id: 7, content: "<|startofcontext|>", special: true },
      { id: 62, content: "<|en|>", special: true },
      { id: 221, content: "<|verbatim|>", special: true },
      { id: 222, content: "<|clean|>", special: true },
    ],
  };

  const tok = CohereTokenizer.fromHuggingFaceJson(mockJson);

  // Auto-detect prompt leaves language slot open
  assert.deepEqual(tok.buildPrompt({ language: "", mode: "clean" }), [
    DECODER_START_ID,
    7,
    4,
    5,
    222,
  ]);

  // Explicit language + verbatim mode
  assert.deepEqual(tok.buildPrompt({ language: "en", mode: "verbatim" }), [
    DECODER_START_ID,
    7,
    4,
    5,
    221,
    62,
  ]);

  // Language extraction from output tokens
  const extracted = tok.extractDetectedLanguage([62, 300, 301, 302]);
  assert.equal(extracted.language, "en");
  assert.deepEqual(extracted.tokens, [300, 301, 302]);

  // Decode SentencePiece + UTF-8 byte fallback (em dash: E2 80 94)
  assert.equal(tok.decode([300, 301, 302, 303, 304, 305]), "Hello, world—");
});

test("splitAudioIntoChunks splits >35 s audio at quietest point", () => {
  // 50 seconds of audio: loud everywhere except a silent valley around 32.0 s
  const totalSamples = 50 * SAMPLE_RATE;
  const audio = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    const t = i / SAMPLE_RATE;
    audio[i] = t >= 31.8 && t <= 32.5 ? 0 : 0.5;
  }

  const chunks = splitAudioIntoChunks(audio);
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].startSec, 0);
  assert.ok(
    chunks[0].endSec >= 31.8 && chunks[0].endSec <= 32.5,
    `expected split in silent valley, got ${chunks[0].endSec}`
  );
  assert.equal(chunks[1].startSec, chunks[0].endSec);
  assert.equal(chunks[1].endSec, 50);
});

test("resampleLinear and encodeWav produce valid PCM WAV output", async () => {
  const input48k = new Float32Array(48000);
  const resampled = resampleLinear(input48k, 48000, 16000);
  assert.equal(resampled.length, 16000);

  const blob = encodeWav(resampled, 16000);
  assert.equal(blob.type, "audio/wav");
  assert.equal(blob.size, 44 + 16000 * 2);

  const header = new Uint8Array(await blob.slice(0, 12).arrayBuffer());
  const riff = String.fromCharCode(...header.slice(0, 4));
  const wave = String.fromCharCode(...header.slice(8, 12));
  assert.equal(riff, "RIFF");
  assert.equal(wave, "WAVE");
});
