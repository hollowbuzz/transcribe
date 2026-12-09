export const ORT_VERSION = "1.31.1";
export const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
export const ORT_ESM_URL = `${ORT_CDN_BASE}ort.webgpu.min.mjs`;

export const MODEL_REPO_BASE =
  "https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/";
export const TOKENIZER_URL =
  "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/tokenizer.json";
export const SAMPLE_AUDIO_URL =
  "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/tests/audio/en_us-1671__row_000110.wav";

export const SAMPLE_RATE = 16000;
export const CHUNK_SECONDS = 35;
export const OVERLAP_SECONDS = 5;
export const MAX_DECODE_TOKENS = 512;

export const DECODER_START_ID = 13764; // "▁"
export const EOS_TOKEN_ID = 3; // "<|endoftext|>"

export const LANGUAGES = [
  { code: "", label: "Auto-detect" },
  { code: "en", label: "English" },
  { code: "ar", label: "Arabic" },
  { code: "zh", label: "Chinese (Mandarin)" },
  { code: "nl", label: "Dutch" },
  { code: "fr", label: "French" },
  { code: "de", label: "German" },
  { code: "el", label: "Greek" },
  { code: "it", label: "Italian" },
  { code: "ja", label: "Japanese" },
  { code: "ko", label: "Korean" },
  { code: "pl", label: "Polish" },
  { code: "pt", label: "Portuguese" },
  { code: "es", label: "Spanish" },
  { code: "vi", label: "Vietnamese" },
];

export const LANGUAGE_NAMES = Object.fromEntries(
  LANGUAGES.filter((l) => l.code).map((l) => [l.code, l.label])
);
