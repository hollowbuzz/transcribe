// Minimal SentencePiece/BPE decoder and prompt builder for Cohere Transcribe 2 Nano.
// Reads directly from Hugging Face's tokenizer.json (CohereLabs/cohere-transcribe-2.0-nano).

import { DECODER_START_ID } from "./config.js";

const BYTE_TOKEN_RE = /^<0x([0-9A-Fa-f]{2})>$/;
const LANG_TOKEN_RE = /^<\|([a-z]{2,3})\|>$/;
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8", { fatal: false });

export class CohereTokenizer {
  constructor(vocabArray, specialSet, tokenToId) {
    this.vocab = vocabArray;
    this.special = specialSet;
    this.tokenToId = tokenToId;
  }

  /**
   * Parse Hugging Face tokenizer.json format.
   * @param {object} json
   */
  static fromHuggingFaceJson(json) {
    const rawVocab = json?.model?.vocab;
    if (!rawVocab || typeof rawVocab !== "object") {
      throw new Error("Invalid tokenizer.json: missing model.vocab");
    }

    const size = Object.keys(rawVocab).length;
    const vocab = new Array(size);
    const tokenToId = Object.create(null);

    for (const [piece, id] of Object.entries(rawVocab)) {
      vocab[id] = piece;
      tokenToId[piece] = id;
    }

    const special = new Set();
    if (Array.isArray(json.added_tokens)) {
      for (const tok of json.added_tokens) {
        if (tok.special && typeof tok.id === "number") {
          special.add(tok.id);
        }
        if (typeof tok.id === "number" && typeof tok.content === "string") {
          vocab[tok.id] = tok.content;
          tokenToId[tok.content] = tok.id;
        }
      }
    }

    return new CohereTokenizer(vocab, special, tokenToId);
  }

  id(token) {
    const idx = this.tokenToId[token];
    if (idx === undefined) {
      throw new Error(`Unknown special token: ${token}`);
    }
    return idx;
  }

  /**
   * Build the Cohere Transcribe 2 decoder prompt.
   * Omitting language lets the model emit <|lang|> as its first output token.
   */
  buildPrompt({ language = "", mode = "clean" } = {}) {
    const normalizedMode = mode === "verbatim" ? "verbatim" : "clean";
    const prompt = [
      DECODER_START_ID,
      this.id("<|startofcontext|>"),
      this.id("<|startoftranscript|>"),
      this.id("<|pnc|>"),
      this.id(`<|${normalizedMode}|>`),
    ];
    if (language) {
      prompt.push(this.id(`<|${language}|>`));
    }
    return prompt;
  }

  /**
   * If the first generated token is a special language tag (e.g. <|en|>),
   * extract the detected language code and return the remaining tokens.
   */
  extractDetectedLanguage(tokens) {
    if (!tokens.length) return { language: null, tokens };
    const first = tokens[0];
    if (this.special.has(first)) {
      const piece = this.vocab[first] || "";
      const match = LANG_TOKEN_RE.exec(piece);
      if (match) {
        return { language: match[1], tokens: tokens.slice(1) };
      }
    }
    return { language: null, tokens };
  }

  /**
   * Decode token IDs into UTF-8 text, skipping special tokens and handling <0xXX> byte fallbacks.
   */
  decode(tokens) {
    const bytes = [];
    for (const id of tokens) {
      if (this.special.has(id)) continue;
      const piece = this.vocab[id];
      if (!piece) continue;
      const byteMatch = BYTE_TOKEN_RE.exec(piece);
      if (byteMatch) {
        bytes.push(parseInt(byteMatch[1], 16));
      } else {
        const encoded = textEncoder.encode(piece.replaceAll("▁", " "));
        for (let i = 0; i < encoded.length; i++) {
          bytes.push(encoded[i]);
        }
      }
    }
    const text = textDecoder.decode(new Uint8Array(bytes));
    return text.startsWith(" ") ? text.slice(1) : text;
  }
}
