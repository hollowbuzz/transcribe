// Core Cohere Transcribe 2 Nano inference engine on ONNX Runtime Web (WebGPU + WASM).
// Engineered for tight mobile RAM budgets (iPhone Safari):
//  - Streams weight downloads straight to OPFS / Cache API
//  - Uses ONNX externalData so weights upload directly to GPU without bloating WASM heap
//  - Loads encoder and decoder sequentially, releasing JS weight buffers immediately after init
//  - Disposes every intermediate tensor & KV cache on every decode step

import {
  EOS_TOKEN_ID,
  MAX_DECODE_TOKENS,
  MODEL_REPO_BASE,
  ORT_CDN_BASE,
  ORT_ESM_URL,
  SAMPLE_RATE,
  TOKENIZER_URL,
} from "./config.js";
import { extractLogMel } from "./features.js";
import { CohereTokenizer } from "./tokenizer.js";
import { computeRms, splitAudioIntoChunks } from "./audio.js";
import {
  ensureCachedOnDisk,
  fetchWithCache,
  hasCachedFile,
  pruneCache,
} from "./storage.js";

let ortPromise = null;
async function loadOrt() {
  if (!ortPromise) {
    ortPromise = import(ORT_ESM_URL).then((mod) => {
      const ort = mod.default || mod;
      ort.env.wasm.wasmPaths = ORT_CDN_BASE;
      if (typeof self !== "undefined" && !self.crossOriginIsolated) {
        ort.env.wasm.numThreads = 1;
      }
      return ort;
    });
  }
  return ortPromise;
}

export async function probeCapabilities() {
  let hasWebGpu = false;
  let hasShaderF16 = false;
  let adapterInfo = null;

  if (typeof navigator !== "undefined" && "gpu" in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        hasWebGpu = true;
        hasShaderF16 = adapter.features?.has?.("shader-f16") ?? false;
        const info = adapter.info || (await adapter.requestAdapterInfo?.().catch(() => null));
        if (info) {
          adapterInfo = [info.vendor, info.architecture, info.description]
            .filter(Boolean)
            .join(" · ");
        }
      }
    } catch {
      // WebGPU unavailable
    }
  }

  return { hasWebGpu, hasShaderF16, adapterInfo };
}

function fileCacheKey(filename, manifestEntry) {
  const hash = manifestEntry?.sha256 ? manifestEntry.sha256.slice(0, 12) : "v1";
  return `${filename}.${hash}`;
}

function yieldForGc(ms = 60) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class CohereTranscribeEngine {
  constructor() {
    this.ort = null;
    this.encoder = null;
    this.decoder = null;
    this.tokenizer = null;
    this.device = null; // "webgpu" | "wasm"
    this.encoderName = null; // "encoder-fp16.onnx" | "encoder.onnx"
    this.adapterInfo = null;
    this.loaded = false;
    this.busy = false;
    this.abortRequested = false;
  }

  async flushGpu() {
    if (this.device !== "webgpu" || !this.ort?.env?.webgpu?.device) return;
    try {
      const gpuDevice = await this.ort.env.webgpu.device;
      await gpuDevice?.queue?.onSubmittedWorkDone?.();
    } catch {
      // Ignore if WebGPU device unavailable
    }
  }

  /**
   * Check whether the required files for the preferred backend are already cached locally.
   */
  async checkCached(preferredDevice = "auto") {
    const caps = await probeCapabilities();
    const device =
      preferredDevice === "wasm"
        ? "wasm"
        : caps.hasWebGpu
          ? "webgpu"
          : "wasm";
    const encoderName =
      device === "webgpu" && caps.hasShaderF16
        ? "encoder-fp16.onnx"
        : "encoder.onnx";

    try {
      const manifestRes = await fetch(`${MODEL_REPO_BASE}manifest.json`, {
        cache: "no-cache",
      });
      if (!manifestRes.ok) return { cached: false, caps, device, encoderName };
      const manifest = await manifestRes.json();

      const required = [
        encoderName,
        `${encoderName}.data`,
        "decoder.onnx",
        "decoder.onnx.data",
      ];
      let totalBytes = 0;
      let cachedBytes = 0;
      for (const name of required) {
        const entry = manifest.files[name];
        const size = entry?.size || 0;
        totalBytes += size;
        if (await hasCachedFile(fileCacheKey(name, entry), size)) {
          cachedBytes += size;
        }
      }
      const tokCached = await hasCachedFile("cohere-nano-tokenizer.json");
      return {
        cached: cachedBytes === totalBytes && totalBytes > 0 && tokCached,
        totalBytes,
        cachedBytes,
        caps,
        device,
        encoderName,
      };
    } catch {
      return { cached: false, caps, device, encoderName };
    }
  }

  /**
   * Download (or read from OPFS/Cache API) and initialize encoder + decoder sessions.
   */
  async load({ preferredDevice = "auto", onProgress } = {}) {
    if (this.loaded) {
      await this.dispose();
    }

    onProgress?.({ stage: "probe", message: "Checking hardware capabilities…", progress: 0 });
    const [ort, caps] = await Promise.all([loadOrt(), probeCapabilities()]);
    this.ort = ort;
    this.adapterInfo = caps.adapterInfo;

    if (preferredDevice === "webgpu" && !caps.hasWebGpu) {
      throw new Error(
        "WebGPU is not available in this browser. Switch backend to Auto or WASM."
      );
    }

    const device =
      preferredDevice === "wasm"
        ? "wasm"
        : caps.hasWebGpu
          ? "webgpu"
          : "wasm";
    let encoderName =
      device === "webgpu" && caps.hasShaderF16
        ? "encoder-fp16.onnx"
        : "encoder.onnx";

    // Request persistent storage so Safari/Chrome is less likely to evict cached weights
    try {
      await navigator.storage?.persist?.();
    } catch {}

    onProgress?.({ stage: "manifest", message: "Fetching model manifest…", progress: 0.02 });
    const manifestRes = await fetch(`${MODEL_REPO_BASE}manifest.json`, {
      cache: "no-cache",
    });
    if (!manifestRes.ok) {
      throw new Error(`Could not fetch model manifest (HTTP ${manifestRes.status}).`);
    }
    const manifest = await manifestRes.json();

    // Keep track of valid keys for cache pruning
    const validKeys = new Set(["cohere-nano-tokenizer.json"]);
    for (const [fname, meta] of Object.entries(manifest.files)) {
      validKeys.add(fileCacheKey(fname, meta));
    }

    // Download tokenizer + model files sequentially straight to disk to keep peak RAM low
    const downloadList = [
      {
        label: "tokenizer",
        url: TOKENIZER_URL,
        key: "cohere-nano-tokenizer.json",
        size: 1_820_000,
      },
      {
        label: encoderName,
        url: `${MODEL_REPO_BASE}${encoderName}`,
        key: fileCacheKey(encoderName, manifest.files[encoderName]),
        size: manifest.files[encoderName].size,
      },
      {
        label: `${encoderName} weights`,
        url: `${MODEL_REPO_BASE}${encoderName}.data`,
        key: fileCacheKey(`${encoderName}.data`, manifest.files[`${encoderName}.data`]),
        size: manifest.files[`${encoderName}.data`].size,
      },
      {
        label: "decoder.onnx",
        url: `${MODEL_REPO_BASE}decoder.onnx`,
        key: fileCacheKey("decoder.onnx", manifest.files["decoder.onnx"]),
        size: manifest.files["decoder.onnx"].size,
      },
      {
        label: "decoder weights",
        url: `${MODEL_REPO_BASE}decoder.onnx.data`,
        key: fileCacheKey("decoder.onnx.data", manifest.files["decoder.onnx.data"]),
        size: manifest.files["decoder.onnx.data"].size,
      },
    ];

    const totalDownloadBytes = downloadList.reduce((acc, item) => acc + item.size, 0);
    let completedBytes = 0;
    const sources = new Set();

    for (const item of downloadList) {
      const src = await ensureCachedOnDisk(item.url, item.key, {
        expectedSize: item.label === "tokenizer" ? null : item.size,
        onProgress: (loaded, total) => {
          const clamped = Math.min(loaded, item.size);
          const overall = completedBytes + clamped;
          onProgress?.({
            stage: "download",
            message: `Downloading ${item.label}…`,
            loadedBytes: overall,
            totalBytes: totalDownloadBytes,
            progress: Math.min(0.82, (overall / totalDownloadBytes) * 0.82),
          });
        },
      });
      sources.add(src);
      completedBytes += item.size;
    }

    // Prune any outdated cached versions in the background
    pruneCache(validKeys).catch(() => {});

    // 1. Load tokenizer
    onProgress?.({
      stage: "init",
      message: "Loading tokenizer…",
      loadedBytes: totalDownloadBytes,
      totalBytes: totalDownloadBytes,
      progress: 0.84,
    });
    const tokFile = await fetchWithCache(TOKENIZER_URL, "cohere-nano-tokenizer.json");
    const tokJson = JSON.parse(new TextDecoder().decode(tokFile.data));
    this.tokenizer = CohereTokenizer.fromHuggingFaceJson(tokJson);

    // Helper to create an ONNX session from cached .onnx + .onnx.data and release JS buffers immediately
    const createSessionFromCache = async (modelFile, sessionOptions) => {
      const graphMeta = manifest.files[modelFile];
      const dataName = `${modelFile}.data`;
      const dataMeta = manifest.files[dataName];

      let graphRes = await fetchWithCache(
        `${MODEL_REPO_BASE}${modelFile}`,
        fileCacheKey(modelFile, graphMeta),
        { expectedSize: graphMeta.size }
      );
      let dataRes = await fetchWithCache(
        `${MODEL_REPO_BASE}${dataName}`,
        fileCacheKey(dataName, dataMeta),
        { expectedSize: dataMeta.size }
      );

      const session = await ort.InferenceSession.create(graphRes.data, {
        ...sessionOptions,
        externalData: [{ path: dataName, data: dataRes.data }],
      });

      // Immediately clear references so GC can reclaim ~213 MB before next session loads
      graphRes = null;
      dataRes = null;
      return session;
    };

    const makeSessionOpts = (ep, gpuOutputs = []) => ({
      executionProviders: [ep],
      logSeverityLevel: 3,
      graphOptimizationLevel: "all",
      ...(ep === "webgpu" && gpuOutputs.length
        ? {
            preferredOutputLocation: Object.fromEntries(
              gpuOutputs.map((name) => [name, "gpu-buffer"])
            ),
          }
        : {}),
    });

    // 2. Initialize encoder (with automatic fp16 -> fp32 fallback on WebGPU)
    onProgress?.({
      stage: "init",
      message: `Compiling encoder (${device === "webgpu" ? "WebGPU" : "WASM"})…`,
      loadedBytes: totalDownloadBytes,
      totalBytes: totalDownloadBytes,
      progress: 0.88,
    });

    try {
      this.encoder = await createSessionFromCache(
        encoderName,
        makeSessionOpts(device, ["cross_k", "cross_v"])
      );
    } catch (fp16Err) {
      if (encoderName === "encoder-fp16.onnx") {
        console.warn("fp16 encoder failed, falling back to fp32 encoder:", fp16Err);
        encoderName = "encoder.onnx";
        onProgress?.({
          stage: "download",
          message: "fp16 unsupported on this GPU — switching to fp32 encoder…",
          progress: 0.5,
        });
        await ensureCachedOnDisk(
          `${MODEL_REPO_BASE}encoder.onnx`,
          fileCacheKey("encoder.onnx", manifest.files["encoder.onnx"]),
          { expectedSize: manifest.files["encoder.onnx"].size }
        );
        await ensureCachedOnDisk(
          `${MODEL_REPO_BASE}encoder.onnx.data`,
          fileCacheKey("encoder.onnx.data", manifest.files["encoder.onnx.data"]),
          {
            expectedSize: manifest.files["encoder.onnx.data"].size,
            onProgress: (loaded, total) => {
              onProgress?.({
                stage: "download",
                message: "Downloading fp32 encoder weights…",
                loadedBytes: loaded,
                totalBytes: total,
                progress: 0.5 + (loaded / (total || 1)) * 0.38,
              });
            },
          }
        );
        this.encoder = await createSessionFromCache(
          encoderName,
          makeSessionOpts(device, ["cross_k", "cross_v"])
        );
      } else if (device === "webgpu" && preferredDevice === "auto") {
        // Fallback to WASM if WebGPU session creation fails completely
        console.warn("WebGPU encoder failed, falling back to WASM:", fp16Err);
        return this.load({ preferredDevice: "wasm", onProgress });
      } else {
        throw fp16Err;
      }
    }

    // Wait for encoder GPU weight upload to settle and let Safari GC reclaim the ~213 MB
    // JS ArrayBuffer before allocating the decoder's ~55 MB ArrayBuffer.
    this.device = device;
    await this.flushGpu();
    await yieldForGc(140);

    // 3. Initialize decoder
    onProgress?.({
      stage: "init",
      message: `Compiling decoder (${device === "webgpu" ? "WebGPU" : "WASM"})…`,
      loadedBytes: totalDownloadBytes,
      totalBytes: totalDownloadBytes,
      progress: 0.94,
    });

    const kvOutputs = [];
    for (let i = 0; i < 8; i++) {
      kvOutputs.push(`present_k_${i}`, `present_v_${i}`);
    }
    this.decoder = await createSessionFromCache(
      "decoder.onnx",
      makeSessionOpts(device, kvOutputs)
    );

    this.encoderName = encoderName;
    this.loaded = true;
    await this.flushGpu();
    await yieldForGc(80);

    onProgress?.({
      stage: "ready",
      message: "Model ready",
      loadedBytes: totalDownloadBytes,
      totalBytes: totalDownloadBytes,
      progress: 1,
    });

    return {
      device: this.device,
      encoderName: this.encoderName,
      precision: this.encoderName.includes("fp16") ? "q4 · fp16" : "q4 · fp32",
      adapterInfo: this.adapterInfo,
      fromCache: !sources.has("network"),
    };
  }

  /**
   * Request cancellation of an ongoing transcription.
   */
  abort() {
    this.abortRequested = true;
  }

  /**
   * Transcribe a single <= 35 s chunk of 16 kHz mono audio.
   */
  async transcribeChunk(
    audio,
    { language = "", mode = "clean", onToken } = {}
  ) {
    if (!this.loaded) {
      throw new Error("Model is not loaded yet.");
    }

    const ort = this.ort;
    const tStart = performance.now();

    // 1. Log-Mel feature extraction
    const tFeat0 = performance.now();
    const { data: melData, frames } = extractLogMel(audio);
    const featMs = performance.now() - tFeat0;

    // 2. Encoder forward pass
    const tEnc0 = performance.now();
    const featsTensor = new ort.Tensor("float32", melData, [1, frames, 128]);
    let encOutputs;
    try {
      encOutputs = await this.encoder.run(
        { features: featsTensor },
        ["cross_k", "cross_v"]
      );
    } finally {
      featsTensor.dispose?.();
    }

    const crossK = encOutputs.cross_k;
    const crossV = encOutputs.cross_v;
    // Drain the WebGPU command queue after the encoder pass so Metal frees transient buffers
    await this.flushGpu();
    const encMs = performance.now() - tEnc0;

    // 3. Autoregressive greedy decoding with KV cache
    const tDec0 = performance.now();
    const prompt = this.tokenizer.buildPrompt({ language, mode });
    const numLayers = crossK.dims[0]; // 4 for Nano
    const fused = this.decoder.inputNames.includes("past_k_0");

    let kvHeads = 4;
    let headDim = 128;
    const pastMeta = this.decoder.inputMetadata?.find?.(
      (m) => m.name === (fused ? "past_k_0" : "past_k")
    );
    if (pastMeta?.isTensor && Array.isArray(pastMeta.shape)) {
      if (typeof pastMeta.shape[1] === "number") kvHeads = pastMeta.shape[1];
      if (typeof pastMeta.shape[3] === "number") headDim = pastMeta.shape[3];
    }

    const makeEmptyKv = (shape) =>
      new ort.Tensor("float32", new Float32Array(0), shape);

    let cache = {};
    if (fused) {
      for (let i = 0; i < numLayers; i++) {
        cache[`past_k_${i}`] = makeEmptyKv([1, kvHeads, 0, headDim]);
        cache[`past_v_${i}`] = makeEmptyKv([1, kvHeads, 0, headDim]);
      }
    } else {
      cache.past_k = makeEmptyKv([numLayers, kvHeads, 0, headDim]);
      cache.past_v = makeEmptyKv([numLayers, kvHeads, 0, headDim]);
    }

    let currentIds = prompt;
    let pastLen = 0;
    const generated = [];
    let repeatCount = 0;
    let lastToken = -1;

    try {
      while (prompt.length + generated.length < MAX_DECODE_TOKENS) {
        if (this.abortRequested) break;

        const inputIdsTensor = new ort.Tensor(
          "int64",
          BigInt64Array.from(currentIds, BigInt),
          [1, currentIds.length]
        );

        const feeds = {
          input_ids: inputIdsTensor,
          cross_k: crossK,
          cross_v: crossV,
          ...cache,
        };

        let seqlensTensor = null;
        let totalLenTensor = null;
        if (fused) {
          seqlensTensor = new ort.Tensor(
            "int32",
            Int32Array.of(pastLen + currentIds.length - 1),
            [1]
          );
          totalLenTensor = new ort.Tensor(
            "int32",
            Int32Array.of(pastLen + currentIds.length),
            []
          );
          feeds.seqlens_k = seqlensTensor;
          feeds.total_seq_len = totalLenTensor;
        }

        let outputs;
        try {
          outputs = await this.decoder.run(feeds);
        } finally {
          inputIdsTensor.dispose?.();
          seqlensTensor?.dispose?.();
          totalLenTensor?.dispose?.();
        }

        pastLen += currentIds.length;

        // Swap KV cache and immediately dispose previous tensors
        const nextCache = {};
        for (const key of Object.keys(cache)) {
          cache[key].dispose?.();
          const outKey = key.replace("past", "present");
          nextCache[key] = outputs[outKey];
        }
        cache = nextCache;

        // Read logits (prefer direct CPU Float32Array, fallback to async GPU readback)
        const logitsTensor = outputs.logits;
        const logitsData =
          logitsTensor.data instanceof Float32Array
            ? logitsTensor.data
            : await logitsTensor.getData();

        const vocabSize = this.tokenizer.vocab.length;
        const startOff =
          logitsData.length > vocabSize ? logitsData.length - vocabSize : 0;

        let bestId = 0;
        let bestVal = logitsData[startOff];
        for (let i = 1; i < vocabSize; i++) {
          const val = logitsData[startOff + i];
          if (val > bestVal) {
            bestVal = val;
            bestId = i;
          }
        }
        logitsTensor.dispose?.();

        if (bestId === EOS_TOKEN_ID) break;

        // Guard against pathological repetition loops on pure silence/noise
        if (bestId === lastToken) {
          repeatCount++;
          if (repeatCount >= 16) break;
        } else {
          lastToken = bestId;
          repeatCount = 0;
        }

        generated.push(bestId);
        currentIds = [bestId];

        // Periodically flush WebGPU command queue & yield so iOS Safari Metal never piles up
        // uncommitted command buffers or triggers main-thread watchdog reloads.
        if (this.device === "webgpu" && generated.length % 16 === 0) {
          await this.flushGpu();
        }

        if (onToken) {
          const { language: detected, tokens: textTokens } = language
            ? { language, tokens: generated }
            : this.tokenizer.extractDetectedLanguage(generated);
          onToken({
            text: this.tokenizer.decode(textTokens),
            language: detected,
            tokenCount: generated.length,
          });
        }
      }
    } finally {
      for (const tensor of Object.values(cache)) {
        tensor?.dispose?.();
      }
      crossK.dispose?.();
      crossV.dispose?.();
      await this.flushGpu();
    }

    const decMs = performance.now() - tDec0;
    const totalMs = performance.now() - tStart;

    const { language: detectedLang, tokens: textTokens } = language
      ? { language, tokens: generated }
      : this.tokenizer.extractDetectedLanguage(generated);

    const text = this.tokenizer.decode(textTokens).trim();

    return {
      text,
      language: detectedLang || language || null,
      tokens: generated.length,
      timing: {
        featuresMs: Math.round(featMs),
        encoderMs: Math.round(encMs),
        decoderMs: Math.round(decMs),
        totalMs: Math.round(totalMs),
      },
    };
  }

  /**
   * Reset abort flag (used when orchestrating chunk-by-chunk externally).
   */
  resetAbort() {
    this.abortRequested = false;
  }

  /**
   * Transcribe audio of any length (automatically splits at quiet points).
   */
  async transcribe(
    audio,
    { language = "", mode = "clean", chunkSec, overlapSec, onProgress, onPartial } = {}
  ) {
    if (!this.loaded) {
      throw new Error("Model must be loaded before transcribing.");
    }
    if (this.busy) {
      throw new Error("Transcription already in progress.");
    }

    this.busy = true;
    this.abortRequested = false;

    try {
      const durationSec = audio.length / SAMPLE_RATE;
      const chunks = splitAudioIntoChunks(audio, chunkSec, overlapSec);
      const segments = [];
      let detectedLanguage = language || null;
      const tAll = performance.now();

      for (let i = 0; i < chunks.length; i++) {
        if (this.abortRequested) break;
        const chunk = chunks[i];
        onProgress?.({
          chunkIndex: i,
          totalChunks: chunks.length,
          startSec: chunk.startSec,
          endSec: chunk.endSec,
        });

        // Skip virtually silent chunks (e.g. accidental dead air)
        if (computeRms(chunk.audio) < 0.0005 && chunks.length > 1) {
          continue;
        }

        const chunkResult = await this.transcribeChunk(chunk.audio, {
          language: detectedLanguage || language,
          mode,
          onToken: ({ text, language: chunkLang }) => {
            if (!detectedLanguage && chunkLang) {
              detectedLanguage = chunkLang;
            }
            const prefix = segments.map((s) => s.text).filter(Boolean).join(" ");
            const combined = prefix ? `${prefix} ${text}` : text;
            onPartial?.({
              text: combined.trim(),
              chunkIndex: i,
              totalChunks: chunks.length,
              language: detectedLanguage,
            });
          },
        });

        if (!detectedLanguage && chunkResult.language) {
          detectedLanguage = chunkResult.language;
        }

        segments.push({
          startSec: chunk.startSec,
          endSec: chunk.endSec,
          text: chunkResult.text,
          timing: chunkResult.timing,
          tokens: chunkResult.tokens,
        });
      }

      const elapsedMs = performance.now() - tAll;
      const fullText = segments
        .map((s) => s.text)
        .filter(Boolean)
        .join(" ")
        .trim();

      return {
        text: fullText,
        segments,
        language: detectedLanguage,
        durationSec,
        elapsedMs,
        realtimeFactor: elapsedMs > 0 ? durationSec / (elapsedMs / 1000) : 0,
        aborted: this.abortRequested,
      };
    } finally {
      this.busy = false;
    }
  }

  async dispose() {
    try {
      await this.encoder?.release?.();
    } catch {}
    try {
      await this.decoder?.release?.();
    } catch {}
    this.encoder = null;
    this.decoder = null;
    this.loaded = false;
  }
}
