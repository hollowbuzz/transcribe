// Audio utilities: 16 kHz mono resampling, quiet-point 35 s chunking, WAV encoding,
// and iPhone Safari + Chrome compatible microphone PCM recording.

import { CHUNK_SECONDS, OVERLAP_SECONDS, SAMPLE_RATE } from "./config.js";

const ENERGY_WINDOW_SAMPLES = 1600; // 0.1 s at 16 kHz

/**
 * Split long 16 kHz audio into <= chunkSec chunks at the quietest 0.1 s window
 * within the final overlapSec of each chunk (matching Cohere's chunking strategy).
 * @param {Float32Array} audio
 * @param {number} [chunkSec]
 * @param {number} [overlapSec]
 * @returns {Array<{ startSample: number, startSec: number, endSec: number, audio: Float32Array }>}
 */
export function splitAudioIntoChunks(
  audio,
  chunkSec = CHUNK_SECONDS,
  overlapSec = OVERLAP_SECONDS
) {
  const maxSamples = chunkSec * SAMPLE_RATE;
  const searchSamples = overlapSec * SAMPLE_RATE;

  if (audio.length <= (chunkSec - overlapSec) * SAMPLE_RATE) {
    return [
      {
        startSample: 0,
        startSec: 0,
        endSec: audio.length / SAMPLE_RATE,
        audio,
      },
    ];
  }

  const chunks = [];
  let idx = 0;

  while (idx < audio.length) {
    if (idx + maxSamples >= audio.length) {
      chunks.push([idx, audio.length]);
      break;
    }

    const searchStart = Math.max(idx, idx + maxSamples - searchSamples);
    const searchEnd = Math.min(idx + maxSamples, audio.length);
    let split = Math.floor((searchStart + searchEnd) / 2);

    if (searchEnd - searchStart > ENERGY_WINDOW_SAMPLES) {
      let lowestEnergy = Infinity;
      for (
        let i = searchStart;
        i < searchEnd - ENERGY_WINDOW_SAMPLES;
        i += ENERGY_WINDOW_SAMPLES
      ) {
        let energy = 0;
        for (let j = i; j < i + ENERGY_WINDOW_SAMPLES; j++) {
          const s = audio[j];
          energy += s * s;
        }
        if (energy < lowestEnergy) {
          lowestEnergy = energy;
          split = i;
        }
      }
    }

    split = Math.max(idx + 1, Math.min(split, audio.length));
    chunks.push([idx, split]);
    idx = split;
  }

  return chunks.map(([start, end]) => ({
    startSample: start,
    startSec: start / SAMPLE_RATE,
    endSec: end / SAMPLE_RATE,
    audio: audio.subarray(start, end),
  }));
}

/**
 * Compute root-mean-square amplitude of a PCM buffer.
 */
export function computeRms(samples) {
  if (!samples.length) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    sum += samples[i] * samples[i];
  }
  return Math.sqrt(sum / samples.length);
}

/**
 * Mix an AudioBuffer down to mono Float32Array.
 */
function mixToMono(audioBuffer) {
  const numChannels = audioBuffer.numberOfChannels;
  const length = audioBuffer.length;
  if (numChannels === 1) {
    return new Float32Array(audioBuffer.getChannelData(0));
  }
  const mono = new Float32Array(length);
  const scale = 1 / numChannels;
  for (let ch = 0; ch < numChannels; ch++) {
    const channelData = audioBuffer.getChannelData(ch);
    for (let i = 0; i < length; i++) {
      mono[i] += channelData[i] * scale;
    }
  }
  return mono;
}

/**
 * High-quality resampling via OfflineAudioContext with clean linear interpolation fallback.
 */
export async function resampleMono(samples, fromRate, toRate = SAMPLE_RATE) {
  if (fromRate === toRate) return samples;
  const targetLength = Math.max(1, Math.round((samples.length * toRate) / fromRate));

  const OfflineCtx =
    typeof OfflineAudioContext !== "undefined"
      ? OfflineAudioContext
      : typeof webkitOfflineAudioContext !== "undefined"
        ? webkitOfflineAudioContext
        : null;

  if (OfflineCtx && targetLength < 16000 * 60 * 30) {
    try {
      const offline = new OfflineCtx(1, targetLength, toRate);
      const buffer = offline.createBuffer(1, samples.length, fromRate);
      buffer.copyToChannel(samples, 0);
      const source = offline.createBufferSource();
      source.buffer = buffer;
      source.connect(offline.destination);
      source.start(0);
      const rendered = await offline.startRendering();
      return new Float32Array(rendered.getChannelData(0));
    } catch {
      // Fallback to linear interpolation below
    }
  }

  return resampleLinear(samples, fromRate, toRate);
}

/**
 * Pure JS linear resampler (also usable in Node tests / fallback).
 */
export function resampleLinear(samples, fromRate, toRate = SAMPLE_RATE) {
  if (fromRate === toRate) return samples;
  const ratio = fromRate / toRate;
  const targetLength = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(targetLength);
  const maxIndex = samples.length - 1;
  for (let i = 0; i < targetLength; i++) {
    const srcIdx = i * ratio;
    const lo = Math.floor(srcIdx);
    const hi = Math.min(lo + 1, maxIndex);
    const frac = srcIdx - lo;
    out[i] = samples[lo] * (1 - frac) + samples[hi] * frac;
  }
  return out;
}

/**
 * Decode an encoded audio file (WAV, M4A, MP3, MP4, OGG, WebM, FLAC) into 16 kHz mono Float32Array.
 */
export async function decodeAudioFile(arrayBuffer) {
  const AudioCtx =
    typeof AudioContext !== "undefined"
      ? AudioContext
      : typeof webkitAudioContext !== "undefined"
        ? webkitAudioContext
        : null;

  if (!AudioCtx) {
    throw new Error("Web Audio API is not supported in this browser.");
  }

  // Request 16 kHz directly so the browser resamples during decode instead of holding
  // a huge 48 kHz stereo buffer + a second OfflineAudioContext buffer in mobile RAM.
  let ctx;
  try {
    ctx = new AudioCtx({ sampleRate: SAMPLE_RATE });
  } catch {
    ctx = new AudioCtx();
  }

  try {
    // Slice buffer because decodeAudioData detaches it in Safari/Chrome
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const mono = mixToMono(decoded);
    const pcm16k =
      decoded.sampleRate === SAMPLE_RATE
        ? mono
        : await resampleMono(mono, decoded.sampleRate, SAMPLE_RATE);
    return {
      pcm: pcm16k,
      durationSec: pcm16k.length / SAMPLE_RATE,
      originalSampleRate: decoded.sampleRate,
    };
  } finally {
    ctx.close().catch(() => {});
  }
}

/**
 * Encode Float32Array PCM into a standard 16-bit mono WAV Blob for playback/download.
 */
export function encodeWav(samples, sampleRate = SAMPLE_RATE) {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

const PCM_WORKLET_CODE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length) {
      const copy = new Float32Array(input[0]);
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
`;

/**
 * Cross-browser (iOS Safari + Desktop Chrome/Firefox/Edge) microphone recorder
 * capturing raw mono PCM via AudioWorklet with ScriptProcessorNode fallback.
 */
export class MicRecorder {
  constructor({ onLevel } = {}) {
    this.onLevel = onLevel;
    this.stream = null;
    this.audioCtx = null;
    this.source = null;
    this.processorNode = null;
    this.silentGain = null;
    this.chunks = [];
    this.totalSamples = 0;
    this.nativeSampleRate = 48000;
    this.recording = false;
    this.startTime = 0;
  }

  async start() {
    if (this.recording) return;

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        "Microphone access requires HTTPS (like GitHub Pages) or localhost."
      );
    }

    const AudioCtx =
      typeof AudioContext !== "undefined" ? AudioContext : webkitAudioContext;
    // Create and resume AudioContext synchronously inside user gesture for iOS Safari
    const audioCtx = new AudioCtx();
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: { ideal: 1 },
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      audioCtx.close().catch(() => {});
      if (err?.name === "NotAllowedError") {
        throw new Error("Microphone permission was denied. Allow mic access in browser settings.");
      }
      throw new Error(`Could not open microphone: ${err?.message || err}`);
    }

    this.audioCtx = audioCtx;
    this.stream = stream;
    this.nativeSampleRate = audioCtx.sampleRate;
    this.chunks = [];
    this.totalSamples = 0;
    this.recording = true;
    this.startTime = performance.now();

    const source = audioCtx.createMediaStreamSource(stream);
    this.source = source;

    // Silent sink keeps processing graph active on Safari without feeding mic back to speakers
    const silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;
    silentGain.connect(audioCtx.destination);
    this.silentGain = silentGain;

    const pushChunk = (data) => {
      if (!this.recording) return;
      this.chunks.push(data);
      this.totalSamples += data.length;
      if (this.onLevel) {
        let sum = 0;
        for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
        const rms = Math.sqrt(sum / data.length);
        this.onLevel(Math.min(1, rms * 4.5));
      }
    };

    let workletReady = false;
    if (audioCtx.audioWorklet && typeof Blob !== "undefined") {
      try {
        const blobUrl = URL.createObjectURL(
          new Blob([PCM_WORKLET_CODE], { type: "application/javascript" })
        );
        try {
          await audioCtx.audioWorklet.addModule(blobUrl);
        } finally {
          URL.revokeObjectURL(blobUrl);
        }
        const workletNode = new AudioWorkletNode(audioCtx, "pcm-capture-processor");
        workletNode.port.onmessage = (ev) => pushChunk(ev.data);
        source.connect(workletNode);
        workletNode.connect(silentGain);
        this.processorNode = workletNode;
        workletReady = true;
      } catch {
        // Fall through to ScriptProcessorNode
      }
    }

    if (!workletReady) {
      const sp = audioCtx.createScriptProcessor(4096, 1, 1);
      sp.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        pushChunk(new Float32Array(input));
      };
      source.connect(sp);
      sp.connect(silentGain);
      this.processorNode = sp;
    }
  }

  getElapsedSec() {
    return this.recording ? (performance.now() - this.startTime) / 1000 : 0;
  }

  async stop() {
    if (!this.recording) return null;
    this.recording = false;

    try {
      this.processorNode?.disconnect();
      this.source?.disconnect();
      this.silentGain?.disconnect();
    } catch {}

    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
    }

    const nativeRate = this.nativeSampleRate;
    const chunks = this.chunks;
    const totalSamples = this.totalSamples;

    this.chunks = [];
    this.totalSamples = 0;
    this.stream = null;
    this.processorNode = null;
    this.source = null;
    this.silentGain = null;

    if (this.audioCtx) {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }

    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    const pcm = await resampleMono(merged, nativeRate, SAMPLE_RATE);
    const wavBlob = encodeWav(pcm, SAMPLE_RATE);

    return {
      pcm,
      durationSec: pcm.length / SAMPLE_RATE,
      wavBlob,
    };
  }
}
