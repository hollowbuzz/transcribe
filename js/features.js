// Log-Mel spectrogram feature extractor matching Hugging Face's CohereAsrFeatureExtractor
// (16 kHz mono, 512-pt FFT, 400-sample Hann window, 160-sample hop, 128 Slaney mel bins,
// 0.97 pre-emphasis, per-bin unbiased standardization, no dither).

import { SAMPLE_RATE } from "./config.js";

const N_FFT = 512;
const WIN_LENGTH = 400;
const HOP_LENGTH = 160;
const N_MELS = 128;
const N_BINS = N_FFT / 2 + 1; // 257
const PREEMPHASIS = 0.97;
const LOG_GUARD = 2 ** -24;
const NORM_EPS = 1e-5;
const WIN_OFFSET = (N_FFT - WIN_LENGTH) / 2;

// Symmetric Hann window (periodic=false), centered inside the 512-sample frame.
const HANN_WINDOW = new Float32Array(N_FFT);
for (let i = 0; i < WIN_LENGTH; i++) {
  HANN_WINDOW[WIN_OFFSET + i] =
    0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN_LENGTH - 1));
}

// Precomputed twiddle tables for 512-point real FFT via 256-point complex FFT.
const HALF_N = N_FFT / 2; // 256
const LOG2_HALF = Math.log2(HALF_N);
const BIT_REV = new Uint16Array(HALF_N);
for (let i = 0; i < HALF_N; i++) {
  let r = 0;
  for (let b = 0; b < LOG2_HALF; b++) {
    r |= ((i >> b) & 1) << (LOG2_HALF - 1 - b);
  }
  BIT_REV[i] = r;
}

const COS_M = new Float64Array(HALF_N / 2);
const SIN_M = new Float64Array(HALF_N / 2);
for (let i = 0; i < HALF_N / 2; i++) {
  COS_M[i] = Math.cos((2 * Math.PI * i) / HALF_N);
  SIN_M[i] = -Math.sin((2 * Math.PI * i) / HALF_N);
}

const COS_N = new Float64Array(HALF_N + 1);
const SIN_N = new Float64Array(HALF_N + 1);
for (let k = 0; k <= HALF_N; k++) {
  COS_N[k] = Math.cos((2 * Math.PI * k) / N_FFT);
  SIN_N[k] = -Math.sin((2 * Math.PI * k) / N_FFT);
}

function hzToSlaneyMel(hz) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  return hz >= minLogHz
    ? minLogMel + Math.log(hz / minLogHz) / logStep
    : hz / fSp;
}

function slaneyMelToHz(mel) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  return mel >= minLogMel
    ? minLogHz * Math.exp(logStep * (mel - minLogMel))
    : fSp * mel;
}

/**
 * Build dense [128, 257] Slaney-normalized mel filterbank matching librosa / transformers,
 * then compress each row to its narrow nonzero span for fast dot products.
 */
export function buildSlaneyMelFilterbank(
  sampleRate = SAMPLE_RATE,
  nFft = N_FFT,
  nMels = N_MELS,
  fMin = 0.0,
  fMax = sampleRate / 2
) {
  const nBins = nFft / 2 + 1;
  const melMin = hzToSlaneyMel(fMin);
  const melMax = hzToSlaneyMel(fMax);

  const fPts = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    const m = melMin + ((melMax - melMin) * i) / (nMels + 1);
    fPts[i] = slaneyMelToHz(m);
  }

  const fftFreqs = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    fftFreqs[k] = (sampleRate * k) / nFft;
  }

  const dense = new Float32Array(nMels * nBins);
  for (let m = 0; m < nMels; m++) {
    const fLeft = fPts[m];
    const fCenter = fPts[m + 1];
    const fRight = fPts[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    const rowOff = m * nBins;
    for (let k = 0; k < nBins; k++) {
      const f = fftFreqs[k];
      const lower = (f - fLeft) / (fCenter - fLeft);
      const upper = (fRight - f) / (fRight - fCenter);
      const tri = Math.max(0, Math.min(lower, upper));
      dense[rowOff + k] = tri * enorm;
    }
  }
  return dense;
}

const SPARSE_MEL = (() => {
  const dense = buildSlaneyMelFilterbank();
  const rows = [];
  for (let m = 0; m < N_MELS; m++) {
    const row = dense.subarray(m * N_BINS, (m + 1) * N_BINS);
    let lo = 0;
    let hi = N_BINS;
    while (lo < N_BINS && row[lo] === 0) lo++;
    while (hi > lo && row[hi - 1] === 0) hi--;
    rows.push({ lo, weights: Float64Array.from(row.subarray(lo, hi)) });
  }
  return rows;
})();

function complexFft256(re, im) {
  for (let i = 0; i < HALF_N; i++) {
    const j = BIT_REV[i];
    if (j > i) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }
  for (let size = 2; size <= HALF_N; size <<= 1) {
    const half = size >> 1;
    const step = HALF_N / size;
    for (let start = 0; start < HALF_N; start += size) {
      for (let k = 0, t = 0; k < half; k++, t += step) {
        const c = COS_M[t];
        const s = SIN_M[t];
        const a = start + k;
        const b = a + half;
        const tr = re[b] * c - im[b] * s;
        const ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}

function realPowerSpectrum512(frame, re, im, power) {
  for (let n = 0; n < HALF_N; n++) {
    re[n] = frame[2 * n];
    im[n] = frame[2 * n + 1];
  }
  complexFft256(re, im);
  for (let k = 0; k <= HALF_N; k++) {
    const a = k % HALF_N;
    const b = (HALF_N - k) % HALF_N;
    const ar = re[a];
    const ai = im[a];
    const br = re[b];
    const bi = im[b];
    const er = (ar + br) * 0.5;
    const ei = (ai - bi) * 0.5;
    const or = (ai + bi) * 0.5;
    const oi = (br - ar) * 0.5;
    const c = COS_N[k];
    const s = SIN_N[k];
    const xr = er + c * or - s * oi;
    const xi = ei + c * oi + s * or;
    power[k] = xr * xr + xi * xi;
  }
}

/**
 * Extract normalized log-Mel features for Cohere Transcribe 2 Nano.
 * @param {Float32Array} audio 16 kHz mono PCM waveform
 * @returns {{ data: Float32Array, frames: number }} shape [frames, 128] row-major
 */
export function extractLogMel(audio) {
  const numSamples = audio.length;
  const frames = Math.floor(numSamples / HOP_LENGTH);
  if (frames < 2) {
    throw new Error("Audio clip is too short to transcribe (need at least 0.05 s).");
  }

  // First-order pre-emphasis filter
  const preemph = new Float32Array(numSamples);
  preemph[0] = audio[0];
  for (let i = 1; i < numSamples; i++) {
    preemph[i] = audio[i] - PREEMPHASIS * audio[i - 1];
  }

  const out = new Float32Array(frames * N_MELS);
  const frame = new Float64Array(N_FFT);
  const re = new Float64Array(HALF_N);
  const im = new Float64Array(HALF_N);
  const power = new Float64Array(N_BINS);

  for (let f = 0; f < frames; f++) {
    const start = f * HOP_LENGTH - N_FFT / 2 + WIN_OFFSET;
    if (start >= 0 && start + WIN_LENGTH <= numSamples) {
      for (let k = 0; k < WIN_LENGTH; k++) {
        frame[WIN_OFFSET + k] = preemph[start + k] * HANN_WINDOW[WIN_OFFSET + k];
      }
    } else {
      for (let k = 0; k < WIN_LENGTH; k++) {
        const idx = start + k;
        frame[WIN_OFFSET + k] =
          idx >= 0 && idx < numSamples
            ? preemph[idx] * HANN_WINDOW[WIN_OFFSET + k]
            : 0;
      }
    }

    realPowerSpectrum512(frame, re, im, power);

    const rowOffset = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      const { lo, weights } = SPARSE_MEL[m];
      let sum = 0;
      for (let j = 0; j < weights.length; j++) {
        sum += weights[j] * power[lo + j];
      }
      out[rowOffset + m] = Math.log(sum + LOG_GUARD);
    }
  }

  // Per-mel-bin normalization across time using unbiased sample standard deviation
  const mean = new Float64Array(N_MELS);
  const variance = new Float64Array(N_MELS);

  for (let f = 0; f < frames; f++) {
    const rowOffset = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      mean[m] += out[rowOffset + m];
    }
  }
  for (let m = 0; m < N_MELS; m++) {
    mean[m] /= frames;
  }

  for (let f = 0; f < frames; f++) {
    const rowOffset = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      const d = out[rowOffset + m] - mean[m];
      variance[m] += d * d;
    }
  }

  const invStd = new Float64Array(N_MELS);
  const denom = frames - 1;
  for (let m = 0; m < N_MELS; m++) {
    invStd[m] = 1.0 / (Math.sqrt(variance[m] / denom) + NORM_EPS);
  }

  for (let f = 0; f < frames; f++) {
    const rowOffset = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      out[rowOffset + m] = (out[rowOffset + m] - mean[m]) * invStd[m];
    }
  }

  return { data: out, frames };
}
