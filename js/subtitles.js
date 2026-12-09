// Subtitle cue builder and SRT / WebVTT exporter.
// Splits transcribed chunks into natural, video-ready caption cues (supporting both LTR
// and RTL languages like Arabic) and refines cue timings using the actual audio energy
// envelope (trimming leading/trailing silence and snapping breaks to nearby pauses).

import { SAMPLE_RATE } from "./config.js";

const FRAME_MS = 50; // 50 ms energy frames (800 samples at 16 kHz)
const FRAME_SAMPLES = (SAMPLE_RATE * FRAME_MS) / 1000;

/**
 * Split a chunk's text into readable subtitle phrases (~35-62 chars / <= 11 words),
 * preferring sentence-ending punctuation (. ! ? ؟) and clause punctuation (, ، ; ؛).
 */
export function splitTextIntoPhrases(text, { maxChars = 58, maxWords = 11 } = {}) {
  const cleaned = (text || "").replace(/\s+/g, " ").trim();
  if (!cleaned) return [];

  // 1. Split first on strong sentence boundaries while keeping the punctuation attached
  const sentences = cleaned
    .split(/(?<=[.!?؟。！？])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);

  const phrases = [];

  for (const sentence of sentences) {
    if (sentence.length <= maxChars && sentence.split(/\s+/).length <= maxWords) {
      phrases.push(sentence);
      continue;
    }

    // 2. Break longer sentences on clause punctuation (, ، ; ؛ : —)
    const clauses = sentence
      .split(/(?<=[,،;؛:—])\s+/)
      .map((s) => s.trim())
      .filter(Boolean);

    let buffer = "";
    const flushBuffer = () => {
      if (buffer.trim()) phrases.push(buffer.trim());
      buffer = "";
    };

    for (const clause of clauses) {
      const candidate = buffer ? `${buffer} ${clause}` : clause;
      if (
        buffer &&
        (candidate.length > maxChars || candidate.split(/\s+/).length > maxWords)
      ) {
        flushBuffer();
      }

      if (clause.length <= maxChars && clause.split(/\s+/).length <= maxWords) {
        buffer = buffer ? `${buffer} ${clause}` : clause;
      } else {
        flushBuffer();
        // 3. Wrap long punctuation-free spans evenly by word count
        const words = clause.split(/\s+/);
        let line = "";
        let count = 0;
        for (const word of words) {
          const next = line ? `${line} ${word}` : word;
          if (line && (next.length > maxChars || count >= maxWords)) {
            phrases.push(line);
            line = word;
            count = 1;
          } else {
            line = next;
            count += 1;
          }
        }
        if (line) phrases.push(line);
      }
    }
    flushBuffer();
  }

  // Merge tiny orphan trailing fragments (e.g. 1 short word) into the previous cue if it fits
  const merged = [];
  for (const phrase of phrases) {
    const prev = merged[merged.length - 1];
    if (
      prev &&
      phrase.length <= 12 &&
      phrase.split(/\s+/).length <= 2 &&
      !/[.!?؟。！？]$/.test(prev) &&
      prev.length + 1 + phrase.length <= maxChars + 14
    ) {
      merged[merged.length - 1] = `${prev} ${phrase}`;
    } else {
      merged.push(phrase);
    }
  }

  return merged;
}

/**
 * Compute per-50ms RMS energy array for a slice of 16 kHz PCM audio.
 */
function computeEnergyEnvelope(pcmSlice) {
  const count = Math.floor(pcmSlice.length / FRAME_SAMPLES);
  const env = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const base = i * FRAME_SAMPLES;
    let sum = 0;
    for (let j = 0; j < FRAME_SAMPLES; j++) {
      const s = pcmSlice[base + j];
      sum += s * s;
    }
    env[i] = Math.sqrt(sum / FRAME_SAMPLES);
  }
  return env;
}

/**
 * Find speech-active start & end offsets (in seconds) within a chunk by trimming quiet edges.
 */
function findSpeechBounds(env, chunkDuration) {
  if (!env.length) return { start: 0, end: chunkDuration };

  let peak = 0;
  for (let i = 0; i < env.length; i++) {
    if (env[i] > peak) peak = env[i];
  }
  if (peak < 1e-4) return { start: 0, end: chunkDuration };

  const threshold = Math.max(0.004, peak * 0.06);
  let first = 0;
  while (first < env.length && env[first] < threshold) first++;
  let last = env.length - 1;
  while (last > first && env[last] < threshold) last--;

  // Add a small natural pad (100 ms) so captions don't clip the first/last syllable
  const start = Math.max(0, (first * FRAME_MS) / 1000 - 0.1);
  const end = Math.min(chunkDuration, ((last + 1) * FRAME_MS) / 1000 + 0.12);
  if (end - start < 0.25) return { start: 0, end: chunkDuration };
  return { start, end };
}

/**
 * Snap a predicted boundary time to the quietest 50 ms frame within ±searchWindowSec.
 */
function snapToQuietPause(env, targetSec, minSec, maxSec, searchWindowSec = 0.65) {
  if (!env.length) return targetSec;
  const loSec = Math.max(minSec, targetSec - searchWindowSec);
  const hiSec = Math.min(maxSec, targetSec + searchWindowSec);
  const loIdx = Math.max(0, Math.floor((loSec * 1000) / FRAME_MS));
  const hiIdx = Math.min(env.length - 1, Math.ceil((hiSec * 1000) / FRAME_MS));
  if (hiIdx <= loIdx) return targetSec;

  let bestIdx = Math.round((targetSec * 1000) / FRAME_MS);
  let bestScore = Infinity;
  for (let i = loIdx; i <= hiIdx; i++) {
    // Prefer low energy, gently biased toward the proportional estimate
    const distSec = Math.abs((i * FRAME_MS) / 1000 - targetSec);
    const score = env[i] * (1 + distSec * 0.35);
    if (score < bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }
  return Math.max(minSec, Math.min(maxSec, (bestIdx * FRAME_MS) / 1000));
}

/**
 * Weight a phrase's spoken duration by visible characters + slight pause at punctuation.
 */
function phraseWeight(phrase) {
  const chars = phrase.replace(/\s+/g, "").length;
  const pauseBonus = /[.!?؟。！？]$/.test(phrase)
    ? 4.5
    : /[,،;؛:—]$/.test(phrase)
      ? 2.0
      : 0;
  return Math.max(3, chars + pauseBonus);
}

/**
 * Build synchronized subtitle cues from transcription segments and (optionally) 16 kHz PCM audio.
 * @param {Array<{ startSec: number, endSec: number, text: string }>} segments
 * @param {Float32Array | null} [pcm16k]
 * @returns {Array<{ id: number, startSec: number, endSec: number, text: string }>}
 */
export function buildSubtitleCues(segments, pcm16k = null) {
  if (!Array.isArray(segments) || !segments.length) return [];

  const cues = [];
  let nextId = 1;

  for (const seg of segments) {
    const phrases = splitTextIntoPhrases(seg.text);
    if (!phrases.length) continue;

    const segStart = Math.max(0, Number(seg.startSec) || 0);
    const segEnd = Math.max(segStart + 0.3, Number(seg.endSec) || segStart + 1);
    const segDur = segEnd - segStart;

    let env = null;
    if (pcm16k && pcm16k.length > 0) {
      const sIdx = Math.max(0, Math.floor(segStart * SAMPLE_RATE));
      const eIdx = Math.min(pcm16k.length, Math.ceil(segEnd * SAMPLE_RATE));
      if (eIdx - sIdx >= FRAME_SAMPLES * 2) {
        env = computeEnergyEnvelope(pcm16k.subarray(sIdx, eIdx));
      }
    }

    const bounds = env ? findSpeechBounds(env, segDur) : { start: 0, end: segDur };
    const activeDur = Math.max(0.25, bounds.end - bounds.start);

    const weights = phrases.map(phraseWeight);
    const totalWeight = weights.reduce((a, b) => a + b, 0);

    // Compute proportional boundaries, then snap internal splits to quiet pauses
    const relTimes = [bounds.start];
    let acc = 0;
    for (let i = 0; i < phrases.length - 1; i++) {
      acc += weights[i];
      const proportional = bounds.start + (acc / totalWeight) * activeDur;
      const prevTime = relTimes[relTimes.length - 1];
      const remainingMin = (phrases.length - 1 - i) * 0.35;
      const minBound = prevTime + 0.35;
      const maxBound = Math.max(minBound, bounds.end - remainingMin);
      const snapped = env
        ? snapToQuietPause(env, proportional, minBound, maxBound)
        : Math.max(minBound, Math.min(maxBound, proportional));
      relTimes.push(snapped);
    }
    relTimes.push(bounds.end);

    for (let i = 0; i < phrases.length; i++) {
      const startSec = segStart + relTimes[i];
      const endSec = Math.max(startSec + 0.25, segStart + relTimes[i + 1]);
      cues.push({
        id: nextId++,
        startSec,
        endSec,
        text: phrases[i],
      });
    }
  }

  // Ensure monotonic, non-overlapping cue boundaries
  for (let i = 1; i < cues.length; i++) {
    if (cues[i].startSec < cues[i - 1].endSec) {
      const mid = (cues[i - 1].endSec + cues[i].startSec) / 2;
      cues[i - 1].endSec = Math.max(cues[i - 1].startSec + 0.15, mid);
      cues[i].startSec = cues[i - 1].endSec;
      if (cues[i].endSec <= cues[i].startSec) {
        cues[i].endSec = cues[i].startSec + 0.25;
      }
    }
  }

  return cues;
}

/**
 * Find the index of the subtitle cue active at `timeSec` (or -1 if none).
 */
export function findActiveCueIndex(cues, timeSec) {
  if (!cues?.length || !Number.isFinite(timeSec)) return -1;
  let lo = 0;
  let hi = cues.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const cue = cues[mid];
    if (timeSec < cue.startSec) {
      hi = mid - 1;
    } else if (timeSec >= cue.endSec) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }
  return -1;
}

function formatTimestamp(sec, decimalSep) {
  const safe = Math.max(0, Number(sec) || 0);
  const totalMs = Math.round(safe * 1000);
  const hrs = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return (
    `${String(hrs).padStart(2, "0")}:` +
    `${String(mins).padStart(2, "0")}:` +
    `${String(secs).padStart(2, "0")}${decimalSep}` +
    `${String(ms).padStart(3, "0")}`
  );
}

/**
 * Format compact cue timestamp for UI pills (MM:SS or H:MM:SS).
 */
export function formatCueLabel(sec) {
  const safe = Math.max(0, Number(sec) || 0);
  const s = Math.floor(safe);
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

/**
 * Serialize cues to standard SubRip (.srt) format.
 */
export function formatSrt(cues) {
  return (
    cues
      .map(
        (cue, idx) =>
          `${idx + 1}\n${formatTimestamp(cue.startSec, ",")} --> ${formatTimestamp(cue.endSec, ",")}\n${cue.text}`
      )
      .join("\n\n") + "\n"
  );
}

/**
 * Serialize cues to standard WebVTT (.vtt) format.
 */
export function formatVtt(cues) {
  const body = cues
    .map(
      (cue, idx) =>
        `${idx + 1}\n${formatTimestamp(cue.startSec, ".")} --> ${formatTimestamp(cue.endSec, ".")}\n${cue.text}`
    )
    .join("\n\n");
  return `WEBVTT\n\n${body}\n`;
}
