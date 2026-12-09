import {
  CHUNK_SECONDS,
  LANGUAGES,
  LANGUAGE_NAMES,
  OVERLAP_SECONDS,
  SAMPLE_AUDIO_URL,
  SAMPLE_RATE,
} from "./config.js";
import { EngineClient } from "./engine-client.js";
import {
  MicRecorder,
  computeRms,
  decodeAudioFile,
  encodeWav,
  splitAudioIntoChunks,
} from "./audio.js";
import { clearModelCache, getCacheStats } from "./storage.js";
import {
  buildSubtitleCues,
  findActiveCueIndex,
  formatCueLabel,
  formatSrt,
  formatVtt,
} from "./subtitles.js";

const HISTORY_KEY = "cohere_nano_transcript_history_v1";
const DRAFT_KEY = "cohere_nano_transcript_draft_v1";
const PREFS_KEY = "cohere_nano_prefs_v1";
const PLAYBACK_SPEEDS = [1, 1.25, 1.5, 2];

function isMobileDevice() {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  return (
    /iPhone|iPad|iPod|Android/i.test(ua) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1)
  );
}

const $ = (id) => document.getElementById(id);

const els = {
  infoJumpBtn: $("infoJumpBtn"),
  statusPill: $("statusPill"),
  statusDot: $("statusDot"),
  statusText: $("statusText"),

  modelCard: $("modelCard"),
  modelTitle: $("modelTitle"),
  modelDesc: $("modelDesc"),
  loadModelBtn: $("loadModelBtn"),
  progressWrap: $("progressWrap"),
  progressFill: $("progressFill"),
  progressLabel: $("progressLabel"),
  progressSize: $("progressSize"),

  errorBanner: $("errorBanner"),
  errorText: $("errorText"),
  dismissErrorBtn: $("dismissErrorBtn"),

  dropZone: $("dropZone"),
  visualizerWrap: $("visualizerWrap"),
  waveformCanvas: $("waveformCanvas"),
  recordTimer: $("recordTimer"),
  recordBtn: $("recordBtn"),
  audioFileInput: $("audioFileInput"),
  sampleBtn: $("sampleBtn"),
  captureHint: $("captureHint"),

  languageSelect: $("languageSelect"),
  modeButtons: [...document.querySelectorAll(".seg-btn")],

  audioStrip: $("audioStrip"),
  audioName: $("audioName"),
  audioPlayer: $("audioPlayer"),
  retranscribeBtn: $("retranscribeBtn"),
  playPauseBtn: $("playPauseBtn"),
  playIcon: $("playIcon"),
  pauseIcon: $("pauseIcon"),
  skipBackBtn: $("skipBackBtn"),
  skipFwdBtn: $("skipFwdBtn"),
  seekTrack: $("seekTrack"),
  seekFill: $("seekFill"),
  seekThumb: $("seekThumb"),
  audioCurrentTime: $("audioCurrentTime"),
  audioDuration: $("audioDuration"),
  speedBtn: $("speedBtn"),

  transcriptBadges: $("transcriptBadges"),
  cancelBtn: $("cancelBtn"),
  copyBtn: $("copyBtn"),
  downloadTxtBtn: $("downloadTxtBtn"),
  downloadSrtBtn: $("downloadSrtBtn"),
  downloadVttBtn: $("downloadVttBtn"),
  clearTranscriptBtn: $("clearTranscriptBtn"),
  viewTabs: $("viewTabs"),
  tabTextBtn: $("tabTextBtn"),
  tabSubtitlesBtn: $("tabSubtitlesBtn"),
  subtitleCount: $("subtitleCount"),
  transcribeStatus: $("transcribeStatus"),
  transcribeStatusText: $("transcribeStatusText"),
  transcribeEta: $("transcribeEta"),
  chunkProgressBar: $("chunkProgressBar"),
  chunkProgressFill: $("chunkProgressFill"),
  transcriptOutput: $("transcriptOutput"),
  subtitlesView: $("subtitlesView"),
  stageTime: $("stageTime"),
  stageCounter: $("stageCounter"),
  autoScrollBtn: $("autoScrollBtn"),
  stageCurrentCue: $("stageCurrentCue"),
  stageNextCue: $("stageNextCue"),
  stagePrevBtn: $("stagePrevBtn"),
  stagePlayBtn: $("stagePlayBtn"),
  stagePlayIcon: $("stagePlayIcon"),
  stagePauseIcon: $("stagePauseIcon"),
  stagePlayLabel: $("stagePlayLabel"),
  stageNextBtn: $("stageNextBtn"),
  stageProgressFill: $("stageProgressFill"),
  subDownloadSrtBtn: $("subDownloadSrtBtn"),
  subDownloadVttBtn: $("subDownloadVttBtn"),
  cueList: $("cueList"),

  aboutPanel: $("aboutPanel"),
  enginePanel: $("enginePanel"),
  cacheSizeSummary: $("cacheSizeSummary"),
  backendSelect: $("backendSelect"),
  diagWebGpu: $("diagWebGpu"),
  diagFp16: $("diagFp16"),
  diagThread: $("diagThread"),
  diagStorage: $("diagStorage"),
  reloadModelBtn: $("reloadModelBtn"),
  clearCacheBtn: $("clearCacheBtn"),

  historyPanel: $("historyPanel"),
  historyCount: $("historyCount"),
  historyList: $("historyList"),
  clearHistoryBtn: $("clearHistoryBtn"),
};

const engine = new EngineClient();

const state = {
  modelLoaded: false,
  modelLoading: false,
  loadPromise: null,
  transcribing: false,
  abortRequested: false,
  recording: false,
  mode: "clean",
  language: "",
  preferredDevice: "auto",
  activeDevice: null,
  activePrecision: null,
  currentAudio: null, // { pcm: Float32Array, name: string, durationSec: number, url: string }
  currentTranscript: "",
  cues: [], // Array<{ id, startSec, endSec, text }>
  cueEls: [], // DOM nodes matching cues
  activeCueIndex: -1,
  activeView: "text", // "text" | "subtitles"
  autoScrollCues: true,
  recorder: null,
  timerInterval: null,
  waveBars: new Array(72).fill(0.05),
  waveCanvasSize: { width: 0, height: 0 },
  lastDrawnWaveKey: "",
  playbackProgress: 0, // 0..1
  playbackRaf: null,
  lastPlaybackUiTick: 0,
  speedIndex: 0,
  isScrubbing: false,
  modelCached: false,
  wakeLock: null,
};

// --- Helpers ---

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 MB";
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00";
  const s = Math.floor(sec);
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function formatEta(seconds) {
  if (!Number.isFinite(seconds) || seconds < 1) return "";
  if (seconds < 60) return `~${Math.ceil(seconds)}s left`;
  const m = Math.floor(seconds / 60);
  const s = Math.ceil(seconds % 60);
  return `~${m}m ${s}s left`;
}

function countWords(text) {
  if (!text) return 0;
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

function showError(message) {
  els.errorText.textContent = message;
  els.errorBanner.classList.remove("hidden");
}

function clearError() {
  els.errorBanner.classList.add("hidden");
  els.errorText.textContent = "";
}

function setStatusPill(kind, text) {
  els.statusDot.className = `status-dot ${kind || ""}`;
  els.statusText.textContent = text;
}

async function acquireWakeLock() {
  if (state.wakeLock || !navigator.wakeLock?.request) return;
  try {
    state.wakeLock = await navigator.wakeLock.request("screen");
    state.wakeLock.addEventListener("release", () => {
      state.wakeLock = null;
    });
  } catch {
    // Wake Lock unsupported or denied
  }
}

async function releaseWakeLock() {
  if (!state.wakeLock) return;
  try {
    await state.wakeLock.release();
  } catch {}
  state.wakeLock = null;
}

// --- Preferences & History ---

function loadPrefs() {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return;
    const prefs = JSON.parse(raw);
    if (typeof prefs.language === "string") state.language = prefs.language;
    if (prefs.mode === "verbatim" || prefs.mode === "clean") state.mode = prefs.mode;
    if (["auto", "webgpu", "wasm"].includes(prefs.preferredDevice)) {
      state.preferredDevice = prefs.preferredDevice;
    }
  } catch {}
}

function savePrefs() {
  try {
    localStorage.setItem(
      PREFS_KEY,
      JSON.stringify({
        language: state.language,
        mode: state.mode,
        preferredDevice: state.preferredDevice,
      })
    );
  } catch {}
}

function saveDraft(draft) {
  try {
    localStorage.setItem(DRAFT_KEY, JSON.stringify(draft));
  } catch {}
}

function loadDraft() {
  try {
    const raw = localStorage.getItem(DRAFT_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function clearDraft() {
  try {
    localStorage.removeItem(DRAFT_KEY);
  } catch {}
}

function restoreDraftIfPresent() {
  const draft = loadDraft();
  if (!draft?.text?.trim()) return;
  setTranscriptText(draft.text);
  const cues = draft.cues?.length
    ? draft.cues
    : draft.segments?.length
      ? buildSubtitleCues(draft.segments)
      : [];
  setSubtitles(cues);
  const badges = [];
  if (draft.language) {
    badges.push({ text: LANGUAGE_NAMES[draft.language] || draft.language, cls: "accent" });
  }
  if (draft.chunksDone && draft.totalChunks) {
    badges.push({ text: `Restored (${draft.chunksDone}/${draft.totalChunks} parts)` });
  } else {
    badges.push({ text: "Restored draft" });
  }
  const wc = countWords(draft.text);
  if (wc > 0) badges.push({ text: `${wc.toLocaleString()} words` });
  renderBadges(badges);
}

function getHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveHistoryItem(item) {
  if (!item.text?.trim()) return;
  try {
    const list = getHistory();
    list.unshift(item);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 20)));
    renderHistory();
  } catch {}
}

function renderHistory() {
  const list = getHistory();
  els.historyCount.textContent = String(list.length);
  if (!list.length) {
    els.historyPanel.classList.add("hidden");
    return;
  }
  els.historyPanel.classList.remove("hidden");
  els.historyList.innerHTML = "";

  for (const item of list) {
    const el = document.createElement("div");
    el.className = "history-item";

    const head = document.createElement("div");
    head.className = "history-item-head";
    const when = new Date(item.createdAt).toLocaleString([], {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
    const lang = item.language ? LANGUAGE_NAMES[item.language] || item.language : "Auto";
    const meta = document.createElement("span");
    meta.textContent = `${item.source} · ${lang} · ${when}`;

    const copySmall = document.createElement("button");
    copySmall.className = "btn btn-small btn-ghost";
    copySmall.type = "button";
    copySmall.textContent = "Copy";
    copySmall.addEventListener("click", () => copyTextToClipboard(item.text, copySmall));

    head.append(meta, copySmall);

    const textEl = document.createElement("div");
    textEl.className = "history-item-text";
    textEl.dir = "auto";
    textEl.textContent = item.text;
    textEl.title = "Click to view in transcript panel";
    textEl.addEventListener("click", () => {
      setTranscriptText(item.text);
      setSubtitles(item.cues || []);
      renderBadges([
        item.language ? { text: LANGUAGE_NAMES[item.language] || item.language, cls: "accent" } : null,
        item.durationSec ? { text: `${item.durationSec.toFixed(1)}s` } : null,
        { text: `${countWords(item.text)} words` },
      ]);
    });

    el.append(head, textEl);
    els.historyList.appendChild(el);
  }
}

// --- Waveform Drawing ---

function measureWaveformCanvas() {
  const canvas = els.waveformCanvas;
  // Use dpr=1 on mobile to cut Retina Canvas 2D GPU backing store memory by 4x-9x on iPhone
  const dpr = isMobileDevice() ? 1 : Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(200, Math.round(rect.width * dpr));
  const height = Math.max(60, Math.round(rect.height * dpr));
  state.waveCanvasSize = { width, height, dpr };
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    state.lastDrawnWaveKey = "";
  }
}

function drawWaveform(bars, { recording = false, progress = 0, force = false } = {}) {
  const canvas = els.waveformCanvas;
  if (!state.waveCanvasSize.width) {
    measureWaveformCanvas();
  }
  const { width, height, dpr = 1 } = state.waveCanvasSize;
  const count = bars.length;
  const playedBars = recording ? count : Math.floor(progress * count);
  const drawKey = recording ? `rec:${Date.now()}` : `play:${playedBars}:${width}x${height}`;
  if (!force && !recording && drawKey === state.lastDrawnWaveKey) {
    return;
  }
  state.lastDrawnWaveKey = drawKey;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, width, height);

  // Subtle center line
  ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
  ctx.lineWidth = Math.max(1, dpr);
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();

  const padX = 12 * dpr;
  const usableW = width - padX * 2;
  const gap = 3 * dpr;
  const barW = Math.max(2 * dpr, (usableW - gap * (count - 1)) / count);
  const maxH = height * 0.78;
  const minH = 4 * dpr;

  for (let i = 0; i < count; i++) {
    const amp = Math.max(0.03, Math.min(1, bars[i]));
    const h = Math.max(minH, amp * maxH);
    const x = padX + i * (barW + gap);
    const y = (height - h) / 2;

    if (recording) {
      ctx.fillStyle = "#ff5a36";
    } else if (progress > 0 && i < playedBars) {
      ctx.fillStyle = "#ff6b4a";
    } else {
      ctx.fillStyle = "rgba(255, 255, 255, 0.24)";
    }

    ctx.fillRect(x, y, barW, h);
  }
}

function computeStaticWaveform(pcm, barCount = 72) {
  const bars = new Array(barCount).fill(0.04);
  if (!pcm?.length) return bars;
  const step = Math.max(1, Math.floor(pcm.length / barCount));
  let maxPeak = 0.01;
  for (let b = 0; b < barCount; b++) {
    const start = b * step;
    const end = Math.min(pcm.length, start + step);
    let peak = 0;
    for (let i = start; i < end; i++) {
      const a = Math.abs(pcm[i]);
      if (a > peak) peak = a;
    }
    bars[b] = peak;
    if (peak > maxPeak) maxPeak = peak;
  }
  return bars.map((v) => Math.max(0.06, v / maxPeak));
}

// --- Custom Studio Audio Player ---

function getAudioDurationSec() {
  const dur = els.audioPlayer.duration;
  if (Number.isFinite(dur) && dur > 0) return dur;
  return state.currentAudio?.durationSec || 0;
}

function syncPlayerUi(overrideProgress = null) {
  const dur = getAudioDurationSec();
  const cur =
    overrideProgress != null ? overrideProgress * dur : els.audioPlayer.currentTime || 0;
  const ratio = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;
  state.playbackProgress = ratio;

  const pct = `${(ratio * 100).toFixed(2)}%`;
  els.seekFill.style.width = pct;
  els.seekThumb.style.left = pct;
  els.seekTrack.setAttribute("aria-valuenow", String(Math.round(ratio * 100)));
  els.audioCurrentTime.textContent = formatTime(cur);
  els.audioDuration.textContent = formatTime(dur);

  if (!state.recording && state.currentAudio) {
    els.recordTimer.textContent = els.audioPlayer.paused && cur === 0
      ? formatTime(dur)
      : `${formatTime(cur)} / ${formatTime(dur)}`;
    drawWaveform(state.waveBars, { recording: false, progress: ratio });
  }

  // Keep the video-style subtitle stage & active cue highlight synced with playback
  syncSubtitlesAtTime(cur, ratio);
}

function setPlayButtonState(playing) {
  els.playIcon.classList.toggle("hidden", playing);
  els.pauseIcon.classList.toggle("hidden", !playing);
  els.playPauseBtn.setAttribute("aria-label", playing ? "Pause audio" : "Play audio");

  els.stagePlayIcon.classList.toggle("hidden", playing);
  els.stagePauseIcon.classList.toggle("hidden", !playing);
  els.stagePlayLabel.textContent = playing ? "Pause" : "Play";
  els.stagePlayBtn.setAttribute("aria-label", playing ? "Pause audio" : "Play audio");
}

function startPlaybackLoop() {
  if (state.playbackRaf) cancelAnimationFrame(state.playbackRaf);
  state.lastPlaybackUiTick = 0;
  const tick = (now) => {
    // Throttle playback UI redraws to ~12 fps (every 80ms) to keep mobile GPU/CPU usage tiny
    if (!state.isScrubbing && now - state.lastPlaybackUiTick >= 80) {
      state.lastPlaybackUiTick = now;
      syncPlayerUi();
    }
    if (!els.audioPlayer.paused && !els.audioPlayer.ended) {
      state.playbackRaf = requestAnimationFrame(tick);
    } else {
      state.playbackRaf = null;
    }
  };
  state.playbackRaf = requestAnimationFrame(tick);
}

function stopPlaybackLoop() {
  if (state.playbackRaf) {
    cancelAnimationFrame(state.playbackRaf);
    state.playbackRaf = null;
  }
}

function seekToFraction(frac) {
  const dur = getAudioDurationSec();
  if (!dur) return;
  const clamped = Math.max(0, Math.min(1, frac));
  els.audioPlayer.currentTime = clamped * dur;
  syncPlayerUi(clamped);
}

function seekToSeconds(sec, autoPlay = false) {
  const dur = getAudioDurationSec();
  if (!dur) return;
  const clamped = Math.max(0, Math.min(dur, sec));
  els.audioPlayer.currentTime = clamped;
  syncPlayerUi(clamped / dur);
  if (autoPlay) {
    els.audioPlayer.play().catch(() => {});
  }
}

function attachScrubHandler(element) {
  const calcFraction = (clientX) => {
    const rect = element.getBoundingClientRect();
    return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  };

  element.addEventListener("pointerdown", (ev) => {
    if (!state.currentAudio || state.recording) return;
    ev.preventDefault();
    state.isScrubbing = true;
    element.classList.add("dragging");
    element.setPointerCapture?.(ev.pointerId);
    const frac = calcFraction(ev.clientX);
    syncPlayerUi(frac);
  });

  element.addEventListener("pointermove", (ev) => {
    if (!state.isScrubbing) return;
    const frac = calcFraction(ev.clientX);
    syncPlayerUi(frac);
  });

  const finishScrub = (ev) => {
    if (!state.isScrubbing) return;
    state.isScrubbing = false;
    element.classList.remove("dragging");
    const frac = calcFraction(ev.clientX);
    seekToFraction(frac);
  };

  element.addEventListener("pointerup", finishScrub);
  element.addEventListener("pointercancel", finishScrub);
}

function initCustomPlayer() {
  const audio = els.audioPlayer;

  els.playPauseBtn.addEventListener("click", () => {
    if (!state.currentAudio) return;
    if (audio.paused || audio.ended) {
      audio.play().catch(() => {});
    } else {
      audio.pause();
    }
  });

  els.skipBackBtn.addEventListener("click", () => {
    if (!state.currentAudio) return;
    seekToSeconds((audio.currentTime || 0) - 10);
  });

  els.skipFwdBtn.addEventListener("click", () => {
    if (!state.currentAudio) return;
    seekToSeconds((audio.currentTime || 0) + 10);
  });

  els.speedBtn.addEventListener("click", () => {
    state.speedIndex = (state.speedIndex + 1) % PLAYBACK_SPEEDS.length;
    const rate = PLAYBACK_SPEEDS[state.speedIndex];
    audio.playbackRate = rate;
    els.speedBtn.textContent = `${rate}×`;
  });

  els.seekTrack.addEventListener("keydown", (ev) => {
    if (!state.currentAudio) return;
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      seekToSeconds((audio.currentTime || 0) - 5);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      seekToSeconds((audio.currentTime || 0) + 5);
    } else if (ev.key === " ") {
      ev.preventDefault();
      els.playPauseBtn.click();
    }
  });

  attachScrubHandler(els.seekTrack);
  attachScrubHandler(els.visualizerWrap);

  audio.addEventListener("play", () => {
    setPlayButtonState(true);
    startPlaybackLoop();
  });

  audio.addEventListener("pause", () => {
    stopPlaybackLoop();
    setPlayButtonState(false);
    syncPlayerUi();
  });

  audio.addEventListener("ended", () => {
    stopPlaybackLoop();
    setPlayButtonState(false);
    syncPlayerUi(0);
  });

  audio.addEventListener("loadedmetadata", () => {
    audio.playbackRate = PLAYBACK_SPEEDS[state.speedIndex];
    syncPlayerUi();
  });

  audio.addEventListener("timeupdate", () => {
    if (!state.isScrubbing && audio.paused) syncPlayerUi();
  });
}

// --- Transcript UI ---

function setTranscriptText(text) {
  state.currentTranscript = text || "";
  if (state.currentTranscript) {
    els.transcriptOutput.textContent = state.currentTranscript;
    els.transcriptOutput.classList.remove("empty");
    els.copyBtn.disabled = false;
    els.downloadTxtBtn.disabled = false;
    els.clearTranscriptBtn.disabled = false;
  } else {
    els.transcriptOutput.textContent = "Your on-device transcript will appear here.";
    els.transcriptOutput.classList.add("empty");
    els.copyBtn.disabled = true;
    els.downloadTxtBtn.disabled = true;
    els.clearTranscriptBtn.disabled = true;
  }
}

function renderBadges(items) {
  els.transcriptBadges.innerHTML = "";
  for (const item of items) {
    if (!item) continue;
    const span = document.createElement("span");
    span.className = `badge ${item.cls || ""}`;
    span.textContent = item.text;
    els.transcriptBadges.appendChild(span);
  }
}

function setTranscriptView(view) {
  const next = view === "subtitles" && state.cues.length > 0 ? "subtitles" : "text";
  state.activeView = next;

  const isSubs = next === "subtitles";
  els.tabTextBtn.classList.toggle("active", !isSubs);
  els.tabTextBtn.setAttribute("aria-selected", String(!isSubs));
  els.tabSubtitlesBtn.classList.toggle("active", isSubs);
  els.tabSubtitlesBtn.setAttribute("aria-selected", String(isSubs));

  els.transcriptOutput.classList.toggle("hidden", isSubs);
  els.subtitlesView.classList.toggle("hidden", !isSubs);

  if (isSubs) {
    const dur = getAudioDurationSec();
    const cur = els.audioPlayer.currentTime || 0;
    syncSubtitlesAtTime(cur, dur > 0 ? cur / dur : 0, true);
  }
}

function setSubtitles(cues) {
  state.cues = Array.isArray(cues) ? cues : [];
  state.cueEls = [];
  state.activeCueIndex = -1;

  const hasCues = state.cues.length > 0;
  els.downloadSrtBtn.disabled = !hasCues;
  els.downloadVttBtn.disabled = !hasCues;
  els.viewTabs.classList.toggle("hidden", !hasCues);
  els.subtitleCount.textContent = String(state.cues.length);

  els.cueList.innerHTML = "";
  if (!hasCues) {
    setTranscriptView("text");
    return;
  }

  const frag = document.createDocumentFragment();
  state.cues.forEach((cue, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cue-item";
    btn.setAttribute("role", "listitem");
    btn.title = `Jump to ${formatCueLabel(cue.startSec)}`;

    const timePill = document.createElement("span");
    timePill.className = "cue-time-pill mono";
    timePill.textContent = formatCueLabel(cue.startSec);

    const textSpan = document.createElement("span");
    textSpan.className = "cue-text";
    textSpan.dir = "auto";
    textSpan.textContent = cue.text;

    btn.append(timePill, textSpan);
    btn.addEventListener("click", () => {
      if (state.currentAudio) {
        seekToSeconds(cue.startSec, true);
      } else {
        highlightCue(idx, false);
      }
    });

    state.cueEls.push(btn);
    frag.appendChild(btn);
  });
  els.cueList.appendChild(frag);

  // Initialize stage display with the first cue preview
  const first = state.cues[0];
  els.stageTime.textContent = `${formatCueLabel(first.startSec)} → ${formatCueLabel(first.endSec)}`;
  els.stageCounter.textContent = `1 / ${state.cues.length}`;
  els.stageCurrentCue.textContent = first.text;
  els.stageCurrentCue.classList.remove("idle");
  els.stageNextCue.textContent = state.cues[1]?.text || "";
  els.stageProgressFill.style.width = "0%";
}

function highlightCue(idx, allowScroll = true) {
  if (idx === state.activeCueIndex) return;
  if (state.activeCueIndex >= 0 && state.cueEls[state.activeCueIndex]) {
    state.cueEls[state.activeCueIndex].classList.remove("active");
  }
  state.activeCueIndex = idx;

  if (idx >= 0 && state.cues[idx]) {
    const cue = state.cues[idx];
    const el = state.cueEls[idx];
    el?.classList.add("active");

    els.stageTime.textContent = `${formatCueLabel(cue.startSec)} → ${formatCueLabel(cue.endSec)}`;
    els.stageCounter.textContent = `${idx + 1} / ${state.cues.length}`;
    els.stageCurrentCue.textContent = cue.text;
    els.stageCurrentCue.classList.remove("idle");
    els.stageNextCue.textContent = state.cues[idx + 1]?.text || "";

    // Scroll only inside the cue list container (never hijack outer page scroll)
    if (allowScroll && state.autoScrollCues && state.activeView === "subtitles" && el) {
      const list = els.cueList;
      const targetTop = el.offsetTop - list.clientHeight * 0.35;
      list.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
    }
  } else if (state.cues.length > 0) {
    // Between cues or before first cue
    const cur = els.audioPlayer.currentTime || 0;
    const upcomingIdx = state.cues.findIndex((c) => c.startSec > cur);
    const upcoming = upcomingIdx >= 0 ? state.cues[upcomingIdx] : null;
    if (cur < 0.05 && state.cues[0]) {
      const first = state.cues[0];
      els.stageTime.textContent = `${formatCueLabel(first.startSec)} → ${formatCueLabel(first.endSec)}`;
      els.stageCounter.textContent = `1 / ${state.cues.length}`;
      els.stageCurrentCue.textContent = first.text;
      els.stageCurrentCue.classList.remove("idle");
      els.stageNextCue.textContent = state.cues[1]?.text || "";
    } else {
      els.stageTime.textContent = formatCueLabel(cur);
      els.stageCounter.textContent = upcomingIdx >= 0 ? `Next ${upcomingIdx + 1} / ${state.cues.length}` : "End";
      els.stageCurrentCue.textContent = "…";
      els.stageCurrentCue.classList.add("idle");
      els.stageNextCue.textContent = upcoming ? upcoming.text : "";
    }
  }
}

function syncSubtitlesAtTime(timeSec, progressRatio = 0, forceScroll = false) {
  if (!state.cues.length) return;
  els.stageProgressFill.style.width = `${(Math.max(0, Math.min(1, progressRatio)) * 100).toFixed(2)}%`;
  const idx = findActiveCueIndex(state.cues, timeSec);
  if (forceScroll && idx === state.activeCueIndex && idx >= 0 && state.cueEls[idx]) {
    const el = state.cueEls[idx];
    const list = els.cueList;
    list.scrollTo({ top: Math.max(0, el.offsetTop - list.clientHeight * 0.35), behavior: "smooth" });
    return;
  }
  highlightCue(idx, !els.audioPlayer.paused || forceScroll);
}

function stepSubtitleCue(delta) {
  if (!state.cues.length) return;
  let base = state.activeCueIndex;
  if (base < 0) {
    const cur = els.audioPlayer.currentTime || 0;
    const nextIdx = state.cues.findIndex((c) => c.startSec >= cur);
    base = nextIdx >= 0 ? (delta > 0 ? nextIdx - 1 : nextIdx) : state.cues.length - 1;
  }
  const target = Math.max(0, Math.min(state.cues.length - 1, base + delta));
  const cue = state.cues[target];
  if (state.currentAudio) {
    seekToSeconds(cue.startSec, !els.audioPlayer.paused);
    highlightCue(target, true);
  } else {
    highlightCue(target, true);
  }
}

function downloadFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function getExportBaseName() {
  const raw = state.currentAudio?.name || "transcript";
  const stripped = raw.replace(/\.[^.]+$/, "").replace(/[^\p{L}\p{N}_-]+/gu, "-").replace(/^-+|-+$/g, "");
  return stripped || `transcript-${new Date().toISOString().slice(0, 10)}`;
}

async function copyTextToClipboard(text, btn) {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
  }
  if (btn) {
    const orig = btn.textContent;
    btn.textContent = "Copied ✓";
    setTimeout(() => {
      btn.textContent = orig;
    }, 1500);
  }
}

// --- Storage & Diagnostics ---

async function refreshDiagnostics() {
  const hostInfo = await engine.init();
  const cacheStats = await getCacheStats();
  const check = await engine.checkCached(state.preferredDevice);

  const gpuLabel = hostInfo.caps.hasWebGpu
    ? hostInfo.caps.adapterInfo || "WebGPU Ready"
    : "Unavailable (WASM)";
  els.diagWebGpu.textContent = gpuLabel;
  els.diagFp16.textContent = hostInfo.caps.hasShaderF16 ? "Supported" : "Fallback (fp32)";
  els.diagThread.textContent =
    hostInfo.mode === "worker" ? "Web Worker" : "Main Thread (WebGPU)";
  els.diagStorage.textContent =
    cacheStats.bytes > 0
      ? `${formatBytes(cacheStats.bytes)} (${cacheStats.files} files)`
      : "Empty";
  els.cacheSizeSummary.textContent =
    cacheStats.bytes > 0 ? formatBytes(cacheStats.bytes) : "Not cached";

  if (!state.modelLoaded && !state.modelLoading) {
    const sizeText = check.totalBytes ? formatBytes(check.totalBytes) : "~269 MB";
    const backendLabel =
      check.device === "webgpu"
        ? check.encoderName.includes("fp16")
          ? "WebGPU · fp16"
          : "WebGPU · fp32"
        : "WASM · CPU";

    state.modelCached = Boolean(check.cached);
    if (check.cached) {
      els.modelTitle.textContent = `Model saved on device (${backendLabel})`;
      els.modelDesc.textContent = `Cached locally (${sizeText}) — loads instantly without re-downloading.`;
      els.loadModelBtn.textContent = "Load Model";
      setStatusPill(state.activeDevice ? "ready" : "", state.activeDevice ? "Standby (Cached)" : "Cached");
    } else {
      els.modelTitle.textContent = `Cohere Transcribe 2 Nano (${backendLabel})`;
      els.modelDesc.textContent = `One-time ${sizeText} download, then saved on your device for private offline use.`;
      els.loadModelBtn.textContent = `Download (${sizeText})`;
      setStatusPill("", "Not Loaded");
    }
  }
}

/**
 * On iPhone/mobile Safari, release ONNX WebGPU buffers + Worker WASM heap (~400+ MB)
 * whenever we are idle, recording, decoding a new file, or playing back audio/subtitles.
 * Weights stay cached on disk in OPFS so reloading on the next transcription takes ~1-2s.
 */
async function releaseModelOnMobileIdle() {
  if (!isMobileDevice() || !state.modelLoaded || state.transcribing || state.modelLoading) {
    return;
  }
  state.modelLoaded = false;
  try {
    await engine.dispose();
  } catch {}
  setStatusPill("ready", "Standby (Cached)");
}

// --- Model Lifecycle ---

async function ensureModelLoaded() {
  if (state.modelLoaded) return;
  if (state.loadPromise) return state.loadPromise;

  clearError();
  state.modelLoading = true;
  els.loadModelBtn.disabled = true;
  els.progressWrap.classList.remove("hidden");
  els.progressFill.style.width = "3%";
  els.progressLabel.textContent = "Starting…";
  els.progressSize.textContent = "";
  setStatusPill("busy", "Loading…");
  await acquireWakeLock();

  state.loadPromise = (async () => {
    try {
      const info = await engine.load({
        preferredDevice: state.preferredDevice,
        onProgress: (p) => {
          const pct = Math.max(2, Math.min(100, Math.round((p.progress || 0) * 100)));
          els.progressFill.style.width = `${pct}%`;
          els.progressLabel.textContent = p.message || "Loading…";
          if (p.totalBytes && p.loadedBytes != null) {
            els.progressSize.textContent = `${formatBytes(p.loadedBytes)} / ${formatBytes(p.totalBytes)}`;
          } else {
            els.progressSize.textContent = `${pct}%`;
          }
        },
      });

      state.modelLoaded = true;
      state.activeDevice = info.device;
      state.activePrecision = info.precision;

      const label = `${info.device === "webgpu" ? "WebGPU" : "WASM"} · ${info.precision}`;
      setStatusPill("ready", label);
      els.modelCard.classList.add("hidden");
      await refreshDiagnostics();
    } catch (err) {
      state.modelLoaded = false;
      setStatusPill("error", "Load Failed");
      els.progressWrap.classList.add("hidden");
      els.loadModelBtn.disabled = false;
      showError(`Model load error: ${err?.message || err}`);
      throw err;
    } finally {
      state.modelLoading = false;
      state.loadPromise = null;
      if (!state.recording && !state.transcribing) {
        await releaseWakeLock();
      }
    }
  })();

  return state.loadPromise;
}

// --- Audio Loading & Transcription ---

function setCurrentAudio({ pcm, name, durationSec, blob }) {
  if (state.currentAudio?.url) {
    URL.revokeObjectURL(state.currentAudio.url);
  }
  els.audioPlayer.pause();
  setPlayButtonState(false);

  const wavBlob = blob || encodeWav(pcm, SAMPLE_RATE);
  const url = URL.createObjectURL(wavBlob);
  state.currentAudio = { pcm, name, durationSec, url };
  state.playbackProgress = 0;

  els.audioName.textContent = name;
  els.audioDuration.textContent = formatTime(durationSec);
  els.audioCurrentTime.textContent = "00:00";
  els.audioPlayer.src = url;
  els.audioPlayer.playbackRate = PLAYBACK_SPEEDS[state.speedIndex];
  els.audioStrip.classList.remove("hidden");
  els.visualizerWrap.classList.add("seekable");
  els.recordTimer.textContent = formatTime(durationSec);
  els.recordTimer.classList.remove("recording");

  state.waveBars = computeStaticWaveform(pcm);
  state.lastDrawnWaveKey = "";
  syncPlayerUi(0);
  drawWaveform(state.waveBars, { recording: false, progress: 0, force: true });
}

async function runTranscription(pcm, sourceName) {
  if (state.transcribing) return;
  clearError();

  if (!state.modelLoaded && state.modelCached) {
    els.transcribeStatus.classList.remove("hidden");
    els.transcribeStatusText.textContent = "Loading model from device…";
    els.transcribeEta.textContent = "";
    els.chunkProgressBar.classList.add("hidden");
  }

  try {
    await ensureModelLoaded();
  } catch {
    els.transcribeStatus.classList.add("hidden");
    return;
  }

  state.transcribing = true;
  state.abortRequested = false;
  await engine.resetAbort();

  els.cancelBtn.classList.remove("hidden");
  els.retranscribeBtn.disabled = true;
  els.sampleBtn.disabled = true;
  els.transcribeStatus.classList.remove("hidden");
  els.transcribeStatusText.textContent = "Preparing audio…";
  els.transcribeEta.textContent = "";
  els.chunkProgressBar.classList.add("hidden");
  els.chunkProgressFill.style.width = "0%";
  setStatusPill("busy", "Transcribing…");
  renderBadges([]);
  setSubtitles([]);
  await acquireWakeLock();

  const startedAt = performance.now();
  const mobile = isMobileDevice();
  // Shorter chunks (15s) on iPhone/mobile keep peak WebGPU encoder activations low (~340 MB)
  const chunkSec = mobile ? 15 : CHUNK_SECONDS;
  const overlapSec = mobile ? 3 : OVERLAP_SECONDS;
  const durationSec = pcm.length / SAMPLE_RATE;
  const chunks = splitAudioIntoChunks(pcm, chunkSec, overlapSec);
  const segments = [];
  let detectedLanguage = state.language || null;
  let lastDraftSave = 0;

  try {
    for (let i = 0; i < chunks.length; i++) {
      if (state.abortRequested) break;
      const chunk = chunks[i];

      if (chunks.length > 1) {
        const pct = Math.round((i / chunks.length) * 100);
        els.chunkProgressBar.classList.remove("hidden");
        els.chunkProgressFill.style.width = `${Math.max(3, pct)}%`;
        els.transcribeStatusText.textContent = `Transcribing part ${i + 1} of ${chunks.length}…`;
        if (i > 0) {
          const elapsedSec = (performance.now() - startedAt) / 1000;
          const remainingSec = (elapsedSec / i) * (chunks.length - i);
          els.transcribeEta.textContent = formatEta(remainingSec);
        }
      } else {
        els.transcribeStatusText.textContent = "Decoding speech on-device…";
        els.transcribeEta.textContent = "";
      }

      // Skip near-silent chunks on multi-chunk files
      if (chunks.length > 1 && computeRms(chunk.audio) < 0.0005) {
        continue;
      }

      const chunkResult = await engine.transcribeChunk(chunk.audio, {
        language: detectedLanguage || state.language,
        mode: state.mode,
        onToken: ({ text, language: chunkLang }) => {
          if (!detectedLanguage && chunkLang) {
            detectedLanguage = chunkLang;
          }
          const prefix = segments.map((s) => s.text).filter(Boolean).join(" ");
          const combined = (prefix ? `${prefix} ${text}` : text).trim();
          if (combined) {
            setTranscriptText(combined);
            const now = performance.now();
            if (now - lastDraftSave > 2000) {
              lastDraftSave = now;
              saveDraft({
                text: combined,
                segments,
                language: detectedLanguage,
                chunksDone: i,
                totalChunks: chunks.length,
                source: sourceName,
                updatedAt: Date.now(),
              });
            }
          }
          if (detectedLanguage) {
            renderBadges([
              { text: LANGUAGE_NAMES[detectedLanguage] || detectedLanguage, cls: "accent" },
            ]);
          }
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

      const fullSoFar = segments.map((s) => s.text).filter(Boolean).join(" ").trim();
      if (fullSoFar) {
        setTranscriptText(fullSoFar);
        saveDraft({
          text: fullSoFar,
          segments,
          language: detectedLanguage,
          chunksDone: i + 1,
          totalChunks: chunks.length,
          source: sourceName,
          updatedAt: Date.now(),
        });
      }

      // Yield briefly between chunks on mobile so Safari's UI, Metal GPU, and GC stay healthy
      if (mobile && i + 1 < chunks.length) {
        await new Promise((r) => setTimeout(r, 40));
      }
    }

    const elapsedMs = performance.now() - startedAt;
    const fullText = segments.map((s) => s.text).filter(Boolean).join(" ").trim();
    const realtimeFactor = elapsedMs > 0 ? durationSec / (elapsedMs / 1000) : 0;
    const cues = buildSubtitleCues(segments, pcm);

    setTranscriptText(fullText || "(No speech detected)");
    setSubtitles(cues);

    const badges = [];
    if (detectedLanguage) {
      badges.push({
        text: LANGUAGE_NAMES[detectedLanguage] || detectedLanguage,
        cls: "accent",
      });
    }
    badges.push({ text: state.mode === "clean" ? "Clean" : "Verbatim" });
    const wc = countWords(fullText);
    if (wc > 0) {
      badges.push({ text: `${wc.toLocaleString()} ${wc === 1 ? "word" : "words"}` });
    }
    if (realtimeFactor > 0) {
      badges.push({
        text: `${realtimeFactor.toFixed(1)}× realtime · ${(elapsedMs / 1000).toFixed(2)}s`,
        cls: "ok",
      });
    }
    if (state.abortRequested) {
      badges.push({ text: "Stopped early" });
    }
    renderBadges(badges);

    if (fullText && !state.abortRequested) {
      clearDraft();
      saveHistoryItem({
        text: fullText,
        cues,
        language: detectedLanguage,
        durationSec,
        source: sourceName,
        createdAt: Date.now(),
      });
    }
  } catch (err) {
    showError(`Transcription failed: ${err?.message || err}`);
  } finally {
    state.transcribing = false;
    els.cancelBtn.classList.add("hidden");
    els.transcribeStatus.classList.add("hidden");
    els.retranscribeBtn.disabled = false;
    els.sampleBtn.disabled = false;
    if (isMobileDevice()) {
      // Immediately reclaim ~400+ MB of WebGPU + WASM memory on iPhone so audio playback,
      // subtitle scrubbing, and starting a new transcription never hit Safari's Jetsam limit.
      await releaseModelOnMobileIdle();
    } else if (state.modelLoaded) {
      const label = `${state.activeDevice === "webgpu" ? "WebGPU" : "WASM"} · ${state.activePrecision}`;
      setStatusPill("ready", label);
    }
    if (!state.recording) {
      await releaseWakeLock();
    }
  }
}

// --- Recording ---

async function toggleRecording() {
  if (state.transcribing) return;
  clearError();

  if (state.recording) {
    state.recording = false;
    els.recordBtn.classList.remove("recording");
    els.recordBtn.setAttribute("aria-label", "Start recording");
    els.captureHint.textContent = "Processing recorded audio…";
    if (state.timerInterval) {
      clearInterval(state.timerInterval);
      state.timerInterval = null;
    }

    try {
      const rec = await state.recorder.stop();
      state.recorder = null;
      if (!rec || rec.durationSec < 0.15) {
        els.captureHint.textContent = "Recording was too short. Tap record and speak clearly.";
        await releaseWakeLock();
        return;
      }
      setCurrentAudio({
        pcm: rec.pcm,
        name: `Voice Recording (${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })})`,
        durationSec: rec.durationSec,
        blob: rec.wavBlob,
      });
      els.captureHint.textContent = "Tap record, pick a Voice Memo or audio file, or drop audio here.";
      await runTranscription(rec.pcm, "Microphone");
    } catch (err) {
      showError(`Recording error: ${err?.message || err}`);
      await releaseWakeLock();
    }
    return;
  }

  // Stop any playing preview and free GPU memory on mobile before opening mic
  els.audioPlayer.pause();
  stopPlaybackLoop();
  await releaseModelOnMobileIdle();

  state.waveBars = new Array(72).fill(0.05);
  drawWaveform(state.waveBars, { recording: true, force: true });

  const recorder = new MicRecorder({
    onLevel: (level) => {
      state.waveBars.shift();
      state.waveBars.push(Math.max(0.06, level));
      drawWaveform(state.waveBars, { recording: true });
    },
  });

  try {
    await recorder.start();
    state.recorder = recorder;
    state.recording = true;
    els.visualizerWrap.classList.remove("seekable");
    els.recordBtn.classList.add("recording");
    els.recordBtn.setAttribute("aria-label", "Stop recording");
    els.recordTimer.textContent = "00:00";
    els.recordTimer.classList.add("recording");
    els.captureHint.textContent = "Recording… tap the red square when finished.";
    await acquireWakeLock();

    state.timerInterval = setInterval(() => {
      if (state.recorder) {
        els.recordTimer.textContent = formatTime(state.recorder.getElapsedSec());
      }
    }, 200);
  } catch (err) {
    showError(err?.message || String(err));
    drawWaveform(state.waveBars, { recording: false, progress: state.playbackProgress });
  }
}

// --- File Upload & Sample ---

async function handleAudioFile(file) {
  if (!file || state.recording || state.transcribing) return;
  clearError();
  els.captureHint.textContent = `Decoding ${file.name}…`;

  // Free previous audio & mobile GPU model BEFORE decoding the new file so RAM never spikes
  els.audioPlayer.pause();
  stopPlaybackLoop();
  if (state.currentAudio) {
    if (state.currentAudio.url) URL.revokeObjectURL(state.currentAudio.url);
    state.currentAudio = null;
  }
  await releaseModelOnMobileIdle();

  try {
    const arrayBuffer = await file.arrayBuffer();
    const decoded = await decodeAudioFile(arrayBuffer);
    // Pass the original compressed File to the audio player directly (avoids allocating
    // a 50+ MB uncompressed WAV copy in iPhone RAM).
    setCurrentAudio({
      pcm: decoded.pcm,
      name: file.name,
      durationSec: decoded.durationSec,
      blob: file,
    });
    els.captureHint.textContent = "Tap record, pick a Voice Memo or audio file, or drop audio here.";
    await runTranscription(decoded.pcm, file.name);
  } catch (err) {
    els.captureHint.textContent = "Tap record, pick a Voice Memo or audio file, or drop audio here.";
    showError(`Could not decode audio file: ${err?.message || err}`);
  }
}

async function handleTrySample() {
  if (state.recording || state.transcribing) return;
  clearError();
  els.sampleBtn.disabled = true;
  els.captureHint.textContent = "Fetching official Cohere sample clip…";

  els.audioPlayer.pause();
  stopPlaybackLoop();
  await releaseModelOnMobileIdle();

  try {
    const res = await fetch(SAMPLE_AUDIO_URL, { mode: "cors", credentials: "omit" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const arrayBuffer = await res.arrayBuffer();
    const decoded = await decodeAudioFile(arrayBuffer);
    setCurrentAudio({
      pcm: decoded.pcm,
      name: "Cohere Test Clip (English)",
      durationSec: decoded.durationSec,
      blob: new Blob([arrayBuffer], { type: "audio/wav" }),
    });
    els.captureHint.textContent = "Tap record, pick a Voice Memo or audio file, or drop audio here.";
    await runTranscription(decoded.pcm, "Sample Clip");
  } catch (err) {
    els.captureHint.textContent = "Tap record, pick a Voice Memo or audio file, or drop audio here.";
    showError(`Could not load sample audio: ${err?.message || err}`);
  } finally {
    els.sampleBtn.disabled = false;
  }
}

// --- Mobile Double-Tap Zoom Guard ---

function installMobileTouchGuard() {
  // CSS `touch-action: manipulation` handles modern iOS/Android; this lightweight fallback
  // prevents double-tap zoom on older iOS WebKit while keeping text selection inside transcripts.
  let lastTouchEnd = 0;
  document.addEventListener(
    "touchend",
    (ev) => {
      if (ev.target?.closest?.("#transcriptOutput")) return;
      const now = Date.now();
      if (now - lastTouchEnd <= 300) {
        ev.preventDefault();
      }
      lastTouchEnd = now;
    },
    { passive: false }
  );
}

// --- Event Wiring & Init ---

function initControls() {
  loadPrefs();
  initCustomPlayer();
  installMobileTouchGuard();

  // Languages
  els.languageSelect.innerHTML = "";
  for (const lang of LANGUAGES) {
    const opt = document.createElement("option");
    opt.value = lang.code;
    opt.textContent = lang.label;
    els.languageSelect.appendChild(opt);
  }
  els.languageSelect.value = state.language;
  els.languageSelect.addEventListener("change", () => {
    state.language = els.languageSelect.value;
    savePrefs();
  });

  // Clean / Verbatim mode
  const syncModeUi = () => {
    for (const btn of els.modeButtons) {
      const active = btn.dataset.mode === state.mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-checked", String(active));
    }
  };
  syncModeUi();
  for (const btn of els.modeButtons) {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      syncModeUi();
      savePrefs();
    });
  }

  // Backend preference
  els.backendSelect.value = state.preferredDevice;
  els.backendSelect.addEventListener("change", async () => {
    state.preferredDevice = els.backendSelect.value;
    savePrefs();
    if (state.modelLoaded) {
      state.modelLoaded = false;
      els.modelCard.classList.remove("hidden");
      els.loadModelBtn.disabled = false;
      await engine.dispose();
    }
    await refreshDiagnostics();
  });

  // Header quick buttons
  els.infoJumpBtn.addEventListener("click", () => {
    els.aboutPanel.open = true;
    els.aboutPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  els.statusPill.addEventListener("click", () => {
    els.enginePanel.open = !els.enginePanel.open;
    els.statusPill.setAttribute("aria-expanded", String(els.enginePanel.open));
    if (els.enginePanel.open) {
      els.enginePanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });

  els.loadModelBtn.addEventListener("click", () => {
    ensureModelLoaded().catch(() => {});
  });

  els.reloadModelBtn.addEventListener("click", async () => {
    if (state.transcribing || state.modelLoading) return;
    state.modelLoaded = false;
    await engine.dispose();
    els.modelCard.classList.remove("hidden");
    els.loadModelBtn.disabled = false;
    await ensureModelLoaded().catch(() => {});
  });

  els.clearCacheBtn.addEventListener("click", async () => {
    if (state.modelLoading || state.transcribing) return;
    await engine.dispose();
    state.modelLoaded = false;
    await clearModelCache();
    els.modelCard.classList.remove("hidden");
    els.progressWrap.classList.add("hidden");
    els.loadModelBtn.disabled = false;
    await refreshDiagnostics();
  });

  els.dismissErrorBtn.addEventListener("click", clearError);
  els.recordBtn.addEventListener("click", toggleRecording);
  els.sampleBtn.addEventListener("click", handleTrySample);

  els.audioFileInput.addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    ev.target.value = "";
    if (file) handleAudioFile(file);
  });

  // Drag & Drop support
  const dz = els.dropZone;
  dz.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dz.classList.add("drag-over");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
  dz.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dz.classList.remove("drag-over");
    const file = ev.dataTransfer?.files?.[0];
    if (file) handleAudioFile(file);
  });

  els.retranscribeBtn.addEventListener("click", () => {
    if (state.currentAudio) {
      runTranscription(state.currentAudio.pcm, state.currentAudio.name);
    }
  });

  els.cancelBtn.addEventListener("click", () => {
    state.abortRequested = true;
    engine.abort().catch(() => {});
    els.transcribeStatusText.textContent = "Stopping…";
  });

  els.copyBtn.addEventListener("click", () => {
    copyTextToClipboard(state.currentTranscript, els.copyBtn);
  });

  els.downloadTxtBtn.addEventListener("click", () => {
    if (!state.currentTranscript) return;
    downloadFile(
      state.currentTranscript + "\n",
      `${getExportBaseName()}.txt`,
      "text/plain;charset=utf-8"
    );
  });

  const handleDownloadSrt = () => {
    if (!state.cues.length) return;
    // Prefix UTF-8 BOM so Windows/Excel/video editors display Arabic SRT cleanly
    downloadFile(
      "\uFEFF" + formatSrt(state.cues),
      `${getExportBaseName()}.srt`,
      "application/x-subrip;charset=utf-8"
    );
  };

  const handleDownloadVtt = () => {
    if (!state.cues.length) return;
    downloadFile(
      formatVtt(state.cues),
      `${getExportBaseName()}.vtt`,
      "text/vtt;charset=utf-8"
    );
  };

  els.downloadSrtBtn.addEventListener("click", handleDownloadSrt);
  els.subDownloadSrtBtn.addEventListener("click", handleDownloadSrt);
  els.downloadVttBtn.addEventListener("click", handleDownloadVtt);
  els.subDownloadVttBtn.addEventListener("click", handleDownloadVtt);

  els.tabTextBtn.addEventListener("click", () => setTranscriptView("text"));
  els.tabSubtitlesBtn.addEventListener("click", () => setTranscriptView("subtitles"));

  els.stagePlayBtn.addEventListener("click", () => els.playPauseBtn.click());
  els.stagePrevBtn.addEventListener("click", () => stepSubtitleCue(-1));
  els.stageNextBtn.addEventListener("click", () => stepSubtitleCue(1));

  els.autoScrollBtn.addEventListener("click", () => {
    state.autoScrollCues = !state.autoScrollCues;
    els.autoScrollBtn.classList.toggle("active", state.autoScrollCues);
    els.autoScrollBtn.setAttribute("aria-pressed", String(state.autoScrollCues));
  });

  els.clearTranscriptBtn.addEventListener("click", () => {
    clearDraft();
    setTranscriptText("");
    setSubtitles([]);
    renderBadges([]);
  });

  els.clearHistoryBtn.addEventListener("click", () => {
    try {
      localStorage.removeItem(HISTORY_KEY);
    } catch {}
    renderHistory();
  });

  window.addEventListener("resize", () => {
    measureWaveformCanvas();
    drawWaveform(state.waveBars, {
      recording: state.recording,
      progress: state.playbackProgress,
      force: true,
    });
  });

  measureWaveformCanvas();
  drawWaveform(state.waveBars, { recording: false, progress: 0, force: true });
  renderHistory();
  restoreDraftIfPresent();
}

async function boot() {
  initControls();
  try {
    await refreshDiagnostics();
  } catch (err) {
    setStatusPill("error", "Error");
    showError(`Initialization failed: ${err?.message || err}`);
  }
}

boot();
