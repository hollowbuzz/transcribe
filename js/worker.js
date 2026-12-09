// Dedicated Web Worker hosting CohereTranscribeEngine so transcription never blocks the UI.

import { CohereTranscribeEngine, probeCapabilities } from "./engine.js";

const engine = new CohereTranscribeEngine();

self.onmessage = async (event) => {
  const { id, type, payload } = event.data;

  try {
    switch (type) {
      case "probe": {
        const caps = await probeCapabilities();
        self.postMessage({ id, ok: true, result: caps });
        break;
      }

      case "checkCached": {
        const result = await engine.checkCached(payload?.preferredDevice);
        self.postMessage({ id, ok: true, result });
        break;
      }

      case "load": {
        const result = await engine.load({
          preferredDevice: payload?.preferredDevice || "auto",
          onProgress: (info) => {
            self.postMessage({ id, event: "loadProgress", data: info });
          },
        });
        self.postMessage({ id, ok: true, result });
        break;
      }

      case "transcribe": {
        const audio = new Float32Array(payload.audioBuffer);
        const result = await engine.transcribe(audio, {
          language: payload.language || "",
          mode: payload.mode || "clean",
          onProgress: (info) => {
            self.postMessage({ id, event: "transcribeProgress", data: info });
          },
          onPartial: (info) => {
            self.postMessage({ id, event: "partial", data: info });
          },
        });
        self.postMessage({ id, ok: true, result });
        break;
      }

      case "transcribeChunk": {
        const audio = new Float32Array(payload.audioBuffer);
        const result = await engine.transcribeChunk(audio, {
          language: payload.language || "",
          mode: payload.mode || "clean",
          onToken: (info) => {
            self.postMessage({ id, event: "token", data: info });
          },
        });
        self.postMessage({ id, ok: true, result });
        break;
      }

      case "resetAbort": {
        engine.resetAbort();
        self.postMessage({ id, ok: true, result: true });
        break;
      }

      case "abort": {
        engine.abort();
        self.postMessage({ id, ok: true, result: true });
        break;
      }

      case "dispose": {
        await engine.dispose();
        self.postMessage({ id, ok: true, result: true });
        break;
      }

      default:
        throw new Error(`Unknown worker message type: ${type}`);
    }
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err?.message || String(err),
    });
  }
};
