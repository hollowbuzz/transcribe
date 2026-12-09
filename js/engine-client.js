// Transparent engine client: runs CohereTranscribeEngine inside a Web Worker when possible,
// and falls back to the main thread if Safari/WebKit exposes WebGPU on window but not inside Workers.

import { CohereTranscribeEngine, probeCapabilities } from "./engine.js";

export class EngineClient {
  constructor() {
    this.worker = null;
    this.localEngine = null;
    this.mode = "worker"; // "worker" | "main"
    this.nextId = 1;
    this.pending = new Map();
    this.readyPromise = null;
  }

  async init() {
    if (this.readyPromise) return this.readyPromise;
    this.readyPromise = this._selectHost();
    return this.readyPromise;
  }

  async _selectHost() {
    const mainCaps = await probeCapabilities();

    // Try spawning an ES module worker first
    if (typeof Worker !== "undefined") {
      try {
        const worker = new Worker(new URL("./worker.js", import.meta.url), {
          type: "module",
        });
        this._attachWorker(worker);
        const workerCaps = await this._callWorker("probe", {}, {});

        // If main thread has WebGPU but worker doesn't (Safari quirk), prefer main thread for WebGPU speed
        if (mainCaps.hasWebGpu && !workerCaps.hasWebGpu) {
          worker.terminate();
          this.worker = null;
          this.localEngine = new CohereTranscribeEngine();
          this.mode = "main";
          return { mode: "main", caps: mainCaps };
        }

        this.mode = "worker";
        return { mode: "worker", caps: workerCaps };
      } catch (err) {
        console.warn("Module Worker unavailable, running engine on main thread:", err);
      }
    }

    this.localEngine = new CohereTranscribeEngine();
    this.mode = "main";
    return { mode: "main", caps: mainCaps };
  }

  _attachWorker(worker) {
    this.worker = worker;
    worker.onmessage = (event) => {
      const msg = event.data;
      const entry = this.pending.get(msg.id);
      if (!entry) return;

      if (msg.event) {
        entry.handlers?.[msg.event]?.(msg.data);
        return;
      }

      this.pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        entry.reject(new Error(msg.error || "Worker error"));
      }
    };

    worker.onerror = (err) => {
      const error = new Error(err?.message || "Inference worker crashed (possibly out of memory).");
      for (const [, entry] of this.pending) {
        entry.reject(error);
      }
      this.pending.clear();
    };
  }

  _callWorker(type, payload, handlers = {}, transfer = []) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject, handlers });
      this.worker.postMessage({ id, type, payload }, transfer);
    });
  }

  async checkCached(preferredDevice = "auto") {
    await this.init();
    if (this.mode === "worker") {
      return this._callWorker("checkCached", { preferredDevice });
    }
    return this.localEngine.checkCached(preferredDevice);
  }

  async load({ preferredDevice = "auto", onProgress } = {}) {
    await this.init();
    if (this.mode === "worker") {
      return this._callWorker(
        "load",
        { preferredDevice },
        { loadProgress: onProgress }
      );
    }
    return this.localEngine.load({ preferredDevice, onProgress });
  }

  async transcribe(audioFloat32, { language = "", mode = "clean", onProgress, onPartial } = {}) {
    await this.init();
    if (this.mode === "worker") {
      // Copy buffer before transferring so UI retains its own audio copy for playback
      const copy = new Float32Array(audioFloat32);
      return this._callWorker(
        "transcribe",
        { audioBuffer: copy.buffer, language, mode },
        { transcribeProgress: onProgress, partial: onPartial },
        [copy.buffer]
      );
    }
    return this.localEngine.transcribe(audioFloat32, {
      language,
      mode,
      onProgress,
      onPartial,
    });
  }

  async transcribeChunk(chunkFloat32, { language = "", mode = "clean", onToken } = {}) {
    await this.init();
    if (this.mode === "worker") {
      // Copy ONLY this single chunk (~1.3 MB) instead of the entire audio file
      const copy = new Float32Array(chunkFloat32);
      return this._callWorker(
        "transcribeChunk",
        { audioBuffer: copy.buffer, language, mode },
        { token: onToken },
        [copy.buffer]
      );
    }
    return this.localEngine.transcribeChunk(chunkFloat32, {
      language,
      mode,
      onToken,
    });
  }

  async resetAbort() {
    if (!this.readyPromise) return;
    await this.init();
    if (this.mode === "worker") {
      return this._callWorker("resetAbort", {});
    }
    this.localEngine.resetAbort();
  }

  async abort() {
    if (!this.readyPromise) return;
    await this.init();
    if (this.mode === "worker") {
      return this._callWorker("abort", {});
    }
    this.localEngine.abort();
  }

  async dispose() {
    if (!this.readyPromise) return;
    await this.init();
    if (this.mode === "worker" && this.worker) {
      try {
        await this._callWorker("dispose", {});
      } catch {}
      // Terminating the worker also releases ONNX Runtime's WASM linear memory heap (~85+ MB),
      // which WebAssembly otherwise never shrinks on iOS Safari.
      this.worker.terminate();
      this.worker = null;
      this.pending.clear();
      this.readyPromise = null;
      return;
    }
    if (this.localEngine) {
      await this.localEngine.dispose();
    }
  }
}
