// On-device model storage using OPFS (Origin Private File System) with Cache API fallback.
// Streams large weight files directly to disk via FileSystemSyncAccessHandle (using a tiny
// helper worker when running on the main thread, such as iOS Safari WebGPU) so downloading
// 200+ MB files never spikes JS RAM on iPhone.

const OPFS_DIR_NAME = "cohere-transcribe-nano-v1";
const CACHE_API_NAME = "cohere-transcribe-nano-v1";

async function getOpfsDir() {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) {
    return null;
  }
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(OPFS_DIR_NAME, { create: true });
  } catch {
    return null;
  }
}

function sanitizeKey(key) {
  return key.replace(/[^a-zA-Z0-9._-]/g, "_");
}

function isDedicatedWorker() {
  return (
    typeof WorkerGlobalScope !== "undefined" &&
    typeof self !== "undefined" &&
    self instanceof WorkerGlobalScope
  );
}

/**
 * Verify an OPFS file is complete (either matches its .ok marker or expectedSize).
 */
async function getVerifiedOpfsFile(dir, safe, expectedSize = null) {
  try {
    const fh = await dir.getFileHandle(safe);
    const file = await fh.getFile();
    if (file.size <= 0) return null;

    // Check .ok integrity marker if present
    try {
      const okFh = await dir.getFileHandle(`${safe}.ok`);
      const okSize = Number((await (await okFh.getFile()).text()).trim());
      if (okSize > 0 && file.size !== okSize) {
        return null;
      }
    } catch {
      // Backwards compatibility with files written before .ok marker existed:
      // require exact expectedSize match if provided.
      if (expectedSize != null && file.size !== expectedSize) {
        return null;
      }
    }

    if (expectedSize != null && file.size !== expectedSize) {
      return null;
    }
    return file;
  } catch {
    return null;
  }
}

/**
 * Check if a file key is already stored locally (without loading it into RAM).
 */
export async function hasCachedFile(key, expectedSize = null) {
  const safe = sanitizeKey(key);
  const dir = await getOpfsDir();
  if (dir) {
    const file = await getVerifiedOpfsFile(dir, safe, expectedSize);
    if (file) return true;
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_API_NAME);
      const res = await cache.match(new Request(`https://local.cache/${safe}`));
      if (!res) return false;
      if (expectedSize != null) {
        const len = Number(res.headers.get("content-length") || 0);
        if (len && len !== expectedSize) return false;
      }
      return true;
    } catch {
      return false;
    }
  }
  return false;
}

/**
 * Read a cached file into a Uint8Array, or return null if missing/incomplete.
 */
async function readCachedFile(key, expectedSize = null) {
  const safe = sanitizeKey(key);
  const dir = await getOpfsDir();
  if (dir) {
    const file = await getVerifiedOpfsFile(dir, safe, expectedSize);
    if (file) {
      const buf = new Uint8Array(await file.arrayBuffer());
      return { data: buf, source: "opfs" };
    }
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_API_NAME);
      const res = await cache.match(new Request(`https://local.cache/${safe}`));
      if (res) {
        const buf = new Uint8Array(await res.arrayBuffer());
        if (expectedSize != null && buf.byteLength !== expectedSize) {
          await cache.delete(new Request(`https://local.cache/${safe}`)).catch(() => {});
          return null;
        }
        return { data: buf, source: "cache" };
      }
    } catch {
      // Ignore cache read error
    }
  }

  return null;
}

/**
 * Stream a download directly into OPFS using the dedicated OPFS helper worker (when on main thread).
 */
function streamToOpfsViaHelperWorker(url, safeName, expectedSize, onProgress) {
  if (typeof Worker === "undefined" || isDedicatedWorker()) {
    return Promise.resolve(false);
  }
  return new Promise((resolve) => {
    let worker;
    try {
      worker = new Worker(new URL("./opfs-worker.js", import.meta.url), {
        type: "module",
      });
    } catch {
      resolve(false);
      return;
    }

    const id = 1;
    const cleanup = (ok) => {
      try { worker.terminate(); } catch {}
      resolve(ok);
    };

    worker.onmessage = (ev) => {
      const msg = ev.data;
      if (msg.event === "progress") {
        onProgress?.(msg.loaded, msg.total);
        return;
      }
      cleanup(Boolean(msg.ok));
    };

    worker.onerror = () => cleanup(false);
    worker.postMessage({ id, url, safeName, expectedSize });
  });
}

/**
 * Stream a Response body straight into OPFS directly (when inside a Worker, or via createWritable).
 */
async function streamResponseToOpfsDirect(dir, safe, response, expectedSize, onProgress) {
  const total = expectedSize || Number(response.headers.get("content-length") || 0);
  const reader = response.body?.getReader?.();
  if (!reader) return false;

  let fh;
  try {
    fh = await dir.getFileHandle(safe, { create: true });
    await dir.removeEntry(`${safe}.ok`).catch(() => {});
  } catch {
    return false;
  }

  // Path 1: Worker synchronous access handle (works in Safari Web Workers with <1 MB RAM)
  if (typeof fh.createSyncAccessHandle === "function") {
    let handle = null;
    let okHandle = null;
    try {
      handle = await fh.createSyncAccessHandle();
      handle.truncate(0);
      let loaded = 0;
      let lastReport = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        handle.write(value, { at: loaded });
        loaded += value.byteLength;
        const now = performance.now();
        if (now - lastReport > 100 || loaded >= total) {
          lastReport = now;
          onProgress?.(loaded, total || loaded);
        }
      }
      handle.flush();
      handle.close();
      handle = null;

      const okFh = await dir.getFileHandle(`${safe}.ok`, { create: true });
      okHandle = await okFh.createSyncAccessHandle();
      const marker = new TextEncoder().encode(String(loaded));
      okHandle.truncate(0);
      okHandle.write(marker, { at: 0 });
      okHandle.flush();
      okHandle.close();
      okHandle = null;
      return true;
    } catch {
      try { handle?.close(); } catch {}
      try { okHandle?.close(); } catch {}
      await dir.removeEntry(safe).catch(() => {});
      return false;
    }
  }

  // Path 2: createWritable (Chrome/Edge/Safari 18+)
  if (typeof fh.createWritable === "function") {
    let writable = null;
    try {
      writable = await fh.createWritable();
      let loaded = 0;
      let lastReport = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        await writable.write(value);
        loaded += value.byteLength;
        const now = performance.now();
        if (now - lastReport > 100 || loaded >= total) {
          lastReport = now;
          onProgress?.(loaded, total || loaded);
        }
      }
      await writable.close();
      writable = null;

      const okFh = await dir.getFileHandle(`${safe}.ok`, { create: true });
      const okW = await okFh.createWritable();
      await okW.write(String(loaded));
      await okW.close();
      return true;
    } catch {
      try { await writable?.abort(); } catch {}
      await dir.removeEntry(safe).catch(() => {});
      return false;
    }
  }

  return false;
}

async function fetchIntoMemoryAndCache(url, safe, expectedSize, onProgress) {
  const response = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!response.ok) {
    throw new Error(`Download failed (${response.status}) for ${url}`);
  }
  const total = expectedSize || Number(response.headers.get("content-length") || 0);
  let bytes;
  if (response.body?.getReader) {
    const reader = response.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, total || loaded);
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
    onProgress?.(bytes.byteLength, total || bytes.byteLength);
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_API_NAME);
      await cache.put(
        new Request(`https://local.cache/${safe}`),
        new Response(bytes, {
          headers: {
            "content-type": "application/octet-stream",
            "content-length": String(bytes.byteLength),
          },
        })
      );
    } catch {
      // Quota exceeded or private browsing — keep going in memory
    }
  }

  return { data: bytes, source: "network" };
}

/**
 * Download and store a file on disk without returning its bytes (keeps JS RAM minimal on iPhone).
 */
export async function ensureCachedOnDisk(url, key, { expectedSize = null, onProgress } = {}) {
  if (await hasCachedFile(key, expectedSize)) {
    onProgress?.(expectedSize || 1, expectedSize || 1);
    return "cache";
  }

  const safe = sanitizeKey(key);
  const dir = await getOpfsDir();

  // On the main thread (e.g. iOS Safari WebGPU), delegate streaming write to opfs-worker.js
  // so createSyncAccessHandle writes chunks directly to disk with < 1 MB JS RAM!
  if (dir && !isDedicatedWorker()) {
    const ok = await streamToOpfsViaHelperWorker(url, safe, expectedSize, onProgress);
    if (ok) return "network";
  }

  // Inside a Worker (or if helper worker unavailable), stream directly to OPFS
  if (dir) {
    const response = await fetch(url, { mode: "cors", credentials: "omit" });
    if (!response.ok) {
      throw new Error(`Download failed (${response.status}) for ${url}`);
    }
    const ok = await streamResponseToOpfsDirect(dir, safe, response, expectedSize, onProgress);
    if (ok) return "network";
  }

  // Final fallback: memory + Cache API
  await fetchIntoMemoryAndCache(url, safe, expectedSize, onProgress);
  return "network";
}

/**
 * Read a file from OPFS / Cache API, downloading first if absent.
 */
export async function fetchWithCache(url, key, { expectedSize = null, onProgress } = {}) {
  const cached = await readCachedFile(key, expectedSize);
  if (cached) {
    const size = cached.data.byteLength;
    onProgress?.(size, expectedSize || size);
    return cached;
  }

  await ensureCachedOnDisk(url, key, { expectedSize, onProgress });
  const afterDownload = await readCachedFile(key, expectedSize);
  if (afterDownload) {
    return { data: afterDownload.data, source: "network" };
  }

  // Private browsing / zero storage quota fallback
  return fetchIntoMemoryAndCache(url, sanitizeKey(key), expectedSize, onProgress);
}

/**
 * Inspect total cached bytes and file count in OPFS + Cache API.
 */
export async function getCacheStats() {
  let bytes = 0;
  let files = 0;
  const seen = new Set();

  const dir = await getOpfsDir();
  if (dir) {
    try {
      for await (const [name, handle] of dir.entries()) {
        if (handle.kind === "file" && !name.endsWith(".part") && !name.endsWith(".ok")) {
          const f = await handle.getFile();
          bytes += f.size;
          files += 1;
          seen.add(name);
        }
      }
    } catch {}
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_API_NAME);
      const keys = await cache.keys();
      for (const req of keys) {
        const name = req.url.split("/").pop();
        if (seen.has(name)) continue;
        const res = await cache.match(req);
        if (res) {
          const len = Number(res.headers.get("content-length") || 0);
          bytes += len;
          files += 1;
        }
      }
    } catch {}
  }

  return { bytes, files };
}

/**
 * Remove stale cached files that are no longer in the active set.
 */
export async function pruneCache(validKeys) {
  const validSafe = new Set();
  for (const k of validKeys) {
    const s = sanitizeKey(k);
    validSafe.add(s);
    validSafe.add(`${s}.ok`);
  }

  const dir = await getOpfsDir();
  if (dir) {
    try {
      for await (const [name] of dir.entries()) {
        if (!validSafe.has(name)) {
          await dir.removeEntry(name).catch(() => {});
        }
      }
    } catch {}
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_API_NAME);
      for (const req of await cache.keys()) {
        const name = req.url.split("/").pop();
        if (!validSafe.has(name)) {
          await cache.delete(req).catch(() => {});
        }
      }
    } catch {}
  }
}

/**
 * Delete all cached model weights from the device.
 */
export async function clearModelCache() {
  const dir = await getOpfsDir();
  if (dir) {
    try {
      const root = await navigator.storage.getDirectory();
      await root.removeEntry(OPFS_DIR_NAME, { recursive: true });
    } catch {
      try {
        for await (const [name] of dir.entries()) {
          await dir.removeEntry(name).catch(() => {});
        }
      } catch {}
    }
  }

  if (typeof caches !== "undefined") {
    try {
      await caches.delete(CACHE_API_NAME);
    } catch {}
  }
}
