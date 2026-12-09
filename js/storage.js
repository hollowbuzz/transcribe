// On-device model storage using OPFS (Origin Private File System) with Cache API fallback.
// Streams large weight files directly to disk in chunks to avoid holding multiple 200+ MB
// buffers in JS RAM on iPhone / iOS Safari.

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

/**
 * Check if a file key is already stored locally (without loading it into RAM).
 */
export async function hasCachedFile(key, expectedSize = null) {
  const safe = sanitizeKey(key);
  const dir = await getOpfsDir();
  if (dir) {
    try {
      const fh = await dir.getFileHandle(safe);
      const file = await fh.getFile();
      if (expectedSize != null && file.size !== expectedSize) return false;
      return file.size > 0;
    } catch {
      // Fall through to Cache API check
    }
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
    try {
      const fh = await dir.getFileHandle(safe);
      const file = await fh.getFile();
      if (expectedSize != null && file.size !== expectedSize) {
        await dir.removeEntry(safe).catch(() => {});
        return null;
      }
      const buf = new Uint8Array(await file.arrayBuffer());
      return { data: buf, source: "opfs" };
    } catch {
      // Not in OPFS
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
 * Stream a Response body straight into OPFS using either createSyncAccessHandle (fast, works in
 * Safari Web Workers) or createWritable (Chrome/Edge/modern Safari). Returns true on success.
 */
async function streamResponseToOpfs(dir, safe, response, expectedSize, onProgress) {
  const tempName = `${safe}.part`;
  let fh;
  try {
    fh = await dir.getFileHandle(tempName, { create: true });
  } catch {
    return false;
  }

  const total = expectedSize || Number(response.headers.get("content-length") || 0);
  const reader = response.body?.getReader?.();
  if (!reader) return false;

  // Path 1: Worker synchronous access handle (best on iOS Safari Workers)
  if (typeof fh.createSyncAccessHandle === "function") {
    let handle = null;
    try {
      handle = await fh.createSyncAccessHandle();
      handle.truncate(0);
      let loaded = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        handle.write(value, { at: loaded });
        loaded += value.byteLength;
        onProgress?.(loaded, total || loaded);
      }
      handle.flush();
      handle.close();
      handle = null;

      // Move/rename temp file to final name
      if (typeof fh.move === "function") {
        await fh.move(safe);
      } else {
        // Fallback: copy via final handle if .move() is absent
        const finalFh = await dir.getFileHandle(safe, { create: true });
        const finalHandle = await finalFh.createSyncAccessHandle();
        const file = await fh.getFile();
        const data = new Uint8Array(await file.arrayBuffer());
        finalHandle.truncate(0);
        finalHandle.write(data, { at: 0 });
        finalHandle.flush();
        finalHandle.close();
        await dir.removeEntry(tempName).catch(() => {});
      }
      return true;
    } catch {
      try {
        handle?.close();
      } catch {}
      await dir.removeEntry(tempName).catch(() => {});
      return false;
    }
  }

  // Path 2: createWritable (Chrome/Edge/Safari 17.4+ main thread & workers)
  if (typeof fh.createWritable === "function") {
    let writable = null;
    try {
      writable = await fh.createWritable();
      let loaded = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        await writable.write(value);
        loaded += value.byteLength;
        onProgress?.(loaded, total || loaded);
      }
      await writable.close();
      writable = null;

      if (typeof fh.move === "function") {
        await fh.move(safe);
      } else {
        const finalFh = await dir.getFileHandle(safe, { create: true });
        const finalW = await finalFh.createWritable();
        await finalW.write(await fh.getFile());
        await finalW.close();
        await dir.removeEntry(tempName).catch(() => {});
      }
      return true;
    } catch {
      try {
        await writable?.abort();
      } catch {}
      await dir.removeEntry(tempName).catch(() => {});
      return false;
    }
  }

  await dir.removeEntry(tempName).catch(() => {});
  return false;
}

/**
 * Download a file with streaming progress, save to OPFS or Cache API, and return its bytes.
 * If already cached, returns immediately from device storage.
 */
export async function fetchWithCache(url, key, { expectedSize = null, onProgress } = {}) {
  const cached = await readCachedFile(key, expectedSize);
  if (cached) {
    const size = cached.data.byteLength;
    onProgress?.(size, expectedSize || size);
    return cached;
  }

  const response = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!response.ok) {
    throw new Error(`Download failed (${response.status}) for ${url}`);
  }

  const total = expectedSize || Number(response.headers.get("content-length") || 0);
  const safe = sanitizeKey(key);
  const dir = await getOpfsDir();

  // Try streaming straight to OPFS so downloading doesn't spike JS RAM
  if (dir && response.body) {
    // Clone only if we don't know whether OPFS write will succeed? No — cloning a 213MB stream
    // buffers it in RAM! Instead test OPFS capability directly on the live stream; if it fails,
    // re-fetch once into memory.
    const streamed = await streamResponseToOpfs(dir, safe, response, total, onProgress);
    if (streamed) {
      const fromOpfs = await readCachedFile(key, expectedSize);
      if (fromOpfs) {
        return { data: fromOpfs.data, source: "network" };
      }
    }
    // OPFS streaming failed — retry fetch into memory + Cache API
    return fetchIntoMemoryAndCache(url, safe, expectedSize, onProgress);
  }

  return consumeResponseIntoMemoryAndCache(response, safe, total, onProgress);
}

async function fetchIntoMemoryAndCache(url, safe, expectedSize, onProgress) {
  const response = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!response.ok) {
    throw new Error(`Download failed (${response.status}) for ${url}`);
  }
  const total = expectedSize || Number(response.headers.get("content-length") || 0);
  return consumeResponseIntoMemoryAndCache(response, safe, total, onProgress);
}

async function consumeResponseIntoMemoryAndCache(response, safe, total, onProgress) {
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

  // Save in Cache API as fallback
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
 * Download and store a file on disk without returning its bytes (keeps RAM minimal during download phase).
 */
export async function ensureCachedOnDisk(url, key, { expectedSize = null, onProgress } = {}) {
  if (await hasCachedFile(key, expectedSize)) {
    onProgress?.(expectedSize || 1, expectedSize || 1);
    return "cache";
  }

  const response = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!response.ok) {
    throw new Error(`Download failed (${response.status}) for ${url}`);
  }

  const total = expectedSize || Number(response.headers.get("content-length") || 0);
  const safe = sanitizeKey(key);
  const dir = await getOpfsDir();

  if (dir && response.body) {
    const ok = await streamResponseToOpfs(dir, safe, response, total, onProgress);
    if (ok) return "network";
    // Fallback if OPFS write failed
    await fetchIntoMemoryAndCache(url, safe, total, onProgress);
    return "network";
  }

  await consumeResponseIntoMemoryAndCache(response, safe, total, onProgress);
  return "network";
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
        if (handle.kind === "file" && !name.endsWith(".part")) {
          const f = await handle.getFile();
          bytes += f.size;
          files += 1;
          seen.add(name);
        }
      }
    } catch {
      // Ignore iteration error
    }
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
    } catch {
      // Ignore
    }
  }

  return { bytes, files };
}

/**
 * Remove stale cached files that are no longer in the active set.
 */
export async function pruneCache(validKeys) {
  const validSafe = new Set([...validKeys].map(sanitizeKey));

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
