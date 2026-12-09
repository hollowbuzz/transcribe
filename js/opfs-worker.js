// Dedicated helper worker for streaming large model downloads directly into OPFS
// via FileSystemSyncAccessHandle (supported on iOS Safari since 15.2) using < 1 MB of RAM.

const OPFS_DIR_NAME = "cohere-transcribe-nano-v1";

self.onmessage = async (event) => {
  const { id, url, safeName, expectedSize } = event.data;
  let handle = null;
  let okHandle = null;

  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(OPFS_DIR_NAME, { create: true });

    const response = await fetch(url, { mode: "cors", credentials: "omit" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const reader = response.body?.getReader?.();
    if (!reader) {
      throw new Error("ReadableStream not supported");
    }

    const total = expectedSize || Number(response.headers.get("content-length") || 0);
    const fh = await dir.getFileHandle(safeName, { create: true });
    if (typeof fh.createSyncAccessHandle !== "function") {
      throw new Error("createSyncAccessHandle unavailable");
    }

    // Remove old .ok marker before overwriting
    await dir.removeEntry(`${safeName}.ok`).catch(() => {});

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
      if (now - lastReport > 120 || loaded >= total) {
        lastReport = now;
        self.postMessage({ id, event: "progress", loaded, total: total || loaded });
      }
    }

    handle.flush();
    handle.close();
    handle = null;

    // Write .ok integrity marker with final byte size
    const okFh = await dir.getFileHandle(`${safeName}.ok`, { create: true });
    okHandle = await okFh.createSyncAccessHandle();
    const markerBytes = new TextEncoder().encode(String(loaded));
    okHandle.truncate(0);
    okHandle.write(markerBytes, { at: 0 });
    okHandle.flush();
    okHandle.close();
    okHandle = null;

    self.postMessage({ id, ok: true, size: loaded });
  } catch (err) {
    try { handle?.close(); } catch {}
    try { okHandle?.close(); } catch {}
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};
