/**
 * Fast Web Stockfish 19 — Universal Auto-Detecting Web / Browser / Node ESM Wrapper
 *
 * Supports ALL devices — from 20-core workstations down to old phones & browsers without SIMD or WASM:
 *  - Full Stockfish 19 (nn-1a298aa575a0.nnue, 94 MB, exact bench 2497913):
 *      mt-relaxed | mt-simd | st-relaxed | st-simd | st-nosimd
 *  - Lite Stockfish 19 (nn-61e7af4bb97d.nnue, 1.1 MB, exact bench 2793281, ~32 MB RAM):
 *      lite-mt-relaxed | lite-mt-simd | lite-st-relaxed | lite-st-simd | lite-st-nosimd | lite-asm
 *  - Automatic device tiering (weak/mobile/low-RAM/saveData/no-SIMD/no-WASM -> Lite + graceful fallback)
 *  - Automatic OOM / instantiation fallback (Full -> Lite -> nosimd -> pure-JS asm)
 *  - Parallel WASM + external NNUE loading with IndexedDB persistent cache
 */

export const NNUE_FILENAME = 'nn-1a298aa575a0.nnue';
export const LITE_NNUE_FILENAME = 'nn-61e7af4bb97d.nnue';

export const VARIANTS = [
  'mt-relaxed',
  'mt-simd',
  'st-relaxed',
  'st-simd',
  'st-nosimd',
  'lite-mt-relaxed',
  'lite-mt-simd',
  'lite-st-relaxed',
  'lite-st-simd',
  'lite-st-nosimd',
  'lite-asm',
];

// Valid minimal WASM module using i32x4.relaxed_dot_i8x16_i7x16_add_s (0xfd 0x93 0x02)
const RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x08, 0x01, 0x60, 0x03, 0x7b, 0x7b, 0x7b, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0d, 0x01, 0x0b, 0x00,
  0x20, 0x00, 0x20, 0x01, 0x20, 0x02,
  0xfd, 0x93, 0x02,
  0x0b,
]);

// Valid minimal WASM module using v128.const (0xfd 0x0c)
const SIMD128_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x16, 0x01, 0x14, 0x00,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0x0b,
]);

// Valid minimal WASM module using memory.copy (bulk-memory) + i32.extend8_s (sign-ext)
const WASM_BULK_SIGNEXT_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
  0x03, 0x02, 0x01, 0x00,
  0x05, 0x03, 0x01, 0x00, 0x01,
  0x0a, 0x11, 0x01, 0x0f, 0x00,
  0x41, 0x00, 0x41, 0x00, 0x41, 0x00,
  0xfc, 0x0a, 0x00, 0x00,
  0x20, 0x00, 0xc0,
  0x0b,
]);

export function isLiteVariant(variant) {
  return String(variant || '').startsWith('lite-');
}

export function isSingleThreadedVariant(variant) {
  const v = String(variant || '');
  return v.startsWith('st-') || v.startsWith('lite-st-') || v === 'lite-asm';
}

export function getNnueFilenameForVariant(variant) {
  return isLiteVariant(variant) ? LITE_NNUE_FILENAME : NNUE_FILENAME;
}

export function detectCapabilities() {
  const wasm = typeof WebAssembly === 'object' && typeof WebAssembly.validate === 'function';
  const wasmBulkSignExt = wasm && WebAssembly.validate(WASM_BULK_SIGNEXT_PROBE);
  const simd = wasm && WebAssembly.validate(SIMD128_PROBE);
  const relaxedSimd = wasm && WebAssembly.validate(RELAXED_SIMD_PROBE);
  let threads = false;
  try {
    if (typeof SharedArrayBuffer !== 'undefined') {
      if (typeof crossOriginIsolated === 'undefined' || crossOriginIsolated) {
        new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
        threads = true;
      }
    }
  } catch {
    threads = false;
  }

  const nav = typeof navigator !== 'undefined' ? navigator : null;
  const cores = nav && nav.hardwareConcurrency ? nav.hardwareConcurrency : 1;
  const deviceMemory = nav && typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null;
  const conn = nav && nav.connection ? nav.connection : null;
  const saveData = Boolean(conn && conn.saveData);
  const effectiveType = conn && conn.effectiveType ? conn.effectiveType : null;
  const isMobile = Boolean(nav && /Android|iPhone|iPad|iPod|Mobile/i.test(nav.userAgent || ''));

  const slowNet = saveData || effectiveType === 'slow-2g' || effectiveType === '2g' || effectiveType === '3g';
  const lowRam = deviceMemory !== null && deviceMemory <= 2;
  const isLowEndDevice =
    !wasmBulkSignExt ||
    !simd ||
    lowRam ||
    slowNet ||
    cores <= 2 ||
    (isMobile && (deviceMemory === null || deviceMemory <= 4 || cores <= 4));

  const recommendedTier = isLowEndDevice ? 'lite' : 'full';
  const recommendedThreads = threads
    ? Math.max(1, Math.min(isLowEndDevice ? 2 : 8, Math.floor(cores / 2) || 1))
    : 1;
  const recommendedHash = isLowEndDevice ? 16 : 64;

  return {
    wasm,
    wasmBulkSignExt,
    simd,
    relaxedSimd,
    threads,
    cores,
    deviceMemory,
    saveData,
    effectiveType,
    isMobile,
    isLowEndDevice,
    recommendedTier,
    recommendedThreads,
    recommendedHash,
  };
}

/**
 * Select the best variant for the current device.
 *
 * @param {ReturnType<typeof detectCapabilities>} [caps]
 * @param {string} [preferred='auto'] Explicit variant name or 'auto'
 * @param {{ tier?: 'auto'|'full'|'lite' }} [opts]
 */
export function selectVariant(caps = detectCapabilities(), preferred = 'auto', opts = {}) {
  if (preferred && preferred !== 'auto') return preferred;

  const tier = opts.tier || 'auto';
  const useLite = tier === 'lite' || (tier === 'auto' && caps.isLowEndDevice);

  if (useLite) {
    if (caps.threads && caps.relaxedSimd) return 'lite-mt-relaxed';
    if (caps.threads && caps.simd) return 'lite-mt-simd';
    if (caps.relaxedSimd) return 'lite-st-relaxed';
    if (caps.simd) return 'lite-st-simd';
    if (caps.wasmBulkSignExt) return 'lite-st-nosimd';
    return 'lite-asm';
  }

  // Full tier (gracefully falls back to lite-asm if WASM bulk-memory/sign-ext unavailable)
  if (caps.threads && caps.relaxedSimd) return 'mt-relaxed';
  if (caps.threads && caps.simd) return 'mt-simd';
  if (caps.relaxedSimd) return 'st-relaxed';
  if (caps.simd) return 'st-simd';
  if (caps.wasmBulkSignExt) return 'st-nosimd';
  return 'lite-asm';
}

// IndexedDB cache for NNUE networks (keyed per filename so Full & Lite cache independently)
const IDB_NAME = 'fast-web-stockfish-nnue-v1';
const IDB_STORE = 'networks';

function openNnueDb() {
  return new Promise((resolve) => {
    if (typeof indexedDB === 'undefined') return resolve(null);
    try {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function getCachedNnue(key) {
  const db = await openNnueDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
      tx.oncomplete = () => db.close();
      tx.onabort = () => db.close();
      tx.onerror = () => db.close();
    } catch {
      db.close();
      resolve(null);
    }
  });
}

async function putCachedNnue(key, buf) {
  const db = await openNnueDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(buf, key);
      tx.oncomplete = () => { db.close(); resolve(); };
      tx.onabort = () => { db.close(); resolve(); };
      tx.onerror = () => { db.close(); resolve(); };
    } catch {
      db.close();
      resolve();
    }
  });
}

export async function loadNnueBuffer(
  nnueUrl,
  { cacheKey = NNUE_FILENAME, useCache = true, onProgress } = {}
) {
  const minValidBytes = cacheKey === LITE_NNUE_FILENAME ? 256 * 1024 : 1024 * 1024;
  if (useCache) {
    const cached = await getCachedNnue(cacheKey);
    if (cached && cached.byteLength > minValidBytes) {
      onProgress?.({ phase: 'nnue-cache-hit', loaded: cached.byteLength, total: cached.byteLength });
      return cached instanceof Uint8Array ? cached : new Uint8Array(cached);
    }
  }

  const res = await fetch(nnueUrl);
  if (!res.ok) throw new Error(`Failed to fetch NNUE (${res.status}): ${nnueUrl}`);
  const total = Number(res.headers.get('content-length') || 0);
  const isEncoded = Boolean(res.headers.get('content-encoding'));

  let u8;
  if (res.body && onProgress) {
    const reader = res.body.getReader();
    let offset = 0;
    let chunks = null;
    if (!isEncoded && total > 0) {
      u8 = new Uint8Array(total);
    } else {
      chunks = [];
    }
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (chunks) {
        chunks.push(value);
        offset += value.byteLength;
      } else if (offset + value.byteLength <= u8.byteLength) {
        u8.set(value, offset);
        offset += value.byteLength;
      } else {
        chunks = [u8.subarray(0, offset), value];
        u8 = null;
        offset += value.byteLength;
      }
      onProgress({ phase: 'nnue-download', loaded: offset, total: !isEncoded && total > 0 ? total : 0 });
    }
    if (chunks) {
      u8 = new Uint8Array(offset);
      let pos = 0;
      for (const c of chunks) {
        u8.set(c, pos);
        pos += c.byteLength;
      }
    } else if (offset !== u8.byteLength) {
      u8 = u8.slice(0, offset);
    }
  } else {
    const ab = await res.arrayBuffer();
    u8 = new Uint8Array(ab);
    onProgress?.({ phase: 'nnue-download', loaded: u8.byteLength, total: u8.byteLength });
  }

  if (useCache) {
    putCachedNnue(cacheKey, u8.slice().buffer);
  }
  return u8;
}

async function bootVariant(variant, caps, options) {
  const baseUrl = options.baseUrl
    ? options.baseUrl.replace(/\/?$/, '/')
    : new URL('./', import.meta.url).href;

  const isSingle = isSingleThreadedVariant(variant);
  const isLite = isLiteVariant(variant);
  const nnueFilename = getNnueFilenameForVariant(variant);
  const moduleName = `sf19-${variant}`;
  const moduleUrl = `${baseUrl}${moduleName}.mjs`;
  const nnueUrl = options.nnueUrl || `${baseUrl}${nnueFilename}`;

  const t0 = performance.now();

  const listeners = new Set();
  if (options.onOutput) listeners.add(options.onOutput);

  function dispatchLine(line) {
    for (const fn of listeners) fn(line);
  }

  let sendRaw;
  let terminateRaw;

  const nnuePromise = options.nnueBuffer
    ? Promise.resolve(
        options.nnueBuffer instanceof Uint8Array
          ? options.nnueBuffer
          : new Uint8Array(options.nnueBuffer)
      )
    : loadNnueBuffer(nnueUrl, {
        cacheKey: nnueFilename,
        useCache: options.cacheNnue !== false,
        onProgress: options.onProgress,
      });

  let usedWorker = false;
  let canInterrupt = !isSingle;
  if (isSingle && typeof Worker !== 'undefined') {
    try {
      const worker = new Worker(`${baseUrl}st-worker.js`, { type: 'module' });
      const nnueBytes = await nnuePromise;
      const isFullOwnBuffer =
        !options.nnueBuffer &&
        nnueBytes.byteOffset === 0 &&
        nnueBytes.byteLength === nnueBytes.buffer.byteLength;
      const transferable = isFullOwnBuffer
        ? nnueBytes.buffer
        : nnueBytes.buffer.slice(nnueBytes.byteOffset, nnueBytes.byteOffset + nnueBytes.byteLength);
      const stopBuffer = caps.threads ? new SharedArrayBuffer(4) : null;
      const stopFlag = stopBuffer ? new Int32Array(stopBuffer) : null;
      let searchGen = 0;

      await new Promise((resolve, reject) => {
        worker.onmessage = (ev) => {
          const msg = ev.data;
          if (msg.type === 'ready') resolve();
          else if (msg.type === 'error') reject(new Error(msg.message));
          else if (msg.type === 'out') dispatchLine(msg.line);
          else if (msg.type === 'err') options.onError?.(msg.line);
        };
        worker.onerror = (e) => reject(new Error(e.message || 'Worker error'));
        worker.postMessage(
          { type: 'init', moduleUrl, nnueBuffer: transferable, stopBuffer },
          [transferable]
        );
      });

      sendRaw = (cmd) => {
        const trimmed = String(cmd || '').trim();
        if (stopFlag && /^stop\b/i.test(trimmed)) {
          if (searchGen > 0) Atomics.store(stopFlag, 0, searchGen);
          return;
        }
        if (stopFlag && /^go\b/i.test(trimmed)) {
          searchGen = (searchGen + 1) | 0;
          if (searchGen <= 0) searchGen = 1;
          worker.postMessage({ type: 'uci', cmd, gen: searchGen });
          return;
        }
        worker.postMessage({ type: 'uci', cmd });
      };
      terminateRaw = () => worker.terminate();
      canInterrupt = Boolean(stopFlag);
      usedWorker = true;
    } catch (workerErr) {
      // Fallback for older browsers without module-worker support
      if (variant !== 'lite-asm' && !String(workerErr?.message || '').includes('module')) {
        throw workerErr;
      }
    }
  }

  if (!usedWorker) {
    const [modFactory, nnueBytes] = await Promise.all([
      import(moduleUrl).then((m) => m.default),
      nnuePromise,
    ]);

    const mod = await modFactory({
      locateFile: (file) => `${baseUrl}${file}`,
      listen: dispatchLine,
      onError: (line) => options.onError?.(line),
    });

    mod.setNnueBuffer(nnueBytes);
    sendRaw = (cmd) => mod.uci(cmd);
    terminateRaw = () => {
      try { mod.uci('quit'); } catch {}
    };
  }

  function send(cmd) {
    sendRaw(cmd);
  }

  function addListener(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  function waitFor(predicate) {
    return new Promise((resolve) => {
      const off = addListener((line) => {
        if (predicate(line)) {
          off();
          resolve(line);
        }
      });
    });
  }

  async function isReady() {
    const p = waitFor((l) => l.trim() === 'readyok');
    send('isready');
    await p;
  }

  const uciDone = waitFor((l) => l.trim() === 'uciok');
  send('uci');
  await uciDone;

  if (!isSingle && options.threads && options.threads > 1) {
    send(`setoption name Threads value ${options.threads}`);
  }
  if (options.hash) {
    send(`setoption name Hash value ${options.hash}`);
  }
  await isReady();

  const startupMs = Math.round(performance.now() - t0);

  async function search({ fen, moves, depth, movetime, nodes } = {}) {
    if (fen) {
      send(moves ? `position fen ${fen} moves ${moves}` : `position fen ${fen}`);
    } else {
      send(moves ? `position startpos moves ${moves}` : 'position startpos');
    }

    let lastInfo = { depth: 0, nodes: 0, nps: 0, time: 0, score: null, pv: '' };
    const tSearch = performance.now();
    const result = await new Promise((resolve) => {
      const off = addListener((line) => {
        if (line.startsWith('info ') && !line.startsWith('info string ') && !line.includes(' currmove ')) {
          const dm = line.match(/\bdepth (\d+)/);
          const nm = line.match(/\bnodes (\d+)/);
          const npsm = line.match(/\bnps (\d+)/);
          const tm = line.match(/\btime (\d+)/);
          const sm = line.match(/\bscore (cp|mate) (-?\d+)/);
          const pvm = line.match(/\bpv (.+)$/);
          if (dm) lastInfo.depth = Number(dm[1]);
          if (nm) lastInfo.nodes = Number(nm[1]);
          if (npsm) lastInfo.nps = Number(npsm[1]);
          if (tm) lastInfo.time = Number(tm[1]);
          if (sm) lastInfo.score = { type: sm[1], value: Number(sm[2]) };
          if (pvm) lastInfo.pv = pvm[1];
        } else if (line.startsWith('bestmove ')) {
          off();
          const parts = line.trim().split(/\s+/);
          const elapsedMs = performance.now() - tSearch;
          resolve({
            bestmove: parts[1] || '',
            ponder: parts[2] === 'ponder' ? (parts[3] || null) : null,
            ...lastInfo,
            elapsedMs: Math.round(elapsedMs),
            nps: lastInfo.nodes > 0 && elapsedMs > 0
              ? Math.round((lastInfo.nodes / elapsedMs) * 1000)
              : lastInfo.nps,
          });
        }
      });

      const goParts = ['go'];
      if (depth) goParts.push('depth', depth);
      if (movetime) goParts.push('movetime', movetime);
      if (nodes) goParts.push('nodes', nodes);
      send(goParts.join(' '));
    });

    return result;
  }

  return {
    variant,
    tier: isLite ? 'lite' : 'full',
    nnueFilename,
    capabilities: caps,
    canInterrupt,
    startupMs,
    send,
    stop: () => send('stop'),
    isReady,
    search,
    addListener,
    terminate: terminateRaw,
  };
}

/**
 * Create a Fast Web Stockfish 19 instance (Full or Lite, with automatic device fallback).
 *
 * @param {object} [options]
 * @param {string} [options.baseUrl] Base URL to dist/ directory (defaults to directory of this script)
 * @param {'auto'|'full'|'lite'} [options.tier='auto'] Engine tier ('auto' selects Lite on low-end/mobile/saveData devices)
 * @param {string} [options.variant='auto'] Explicit variant name (e.g. 'mt-relaxed', 'lite-st-simd', 'lite-st-nosimd', 'lite-asm') or 'auto'
 * @param {boolean} [options.fallbackToLite=true] Automatically fall back to Lite / nosimd / asm if preferred variant fails (e.g. OOM)
 * @param {string} [options.nnueUrl] Custom URL for the NNUE file
 * @param {Uint8Array|ArrayBuffer} [options.nnueBuffer] Preloaded NNUE bytes (skips fetch)
 * @param {boolean} [options.cacheNnue=true] Cache NNUE in IndexedDB
 * @param {number} [options.threads] Initial Threads option (MT variants only)
 * @param {number} [options.hash] Initial Hash MB option
 * @param {(line: string) => void} [options.onOutput] UCI stdout listener
 * @param {(err: string) => void} [options.onError] UCI stderr listener
 * @param {(p: {phase: string, loaded: number, total: number}) => void} [options.onProgress]
 */
export async function createFastStockfish(options = {}) {
  const caps = detectCapabilities();
  const preferred = options.variant || 'auto';
  const tier = options.tier || 'auto';
  const primary = selectVariant(caps, preferred, { tier });

  const allowFallback = preferred === 'auto' && options.fallbackToLite !== false;
  const fallbackChain = [primary];
  if (allowFallback) {
    if (!isLiteVariant(primary)) {
      const liteBest = selectVariant(caps, 'auto', { tier: 'lite' });
      if (!fallbackChain.includes(liteBest)) fallbackChain.push(liteBest);
    }
    if (caps.wasmBulkSignExt && !fallbackChain.includes('lite-st-nosimd')) {
      fallbackChain.push('lite-st-nosimd');
    }
    if (!fallbackChain.includes('lite-asm')) {
      fallbackChain.push('lite-asm');
    }
  }

  let lastErr = null;
  for (const variant of fallbackChain) {
    try {
      const attemptOpts = variant === primary
        ? options
        : { ...options, nnueUrl: undefined, nnueBuffer: undefined };
      return await bootVariant(variant, caps, attemptOpts);
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr;
}
