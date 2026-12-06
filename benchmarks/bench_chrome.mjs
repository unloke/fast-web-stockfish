import { spawn } from 'node:child_process';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8791;
const DEBUG_PORT = 9229;

// Start local COOP/COEP server
const srv = spawn(process.execPath, [path.join(root, 'server.mjs')], {
  env: { ...process.env, PORT: String(PORT) },
  stdio: ['ignore', 'pipe', 'pipe'],
});
await new Promise((r) => setTimeout(r, 600));

// Start headless Chrome with remote debugging
const userDataDir = path.join(root, '.chrome-bench-profile');
fs.rmSync(userDataDir, { recursive: true, force: true });
const chrome = spawn(CHROME, [
  '--headless=new',
  `--remote-debugging-port=${DEBUG_PORT}`,
  `--user-data-dir=${userDataDir}`,
  '--no-first-run',
  '--no-default-browser-check',
  '--disable-gpu',
  'about:blank',
], { stdio: ['ignore', 'pipe', 'pipe'] });

async function waitCdp() {
  for (let i = 0; i < 40; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${DEBUG_PORT}/json/list`);
      const list = await res.json();
      const page = list.find((t) => t.type === 'page');
      if (page && page.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
    } catch {}
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error('Chrome CDP did not start');
}

const wsUrl = await waitCdp();
const ws = new WebSocket(wsUrl);
await new Promise((res, rej) => {
  ws.addEventListener('open', res);
  ws.addEventListener('error', rej);
});

let nextId = 1;
const pending = new Map();
ws.addEventListener('message', (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) reject(new Error(msg.error.message));
    else resolve(msg.result);
  } else if (msg.method === 'Runtime.exceptionThrown') {
    console.error('[Chrome Exception]', JSON.stringify(msg.params.exceptionDetails));
  }
});

function cdp(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

await cdp('Page.enable');
await cdp('Runtime.enable');

async function runChromeMode(mode, hash = 64) {
  const url = `http://127.0.0.1:${PORT}/?autorun=${mode}&hash=${hash}`;
  await cdp('Page.navigate', { url });
  const t0 = Date.now();
  while (Date.now() - t0 < 120000) {
    await new Promise((r) => setTimeout(r, 500));
    const ev = await cdp('Runtime.evaluate', {
      expression: 'window.__BENCH_RESULT__ ? JSON.stringify(window.__BENCH_RESULT__) : (document.getElementById("status")?.textContent || "")',
      returnByValue: true,
    });
    const val = ev?.result?.value;
    if (typeof val === 'string' && val.startsWith('{')) {
      return JSON.parse(val);
    }
    if (typeof val === 'string' && val.startsWith('Error:')) {
      throw new Error(`Browser benchmark error (${mode}): ${val}`);
    }
  }
  throw new Error(`Browser benchmark timed out (${mode})`);
}

try {
  console.log('=== Real Chrome Headless Benchmark (Full + Lite + Legacy Fallbacks) ===\n');
  for (const [label, mode, hash] of [
    ['Chrome Full MT 1T (fixed-depth)', 'mt', 64],
    ['Chrome Full ST 1T (Zero-Asyncify vs nmrugg ST)', 'st', 64],
    ['Chrome Full MT 4T (2s/pos)', 'mt4', 128],
    ['Chrome Lite MT 1T (1.1MB NNUE, fixed-depth)', 'lite-mt', 64],
    ['Chrome Lite ST 1T (Zero-Asyncify vs nmrugg Lite ST)', 'lite-st', 64],
    ['Chrome Lite MT 4T (2s/pos)', 'lite-mt4', 128],
    ['Chrome Lite MT 8T (2s/pos)', 'lite-mt8', 256],
    ['Chrome Legacy No-SIMD WASM (vs nmrugg ASM.JS)', 'lite-nosimd', 16],
    ['Chrome Legacy Pure JS ASM (vs nmrugg ASM.JS)', 'lite-asm', 16],
  ]) {
    const res = await runChromeMode(mode, hash);
    const pct = ((res.speedup - 1) * 100).toFixed(1);
    console.log(`[${label}]`);
    console.log(`  nmrugg-19       : ${res.nmRes.aggNps.toLocaleString().padStart(10)} nps | nodes=${res.nmRes.totalNodes.toLocaleString()} | time=${res.nmRes.totalMs}ms | startup=${res.nmRes.startupMs}ms`);
    console.log(`  Fast Stockfish  : ${res.fastRes.aggNps.toLocaleString().padStart(10)} nps | nodes=${res.fastRes.totalNodes.toLocaleString()} | time=${res.fastRes.totalMs}ms | startup=${res.fastRes.startupMs}ms`);
    console.log(`  Speedup         : ${res.speedup.toFixed(2)}x (+${pct}%) | Node parity: ${res.nmRes.totalNodes === res.fastRes.totalNodes ? 'EXACT MATCH' : 'movetime run'}\n`);
  }
} finally {
  ws.close();
  chrome.kill();
  srv.kill();
  setTimeout(() => {
    try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
  }, 500);
}
