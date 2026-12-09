import { spawn } from 'node:child_process';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const distDir = path.join(root, 'dist');
const CHROME = process.env.CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8796;
const DEBUG_PORT = 9232;

const MIME = {
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.wasm': 'application/wasm',
  '.html': 'text/html',
};

const server = http.createServer((req, res) => {
  const urlPath = new URL(req.url, 'http://127.0.0.1').pathname.slice(1);
  const headers = {
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'Cross-Origin-Resource-Policy': 'same-origin',
  };
  if (!urlPath) {
    res.writeHead(200, { ...headers, 'Content-Type': 'text/html' });
    res.end('<!doctype html><title>stop-bench</title>');
    return;
  }
  const filePath = path.join(distDir, urlPath);
  if (!filePath.startsWith(distDir) || !fs.existsSync(filePath)) {
    res.writeHead(404, headers).end();
    return;
  }
  res.writeHead(200, {
    ...headers,
    'Content-Type': MIME[path.extname(filePath)] || 'application/octet-stream',
  });
  fs.createReadStream(filePath).pipe(res);
});

await new Promise((r) => server.listen(PORT, '127.0.0.1', r));

const userDataDir = path.join(root, '.chrome-stop-profile');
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
      if (page?.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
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
await cdp('Page.navigate', { url: `http://127.0.0.1:${PORT}/` });
await new Promise((r) => setTimeout(r, 300));

const expr = `(async () => {
  const { createFastStockfish } = await import('/fast-stockfish.js');
  const results = {};

  for (const variant of ['st-relaxed', 'lite-st-relaxed']) {
    const nnueFile = variant.startsWith('lite-') ? '/nn-61e7af4bb97d.nnue' : '/nn-1a298aa575a0.nnue';
    const nnueBuf = await fetch(nnueFile).then(r => r.arrayBuffer());

    const eng = await createFastStockfish({
      baseUrl: '/',
      variant,
      nnueBuffer: nnueBuf,
      cacheNnue: false,
      hash: 32,
    });

    // Helper: wait for next bestmove
    const nextBestmove = () => new Promise((resolve) => {
      let lastDepth = 0, lastNodes = 0;
      const off = eng.addListener((line) => {
        if (line.startsWith('info ') && !line.startsWith('info string ')) {
          const dm = line.match(/\\bdepth (\\d+)/);
          const nm = line.match(/\\bnodes (\\d+)/);
          if (dm) lastDepth = Number(dm[1]);
          if (nm) lastNodes = Number(nm[1]);
        } else if (line.startsWith('bestmove ')) {
          off();
          resolve({ line, depth: lastDepth, nodes: lastNodes });
        }
      });
    });

    // Test 1: Stop during go infinite
    eng.send('position startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 a7a6');
    let bmP = nextBestmove();
    eng.send('go infinite');
    await new Promise(r => setTimeout(r, 150));
    const tStop1 = performance.now();
    eng.stop();
    const r1 = await bmP;
    const stopLatencyInfMs = +(performance.now() - tStop1).toFixed(2);

    // Test 2: Stop during go depth 26, immediately followed by next-move go depth 18 (race-free + warm hash)
    eng.send('position startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7');
    bmP = nextBestmove();
    eng.send('go depth 26');
    await new Promise(r => setTimeout(r, 200));
    const tStop2 = performance.now();
    eng.stop();
    const r2a = await bmP;
    const stopLatencyDepthMs = +(performance.now() - tStop2).toFixed(2);

    // Next ply with WARM hash (same worker!)
    const tWarm = performance.now();
    const warmRes = await eng.search({
      moves: 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1',
      depth: 18,
    });
    const warmMs = Math.round(performance.now() - tWarm);

    // Test 3: go infinite on forced mate-in-1 (tests while(!threads.stop && limits.infinite) loop)
    eng.send('position fen 6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1');
    bmP = nextBestmove();
    eng.send('go infinite');
    await new Promise(r => setTimeout(r, 80));
    const tStopMate = performance.now();
    eng.stop();
    const rMate = await bmP;
    const stopLatencyMateMs = +(performance.now() - tStopMate).toFixed(2);

    // Test 4: Rapid 5-ply stepping with SAB stop (same worker) vs hardResetWorker (terminate + recreate)
    const movesList = [
      'e2e4',
      'e2e4 c7c5',
      'e2e4 c7c5 g1f3',
      'e2e4 c7c5 g1f3 d7d6',
      'e2e4 c7c5 g1f3 d7d6 d2d4',
      'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4',
    ];
    const tRapidSab = performance.now();
    for (let i = 0; i < 5; i++) {
      eng.send('position startpos moves ' + movesList[i]);
      const p = nextBestmove();
      eng.send('go depth 22');
      await new Promise(r => setTimeout(r, 40));
      eng.stop();
      await p;
    }
    const finalSab = await eng.search({ moves: movesList[5], depth: 18 });
    const rapidSabMs = Math.round(performance.now() - tRapidSab);
    eng.terminate();

    // Compare: hardResetWorker (terminate + recreate worker on every interrupted ply)
    const tRapidReset = performance.now();
    let cur = await createFastStockfish({
      baseUrl: '/', variant, nnueBuffer: nnueBuf, cacheNnue: false, hash: 32,
    });
    for (let i = 0; i < 5; i++) {
      cur.send('position startpos moves ' + movesList[i]);
      cur.send('go depth 22');
      await new Promise(r => setTimeout(r, 40));
      cur.terminate();
      cur = await createFastStockfish({
        baseUrl: '/', variant, nnueBuffer: nnueBuf, cacheNnue: false, hash: 32,
      });
    }
    const finalReset = await cur.search({ moves: movesList[5], depth: 18 });
    const rapidResetMs = Math.round(performance.now() - tRapidReset);
    cur.terminate();

    results[variant] = {
      crossOriginIsolated: self.crossOriginIsolated,
      canInterrupt: eng.canInterrupt,
      stopLatencyInfMs,
      stopLatencyDepthMs,
      stopLatencyMateMs,
      mateBestmove: rMate.line,
      warmDepth18: { depth: warmRes.depth, nodes: warmRes.nodes, ms: warmMs },
      rapid5PlyPlusDepth18: {
        withSabStopMs: rapidSabMs,
        withHardResetMs: rapidResetMs,
        speedup: +(rapidResetMs / rapidSabMs).toFixed(2) + 'x',
        finalSabNodes: finalSab.nodes,
        finalResetNodes: finalReset.nodes,
      },
    };
  }
  return results;
})()`;

try {
  const ev = await cdp('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (ev.exceptionDetails) {
    console.error('ERROR:', JSON.stringify(ev.exceptionDetails, null, 2));
    process.exitCode = 1;
  } else {
    console.log(JSON.stringify(ev.result.value, null, 2));
  }
} finally {
  ws.close();
  chrome.kill();
  server.close();
  setTimeout(() => {
    try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
  }, 500);
}
