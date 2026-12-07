import { spawn } from 'node:child_process';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const distDir = path.join(root, 'dist');
const CHROME = process.env.CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8795;
const DEBUG_PORT = 9231;

const MIME = {
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.wasm': 'application/wasm',
  '.html': 'text/html',
};

const stWorkerSrc = fs.readFileSync(path.join(distDir, 'st-worker.js'), 'utf8');
// Instrument an in-memory copy of dist/st-worker.js to report HEAPU8.buffer.byteLength
const instrumentedWorker = stWorkerSrc
  .replace(
    "self.postMessage({ type: 'ready' });",
    "self.postMessage({ type: 'heap', bytes: mod.HEAPU8.buffer.byteLength });\n      self.postMessage({ type: 'ready' });"
  )
  .replace(
    'mod.uci(msg.cmd);',
    "mod.uci(msg.cmd);\n      self.postMessage({ type: 'heap', bytes: mod.HEAPU8.buffer.byteLength });"
  );

const server = http.createServer((req, res) => {
  const urlPath = new URL(req.url, 'http://127.0.0.1').pathname.slice(1);
  if (!urlPath) {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end('<!doctype html><title>mem</title>');
    return;
  }
  if (urlPath === 'st-worker-mem.js') {
    res.writeHead(200, { 'Content-Type': 'text/javascript' });
    res.end(instrumentedWorker);
    return;
  }
  const filePath = path.join(distDir, urlPath);
  if (!filePath.startsWith(distDir) || !fs.existsSync(filePath)) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(filePath)] || 'application/octet-stream' });
  fs.createReadStream(filePath).pipe(res);
});

await new Promise((r) => server.listen(PORT, '127.0.0.1', r));

const userDataDir = path.join(root, '.chrome-mem-profile');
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

const variants = [
  { name: 'sf19-st-simd', nnue: 'nn-1a298aa575a0.nnue' },
  { name: 'sf19-st-relaxed', nnue: 'nn-1a298aa575a0.nnue' },
  { name: 'sf19-lite-st-simd', nnue: 'nn-61e7af4bb97d.nnue' },
  { name: 'sf19-lite-st-relaxed', nnue: 'nn-61e7af4bb97d.nnue' },
];

try {
  for (const v of variants) {
    const expr = `(async () => {
      const nnue = await fetch('/${v.nnue}').then(r => r.arrayBuffer());
      const w = new Worker('/st-worker-mem.js', { type: 'module' });
      let heap = 0;
      const waitFor = (s) => new Promise((resolve, reject) => {
        const f = ({ data }) => {
          if (data.type === 'heap') heap = data.bytes;
          else if (data.type === 'error') { w.removeEventListener('message', f); reject(new Error(data.message)); }
          else if (data.type === 'ready' && s === 'ready') { w.removeEventListener('message', f); resolve(); }
          else if (data.type === 'out' && data.line.startsWith(s)) { w.removeEventListener('message', f); resolve(data.line); }
        };
        w.addEventListener('message', f);
      });
      const MB = (b) => +(b / 1048576).toFixed(1);
      let p = waitFor('ready');
      w.postMessage({ type: 'init', moduleUrl: '/${v.name}.mjs', nnueBuffer: nnue }, [nnue]);
      await p;
      const afterInitMB = MB(heap);
      const send = (cmd) => w.postMessage({ type: 'uci', cmd });
      p = waitFor('uciok'); send('uci'); await p;
      const afterUciMB = MB(heap);
      send('setoption name Hash value 16');
      p = waitFor('readyok'); send('isready'); await p;
      const afterHash16MB = MB(heap);
      p = waitFor('bestmove'); send('position startpos'); send('go depth 20'); const bm1 = await p;
      const afterDepth20MB = MB(heap);
      send('setoption name MultiPV value 5');
      p = waitFor('bestmove'); send('position fen r1bq1rk1/ppp2ppp/2np1n2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 6'); send('go depth 18'); const bm2 = await p;
      const afterMultiPVMB = MB(heap);
      send('setoption name Hash value 64');
      p = waitFor('readyok'); send('isready'); await p;
      const afterHash64MB = MB(heap);
      w.terminate();
      return { afterInitMB, afterUciMB, afterHash16MB, afterDepth20MB, afterMultiPVMB, afterHash64MB, bm1, bm2 };
    })()`;
    const ev = await cdp('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
    if (ev.exceptionDetails) {
      console.error(v.name, 'ERROR:', JSON.stringify(ev.exceptionDetails));
    } else {
      console.log(v.name.padEnd(22), ev.result.value);
    }
  }
} finally {
  ws.close();
  chrome.kill();
  server.close();
  setTimeout(() => {
    try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
  }, 500);
}
