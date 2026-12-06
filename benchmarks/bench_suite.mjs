import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');

// Diverse benchmark positions from Stockfish's official benchmark suite
export const BENCH_POSITIONS = [
  { name: 'startpos', cmd: 'position startpos', depth: 20 },
  { name: 'kiwipete', cmd: 'position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1', depth: 18 },
  { name: 'middlegame', cmd: 'position fen r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8', depth: 18 },
  { name: 'tactical', cmd: 'position fen 2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1', depth: 18 },
  { name: 'endgame', cmd: 'position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1', depth: 22 },
  { name: 'complex', cmd: 'position fen r2q1rk1/1ppnbppp/p2p1n2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR1B1R w - - 0 11', depth: 18 },
];

export function runUciBenchmark({
  label,
  spawnCmd,
  spawnArgs,
  threads = 1,
  hash = 64,
  mode = 'depth', // 'depth' | 'movetime'
  movetimeMs = 3000,
  nodeFlags = [],
  env = {},
}) {
  return new Promise((resolve, reject) => {
    const t0 = performance.now();
    const child = spawn(spawnCmd, [...nodeFlags, ...spawnArgs], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, ...env },
    });

    let buf = '';
    let errBuf = '';
    let state = 'init';
    let startupMs = 0;
    let posIdx = 0;
    let totalNodes = 0;
    let totalSearchMs = 0;
    let posStart = 0;
    let lastNodes = 0;
    let lastNps = 0;
    let perPos = [];

    function send(line) {
      child.stdin.write(line + '\n');
    }

    function startNextPos() {
      if (posIdx >= BENCH_POSITIONS.length) {
        state = 'done';
        send('quit');
        return;
      }
      const p = BENCH_POSITIONS[posIdx];
      lastNodes = 0;
      lastNps = 0;
      send('ucinewgame');
      send('isready');
      state = 'wait_ready_pos';
    }

    function handleLine(line) {
      if (state === 'init' && line.trim() === 'readyok') {
        startupMs = performance.now() - t0;
        if (threads > 1) send(`setoption name Threads value ${threads}`);
        send(`setoption name Hash value ${hash}`);
        send('isready');
        state = 'wait_opts';
      } else if (state === 'wait_opts' && line.trim() === 'readyok') {
        startNextPos();
      } else if (state === 'wait_ready_pos' && line.trim() === 'readyok') {
        const p = BENCH_POSITIONS[posIdx];
        send(p.cmd);
        posStart = performance.now();
        if (mode === 'depth') {
          send(`go depth ${p.depth}`);
        } else {
          send(`go movetime ${movetimeMs}`);
        }
        state = 'searching';
      } else if (state === 'searching') {
        if (line.startsWith('info ')) {
          const nm = line.match(/\bnodes (\d+)/);
          const npsm = line.match(/\bnps (\d+)/);
          if (nm) lastNodes = Number(nm[1]);
          if (npsm) lastNps = Number(npsm[1]);
        } else if (line.startsWith('bestmove ')) {
          const dt = performance.now() - posStart;
          const bestmove = line.split(/\s+/)[1];
          totalNodes += lastNodes;
          totalSearchMs += dt;
          perPos.push({
            name: BENCH_POSITIONS[posIdx].name,
            nodes: lastNodes,
            ms: Math.round(dt),
            nps: Math.round((lastNodes / dt) * 1000),
            bestmove,
          });
          posIdx++;
          startNextPos();
        }
      }
    }

    child.stdout.on('data', (chunk) => {
      buf += chunk.toString();
      let nl;
      while ((nl = buf.indexOf('\n')) !== -1) {
        const line = buf.slice(0, nl).replace(/\r$/, '');
        buf = buf.slice(nl + 1);
        handleLine(line);
      }
    });

    child.stderr.on('data', (chunk) => {
      errBuf += chunk.toString();
    });

    child.on('error', reject);
    child.on('close', (code) => {
      const aggNps = totalSearchMs > 0 ? Math.round((totalNodes / totalSearchMs) * 1000) : 0;
      resolve({
        label,
        code,
        startupMs: Math.round(startupMs),
        totalNodes,
        totalSearchMs: Math.round(totalSearchMs),
        aggNps,
        perPos,
        errBuf,
      });
    });

    send('uci');
    send('isready');
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const mt = path.join(root, 'node_modules/stockfish/bin/stockfish-19.js');
  const st = path.join(root, 'node_modules/stockfish/bin/stockfish-19-single.js');

  console.log('=== Baseline: nmrugg/stockfish.js v19.0.1 (Full NNUE, Node v24 V8) ===\n');

  const configs = [
    { label: 'nmrugg-19 MT (1T, fixed-depth)', spawnCmd: process.execPath, spawnArgs: [mt], threads: 1, hash: 64, mode: 'depth' },
    { label: 'nmrugg-19 MT (4T, 2s/pos)', spawnCmd: process.execPath, spawnArgs: [mt], threads: 4, hash: 128, mode: 'movetime', movetimeMs: 2000 },
    { label: 'nmrugg-19 MT (8T, 2s/pos)', spawnCmd: process.execPath, spawnArgs: [mt], threads: 8, hash: 256, mode: 'movetime', movetimeMs: 2000 },
    { label: 'nmrugg-19 ST-single (1T, fixed-depth)', spawnCmd: process.execPath, spawnArgs: [st], threads: 1, hash: 64, mode: 'depth' },
  ];

  for (const cfg of configs) {
    const r = await runUciBenchmark(cfg);
    console.log(`${r.label}:`);
    console.log(`  Startup: ${r.startupMs} ms | Total Nodes: ${r.totalNodes.toLocaleString()} | Time: ${r.totalSearchMs} ms | Aggregate NPS: ${r.aggNps.toLocaleString()}`);
    for (const p of r.perPos) {
      console.log(`    - ${p.name.padEnd(11)}: ${String(p.nps).padStart(10)} nps | ${String(p.nodes).padStart(10)} nodes | ${String(p.ms).padStart(5)} ms | bm=${p.bestmove}`);
    }
    console.log('');
  }
}
