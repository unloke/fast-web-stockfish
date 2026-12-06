import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');

function runEngine(scriptPath, commands, label) {
  return new Promise((resolve, reject) => {
    const t0 = performance.now();
    const child = spawn(process.execPath, [scriptPath], {
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let readyTime = null;
    let out = '';
    let err = '';
    let readyCount = 0;

    child.stdout.on('data', (chunk) => {
      const s = chunk.toString();
      out += s;
      const matches = out.match(/readyok/g);
      const count = matches ? matches.length : 0;
      if (count >= 1 && readyCount === 0) {
        readyCount = 1;
        readyTime = performance.now() - t0;
        for (const cmd of commands) {
          child.stdin.write(cmd + '\n');
        }
        child.stdin.write('isready\n');
      } else if (count >= 2 && readyCount === 1) {
        readyCount = 2;
        child.stdin.write('quit\n');
      }
    });
    child.stderr.on('data', (chunk) => {
      err += chunk.toString();
    });
    child.on('error', reject);
    child.on('close', (code) => {
      const total = performance.now() - t0;
      resolve({ label, code, readyTime, total, out, err });
    });

    child.stdin.write('uci\nisready\n');
  });
}

function parseMetrics(out) {
  const nodes = [...out.matchAll(/Nodes searched\s*:\s*(\d+)/g)].map(m => Number(m[1]));
  const nps = [...out.matchAll(/Nodes\/second\s*:\s*(\d+)/g)].map(m => Number(m[1]));
  const timeMs = [...out.matchAll(/Total time \(ms\)\s*:\s*(\d+)/g)].map(m => Number(m[1]));
  const stNps = [...out.matchAll(/Nodes\/second\s*:\s*(\d+)/g)].map(m => Number(m[1]));
  return { nodes, nps, timeMs, stNps };
}

const mt = path.join(root, 'node_modules/stockfish/bin/stockfish-19.js');
const st = path.join(root, 'node_modules/stockfish/bin/stockfish-19-single.js');

console.log('=== Benchmarking nmrugg/stockfish.js v19.0.1 (Full NNUE) ===\n');

for (const [label, script, cmds] of [
  ['nmrugg MT (1T bench)', mt, ['bench']],
  ['nmrugg MT (1T speedtest 5s)', mt, ['speedtest 1 64 5']],
  ['nmrugg MT (4T speedtest 5s)', mt, ['speedtest 4 128 5']],
  ['nmrugg MT (8T speedtest 5s)', mt, ['speedtest 8 256 5']],
  ['nmrugg ST-single (1T bench)', st, ['bench']],
  ['nmrugg ST-single (1T speedtest 5s)', st, ['speedtest 1 64 5']],
]) {
  const res = await runEngine(script, cmds, label);
  const m = parseMetrics(res.out + '\n' + res.err);
  console.log(`[${label}] startup=${res.readyTime?.toFixed(0)}ms nodes=${m.nodes.join(',')} nps=${m.nps.join(',')} timeMs=${m.timeMs.join(',')}`);
  if (res.code !== 0) {
    console.error('  exit code:', res.code, 'err:', res.err.slice(-300));
  }
}
