import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { runUciBenchmark } from './bench_suite.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');

// Runs interleaved rounds of multiple engines to cancel thermal / P-vs-E core drift.
export async function runAB(engines, { rounds = 2, threads = 1, hash = 64, mode = 'depth', movetimeMs = 2000 } = {}) {
  const results = new Map(engines.map(e => [e.label, []]));

  for (let round = 0; round < rounds; round++) {
    const order = round % 2 === 0 ? engines : [...engines].reverse();
    for (const eng of order) {
      const r = await runUciBenchmark({
        label: eng.label,
        spawnCmd: process.execPath,
        spawnArgs: eng.args,
        threads,
        hash,
        mode,
        movetimeMs,
        nodeFlags: eng.nodeFlags || [],
      });
      results.get(eng.label).push(r);
      process.stdout.write(`  [round ${round + 1}/${rounds}] ${eng.label.padEnd(28)} -> ${r.aggNps.toLocaleString().padStart(10)} nps (nodes=${r.totalNodes}, startup=${r.startupMs}ms)\n`);
    }
  }

  console.log('\n=== Summary (median NPS across interleaved rounds) ===');
  const baseLabel = engines[0].label;
  let baseNps = 0;
  for (const eng of engines) {
    const arr = results.get(eng.label);
    const sorted = [...arr].sort((a, b) => a.aggNps - b.aggNps);
    const med = sorted[Math.floor(sorted.length / 2)];
    const avgNps = Math.round(arr.reduce((s, x) => s + x.aggNps, 0) / arr.length);
    const avgStart = Math.round(arr.reduce((s, x) => s + x.startupMs, 0) / arr.length);
    if (eng.label === baseLabel) baseNps = avgNps;
    const ratio = baseNps > 0 ? ((avgNps / baseNps - 1) * 100) : 0;
    const mult = baseNps > 0 ? (avgNps / baseNps) : 1;
    console.log(
      `${eng.label.padEnd(28)} | avg=${avgNps.toLocaleString().padStart(10)} nps | med=${med.aggNps.toLocaleString().padStart(10)} nps | ` +
      `${mult.toFixed(2)}x (${ratio >= 0 ? '+' : ''}${ratio.toFixed(1)}%) | startup=${avgStart}ms | nodes=${med.totalNodes}`
    );
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const names = process.argv.slice(2);
  const mt = path.join(root, 'node_modules/stockfish/bin/stockfish-19.js');
  const st = path.join(root, 'node_modules/stockfish/bin/stockfish-19-single.js');

  const engines = names.map((n) => {
    if (n === 'nmrugg-mt') return { label: 'nmrugg-19 MT', args: [mt] };
    if (n === 'nmrugg-st') return { label: 'nmrugg-19 ST', args: [st] };
    return {
      label: n,
      args: [path.join(root, 'benchmarks/run_fast.mjs'), path.join(root, `build/out/${n}/${n}.mjs`)],
    };
  });

  await runAB(engines, { rounds: 2, threads: 1, hash: 64, mode: 'depth' });
}
