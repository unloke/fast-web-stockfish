import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { runAB } from './bench_ab.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');

const nmMt = path.join(root, 'node_modules/stockfish/bin/stockfish-19.js');
const nmSt = path.join(root, 'node_modules/stockfish/bin/stockfish-19-single.js');
const nmLiteMt = path.join(root, 'node_modules/stockfish/bin/stockfish-19-lite.js');
const nmLiteSt = path.join(root, 'node_modules/stockfish/bin/stockfish-19-lite-single.js');
const nmAsm = path.join(root, 'node_modules/stockfish/bin/stockfish-19-asm.js');

const runner = path.join(root, 'benchmarks/run_fast.mjs');
const dist = (f) => path.join(root, 'dist', f);
const liteNnue = dist('nn-61e7af4bb97d.nnue');

const mode = process.argv[2] || 'all';

if (mode === 'all' || mode === '1t' || mode === 'full') {
  console.log('\n=== FULL 1 THREAD — Fixed Depth 6-Position Parity Suite (Hash 64 MB) ===');
  await runAB(
    [
      { label: 'nmrugg-19 MT (1T)', args: [nmMt] },
      { label: 'nmrugg-19 ST (1T)', args: [nmSt] },
      { label: 'Fast SF19 mt-relaxed (1T)', args: [runner, dist('sf19-mt-relaxed.mjs')] },
      { label: 'Fast SF19 st-relaxed (1T)', args: [runner, dist('sf19-st-relaxed.mjs')] },
      { label: 'Fast SF19 mt-simd (1T)', args: [runner, dist('sf19-mt-simd.mjs')] },
      { label: 'Fast SF19 st-simd (1T)', args: [runner, dist('sf19-st-simd.mjs')] },
    ],
    { rounds: 2, threads: 1, hash: 64, mode: 'depth' }
  );
}

if (mode === 'all' || mode === 'mt' || mode === 'full') {
  console.log('\n=== FULL 4 THREADS — 2s/pos Sustained Search (Hash 128 MB) ===');
  await runAB(
    [
      { label: 'nmrugg-19 MT (4T)', args: [nmMt] },
      { label: 'Fast SF19 mt-relaxed (4T)', args: [runner, dist('sf19-mt-relaxed.mjs')] },
      { label: 'Fast SF19 mt-simd (4T)', args: [runner, dist('sf19-mt-simd.mjs')] },
    ],
    { rounds: 2, threads: 4, hash: 128, mode: 'movetime', movetimeMs: 2000 }
  );

  console.log('\n=== FULL 8 THREADS — 2s/pos Sustained Search (Hash 256 MB) ===');
  await runAB(
    [
      { label: 'nmrugg-19 MT (8T)', args: [nmMt] },
      { label: 'Fast SF19 mt-relaxed (8T)', args: [runner, dist('sf19-mt-relaxed.mjs')] },
      { label: 'Fast SF19 mt-simd (8T)', args: [runner, dist('sf19-mt-simd.mjs')] },
    ],
    { rounds: 2, threads: 8, hash: 256, mode: 'movetime', movetimeMs: 2000 }
  );
}

if (mode === 'all' || mode === 'lite') {
  console.log('\n=== LITE 1 THREAD — Fixed Depth 6-Position Parity Suite (Hash 64 MB, 1.1 MB NNUE) ===');
  await runAB(
    [
      { label: 'nmrugg-19 lite MT (1T)', args: [nmLiteMt] },
      { label: 'nmrugg-19 lite ST (1T)', args: [nmLiteSt] },
      { label: 'Fast Lite mt-relaxed (1T)', args: [runner, dist('sf19-lite-mt-relaxed.mjs'), liteNnue] },
      { label: 'Fast Lite st-relaxed (1T)', args: [runner, dist('sf19-lite-st-relaxed.mjs'), liteNnue] },
      { label: 'Fast Lite mt-simd (1T)', args: [runner, dist('sf19-lite-mt-simd.mjs'), liteNnue] },
      { label: 'Fast Lite st-simd (1T)', args: [runner, dist('sf19-lite-st-simd.mjs'), liteNnue] },
    ],
    { rounds: 2, threads: 1, hash: 64, mode: 'depth' }
  );

  console.log('\n=== LITE 4 THREADS — 2s/pos Sustained Search (Hash 128 MB) ===');
  await runAB(
    [
      { label: 'nmrugg-19 lite MT (4T)', args: [nmLiteMt] },
      { label: 'Fast Lite mt-relaxed (4T)', args: [runner, dist('sf19-lite-mt-relaxed.mjs'), liteNnue] },
      { label: 'Fast Lite mt-simd (4T)', args: [runner, dist('sf19-lite-mt-simd.mjs'), liteNnue] },
    ],
    { rounds: 2, threads: 4, hash: 128, mode: 'movetime', movetimeMs: 2000 }
  );

  console.log('\n=== LITE 8 THREADS — 2s/pos Sustained Search (Hash 256 MB) ===');
  await runAB(
    [
      { label: 'nmrugg-19 lite MT (8T)', args: [nmLiteMt] },
      { label: 'Fast Lite mt-relaxed (8T)', args: [runner, dist('sf19-lite-mt-relaxed.mjs'), liteNnue] },
      { label: 'Fast Lite mt-simd (8T)', args: [runner, dist('sf19-lite-mt-simd.mjs'), liteNnue] },
    ],
    { rounds: 2, threads: 8, hash: 256, mode: 'movetime', movetimeMs: 2000 }
  );
}

if (mode === 'all' || mode === 'legacy') {
  console.log('\n=== LEGACY / LOW-END FALLBACKS — 1s/pos (Hash 16 MB, No-SIMD WASM & Pure JS ASM) ===');
  await runAB(
    [
      { label: 'nmrugg-19 ASM.JS (lite)', args: [nmAsm] },
      { label: 'Fast Lite asm (pure JS)', args: [runner, dist('sf19-lite-asm.mjs'), liteNnue] },
      { label: 'Fast Lite st-nosimd (WASM)', args: [runner, dist('sf19-lite-st-nosimd.mjs'), liteNnue] },
      { label: 'Fast Full st-nosimd (WASM)', args: [runner, dist('sf19-st-nosimd.mjs')] },
    ],
    { rounds: 1, threads: 1, hash: 16, mode: 'movetime', movetimeMs: 1000 }
  );
}
