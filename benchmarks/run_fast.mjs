import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { pathToFileURL, fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');

const jsPath = path.resolve(process.argv[2]);
const nnuePath = process.argv[3]
  ? path.resolve(process.argv[3])
  : path.join(root, 'dist', 'nn-1a298aa575a0.nnue');

const modFactory = (await import(pathToFileURL(jsPath).href)).default;
const nnue = fs.readFileSync(nnuePath);

const mod = await modFactory({
  listen(line) {
    process.stdout.write(line + '\n');
  },
  onError(line) {
    process.stderr.write(line + '\n');
  },
});

mod.setNnueBuffer(nnue);

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  mod.uci(trimmed);
  if (trimmed === 'quit') {
    rl.close();
    setTimeout(() => process.exit(0), 100);
  }
});
