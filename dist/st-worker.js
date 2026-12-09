// Dedicated Web Worker host for Zero-Asyncify Single-Threaded Fast Stockfish 19
let mod = null;

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      const modFactory = (await import(msg.moduleUrl)).default;
      const baseUrl = msg.moduleUrl.slice(0, msg.moduleUrl.lastIndexOf('/') + 1);
      mod = await modFactory({
        locateFile: (file) => baseUrl + file,
        listen: (line) => self.postMessage({ type: 'out', line }),
        onError: (line) => self.postMessage({ type: 'err', line }),
      });
      if (msg.stopBuffer && typeof mod.setStopBuffer === 'function') {
        mod.setStopBuffer(msg.stopBuffer);
      }
      mod.setNnueBuffer(new Uint8Array(msg.nnueBuffer));
      msg.nnueBuffer = null;
      self.postMessage({ type: 'ready' });
    } else if (msg.type === 'uci' && mod) {
      if (typeof msg.gen === 'number' && typeof mod.setActiveSearchGen === 'function') {
        mod.setActiveSearchGen(msg.gen);
      }
      mod.uci(msg.cmd);
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.message || String(err) });
  }
};
