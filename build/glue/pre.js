if (!Module['listen']) Module['listen'] = function(data) { console.log(data); };
if (!Module['onError']) Module['onError'] = function(data) { console.error(data); };

Module['_stopFlag'] = Module['stopBuffer']
  ? (Module['stopBuffer'] instanceof Int32Array ? Module['stopBuffer'] : new Int32Array(Module['stopBuffer']))
  : null;
Module['_activeGen'] = 0;

Module['setStopBuffer'] = function(buf) {
  Module['_stopFlag'] = buf ? (buf instanceof Int32Array ? buf : new Int32Array(buf)) : null;
};

Module['setActiveSearchGen'] = function(gen) {
  Module['_activeGen'] = gen | 0;
};

Module['getRecommendedNnue'] = function() {
  return UTF8ToString(_getRecommendedNnue()) || '';
};

Module['setNnueBuffer'] = function(buf) {
  if (!buf || !buf.byteLength) throw new Error('Invalid NNUE buffer');
  var u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (typeof _setNnueStream === 'function') {
    Module['_nnueSrc'] = u8;
    try {
      _setNnueStream(u8.byteLength);
    } finally {
      Module['_nnueSrc'] = null;
    }
    return;
  }
  var ptr = _malloc(u8.byteLength);
  if (!ptr) throw new Error('Failed to allocate ' + u8.byteLength + ' bytes for NNUE');
  if (typeof updateMemoryViews === 'function') updateMemoryViews();
  Module['HEAPU8'].set(u8, ptr);
  _setNnueBuffer(ptr, u8.byteLength);
};

Module['uci'] = function(command) {
  var sz = lengthBytesUTF8(command) + 1;
  var ptr = _malloc(sz);
  if (!ptr) throw new Error('Failed to allocate ' + sz + ' bytes for UCI command');
  if (typeof updateMemoryViews === 'function') updateMemoryViews();
  stringToUTF8(command, ptr, sz);
  _uci(ptr);
};

Module['print'] = function(data) {
  if (Module['listen']) Module['listen'](data);
};

Module['printErr'] = function(data) {
  if (Module['onError']) Module['onError'](data);
};
