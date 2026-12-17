"""Minimal GGUF reader (v2/v3) for the few small tensors and metadata arrays we need (ds41 converter, part A).

Reads the header with pread only; tensor data is fetched per tensor, never the whole file. Types supported: F32, F16.
Own code (no llama.cpp / Larry-DS code copied).
"""
import os
import struct
import numpy as np

_SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
_NP = {0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16, 4: np.uint32, 5: np.int32, 6: np.float32,
       7: np.bool_, 10: np.uint64, 11: np.int64, 12: np.float64}
GGML = {0: ('F32', np.float32), 1: ('F16', np.float16)}


class Gguf:
    def __init__(self, path):
        self.path = path
        self.kv = {}
        self.tensors = {}  # name -> (ggml_type, ne tuple, abs offset)
        with open(path, 'rb') as f:
            self._f = f
            assert f.read(4) == b'GGUF', 'not a GGUF file'
            self.version, = self._rd('I')
            nt, nk = self._rd('QQ')
            for _ in range(nk):
                k = self._str()
                t, = self._rd('I')
                self.kv[k] = self._val(t)
            infos = []
            for _ in range(nt):
                n = self._str()
                nd, = self._rd('I')
                ne = self._rd('Q' * nd)
                ty, = self._rd('I')
                off, = self._rd('Q')
                infos.append((n, ty, ne, off))
            align = int(self.kv.get('general.alignment', 32))
            pos = f.tell()
            base = (pos + align - 1) // align * align
            for n, ty, ne, off in infos:
                self.tensors[n] = (ty, tuple(ne), base + off)
            self._f = None

    def _rd(self, fmt):
        return struct.unpack('<' + fmt, self._f.read(struct.calcsize('<' + fmt)))

    def _str(self):
        n, = self._rd('Q')
        return self._f.read(n).decode('utf8', 'replace')

    def _val(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et, = self._rd('I')
            n, = self._rd('Q')
            if et == 8:
                return [self._str() for _ in range(n)]
            if et == 9:
                return [self._val(9) for _ in range(n)]
            dt = np.dtype(_NP[et]).newbyteorder('<')
            return np.frombuffer(self._f.read(n * dt.itemsize), dt)
        return self._rd(_SCALAR[t])[0]

    def info(self, name):
        """-> (type name, numpy shape [reverse of GGUF ne], byte offset, byte size)"""
        ty, ne, off = self.tensors[name]
        if ty not in GGML:
            raise NotImplementedError(f'{name}: ggml type {ty} not supported (F32/F16 only)')
        n = 1
        for d in ne:
            n *= d
        return GGML[ty][0], tuple(reversed(ne)), off, n * np.dtype(GGML[ty][1]).itemsize

    def read(self, name):
        tn, shape, off, size = self.info(name)
        fd = os.open(self.path, os.O_RDONLY)
        try:
            buf = os.pread(fd, size, off)
        finally:
            os.close(fd)
        assert len(buf) == size
        return np.frombuffer(buf, GGML[self.tensors[name][0]][1]).reshape(shape)
