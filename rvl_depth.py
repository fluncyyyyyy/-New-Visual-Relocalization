"""Decode rtabmap 'DEPTHRVL' (Wilson RVL) compressed depth from a DB Data.depth blob.

Canonical copy used by ``export_map_folder.py``.
"""
import numpy as np, struct


class _RVL:
    def __init__(s, words):
        s.w = words; s.pos = 0; s.word = 0; s.nib = 0
    def vle(s):
        value = 0; bits = 29
        while True:
            if s.nib == 0:
                s.word = int(s.w[s.pos]) & 0xFFFFFFFF; s.pos += 1; s.nib = 8
            nibble = s.word & 0xf0000000
            value |= ((nibble << 1) & 0xFFFFFFFF) >> bits
            s.word = (s.word << 4) & 0xFFFFFFFF; s.nib -= 1; bits -= 3
            if not (nibble & 0x80000000):
                return value


def decode_depth(blob):
    """blob: bytes from Data.depth (starts with b'DEPTHRVL'). Returns (H,W) uint16 depth (mm)."""
    if bytes(blob[:8]) != b'DEPTHRVL':
        raise ValueError('not DEPTHRVL')
    cols, rows = struct.unpack('<2i', bytes(blob[8:16]))
    words = np.frombuffer(bytes(blob[16:]), np.uint32)
    d = _RVL(words); out = np.zeros(rows*cols, np.uint16); oi = 0; prev = 0; n = rows*cols
    while n > 0:
        z = d.vle(); n -= z; out[oi:oi+z] = 0; oi += z
        nz = d.vle(); n -= nz
        for _ in range(nz):
            p = d.vle(); delta = (p >> 1) ^ -(p & 1); prev = (prev + delta) & 0xFFFF
            out[oi] = prev; oi += 1
    return out.reshape(rows, cols)


if __name__ == '__main__':
    import argparse, sqlite3, time
    ap = argparse.ArgumentParser()
    ap.add_argument("database")
    A = ap.parse_args()
    c = sqlite3.connect(A.database)
    blob = c.execute('SELECT depth FROM Data WHERE depth IS NOT NULL LIMIT 1').fetchone()[0]
    t0 = time.time(); d = decode_depth(blob); dt = time.time()-t0
    valid = d[d > 0]
    print(f'  decoded {d.shape} in {dt:.1f}s | nonzero {len(valid)}/{d.size} ({100*len(valid)/d.size:.0f}%) '
          f'| depth(mm) min={valid.min()} median={int(np.median(valid))} max={valid.max()}')
