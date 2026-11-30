"""The prover's randomness (zkpcs.rand_field, a ChaCha20 stream on the GPU): the device ChaCha20 matches the
RFC 8439 test vector and a reference implementation over many blocks; each field element is its block's
128-bit words reduced mod p; the elements are below p and their bytes and residues look uniform."""
import os
import struct
import numpy as np

M = 0xFFFFFFFF


def _ref_block(key, ctr, nonce):
    """RFC 8439 section 2.3 (pure Python)."""
    def rotl(a, b):
        return ((a << b) | (a >> (32 - b))) & M

    def qr(x, a, b, c, d):
        x[a] = (x[a] + x[b]) & M; x[d] = rotl(x[d] ^ x[a], 16)
        x[c] = (x[c] + x[d]) & M; x[b] = rotl(x[b] ^ x[c], 12)
        x[a] = (x[a] + x[b]) & M; x[d] = rotl(x[d] ^ x[a], 8)
        x[c] = (x[c] + x[d]) & M; x[b] = rotl(x[b] ^ x[c], 7)
    s = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574] + list(key) + [ctr] + list(nonce)
    x = list(s)
    for _ in range(10):
        qr(x, 0, 4, 8, 12); qr(x, 1, 5, 9, 13); qr(x, 2, 6, 10, 14); qr(x, 3, 7, 11, 15)
        qr(x, 0, 5, 10, 15); qr(x, 1, 6, 11, 12); qr(x, 2, 7, 8, 13); qr(x, 3, 4, 9, 14)
    return [(a + b) & M for a, b in zip(x, s)]


def test_rng():
    import torch
    from zk.field import P
    from zk.recur_glm.zkpcs import chacha_blocks, rand_field
    # RFC 8439 2.3.2: key 00..1f, counter 1, nonce 00:00:00:09:00:00:00:4a:00:00:00:00
    key = struct.unpack("<8I", bytes(range(32)))
    nonce = struct.unpack("<3I", bytes.fromhex("000000090000004a00000000"))
    want = bytes.fromhex("10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e"
                         "d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e")
    got = chacha_blocks(key, 1, c0=1, nonce=nonce, raw=True).get().tobytes()
    assert got == want, "ChaCha20: RFC 8439 test vector"
    assert struct.unpack("<16I", want) == tuple(_ref_block(key, 1, nonce))
    # random key, 300 blocks from a counter near 2^32 - 300: words and field elements against the reference
    key = struct.unpack("<8I", os.urandom(32))
    c0 = (1 << 32) - 300
    raw = chacha_blocks(key, 300, c0=c0, raw=True).get().reshape(300, 16)
    fe = chacha_blocks(key, 300, c0=c0).get().reshape(300, 2)
    for i in range(300):
        ref = _ref_block(key, c0 + i, (0, 0, 0))
        assert list(raw[i]) == ref, f"block {i}"
        for e in range(2):                      # 256 stream bits per element
            v = sum(ref[8 * e + j] << (32 * j) for j in range(8))
            assert int(fe[i, e]) == v % P, f"block {i}, element {e}"
    print("ChaCha20 on the GPU: RFC 8439 vector, 300 blocks and their field elements match the reference")
    # rand_field: below p, distinct streams per call, uniform-looking
    n = 1 << 24
    a = rand_field(n).cpu().numpy().view(np.uint32).astype(np.int64)
    b = rand_field(n).cpu().numpy().view(np.uint32).astype(np.int64)
    assert a.shape == (n,) and (a < P).all() and (a >= 0).all() and not np.array_equal(a, b)
    assert rand_field(0).numel() == 0 and rand_field(5).numel() == 5
    mean = a.mean() / (P - 1)
    assert abs(mean - 0.5) < 6 * (1 / np.sqrt(12 * n)), mean
    for m in (2, 3, 256, 1009):                     # residues mod small m: chi-square, 6 sigma
        c = np.bincount(a % m, minlength=m)
        chi = ((c - n / m) ** 2 / (n / m)).sum()
        assert abs(chi - (m - 1)) < 6 * np.sqrt(2 * (m - 1)), (m, chi)
    lo = np.bincount(a & 0xFF, minlength=256)       # low byte
    chi = ((lo - n / 256) ** 2 / (n / 256)).sum()
    assert abs(chi - 255) < 6 * np.sqrt(510), chi
    print(f"rand_field: 2^24 elements below p, mean {mean:.5f}, residue and byte frequencies uniform (6 sigma)")


if __name__ == "__main__":
    test_rng()
