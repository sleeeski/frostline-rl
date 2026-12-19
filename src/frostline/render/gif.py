"""Minimal animated GIF writer (GIF89a, one global palette, LZW), so a clip
needs no ffmpeg or imaging library. Built for this game's art: everything is
drawn from a limited palette, so frames have few colours. When there are more
than 256, the 128 most frequent are kept, 128 more are spread out by
farthest-point sampling, and every colour maps to its nearest kept entry.
Frames after the first store only the rectangle that changed.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _palette(frames: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    keys = [(f[..., 0].astype(np.uint32) << 16) | (f[..., 1].astype(np.uint32) << 8) | f[..., 2]
            for f in frames]
    colours, counts = np.unique(np.concatenate([k.ravel() for k in keys]), return_counts=True)
    if len(colours) <= 256:
        keep = colours
    else:
        # half the table for the most frequent colours, the other half spread out
        # by farthest-point sampling, so rare colours are never far from an entry
        order = np.argsort(-counts, kind="stable")
        keep = list(colours[order[:128]])
        rest = colours[order[128:]]
        pts = np.stack([(rest >> 16) & 255, (rest >> 8) & 255, rest & 255], 1).astype(np.int32)
        kp = np.stack([(np.array(keep) >> 16) & 255, (np.array(keep) >> 8) & 255, np.array(keep) & 255], 1)
        dist = ((pts[:, None, :] - kp[None, :, :].astype(np.int32)) ** 2).sum(2).min(1)
        for _ in range(128):
            i = int(np.argmax(dist))
            keep.append(rest[i])
            dist = np.minimum(dist, ((pts - pts[i]) ** 2).sum(1))
        keep = np.array(sorted(keep), dtype=np.uint32)
    rgb = np.stack([(keep >> 16) & 255, (keep >> 8) & 255, keep & 255], 1).astype(np.int32)
    lookup = {}
    for c in colours.tolist():
        i = int(np.searchsorted(keep, c))
        if i < len(keep) and keep[i] == c:
            lookup[c] = i
        else:
            v = np.array([(c >> 16) & 255, (c >> 8) & 255, c & 255])
            lookup[c] = int(np.argmin(((rgb - v) ** 2).sum(1)))
    src = np.array(list(lookup), dtype=np.uint32)
    dst = np.array(list(lookup.values()), dtype=np.uint8)
    order = np.argsort(src)
    src, dst = src[order], dst[order]
    indexed = [dst[np.searchsorted(src, k)] for k in keys]
    table = np.zeros((256, 3), np.uint8)
    table[:len(rgb)] = rgb
    return table, indexed


def _lzw(data: bytes, min_size: int = 8) -> bytes:
    clear, end = 1 << min_size, (1 << min_size) + 1
    out, bits, nbits = bytearray(), 0, 0
    size = min_size + 1

    def emit(code):
        nonlocal bits, nbits
        bits |= code << nbits
        nbits += size
        while nbits >= 8:
            out.append(bits & 255)
            bits >>= 8
            nbits -= 8
    table = {bytes([i]): i for i in range(clear)}
    nxt = end + 1
    emit(clear)
    w = b""
    for b in data:
        wc = w + bytes((b,))
        if wc in table:
            w = wc
            continue
        emit(table[w])
        if nxt < 4096:
            table[wc] = nxt
            nxt += 1
            if nxt > (1 << size) and size < 12:
                size += 1
        else:
            emit(clear)
            table = {bytes([i]): i for i in range(clear)}
            nxt, size = end + 1, min_size + 1
        w = bytes((b,))
    if w:
        emit(table[w])
    emit(end)
    if nbits:
        out.append(bits & 255)
    blocks = bytearray([min_size])
    for i in range(0, len(out), 255):
        chunk = out[i:i + 255]
        blocks.append(len(chunk))
        blocks += chunk
    blocks.append(0)
    return bytes(blocks)


def write_gif(path: str | Path, frames: list[np.ndarray], delays_cs: list[int], loop: bool = True) -> Path:
    """``frames``: (H, W, 3) uint8 arrays of one size. ``delays_cs``: per frame,
    in hundredths of a second (browsers treat < 2 as 10, so keep >= 2)."""
    if not frames or len(frames) != len(delays_cs):
        raise ValueError("need one delay per frame, and at least one frame")
    h, w = frames[0].shape[:2]
    table, indexed = _palette(frames)
    out = bytearray(b"GIF89a")
    out += struct.pack("<HHBBB", w, h, 0xF7, 0, 0)          # global table, 256 entries
    out += table.tobytes()
    if loop:
        out += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"
    prev = None
    for idx, delay in zip(indexed, delays_cs):
        if prev is None:
            y0, x0, y1, x1 = 0, 0, h, w
        else:
            diff = idx != prev
            if not diff.any():
                y0, x0, y1, x1 = 0, 0, 1, 1
            else:
                rows, cols = np.flatnonzero(diff.any(1)), np.flatnonzero(diff.any(0))
                y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        out += b"\x21\xF9\x04" + struct.pack("<BHBB", 0x04, max(2, int(delay)), 0, 0)
        out += b"\x2C" + struct.pack("<HHHHB", x0, y0, x1 - x0, y1 - y0, 0)
        out += _lzw(idx[y0:y1, x0:x1].tobytes())
        prev = idx
    out += b"\x3B"
    path = Path(path)
    path.write_bytes(bytes(out))
    return path
