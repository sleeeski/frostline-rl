"""One winter-sunset palette. Every colour on screen comes from here.

Ramps run dark -> light in five steps and are hue shifted: shadows lean to
violet, lights lean to cream. All colours are snapped to 15-bit RGB, like the
hardware this game pretends to run on.
"""
from __future__ import annotations

import numpy as np


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def snap15(a):
    """Snap 8-bit channels to the 5-bit-per-channel gamut."""
    a = np.asarray(a).astype(np.int32)
    q = np.clip((a * 31 + 127) // 255, 0, 31)
    return ((q << 3) | (q >> 2)).astype(np.uint8)


# Key colours
INK = rgb("181832")
VIOLET = rgb("383660")
ASPHALT = rgb("595973")
SNOW_SHADE = rgb("92C9E8")
SNOW_LIGHT = rgb("FFF4DC")
GLACIER = rgb("39E7D7")
SUNSET = rgb("FF9267")
GOLD = rgb("FFD152")
CORAL = rgb("FF4865")
WHITE = rgb("FFFFF6")
HAZE = rgb("E9A99C")          # where the ground meets the sky
HAZE_FAR = rgb("B58DB0")      # lilac that tints distant scenery

_RAMPS = {
    "ink":     "12122A 1C1D3A 2A2C50 41466E 6A739C",
    "rubber":  "111128 1B1B36 2B2B4C 41426A 63688E",
    "char":    "16172F 25284A 3A4068 596490 8C9ABC",   # seal / puffin plumage
    "steel":   "24264A 454A72 737C9E A9B6C8 EAF2EC",
    "cream":   "5F5A8C 9C92B8 D6C6CC FFF4DC FFFFF6",
    "snow":    "5E78BC 8AB8E2 BCDDEE F4EEE2 FFFCF0",
    "coral":   "4E1B4C 98264F DB3558 FF5A66 FFA283",
    "saffron": "74304F BE5638 EE8F2E FFC23E FFEE9C",
    "amber":   "55284C 9C443E DE7A34 FFAE3C FFDF8C",
    "gold":    "6E3A50 B4703A E8A838 FFD152 FFF2AE",
    "orange":  "6A2346 B43C40 F06A38 FF9A4E FFD08E",
    "teal":    "163A5E 17688A 1CA3AC 39E7D7 B4FFE8",
    "blue":    "1C2458 2A4690 3C74C4 64A8E4 B4E0F4",
    "violet":  "1E1B42 383660 524C84 7668A4 A890C4",
    "plum":    "2A1A44 4C2A62 7A3F7C AA6294 DC98AC",
    "wood":    "3E2246 70404E A66C54 D8A070 F6D4A0",
    "pine":    "122A48 174458 22646A 3F9080 86C8A0",
    "asphalt": "32325A 45456A 595973 6C6C88 8686A0",
    "peach":   "8A4A78 C46C80 F49478 FFC090 FFE6BC",
    "rust":    "3C1E46 6E2E4C A8483E D4744A F0AC74",
    "window":  "B8603C E89040 FFC85A FFE68E FFF8CC",
    "flag":    "4E1B4C 98264F DB3558 FF5A66 FFA283",
}
RAMP_ID = {k: i for i, k in enumerate(_RAMPS)}
RAMPS = snap15(np.array([[rgb(c) for c in v.split()] for v in _RAMPS.values()]))


def tone(name: str, i: int) -> tuple[int, int, int]:
    return tuple(int(c) for c in RAMPS[RAMP_ID[name], i])


def mix(a, b, t: float) -> tuple[int, int, int]:
    return tuple(int(round(p + (q - p) * t)) for p, q in zip(a, b))


BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16


def bayer(h: int, w: int) -> np.ndarray:
    """Ordered dither thresholds in (0, 1), tiled to (h, w)."""
    return np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
