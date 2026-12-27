"""The panel beside the game picture: what the agent saw, thought and learned at that frame.

Drawn afterwards, on the computer. Nothing in it is an estimate: the numbers are bytes of the console's
RAM, saved by Mesen together with the picture, and the controllers are the rows of the movie.
Used by tools/run_training_and_capture.py.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import ram_map

W, H = 320, 480
LEFT, RIGHT = 14, W - 14
FPS = 39375000 / 655171
BG, LINE, DIM, SOFT, INK = (18, 18, 24), (44, 44, 54), (78, 78, 90), (140, 140, 152), (236, 236, 240)
GREEN, RED, AMBER = (92, 200, 160), (226, 92, 84), (240, 178, 72)
ACTIONS = ("Run + jump", "Run", "Wait", "Walk + jump")
SENSES = ("Enemy near", "Standing high", "Wall ahead", "Pit ahead")
Q0 = ram_map.QTABLE[0]
VAR_BEST, VAR_PREV, VAR_PAD, VAR_LASTX = 0x65, 0x69, 0x6A, 0x6B       # src/agent_ram.inc


# ---- drawing ---------------------------------------------------------------------------------------
@lru_cache(None)
def font(size: int, bold: bool):
    import matplotlib                       # it brings a monospaced font along
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(f"{matplotlib.get_data_path()}/fonts/ttf/{name}", size)


@lru_cache(20000)
def glyphs(s: str, size: int, bold: bool) -> Image.Image:
    """Smooth text in only four shades: a GIF has 256 colours for everything."""
    f = font(size, bold)
    im = Image.new("L", (int(f.getlength(s)) + 2, size + 6))
    ImageDraw.Draw(im).text((0, 0), s, fill=255, font=f)
    return im.point([round(v / 85) * 85 for v in range(256)])


def text(im, x, y, s, color=INK, size=12, bold=False, right=False) -> None:
    g = glyphs(s, size, bold)
    im.paste(color, (x - g.width + 2 if right else x, y), g)


def mix(a, b, t):
    return tuple(round(p + (q - p) * t) for p, q in zip(a, b))


def heat(q: int):
    """Red is bad, green is good, in seven steps each."""
    return mix((38, 38, 48), GREEN if q > 0 else RED, min(7, -(-abs(q) // 9)) / 7)


def controller(d, x, y, pad) -> None:
    on = lambda bit: bool(pad >> bit & 1)
    d.rectangle((x, y, x + 139, y + 47), fill=(200, 200, 204))
    d.rectangle((x + 4, y + 6, x + 135, y + 43), fill=(34, 34, 40))
    dpad(d, x + 25, y + 25, 9, on)
    for i, bit in enumerate((5, 4)):                                        # Select, Start
        d.rectangle((x + 50 + 17 * i, y + 26, x + 62 + 17 * i, y + 31), fill=GREEN if on(bit) else (110, 110, 118))
    for i, bit in enumerate((6, 7)):                                        # B, A
        d.rectangle((x + 87 + 22 * i, y + 17, x + 104 + 22 * i, y + 34), fill=(200, 200, 204))
        d.rectangle((x + 89 + 22 * i, y + 19, x + 102 + 22 * i, y + 32), fill=GREEN if on(bit) else (128, 44, 40))


def dpad(d, x, y, s, on) -> None:
    off, h = (78, 78, 90), s // 2
    for bit, dx, dy in ((0, 1, 0), (1, -1, 0), (2, 0, 1), (3, 0, -1)):
        cx, cy = x + dx * s, y + dy * s
        d.rectangle((cx - h, cy - h, cx + h, cy + h), fill=GREEN if on(bit) else off)
    d.rectangle((x - h, y - h, x + h, y + h), fill=off)


# ---- what happened -----------------------------------------------------------------------------------
def q_table(ram) -> list[int]:
    return [v - 128 for v in ram[Q0: Q0 + 64]]


def follow(ram: dict[int, bytes], first: int, last: int) -> tuple[dict[int, dict], int]:
    """Find the decisions and updates in the RAM after each row of one episode, `last` being the row that
    ends it. Every update is recomputed and has to match the Q table. -> {row: newest of each}, updates"""
    out, now, prev, updates = {}, {}, 0, 0
    for r in range(first, last + 1):
        new, old = ram[r], ram.get(r - 1)
        if old is not None and r > first:
            before, after = q_table(old), q_table(new)
            t = None
            if r == last:
                won = after[prev - 64] > before[prev - 64] or before[prev - 64] >= 61
                t, reward = [64 if won else -64], None
            elif new[VAR_PREV] and new[9] & 3 == 0 and old[0x0E] == 8 and old[0x1D] == 0 and old[0x772] == 3:
                state = new[VAR_PREV] - 64 & ~3
                now = dict(now, state=state >> 2, four=before[state: state + 4], action=new[VAR_PREV] & 3, best=new[VAR_BEST] & 3)
                gain = (new[VAR_LASTX] - old[VAR_LASTX] + 8 & 255) - 8
                top = max(now["four"]) + 128
                reward = (gain + 8 >> 3) - 8
                t = [top - (top >> 3) + reward - 112 + e for e in (-1, 0, 1)]         # the 6502 rounds with its carries
            if t and prev:
                want = [q - 128 for v in t for q in [((v + 128 + before[prev - 64] + 128 >> 1) + before[prev - 64] + 128 + 1) >> 1]]
                rest = [i for i in range(64) if before[i] != after[i] and i != prev - 64]
                if after[prev - 64] not in want or rest:
                    raise SystemExit(f"row {r}: the panel does not understand this Q update: "
                                     f"{before[prev - 64]} -> {after[prev - 64]}, expected {want}, others {rest}")
                now = dict(now, update=(prev - 64, before[prev - 64], after[prev - 64], reward, t[0] > 0))
                updates += 1
            elif before != after:
                raise SystemExit(f"row {r}: the Q table changed without a decision")
            if r != last:
                prev = new[VAR_PREV] or prev
        out[r] = now
    return out, updates


def snapshot(ram: bytes) -> dict:
    """For a single frame of a time lapse: the decision that is being carried out."""
    if not ram[VAR_PREV]:
        return {}
    i = ram[VAR_PREV] - 64
    return dict(state=i >> 2, four=q_table(ram)[i & ~3: (i & ~3) + 4], action=i & 3, best=ram[VAR_BEST] & 3)


# ---- the panel ---------------------------------------------------------------------------------------
def draw(row: int, pads, speed: str, mark: dict, ram: bytes, episode=None, now=None, history=(), total=80, explore=0.0, cells=None):
    """-> 480 x 320 RGB. history: (max x, cleared) of every episode so far, the current one last."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((LEFT, 13, LEFT + 2, 30), fill=GREEN)
    text(im, LEFT + 10, 10, "6502 Q-learning", size=17, bold=True)
    s = row / FPS
    text(im, LEFT + 10, 34, f"{int(s) // 60:02}:{s % 60:05.2f}   " + (f"Episode {episode} of {total}" if episode else "World 1-2"), SOFT)
    text(im, RIGHT, 34, speed, AMBER, right=True)
    rule = lambda y: d.line((LEFT, y, RIGHT, y), fill=LINE)
    rule(56)

    text(im, LEFT, 62, "Controller inputs")
    text(im, RIGHT, 62, "in use" if any(pads) else "idle ($00)", AMBER if any(pads) else GREEN, right=True)
    for i, p in enumerate(pads):
        x = LEFT + 153 * i
        controller(d, x, 82, p)
        text(im, x, 132, f"P{i + 1} " + "".join(c if p >> b & 1 else "." for b, c in enumerate("RLDUTSBA")), GREEN if p else DIM, 11)
    rule(151)
    if episode is None:
        boot_part(im, d, row, mark, ram, cells)
    else:
        agent_part(im, d, rule, ram, now, history, total, explore)
    return np.asarray(im)


def boot_part(im, d, row, mark, ram, cells) -> None:
    if row < mark["stage0"]:
        text(im, LEFT, 160, "Glitch run")
        for i, l in enumerate(("Recorded input plays World 1-2", "until the game runs the bytes of",
                               "the controllers as 6502 code.", "", "Exploit: ratnes, Mikola Lysenko")):
            text(im, LEFT, 184 + 17 * i, l, SOFT)
        return
    loader = row < mark["stage1"]
    text(im, LEFT, 160, "Typing a loader" if loader else "Typing the agent")
    if loader:
        first, data = min(cells), bytes(cells[a] for a in sorted(cells))
        good = [ram[first + i] == v for i, v in enumerate(data)]
        done, size, what = sum(good), len(data), "one instruction per frame"
    else:
        first, size, what = 0x200, 512, "two bytes per frame"
        done = min(size, 2 * (row - mark["stage1"] + 1))
        good = [i < done for i in range(size)]
    text(im, RIGHT, 160, f"{done} / {size} bytes", GREEN, right=True)
    text(im, LEFT, 178, what, SOFT)
    d.rectangle((LEFT, 200, RIGHT, 203), fill=LINE)
    d.rectangle((LEFT, 200, LEFT + (RIGHT - LEFT) * done // size, 203), fill=GREEN)
    top = max(0, min((done - 1) // 8 - 13, size // 8 - 14)) if not loader else 0
    for line in range(14):
        at = 8 * (top + line)
        if at >= size:
            break
        y = 214 + 18 * line
        text(im, LEFT, y, f"${first + at:04X}", DIM)
        for i in range(at, min(at + 8, size)):
            text(im, LEFT + 52 + 30 * (i - at), y, f"{ram[first + i]:02X}" if good[i] else "..", GREEN if good[i] else DIM)


def agent_part(im, d, rule, ram, now, history, total, explore) -> None:
    now = now or {}
    state, action = now.get("state"), now.get("action")
    text(im, LEFT, 157, "It sees")
    for i, name in enumerate(SENSES):
        on = state is not None and bool(state >> 3 - i & 1) == (i == 2)     # only WALL is stored as a 1
        y = 176 + 16 * i
        d.rectangle((LEFT, y + 4, LEFT + 6, y + 10), fill=GREEN if on else LINE)
        text(im, LEFT + 14, y, name, INK if on else DIM)
    d.rectangle((174, 160, RIGHT, 238), outline=LINE, fill=(24, 24, 31))
    text(im, 182, 164, "Output $06FC", SOFT, 11)
    pad = ram[VAR_PAD] if state is not None else 0
    dpad(d, 201, 200, 9, lambda bit: bit != 3 and bool(pad >> bit & 1))     # Up does nothing here
    for i, bit in enumerate((6, 7)):
        on = pad >> bit & 1
        d.rectangle((240 + 28 * i, 189, 261 + 28 * i, 210), fill=GREEN if on else (40, 40, 50))
        text(im, 246 + 28 * i, 191, "BA"[i], BG if on else DIM, 14, True)
    text(im, 182, 219, ACTIONS[action] if state is not None else "-", GREEN, 11)
    rule(247)

    text(im, LEFT, 253, "Q value of each move")
    if state is not None:
        lucky = action != now["best"]
        text(im, RIGHT, 253, "random move" if lucky else "best move", AMBER if lucky else GREEN, right=True)
    for i, name in enumerate(ACTIONS):
        y, q, chosen = 272 + 16 * i, now["four"][i] if state is not None else 0, i == action
        text(im, LEFT, y, name, INK if chosen else SOFT)
        d.line((187, y + 1, 187, y + 13), fill=DIM)
        if q:
            d.rectangle((min(187, 187 + q), y + 4, max(187, 187 + q), y + 10), fill=(GREEN if q > 0 else RED) if chosen else DIM)
        text(im, RIGHT, y, f"{q:+d}" if state is not None else "-", INK if chosen else SOFT, right=True)
    rule(341)

    text(im, LEFT, 347, "Q table: 16 states x 4 moves")
    if "update" in now:
        cell, old, new, reward, good = now["update"]
        why = f"reward {reward:+d}" if reward is not None else "flagpole +64" if good else "death -64"
        text(im, LEFT, 365, "Last update", SOFT)
        text(im, 102, 365, f"{old:+d} > {new:+d}", GREEN if new > old else RED if new < old else SOFT)
        text(im, RIGHT, 365, why, SOFT if reward is not None else GREEN if good else RED, right=True)
    for i, q in enumerate(q_table(ram)):
        x, y = LEFT + 18 * (i >> 2) + 2, 385 + 10 * (i & 3)
        d.rectangle((x, y, x + 15, y + 7), fill=heat(q))
        if "update" in now and now["update"][0] == i:
            d.rectangle((x - 1, y - 1, x + 16, y + 8), outline=INK)
    rule(430)

    text(im, LEFT, 434, "Distance, green = cleared", size=11)
    text(im, RIGHT, 434, f"explores {100 * explore:.2g}%", SOFT, 11, right=True)
    step = (RIGHT - LEFT) / total
    for i in range(total):
        x = round(LEFT + i * step)
        x2 = max(x, round(LEFT + (i + 1) * step) - 2)
        if i < len(history):
            far, won = history[i]
            d.rectangle((x, 474 - round(20 * min(1, far / 3161)), x2, 474),
                        fill=GREEN if won else INK if i == len(history) - 1 else SOFT)
        else:
            d.rectangle((x, 474, x2, 474), fill=LINE)
