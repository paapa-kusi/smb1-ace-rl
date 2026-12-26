#!/usr/bin/env python3
"""Which RAM does Super Mario Bros. leave alone, and does it leave the agent alone?

1. The unmodified game, without the agent. Random button mashing in 1-1, 1-2 and 1-3, small, big
   and with fire flower, from the start and from later pages, with everything that comes with it:
   jumps, stomps, coins, blocks, pipes, deaths, respawns, sound. Every RAM write by a ROM
   instruction is counted, and what nobody wrote is free.
2. The same game with the agent in it, for many complete training runs. Every ROM write into a
   byte that belongs to the agent is an error, and so is a stack that comes down to its code.

The game also wipes whole pages ($90CC) at power-on and between areas. Those writes are left out
of the first part: the agent starts new lives without that routine's page loop. The second part
counts everything.

Mesen 2 watches the same bytes and the stack during the recorded run (tools/run_training_and_capture.py).
"""
from __future__ import annotations

import argparse
import collections
import itertools
import random
from concurrent.futures import ThreadPoolExecutor

import asm6502
import fastnes
import ram_map
import romfile

CONTINUE_GAME, LOAD_AREA = 0x9264, 0x8FE4       # where to pick a level; where to pick a page
R, L, DOWN, B, A = 0x01, 0x02, 0x04, 0x40, 0x80
MOVES = [R | B] * 4 + [R | B | A] * 6 + [R | A] * 3 + [R, A, B, L | B, L | A, DOWN, 0]
MAX_PAGE = {1: 10, 2: 9, 3: 8}

HOLES = ram_map.HOLES + [ram_map.HOOK]
# Writes that cannot happen while the agent runs: {byte: ROM instruction}.
#   $0764        INC when Start is pressed on the title screen
#   $07D7-$07DC  the TOP score, stored when a score beats it. The agent's code there reads as a
#                number no score can beat; asm6502.check_agent makes sure of that.
EXPECTED = {0x764: 0x82EC, **{a: 0x8FB2 for a in range(0x7D7, 0x7DD)}}
RESIDENT = ({a for lo, hi in HOLES for a in range(lo, hi + 1)}
            | {ram_map.SPARE, *ram_map.VARS, *range(ram_map.QTABLE[0], sum(ram_map.QTABLE))})


def play_vanilla(prg: bytes, level: int, seed: int, frames: int) -> tuple[dict, int, collections.Counter]:
    """-> ({RAM byte: last ROM instruction that wrote it}, deepest stack address, what happened)"""
    rng = random.Random(level * 1000 + seed)
    n = fastnes.power_on(prg).go(60)
    n.ram[0x7A7] = rng.randrange(1, 256)
    seen = collections.Counter()
    n.trace = 1
    pad = 0
    n.lowsp = 255
    end, wait, was = n.frame + frames, 0, None
    while n.frame < end:
        if n.ram[0x770] != 1:                               # title screen or game over: press Start
            pad = 0x10 if n.frame // 8 & 1 else 0
            wait = 1
        elif wait <= 0:
            pad, wait = rng.choice(MOVES), rng.randrange(4, 40)
        wait -= 1
        now = n.frame
        while n.frame == now:
            for stop in (CONTINUE_GAME, LOAD_AREA):
                if n.pc == stop:
                    if stop == CONTINUE_GAME:
                        n.ram[0x75F], n.ram[0x75C], n.ram[0x760] = 0, level - 1, (0, 2, 3)[level - 1]
                    else:
                        n.ram[0x75B] = rng.choice([0, rng.randrange(MAX_PAGE[level])])
                        n.ram[0x75A] = 2
                        n.ram[0x756] = rng.randrange(3)     # small, big, fire
                        n.ram[0x754] = n.ram[0x756] == 0
                        seen["starts"] += 1
                    n.go(1, pad, stop + 3)                  # past the JSR, or past the LDY and on
                    break
            else:
                n.go(1, pad, LOAD_AREA if n.ram[0x770] == 1 and n.ram[0x772] == 0 else CONTINUE_GAME)
        sub = n.ram[0x0E]
        if sub != was and n.ram[0x770] == 1:
            seen[{11: "deaths", 6: "deaths", 4: "flagpoles", 3: "pipes", 2: "pipes", 9: "growing", 10: "shrinking", 12: "fire"}.get(sub, "")] += 1
        was = sub
    return {x: n.WP[x] for x in range(2048) if n.W[x]}, 0x100 + n.lowsp, seen


def with_seed(units: dict, seed: int) -> dict:
    boot = dict(units["boot"])
    at = boot["sym"]["Seed"] - boot["org"]
    boot["code"] = boot["code"][:at] + seed.to_bytes(2, "little") + boot["code"][at + 2:]
    return dict(units, boot=boot)


def seeds(count: int) -> list[int]:
    """Seeds for statistics. The published run's own seed is not among them."""
    every = (asm6502.SEED + 257 * i & 0xFFFF for i in range(1, 60_000))
    return list(itertools.islice((s for s in every if s not in asm6502.DEAD_SEEDS and s != asm6502.SEED), count))


def watch_agent(prg: bytes, units: dict, episodes: int):
    n = fastnes.boot(prg, units)
    n.go(1)                         # boot.asm has done its copying
    n.trace, n.lowsp = 2, 255       # 2: count the page wipes too
    got = len(fastnes.train(n, units, episodes))
    # The page-0 wipe at every new life may clear the variables: the agent counts on it. $006C is a free
    # byte next to them, so the wipe is all that ever writes there and tells how often it happened.
    wipes = n.W[0x6C]
    hits = {a: (n.W[a], n.WP[a]) for a in sorted(RESIDENT) if n.W[a] != (wipes if a in ram_map.VARS else 0)}
    reads = {a: n.RP[a] for a in RESIDENT if n.Rd[a]}
    return got, n.frame, hits, reads, 0x100 + n.lowsp


def spans(cells) -> list[tuple[int, int]]:
    out = []
    for a in sorted(cells):
        if out and a == out[-1][1] + 1:
            out[-1][1] = a
        else:
            out.append([a, a])
    return [tuple(s) for s in out]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rom")
    p.add_argument("--games", type=int, default=24, help="mashing sessions per level")
    p.add_argument("--frames", type=int, default=30_000, help="frames per session")
    p.add_argument("--runs", type=int, default=32, help="training runs with different random seeds")
    p.add_argument("--episodes", type=int, default=80)
    a = p.parse_args()
    prg = romfile.load(a.rom).prg
    units = asm6502.build(verbose=False)
    lines, bad = [], []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    with ThreadPoolExecutor() as ex:
        say(f"1. unmodified SMB1, random play, {a.games} x {a.frames} frames per level")
        written = {}
        for level in (1, 2, 3):
            runs = list(ex.map(lambda s: play_vanilla(prg, level, s, a.frames), range(a.games)))
            writer = {x: pc for w, _, _ in runs for x, pc in w.items()}
            written[level] = set(writer)
            seen = sum((s for _, _, s in runs), collections.Counter())
            clash = sorted(written[level] & RESIDENT)
            say(f"   1-{level}: {len(written[level])} of 2048 bytes written, stack down to ${min(s for _, s, _ in runs):04X}; "
                + ", ".join(f"{v} {k}" for k, v in sorted(seen.items()) if k))
            say("        written bytes that the agent uses: " + (", ".join(f"${x:04X} by ${writer[x]:04X}" for x in clash) or "none"))
            clash = [x for x in clash if EXPECTED.get(x) != writer[x]]
            say("        of these, not explained in EXPECTED: " + (", ".join(f"${x:04X}" for x in clash) or "none"))
            if level == 1 and clash:
                bad.append("SMB1 writes to the agent's RAM in 1-1")
        free = set(range(2048)) - written[1]
        say(f"   free in 1-1 outside pages 2, 3 and 5: "
            + ", ".join(f"${x:04X}-${y:04X}" for x, y in spans(x for x in free if x >> 8 not in (2, 3, 5)) if y - x > 2))
        say()
        say(f"2. with the agent, {a.runs} training runs of {a.episodes} episodes")
        runs = list(ex.map(lambda s: watch_agent(prg, with_seed(units, s), a.episodes), seeds(a.runs)))
    hits = collections.Counter()
    reads = {}
    for got, _, h, r, _ in runs:
        hits.update({(x, pc): c for x, (c, pc) in h.items()})
        reads |= r
        if got != a.episodes:
            bad.append(f"a run ended after {got} episodes")
    low = min(r[4] for r in runs)
    say(f"   {sum(r[0] for r in runs)} episodes, {sum(r[1] for r in runs):,} frames")
    say(f"   ROM writes into the agent's {len(RESIDENT)} bytes: {sum(hits.values())}"
        + "".join(f"\n      ${x:04X} by ${pc:04X}, {c} times" for (x, pc), c in hits.items()))
    say(f"   deepest stack byte ${low:04X}; the agent's code ends below ${ram_map.STACK_FLOOR:04X}")
    say("   ROM instructions that read these bytes: " + ", ".join(f"${pc:04X} (${min(x for x in reads if reads[x] == pc):04X})" for pc in sorted(set(reads.values()))))
    say("      ($E3EB is BIT $01A9, which only hides an LDA #1; $8FA4 compares scores with the TOP score)")
    if hits:
        bad.append("ROM writes into the agent")
    if low < ram_map.STACK_FLOOR:
        bad.append("the stack reached the agent")
    say()
    say("FAILED: " + "; ".join(bad) if bad else "OK: no collisions")
    asm6502.save(romfile.BUILD / "ram_report.txt", ("\n".join(lines) + "\n").encode())
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
