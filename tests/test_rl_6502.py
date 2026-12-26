#!/usr/bin/env python3
"""Tests of the assembled 6502 bytes. Run: python tests/test_rl_6502.py

NoRom    runs pieces of the agent, from the addresses where they really live, on the small strict
         6502 of tools/nes6502.py.
WithRom  runs the whole agent inside your own SMB1 dump on tools/fastnes.py and compares it with
         models written in Python from the game state alone. Skipped without a ROM or a C compiler.
"""
from __future__ import annotations

import collections
import ctypes
import random
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import asm6502                      # noqa: E402
import encode_ace_inputs as ace     # noqa: E402
import nes6502                      # noqa: E402
import ram_map                      # noqa: E402

UNITS = asm6502.build(verbose=False)
AGENT, SYM = UNITS["agent"], UNITS["agent"]["sym"]
_, _, LISTING = asm6502.assemble_file(asm6502.BUILD / "rl_agent_placed.asm", 0x0100)
EXPLORE = bytes([0x90, 0x0A, 0x09, 0xFC, 0xFC, 0xFC, 0xFB, 0xFB, 0xFE, 0xFF])       # what is at $B42F
PADS = bytes([0xE9, 0x61, 0x0C, 0x81])                                              # and at $AC22


def at(text: str, nth=0) -> int:
    """Address of an instruction in the placed code."""
    return sorted(pc for pc, code, t in LISTING if code and t.strip() == text)[nth]


def target(m: int, dx: int) -> int:
    """Q target from the documentation: 7/8 of the best next value plus the reward."""
    return m - (m >> 3) + SYM["LIVING"] + ((SYM["SLACK"] + dx) >> 3)


class Cpu(nes6502.NES):
    def __init__(self):
        super().__init__(exec_ranges=((0x0100, 0x0800),))
        for a, code in AGENT["chunks"]:
            self.ram[a: a + len(code)] = code
        self.s = 0xF8

    def rd(self, a):
        for base, table in ((SYM["Explore"], EXPLORE), (SYM["Pads"], PADS)):
            if base <= a < base + len(table):
                return table[a - base]
        return super().rd(a)

    def go(self, start, stop):
        self.pc, self.s = start, 0xF8
        return self.run(lambda n: n.pc == stop, 200)


class NoRom(unittest.TestCase):
    def test_every_byte_is_in_a_verified_hole(self):
        holes = [a for lo, hi in ram_map.HOLES + [ram_map.HOOK] for a in range(lo, hi + 1)]
        q = range(ram_map.QTABLE[0], sum(ram_map.QTABLE))
        code = [a + i for a, c in AGENT["chunks"] for i in range(len(c))]
        everything = code + list(q) + [ram_map.SPARE, *ram_map.VARS]
        self.assertEqual(len(holes), len(set(holes)))
        self.assertEqual(len(everything), len(set(everything)))
        self.assertLessEqual(set(code), set(holes))
        self.assertEqual(SYM["Hook"], ram_map.HOOK[0])
        self.assertFalse([a for a in everything if 0x200 <= a < 0x400], "sprites and VRAM buffers are off limits")
        self.assertLess(max(a for a in everything if a < 0x200), ram_map.STACK_FLOOR)

    def test_movie_is_empty_after_the_boot(self):
        movie = ace.Movie(UNITS)
        path = asm6502.BUILD / "test.fm2"
        movie.write_fm2(path, 5000)
        ace.verify(path, movie, UNITS)
        rows = [ace.fm2_to_pads(r)[:2] for r in ace.read_fm2(path)[1]]
        self.assertEqual({p for r in rows[movie.mark["boot"]:] for p in r}, {0})
        path.unlink()

    def test_update_for_every_q_and_target(self):
        n, worst = Cpu(), 0
        end = at("sta QBASE,x") + 3
        for q in range(256):
            for t in range(256):
                n.ram[SYM["prev"]], n.ram[0x155], n.a, n.c = 0x55, q, t, 0
                n.go(SYM["Update"], end)
                self.assertEqual(n.ram[0x155], (((t + q) >> 1) + q + 1) >> 1)
                worst = max(worst, abs(n.ram[0x155] - (q + (t - q) / 4)))
        self.assertLess(worst, 1)               # Q += (T - Q) / 4, and never a wrap from +127 to -128

    def test_target(self):
        n = Cpu()
        start = max(pc for pc, c, t in LISTING if c and t.strip() == "bpl Scan") + 2
        rng = random.Random(1)
        slack = SYM["SLACK"] - 1                # a borrow can cost one pixel
        for m in range(1, 215):                 # training runs peak at about 190
            for dx in {-slack, -1, 0, 1, 183, 184, 246, *rng.sample(range(-slack, 247), 12)}:
                last = rng.randrange(256)
                n.ram[SYM["lastx"]], n.ram[SYM["PlayerX"]], n.a, n.c = last, (last + dx) & 255, m, rng.randrange(2)
                n.go(start, SYM["Update"])
                self.assertLessEqual(abs(n.a - target(m, dx)), 1, (m, dx, n.a))
                self.assertEqual(n.c, 0)        # Update relies on it
                self.assertEqual(n.ram[SYM["lastx"]], n.ram[SYM["PlayerX"]])

    def test_prizes(self):
        """AreaNumber is 0 after a death and 1 after the flagpole."""
        n = Cpu()
        for area, prize in ((0, -64), (1, 64)):
            n.ram[SYM["AreaNumber"]], n.c = area, 1
            n.go(at("lsr AreaNumber"), SYM["Update"])
            self.assertEqual((n.a - 128, n.c, n.ram[SYM["AreaNumber"]]), (prize, 0, 0))

    def test_dead_seeds_are_refused(self):
        for seed in asm6502.DEAD_SEEDS:
            with self.assertRaises(SystemExit):
                asm6502.build(verbose=False, seed=seed)

    def test_best_action(self):
        n, rng = Cpu(), random.Random(2)
        for _ in range(2000):
            s = rng.randrange(16)
            q = [rng.choice([1, 127, 128, 129, 255, rng.randrange(1, 256)]) for _ in range(4)]
            i = 0x40 | s * 4
            n.ram[0x100 + i: 0x104 + i] = bytes(q)
            n.x = i
            n.go(at("ldy #3"), max(pc for pc, c, t in LISTING if c and t.strip() == "bpl Scan") + 2)
            self.assertEqual((n.a, n.ram[SYM["best"]]), (max(q), i + q.index(max(q))))

    def test_epsilon_greedy(self):
        n = Cpu()
        for tens in range(10):
            explored = 0
            for r in range(256):
                n.ram[SYM["EpisodeTens"]], n.ram[SYM["Random"]], n.ram[SYM["best"]] = tens, r, 0x56
                other = n.ram[SYM["Random"] + 1] = r * 7 & 255
                n.go(at("ldy EpisodeTens"), at("sta SavedJoypad1"))
                random_action = r & EXPLORE[tens] == 0
                explored += random_action
                want = 0x56 ^ (other & 3) if random_action else 0x56
                self.assertEqual(n.ram[SYM["prev"]], want)
                self.assertEqual(n.ram[SYM["pad"]], PADS[want & 3])
                self.assertEqual(n.a, PADS[want & 3] & 0x7F)        # A is let go for one frame
            self.assertEqual(explored, 256 >> bin(EXPLORE[tens]).count("1"))


def rom_or_skip():
    import fastnes
    import romfile
    try:
        prg = romfile.load().prg
        fastnes.power_on(prg)
        return prg
    except SystemExit as e:
        raise unittest.SkipTest(str(e))


class WithRom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prg = rom_or_skip()

    def start(self, seed=asm6502.SEED):
        import fastnes
        from find_safe_ram import with_seed
        return fastnes.boot(self.prg, with_seed(UNITS, seed))

    def test_rom_entry_points(self):
        p = lambda a, n: self.prg[a - 0x8000: a - 0x8000 + n].hex()
        self.assertEqual(p(SYM["Explore"], 10), EXPLORE.hex())
        self.assertEqual(p(SYM["Pads"], 4), PADS.hex())
        self.assertEqual(p(0x8057, 3), "4c5780")                    # EndlessLoop
        table = next(a for a in range(0x8200, 0x8230) if p(a, 5) == "ad7007" + "2004")      # LDA OperMode / JSR JumpEngine
        entry = table + 6 + 2 * ram_map.OPERMODE
        self.assertEqual(p(entry, 2), "6b07")                       # and entry $46 of it is $076B

    def test_what_the_agent_sees(self):
        """The state bits against the level data and sprite positions, at 3,000 decisions."""
        n = self.start()
        def tile(x, row):
            c = x >> 4 & 31
            return n.ram[(0x500 if c < 16 else 0x5D0) + (c & 15) + row * 16]
        wrong = collections.Counter()
        for _ in range(3000):
            n.go(5000, 0, at("lda EnemyRelX"))
            x, y = n.ram[0x6D] << 8 | n.ram[0x86], n.ram[0xCE]
            foot = (((y + 0x18) & 0xF0) - 0x20 & 0xFF) >> 4
            ahead = (n.ram[0x3AE] - n.ram[0x3AD]) & 255
            want = ahead < SYM["ENEMY_LOOK"], y < SYM["HIGH_LINE"], tile(x + 16, foot) != 0, tile(x + 16, 11) == 0
            n.go(1, 0, at("sta prev"))
            s = n.a >> 2 & 15
            got = not s & 8, not s & 4, bool(s & 2), not s & 1
            for name, a, b in zip(("enemy", "high", "wall", "pit"), want, got):
                wrong[name] += a != b and not (name == "enemy" and abs(ahead - SYM["ENEMY_LOOK"]) <= 1 or ahead in (0, 255))
            n.go(1, 0, 0x8057)
        self.assertEqual(+wrong, collections.Counter())

    def test_every_update_of_a_training_run(self):
        """Reward, target, Q table, exploration and choice, recomputed in Python for 2,000 decisions
        and every end of an episode in between. The scoreboard has to show the progress."""
        n = self.start()
        q0, prev, pad = ram_map.QTABLE[0], SYM["prev"], SYM["pad"]
        last_x, mine, best_x, ends = None, [128] * 64, 40, collections.Counter()
        for _ in range(2000):
            n.go(5000, 0, at("lda EnemyRelX"))
            q = list(n.ram[q0: q0 + 64])
            x, p = n.ram[0x6D] << 8 | n.ram[0x86], n.ram[prev]
            if not p and last_x is not None:            # a new life: the last action got the prize or the penalty
                old, now = mine[last - 0x40], q[last - 0x40]
                lost, won = ((((t + old) >> 1) + old + 1) >> 1 for t in (64, 192))
                self.assertIn(now, (lost, won))
                ends[now == won] += 1
                self.assertTrue(now == lost or last_x > 2900)
                mine[last - 0x40], best_x = now, 40
            self.assertEqual(q, mine)
            best_x = max(best_x, x)
            score = int("".join(map(str, n.ram[0x7E3: 0x7E9])))
            self.assertLessEqual(abs(best_x - 40 - score), 4, (x, score))
            explore = n.ram[0x7A7] & EXPLORE[n.ram[0x7F3]] == 0
            n.go(1, 0, SYM["Update"])
            t = n.a
            n.go(1, 0, at("sta pad"))
            chosen = n.ram[prev] - 0x40
            four = q[chosen & ~3: (chosen & ~3) + 4]
            if p:
                if x - last_x < 255 - SYM["SLACK"]:         # a longer flight wraps, about once in 5,000
                    self.assertLessEqual(abs(t - target(max(four), x - last_x)), 1)
                q[p - 0x40] = (((t + q[p - 0x40]) >> 1) + q[p - 0x40] + 1) >> 1
            self.assertEqual(q, list(n.ram[q0: q0 + 64]))
            mine, last = q, n.ram[prev]
            if not explore:
                self.assertEqual(chosen & 3, four.index(max(four)))
            last_x = x
        self.assertGreater(min(ends[True], ends[False]), 5)

    def test_smb1_plays_as_if_the_agent_were_a_player(self):
        """Fork the machine at the start of an episode: once with the agent, once plain SMB1 with the
        agent's bytes erased and its buttons on controller 1. All other RAM stays equal, every frame."""
        import fastnes
        holes = {a for lo, hi in ram_map.HOLES + [ram_map.HOOK] for a in range(lo, hi + 1)}
        skip = (holes | set(range(0x100, 0x200)) | set(ram_map.VARS) | set(range(8))      # code, stack, scratch
                | set(range(0x7E3, 0x7E9)) | {0x7F3, 0x7F4} | set(range(0x300, 0x341))                     # the two counters, their VRAM update
                | {0x770, 0x6FC, 0x74A, 0x778})                                           # OperMode, joypad copies, $2000 copy
        rti = 0x8181

        def frame(m, pad=0):
            m.go(4, pad, rti)
            m.go(1, pad, 0x8057)

        def episodes(seed):
            n, frames = self.start(seed), 0
            n.go(2).go(1, 0, 0x8057)
            for _ in range(6):
                while n.ram[0x772] == 0 or n.ram[0x7F3: 0x7F5] == getattr(n, "seen", None):
                    frame(n)
                v = fastnes.Nes()
                ctypes.memmove(ctypes.byref(v), ctypes.byref(n), ctypes.sizeof(n))
                v.ram[0x770] = 1
                for a in holes:
                    v.ram[a] = 0
                while True:
                    frame(n)
                    if n.ram[0x772] == 0:
                        break
                    frame(v, n.ram[0x6FC])
                    frames += 1
                    differ = [hex(a) for a in range(2048) if n.ram[a] != v.ram[a] and a not in skip]
                    if differ:
                        return f"seed {seed:#x}, frame {frames}: {differ[:8]}"
            return frames

        with ThreadPoolExecutor() as ex:
            for r in ex.map(episodes, range(1, 9)):
                self.assertIsInstance(r, int, r)
                self.assertGreater(r, 3000)

    def test_no_collisions(self):
        from find_safe_ram import watch_agent, with_seed, seeds
        with ThreadPoolExecutor() as ex:
            for got, _, hits, _, low in ex.map(lambda s: watch_agent(self.prg, with_seed(UNITS, s), 30), seeds(8)):
                self.assertEqual((got, hits), (30, {}))
                self.assertGreaterEqual(low, ram_map.STACK_FLOOR)

    def test_it_learns(self):
        import numpy as np
        import fastnes
        from find_safe_ram import seeds, with_seed
        from run_training_and_capture import without_learning
        def rate(units):
            with ThreadPoolExecutor() as ex:
                runs = ex.map(lambda s: fastnes.train(fastnes.boot(self.prg, with_seed(units, s)), units, 80), seeds(48))
                return np.array([[r["cleared"] for r in run] for run in runs])
        learning, frozen = rate(UNITS), rate(without_learning(UNITS))
        self.assertLess(learning[:, :10].mean(), 0.3)
        self.assertGreater(learning[:, -20:].mean(), 0.6)     # 0.84 over 192 seeds
        self.assertLess(frozen[:, -20:].mean(), 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
