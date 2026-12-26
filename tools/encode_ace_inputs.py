#!/usr/bin/env python3
"""Turn the assembled stages into controller input: one plain FM2 movie, no script.

    rows 0-3449      Mikola Lysenko's run (ratnes): power-on to the ACE in World 1-2, unchanged
    stage 0          one instruction per frame, typed on both controllers, writes the loader into
                     zero page and jumps to it
    stage 1          256 frames, two bytes each: boot.asm with the agent inside it
    after that       nothing. Both controllers stay empty for as long as you like.

How stage 0 works. The prefix leaves OperMode_Task ($0772) at 6, one past the end of the game's
jump table. Every NMI the game reads both controllers into $06FC/$06FD and then jumps to $06FC.
Controller 1 is the opcode, controller 2 the low operand byte, and the zero that SMB1 keeps in
$06FE the high one: `STA $0080` is A+Up+Down+Right on 1 and A on 2. The bytes that follow are
harmless and end in an RTS, so the game comes back next frame for another one. A, X and Y are
always $06, $FF and $0E there, so STA/STX/STY give three starting values and INC/DEC/ASL/LSR
make the rest.

The game drops Start and Select while they are held for a second frame, which would change the
instruction, so the plan never needs either button twice in a row on one controller.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import asm6502

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
PREFIX = ROOT / "third_party" / "ratnes" / "mario-3416.fm2"
MOVIE = BUILD / "smb1_ace_rl.fm2"
HANDOFF_ROW = 3450      # first row of the prefix that types an instruction of its own
EMPTY_ROWS = 215_000    # one hour of nothing; the training needs about 45 minutes
BUTTONS = "RLDUTSBA"    # FM2 column order; column i is bit i of the byte the game sees
START_SELECT = 0x30
OPCODE = dict(STA=0x8D, STX=0x8E, STY=0x8C, INC=0xEE, DEC=0xCE, ASL=0x0E, LSR=0x4E, JMP=0x4C)
REGS = dict(STA=0x06, STX=0xFF, STY=0x0E)
UNARY = {
    "INC": lambda v: (v + 1) & 0xFF,
    "DEC": lambda v: (v - 1) & 0xFF,
    "ASL": lambda v: (v << 1) & 0xFF,
    "LSR": lambda v: v >> 1,
}
IDLE = ("ASL", 0x00)    # the junk after $06FC shifts $0000 every frame anyway


# ---- stage 0 --------------------------------------------------------------------------------
def recipes() -> dict[int, tuple[str, ...]]:
    """Shortest instruction sequence that leaves each value in a cell of unknown contents."""
    best = {v: (op,) for op, v in REGS.items()}
    todo = collections.deque(best)
    while todo:
        v = todo.popleft()
        for op, f in UNARY.items():
            if f(v) not in best:
                best[f(v)] = best[v] + (op,)
                todo.append(f(v))
    return best


def plan_stage0(cells: dict[int, int], entry: int) -> list[tuple[str, int]]:
    """Order the instructions so neither controller repeats Start or Select."""
    rec = recipes()
    left = {a: collections.deque(rec[v]) for a, v in cells.items()}
    out, held = [], (START_SELECT, START_SELECT)  # assume the worst about the prefix
    while left:
        ok = [a for a, q in left.items()
              if not (OPCODE[q[0]] & held[0] & START_SELECT or a & held[1] & START_SELECT)]
        if ok:
            # Cells whose address needs both buttons can only follow one that needs none.
            share = collections.Counter()
            for a, q in left.items():
                share[a & START_SELECT] += len(q)
            a = max(ok, key=lambda a: (share[a & START_SELECT], len(left[a]), -a))
            op = (left[a].popleft(), a)
            if not left[a]:
                del left[a]
        else:
            op = IDLE
        out.append(op)
        held = OPCODE[op[0]], op[1]
    if entry & held[1] & START_SELECT:
        out.append(IDLE)
    return out + [("JMP", entry)]


def stage0_rows(plan) -> list[tuple[int, int]]:
    return [(OPCODE[op], a) for op, a in plan]


# ---- movie ----------------------------------------------------------------------------------
def pads_to_fm2(*pads: int) -> str:
    """Two controllers, or four for a movie with a Four Score."""
    return "|0|" + "".join("".join(c if v >> i & 1 else "." for i, c in enumerate(BUTTONS)) + "|" for v in pads) + "|"


def fm2_to_pads(line: str) -> tuple[int, ...]:
    """Two controllers, or all four of a Four Score movie."""
    parts = line.split("|")[2:]
    f = lambda s: sum(1 << i for i, c in enumerate(s[:8]) if c not in " .")
    return tuple(map(f, parts[: 4 if len(parts) > 5 else 2]))


def read_fm2(path: Path) -> tuple[list[str], list[str]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [l for l in lines if l and l[0] != "|"], [l for l in lines if l[:1] == "|"]


class Movie:
    """All rows plus the row number at which each part starts."""

    def __init__(self, units: dict, prefix: Path = PREFIX):
        self.header, rows = read_fm2(prefix)
        self.prefix_rows = rows[:HANDOFF_ROW]
        loader = units["stage1_loader"]
        self.cells = {loader["org"] + i: b for i, b in enumerate(loader["code"])}
        self.plan = plan_stage0(self.cells, loader["org"])
        data = units["boot"]["code"].ljust(asm6502.PAYLOAD_MAX, b"\0")
        stage0 = stage0_rows(self.plan)
        stage1 = [(data[i], data[i + 1]) for i in range(0, len(data), 2)]
        self.pads = stage0 + stage1
        self.mark = dict(stage0=HANDOFF_ROW, stage1=HANDOFF_ROW + len(stage0), boot=HANDOFF_ROW + len(self.pads))

    def rows(self, empty=0) -> list[tuple[int, int]]:
        return [fm2_to_pads(r)[:2] for r in self.prefix_rows] + self.pads + [(0, 0)] * empty

    def write_fm2(self, path: Path, empty: int) -> None:
        head = [h for h in self.header if not h.startswith("comment")]
        head += [
            "comment author ratnes (World 1-2 ACE, rows 0-3449); smb1-ace-rl (rows 3450 on)",
            *(f"comment row {r} {n}" for n, r in self.mark.items()),
            f"comment from row {self.mark['boot']} on both controllers are empty",
        ]
        rows = self.prefix_rows + [pads_to_fm2(*p) for p in self.pads + [(0, 0)] * empty]
        Path(path).write_text("\n".join(head + rows) + "\n", encoding="utf-8", newline="\n")


# ---- round trip -----------------------------------------------------------------------------
def replay(rows: list[tuple[int, int]]) -> dict:
    """Decode the finished movie the way the console does and return what lands in RAM.

    Independent of the planner: applies SMB1's Start/Select filter, executes the typed
    instructions, and collects the stream.
    """
    ram, held = {}, [START_SELECT, START_SELECT]
    names = {v: k for k, v in OPCODE.items()}
    row = HANDOFF_ROW
    while True:
        seen = []
        for i, v in enumerate(rows[row]):
            if v & held[i] & START_SELECT:
                v &= ~START_SELECT & 0xFF
            else:
                held[i] = v
            seen.append(v)
        row += 1
        op, a = names[seen[0]], seen[1]
        if op == "JMP":
            break
        ram[a] = REGS[op] if op in REGS else UNARY[op](ram.get(a, 0))
    end = row + asm6502.PAYLOAD_MAX // 2
    return dict(ram=ram, entry=a, payload=bytes(b for p in rows[row:end] for b in p), rest=rows[end:])


def verify(path: Path, movie: Movie, units: dict) -> list[str]:
    rows = [fm2_to_pads(r)[:2] for r in read_fm2(path)[1]]
    original = [fm2_to_pads(r)[:2] for r in read_fm2(PREFIX)[1][:HANDOFF_ROW]]
    got, code = replay(rows), units["boot"]["code"]
    checks = {
        "prefix untouched": rows[:HANDOFF_ROW] == original,
        "loader": all(got["ram"].get(a) == v for a, v in movie.cells.items()) and got["entry"] == 0x80,
        "payload": got["payload"][: len(code)] == code,
        "every row after the boot empty": len(got["rest"]) > 0 and not any(any(p) for p in got["rest"]),
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise SystemExit(f"round trip FAILED: {', '.join(bad)}")
    return list(checks)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=MOVIE)
    p.add_argument("--empty", type=int, default=EMPTY_ROWS, help="rows without input at the end")
    p.add_argument("--seed", type=lambda s: int(s, 0), default=asm6502.SEED, help="start value of SMB1's random register")
    a = p.parse_args()
    units = asm6502.build(verbose=False, seed=a.seed)
    m = Movie(units)
    m.write_fm2(a.out, a.empty)
    ok = verify(a.out, m, units)
    print(f"stage 0: {len(m.plan)} instructions for {len(m.cells)} bytes")
    print("rows: " + ", ".join(f"{n} {r}" for n, r in m.mark.items()))
    print(f"{a.out.name}: {m.mark['boot']} rows of input, then {a.empty} empty ones ({', '.join(ok)})")


if __name__ == "__main__":
    main()
