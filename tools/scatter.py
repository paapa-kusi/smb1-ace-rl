"""A linker for swiss-cheese memory: cuts linear 6502 code into small holes.

Input is an ordinary source file. The code is split into runs that end in RTS, JMP or another
instruction that never falls through. Runs are laid out one after the other; when a hole is
full, a jump to the next hole is inserted: a JMP, or a two-byte branch where the flags are
certain. Branches reach only 128 bytes, so few layouts work. Running this file searches for one;
the build itself uses the layout pinned in tools/ram_map.py. The result is written as plain ca65 source with .org
lines, so that any assembler can check it.
"""
from __future__ import annotations

import math
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import asm6502

ENDS = {"rts", "rti", "jmp"}
ALWAYS = re.compile(r"^\s*(?:\w+:)?\s*(b\w\w\s+\w+)\s*;\s*always")      # a branch marked "; always" ends a run too


def parse(path: Path):
    """-> (constant lines, [(labels, text, size, target of a branch or None)], symbols)"""
    a = asm6502.Assembler(0x0300)
    a.measuring = True
    a.read(path)
    a.assemble()
    const, items, labels = [], [], []
    never_falls = {f"{path.name}:{n}" for n, l in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if ALWAYS.match(l)}
    for (where, _), (_, code, text) in zip(a.lines, a.listing):
        text = text.strip()
        if re.match(r"[A-Za-z_]\w*\s*=", text):
            const.append(text)
            continue
        m = re.match(r"([A-Za-z_]\w*):\s*(.*)$", text)
        if m:
            labels.append(m[1])
            text = m[2]
        if not text:
            continue
        word = text.split()[0].lower()
        branch = text.split()[1] if "rel" in asm6502.OPS.get(word, {}) else None
        always = where in never_falls
        items.append((labels, text, len(code), branch, always))
        labels = []
    return const, items, labels


def runs(items):
    out = [[]]
    for i, it in enumerate(items):
        out[-1].append(it)
        word = it[1].split()[0].lower()
        if (word in ENDS or it[4] or word == ".byte") and i + 1 < len(items):
            out.append([])
    return out


TAKEN = dict(beq=("z", 1), bne=("z", 0), bcs=("c", 1), bcc=("c", 0), bmi=("n", 1), bpl=("n", 0))
KEEP = {"sta", "stx", "sty", "pha", "php", "nop"}
KEEP_C = {"lda", "ldx", "ldy", "inx", "iny", "dex", "dey", "tax", "tay", "txa", "tya", "and", "ora", "eor", "inc", "dec", "pla"}


def annotate(run):
    """Before each instruction: a branch that is certain to be taken there, or None.

    Follows the flags along straight code only; a label or a JSR forgets everything.
    """
    known, out = {}, []
    for labels, text, *_ in run:
        if labels:
            known = {}
        out.append(next((b for b, (f, v) in TAKEN.items() if known.get(f) == v), None))
        op, _, arg = text.lower().partition(" ")
        c = known.get("c")
        if op in TAKEN:
            f, v = TAKEN[op]
            known[f] = 1 - v                    # it was not taken
        elif op in KEEP:
            pass
        elif op in ("clc", "sec"):
            known["c"] = int(op == "sec")
        else:
            known = {}
            if op in KEEP_C and c is not None:
                known["c"] = c
            m = re.match(r"#\$?([0-9a-f]+)$", arg)
            if op in ("lda", "ldx", "ldy") and m:
                v = int(m[1], 16 if "$" in arg else 10)
                known |= dict(z=int(v == 0), n=v >> 7)
    return out


def place(run_list, holes: dict, hook, layout) -> tuple[dict, int, int, int]:
    """Lay the runs out. layout = (order of the runs, order in which the holes are filled).

    -> ({address: (labels, text, size, branch)}, jumps, branches that are too far, bytes left over)
    """
    run_order, hole_order = layout
    free = dict(holes)
    out, where, glue, missing = {}, {}, 0, 0
    queue = list(hole_order)
    for r in run_order:
        run, sure = run_list[r]
        left = sum(i[2] for i in run)
        pc = end = None
        for k, (labels, text, size, branch, _) in enumerate(run):
            tail = 2 if k + 1 < len(run) and sure[k + 1] else 3     # what a jump after this one costs
            fits = lambda a, e: a + left <= e or a + size + tail <= e
            if pc is None or not fits(pc, end):
                if pc is None and r == 0:
                    new, stop = hook[0], hook[1] + 1                # the entry point has to be at the hook
                else:
                    only_branch = pc is not None and end - pc < 3
                    new = next((a for a in queue if fits(a, free[a])
                                and not (only_branch and not -128 <= a - pc - 2 <= 127)), None)
                    if new is None:
                        missing += left
                        break
                    queue.remove(new)
                    stop = free.pop(new)
                if pc is not None:
                    name = f"Go{glue}"
                    glue += 1
                    short = sure[k] and -128 <= new - pc - 2 <= 127
                    out[pc] = ([], f"{sure[k] if short else 'jmp'} {name}", 2 if short else 3, None)
                    labels = labels + [name]
                    pc += 2 if short else 3
                    if end - pc > 3:
                        free[pc] = end
                        queue.append(pc)
                pc, end = new, stop
            out[pc] = (labels, text, size, branch)
            for n in labels:
                where[n] = pc
            pc += size
            left -= size
        if pc is not None and end - pc > 3:
            free[pc] = end
            queue.insert(0, pc)
    far = sum(b is not None and b in where and not -128 <= where[b] - a - 2 <= 127 for a, (_, _, _, b) in out.items())
    return out, glue, far, missing


def _anneal(args):
    """Simulated annealing over both orders. -> a layout without faults, or None"""
    run_list, holes, hook, seed, steps = args
    rng = random.Random(seed)
    state = [list(range(len(run_list))), rng.sample(sorted(holes), len(holes))]
    cost = lambda s: (lambda g: 4 * g[3] + 6 * g[2] + .1 * g[1])(place(run_list, holes, hook, s))
    now = cost(state)
    for i in range(steps):
        heat = 12 * (1 - i / steps) + .2
        new = [state[0][:], state[1][:]]
        if rng.random() < .1:
            a, b = rng.sample(range(1, len(run_list)), 2)
            new[0][a], new[0][b] = new[0][b], new[0][a]
        else:
            a, b = rng.randrange(len(holes)), rng.randrange(len(holes))
            if rng.random() < .5:
                new[1][a], new[1][b] = new[1][b], new[1][a]
            else:
                new[1].insert(b, new[1].pop(a))
        then = cost(new)
        if then <= now or rng.random() < math.exp((now - then) / heat):
            state, now = new, then
            if now < 4:
                return state
    return None


def search(source: Path, holes, hook, tries=600) -> list:
    """Look for a layout on all cores. Returns what to pin as ram_map.LAYOUT."""
    run_list = [(r, annotate(r)) for r in runs(parse(source)[1])]
    spans = {lo: hi + 1 for lo, hi in holes}
    best, since = None, 0
    with ProcessPoolExecutor() as pool:
        for state in pool.map(_anneal, [(run_list, spans, hook, s, 20_000) for s in range(tries)]):
            since += best is not None
            if since > 40:                          # good enough
                pool.shutdown(wait=False, cancel_futures=True)
                break
            if state is None:
                continue
            try:
                got = link(source, asm6502.BUILD / "candidate.asm", holes, hook, state)
                asm6502.check_agent(got)
            except SystemExit as e:
                print(e, flush=True)
                continue
            if best is None or got["glue"] < best[0]:
                best = got["glue"], state
                print(f"{got['glue']} jumps: {pretty(state)}", flush=True)
    if best is None:
        raise SystemExit("no layout found")
    return best[1]


def pretty(state) -> str:
    return f"({state[0]}, [{', '.join(f'0x{a:04X}' for a in state[1])}])"


def link(source: Path, placed: Path, holes, hook, layout) -> dict:
    const, items, _ = parse(source)
    run_list = [(r, annotate(r)) for r in runs(items)]
    need = sum(i[2] for i in items)
    out, glue, far, missing = place(run_list, {lo: hi + 1 for lo, hi in holes}, hook, layout)
    if far or missing:
        raise SystemExit(f"{source.name} has changed and no longer fits its layout ({missing} bytes without a place, {far} branches "
                         "too far). Run tools/scatter.py and pin the new layout in tools/ram_map.py")
    L = [f"; {placed.name} - generated by tools/scatter.py from {source.name}. Do not edit.", ""]
    L += const
    pc = None
    for a in sorted(out):
        labels, text, size, _ = out[a]
        if a != pc:
            L += ["", f".org ${a:04X}"]
        L += [f"{n}:" for n in labels] + [f"        {text}"]
        pc = a + size
    placed.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    asm = asm6502.Assembler(hook[0])
    asm.read(placed)
    asm.assemble()
    chunks: list[tuple[int, bytearray]] = []
    for at, code, _ in asm.listing:
        if code:
            if chunks and chunks[-1][0] + len(chunks[-1][1]) == at:
                chunks[-1][1].extend(code)
            else:
                chunks.append((at, bytearray(code)))
    return dict(chunks=[(a, bytes(b)) for a, b in chunks], sym=dict(asm.syms), code=need, glue=glue)


if __name__ == "__main__":
    import ram_map
    print("LAYOUT =", pretty(search(asm6502.SRC / "rl_agent.asm", ram_map.HOLES, ram_map.HOOK)))
