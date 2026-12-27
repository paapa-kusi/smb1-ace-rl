#!/usr/bin/env python3
"""Let the agent train on the real ROM in headless Mesen 2 and record what happened.

Plays build/smb1_ace_rl.fm2 from power-on. After row 4143 the movie is empty: everything the log
and the pictures show was decided by the 6502 code in the console's RAM.

    build/training_log.csv          one line per episode, from Mesen
    build/seeds.csv                 clear rate over many random seeds, with and without learning
    assets/learning_curve.png
    assets/demo.gif, assets/training_highlights.mp4

    --play       watch it live in Mesen's window instead
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

import asm6502
import encode_ace_inputs as ace
import fastnes
import mesen
import panel
import ram_map
import record_video
import romfile
from find_safe_ram import seeds, with_seed

ROOT = Path(__file__).resolve().parent.parent
BUILD, ASSETS = ROOT / "build", ROOT / "assets"
CSV, SEEDS_CSV = BUILD / "training_log.csv", BUILD / "seeds.csv"
COLUMNS = ("max_x", "total_reward", "cleared", "q_updates")
FLAGPOLE = 3161                 # x at which Mario grabs it


def epsilon(prg: bytes, units: dict, episode: int) -> float:
    """Probability of a random action, from the ROM table the agent borrows."""
    mask = prg[units["agent"]["sym"]["Explore"] - 0x8000 + episode % 100 // 10]
    return 0.5 ** bin(mask).count("1")


def without_learning(units: dict) -> dict:
    """The same agent, except that Update does not store: STA QBASE,X becomes LDA."""
    code, chunks = units["boot"]["code"], units["boot"]["sym"]["Chunks"] - units["boot"]["org"]
    store = b"\x9d" + ram_map.SPARE.to_bytes(2, "little")
    if code[chunks:].count(store) != 1:
        raise SystemExit("cannot find the store in Update")
    code = code[:chunks] + code[chunks:].replace(store, b"\xbd" + store[1:])
    return dict(units, boot=dict(units["boot"], code=code))


# ---- statistics ----------------------------------------------------------------------------------
def many_seeds(prg: bytes, units: dict, episodes: int, count: int) -> dict[str, np.ndarray]:
    """-> {"learning" / "frozen": cleared, [seed, episode]}"""
    out = {}
    with ThreadPoolExecutor() as ex:
        for name, u in (("learning", units), ("frozen", without_learning(units))):
            runs = ex.map(lambda s: fastnes.train(fastnes.boot(prg, with_seed(u, s)), u, episodes), seeds(count))
            out[name] = np.array([[r["cleared"] for r in run] for run in runs])
    with open(SEEDS_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "clear_rate_learning", "clear_rate_frozen", "seeds"])
        for e in range(episodes):
            w.writerow([e + 1, *(round(float(out[k][:, e].mean()), 4) for k in ("learning", "frozen")), count])
    return out


def rolling(v, width=10):
    v = np.asarray(v, float)
    return np.array([v[max(0, i - width + 1): i + 1].mean() for i in range(len(v))])


def plot(rows: list[dict], stats: dict[str, np.ndarray], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, base, blue, orange = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#e8702a"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "DejaVu Sans"], "font.size": 11})
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 8), dpi=150, sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.32))
    n = len(rows)
    ep = np.arange(1, n + 1)
    x = np.array([r["max_x"] for r in rows])
    won = np.array([bool(r["cleared"]) for r in rows])
    a.axhline(FLAGPOLE, color=base, lw=1, zorder=1)
    a.text(n * 1.01 + 1, FLAGPOLE, "flagpole", va="center", color=soft)
    a.plot(ep, rolling(x), color=blue, lw=2, zorder=2, label="mean of the last 10")
    a.scatter(ep[~won], x[~won], s=42, facecolor="white", edgecolor=blue, lw=1.5, zorder=3, label="episode, not cleared")
    a.scatter(ep[won], x[won], s=42, facecolor=blue, edgecolor="white", lw=1, zorder=3, label="episode, level cleared")
    a.set_ylim(0, 3500)
    a.set_ylabel("furthest x (pixels)", color=soft)
    a.legend(loc="lower right", frameon=False, labelcolor=soft)
    a.set_title(f"The recorded run in Mesen 2: {won.sum()} of {n} episodes cleared, {won[-20:].sum()} of the last 20", loc="left", color=ink, fontsize=13)
    count = len(stats["learning"])
    for k, c, text in (("learning", blue, "learning"), ("frozen", orange, "same agent,\nQ table frozen")):
        v = 100 * rolling(stats[k].mean(0), 5)
        b.plot(np.arange(1, len(v) + 1), v, color=c, lw=2)
        b.text(len(v) * 1.01 + 1, v[-1], text, va="center", color=soft)
    b.set_ylim(0, 100)
    b.set_ylabel("episodes cleared (%)", color=soft)
    b.set_xlabel("episode", color=soft)
    b.set_title(f"{count} runs with other random seeds: share that clears World 1-1 (mean of 5 episodes)", loc="left", color=ink, fontsize=13)
    b.set_xlim(0, n + 1)
    b.tick_params(labelbottom=True)
    a.tick_params(labelbottom=True)
    for s in (a, b):
        s.grid(axis="y", color=grid, lw=.8)
        s.set_axisbelow(True)
        s.tick_params(colors=soft, length=0)
        for side in ("top", "right", "left"):
            s.spines[side].set_visible(False)
        s.spines["bottom"].set_color(base)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---- pictures ------------------------------------------------------------------------------------
def frame(picture: np.ndarray, side: np.ndarray) -> np.ndarray:
    """832 x 480: the NES picture at twice its size, and the panel."""
    return np.concatenate((picture.repeat(2, 0).repeat(2, 1), side), 1)


def write_gif(path: Path, count: int, picture, ms: list[int]) -> None:
    """picture(i) -> an RGB array. Shared palette, and only the pixels that changed."""
    pack = lambda a: a[..., 0].astype(np.uint32) << 16 | a[..., 1].astype(np.uint32) << 8 | a[..., 2]
    keys = np.zeros(0, np.uint32)
    for i in range(count):
        keys = np.union1d(keys, pack(picture(i)))
    clear = len(keys)
    if clear >= 255:
        raise SystemExit(f"{clear} colours: not a plain NES picture")
    pal = b"".join(int(k).to_bytes(3, "big") for k in keys).ljust(768, b"\0")
    images, durations, last = [], [], None
    for i in range(count):
        idx = np.searchsorted(keys, pack(picture(i))).astype(np.uint8)
        if last is not None and (idx == last).all():
            durations[-1] += ms[i]
            continue
        shown = idx if last is None else np.where(idx == last, clear, idx).astype(np.uint8)
        last = idx
        im = Image.fromarray(shown, "P")
        im.putpalette(pal)
        images.append(im)
        durations.append(ms[i])
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0,
                   transparency=clear, disposal=1, optimize=False)


class Shot(NamedTuple):
    row: int
    ms: int                 # in the GIF
    speed: str
    episode: int | None


def furthest_rows(model, boot: int, log: list[dict]) -> list[int]:
    """One row per episode: where Mario first got as far as he ever would. For the time lapse."""
    out, row = [], boot
    for r in log:
        best, at = -1, row
        for i in range(r["frames"]):
            model.go(1)
            x = model.ram[0x6D] << 8 | model.ram[0x86]
            if model.ram[0x772] == 3 and model.ram[0x0E] == 8 and x > best:
                best, at = x, row + i
        out.append(at)
        row += r["frames"]
    return out


def scenes(boot: int, log: list[dict], peaks: list[int]) -> tuple[list[Shot], list[Shot], list, dict]:
    """-> shots of the GIF, shots of the video, its sound (first row, frames, audible), and the episodes
    shown from start to end: {episode: (first row, row that ends it)}"""
    start = [boot]
    for r in log:
        start.append(start[-1] + r["frames"])
    end = next((e for e in range(len(log), 0, -1) if log[e - 1]["cleared"]), len(log))
    full = {e: (start[e - 1], start[e]) for e in sorted({1, 10, end}) if e <= end}
    typing = boot - 694                                             # where the recorded run is replaced
    gif, video, sound = [], [], []

    def play(a, b, fast, episode=None, slow=1, hold=700):
        """The row b as well: it holds the last update of an episode."""
        n = 3 * fast
        shots = [Shot(r, 50, f"{fast}x speed" if fast > 1 else "", episode) for r in range(a, b, n)]
        if episode:
            shots.append(Shot(b, hold, shots[-1].speed, episode))
        gif.extend(shots)
        rows = list(range(a, b + bool(episode), slow))
        video.extend(Shot(r, 0, f"{slow}x speed" if slow > 1 else "", episode) for r in rows)
        sound.append((a, len(rows), slow == 1))
        if episode:
            video.extend([video[-1]] * 45)
            sound.append((b, 45, False))

    play(typing - 160, typing, 1)
    play(typing, boot, 4, slow=2)
    for e, (a, b) in full.items():
        if e == end:
            lapse = [Shot(peaks[i - 1], 130, "time lapse", i) for i in range(max(k for k in full if k < e) + 1, e)]
            gif.extend(lapse)
            video.extend(s for s in lapse for _ in range(8))
            sound.append((boot, 8 * len(lapse), False))
        play(a, b, 2 if e == 1 else 3, e, hold=3000 if e == end else 700)
    return gif, video, sound, full


def policy(ram: bytes) -> str:
    """The Q table in words. State bits, high to low: enemy near, standing high, wall, pit."""
    acts = ["run+jump", "run", "wait", "walk+jump"]
    L = ["enemy  high  wall  pit    " + "".join(f"{a:>10}" for a in acts) + "   best"]
    for s in range(16):
        q = [v - 128 for v in ram[ram_map.QTABLE[0] + 4 * s: ram_map.QTABLE[0] + 4 * s + 4]]
        flags = not s & 8, not s & 4, bool(s & 2), not s & 1
        best = acts[q.index(max(q))] if any(q) else "(never seen)"
        L.append(" ".join(f"{'yes' if f else '-':^5}" for f in flags) + "   " + "".join(f"{v:>10}" for v in q) + "   " + best)
    return "\n".join(L) + "\n"


# ---- main ----------------------------------------------------------------------------------------
def play_window(exe: Path, rom: Path, movie: ace.Movie) -> None:
    script = BUILD / "smb1_ace_rl.lua"
    rows = "".join(bytes(r).hex() for r in movie.rows())
    script.write_text(Path(__file__).with_name("play_in_mesen.lua").read_text(encoding="utf-8").replace("@ROWS@", rows), encoding="utf-8")
    mesen.prepare_window(exe)
    print("Mesen types the exploit for 69 seconds (Tab is fast forward), then the agent is on its own.")
    subprocess.run([str(exe), "--doNotSaveSettings", *(f"--{k}={v}" for k, v in mesen.SETTINGS.items()), str(rom.resolve()), str(script)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rom", help="your SMB1 dump (default: found in roms/ or here)")
    p.add_argument("--mesen", help="Mesen 2 executable (default: $MESEN, .tools/, PATH)")
    p.add_argument("--fetch-mesen", action="store_true", help="download Mesen 2.1.1 into .tools/ if missing")
    p.add_argument("--play", action="store_true", help="watch the agent live in Mesen's window")
    p.add_argument("--episodes", type=int, default=80)
    p.add_argument("--seeds", type=int, default=192, help="runs for the statistics")
    p.add_argument("--no-pictures", action="store_true", help="only the logs and the learning curve")
    p.add_argument("--no-video", action="store_true", help="skip the MP4")
    a = p.parse_args()
    rom, exe = romfile.load(a.rom), mesen.find(a.mesen, a.fetch_mesen)
    units = asm6502.build(verbose=False)
    movie = ace.Movie(units)
    boot = movie.mark["boot"]
    if a.play:
        return play_window(exe, rom.path, movie)

    if not ace.MOVIE.exists():
        raise SystemExit("no movie yet: run tools/encode_ace_inputs.py")
    ace.verify(ace.MOVIE, movie, units)                 # also: every row after the boot is empty
    rows = [ace.fm2_to_pads(r)[:2] for r in ace.read_fm2(ace.MOVIE)[1]]

    print(f"{a.seeds} seeds, with and without learning ...", flush=True)
    stats = many_seeds(rom.prg, units, a.episodes, a.seeds)
    for k, v in stats.items():
        print(f"  {k:9} cleared: first 10 episodes {v[:, :10].mean():.0%}, last 20 {v[:, -20:].mean():.0%}, "
              f"median run {np.median(v[:, -20:].mean(1)):.0%}, worst tenth of the runs below {np.quantile(v[:, -20:].mean(1), .1):.0%}")

    # The fast core plays the same run first, so the rows worth a picture are known in advance.
    model = fastnes.boot(rom.prg, units)
    log = fastnes.train(model, units, a.episodes)
    last = boot + sum(r["frames"] for r in log)
    if last >= len(rows):
        raise SystemExit("the movie is too short: encode_ace_inputs.py --empty")
    gif, video, sound, full = scenes(boot, log, furthest_rows(fastnes.boot(rom.prg, units), boot, log))
    a.no_video |= a.no_pictures or os.name != "nt" or not shutil.which("ffmpeg")
    want = {s.row for s in ([] if a.no_pictures else gif) + ([] if a.no_video else video)}
    ram_rows = want | {last} | {r for lo, hi in full.values() for r in range(lo, hi + 1)}
    print(f"Mesen: {last:,} frames from power-on, {boot:,} of them with input ...", flush=True)
    run = mesen.play(exe, rom.path, rows, want, ram_rows, dict(boot=boot, units=units, episodes=a.episodes))

    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "max_x", "total_reward", "epsilon", "cleared", "q_updates"])
        for r in run["episodes"]:
            w.writerow([r["episode"], r["max_x"], r["total_reward"], epsilon(rom.prg, units, r["episode"]), r["cleared"], r["q_updates"]])
    won = [r["cleared"] for r in run["episodes"]]
    print(f"{CSV.name}: {len(won)} episodes, cleared {sum(won[:10])} of the first 10, {sum(won[-20:])} of the last 20")
    print(f"writes by the ROM or the stack into the agent, its variables or its Q table: {run['collisions']}; "
          f"deepest stack byte ${run['stack']:04X}")
    same = [[r[c] for c in COLUMNS] for r in run["episodes"]] == [[r[c] for c in COLUMNS] for r in log]
    print("fast core and Mesen agree on every episode" if same else "fast core and Mesen DISAGREE")
    ram = run["ram"][last]
    text = policy(ram)
    (BUILD / "policy.txt").write_text(text)
    print(text, end="")
    if run["collisions"] or not run["own_writes"] or not same:         # own writes prove that the watch works
        raise SystemExit("FAILED: " + " ".join(run["remarks"][:5]))
    plot(run["episodes"], stats, ASSETS / "learning_curve.png")

    if a.no_pictures:
        return
    thoughts, updates = {}, 0
    for lo, hi in full.values():
        found, count = panel.follow(run["ram"], lo, hi)
        thoughts |= {r: found[r] for r in found if r not in thoughts}
        updates += count
    print(f"panel: {updates} Q updates of episodes {', '.join(map(str, full))} recomputed, all equal to the console's")
    # The game blanks the screen just before an episode ends: keep the last real picture there.
    index, shown = {}, 0
    for i, r in enumerate(sorted(want)):
        shown = i if r < boot or (run["pics"][i] != run["pics"][i][0, 0]).any() else shown
        index[r] = shown
    done = [(r["max_x"], bool(r["cleared"])) for r in run["episodes"]]

    def pic(s: Shot) -> np.ndarray:
        ram, e = run["ram"][s.row], s.episode
        more = {}
        if e:
            over = s.row >= full[e][1] if e in full else False
            far = max((run["ram"][r][0x6D] << 8 | run["ram"][r][0x86] for r in range(full[e][0], s.row + 1)
                       if run["ram"][r][0x772] == 3 and run["ram"][r][0x0E] == 8), default=0) if e in full else done[e - 1][0]
            more = dict(episode=e, now=thoughts[s.row] if e in full else panel.snapshot(ram), total=a.episodes,
                        history=done[:e - 1] + [done[e - 1] if over or e not in full else (far, False)],
                        explore=epsilon(rom.prg, units, e))
        return frame(run["pics"][index[s.row]], panel.draw(s.row, rows[s.row], s.speed, movie.mark, ram, cells=movie.cells, **more))

    out = ASSETS / "demo.gif"
    write_gif(out, len(gif), lambda i: pic(gif[i]), [s.ms for s in gif])
    size = out.stat().st_size / 1e6
    print(f"{out.name}: {sum(s.ms for s in gif) / 1000:.0f} s, {size:.2f} MB")
    if size >= 8:
        raise SystemExit("demo.gif is over 8 MB")
    if not a.no_video:
        record_video.record(exe, rom.path, rows[:boot], last, run["ram"][last], sound, map(pic, video), ASSETS / "training_highlights.mp4")


if __name__ == "__main__":
    main()
