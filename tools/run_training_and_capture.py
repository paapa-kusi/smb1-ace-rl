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

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import asm6502
import encode_ace_inputs as ace
import fastnes
import mesen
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
def caption_font():
    return ImageFont.load_default(13)


def frame(picture: np.ndarray, text: str) -> np.ndarray:
    """512 x 480, nearest neighbour. The caption covers the 8 top lines, which a TV does not show."""
    im = Image.fromarray(picture).resize((512, 480), Image.NEAREST)
    d = ImageDraw.Draw(im)
    d.fontmode = "1"
    d.rectangle((0, 0, 511, 15), fill=(0, 0, 0))
    d.text((6, 0), text, fill=(255, 255, 255), font=caption_font())
    return np.asarray(im)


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


def scenes(boot: int, log: list[dict], eps) -> tuple[list, list]:
    """-> clips for the GIF and for the video: (first row, last row + 1, step, caption)"""
    start = [boot]
    for r in log:
        start.append(start[-1] + r["frames"])
    span = lambda e: (start[e - 1], start[e])
    n = len(log)
    end = next((e for e in range(n, 0, -1) if log[e - 1]["cleared"]), n)
    how = lambda e: "clears World 1-1" if log[e - 1]["cleared"] else "dies"
    text = lambda e, more="": f"Episode {e}: {how(e)}. No controller input, explores {100 * eps(e):.2g}% of the time{more}"
    trigger = "World 1-2: ratnes' glitch run (controller input)"
    typing = "typing the agent into RAM through the controller ports"
    dies = [e for e in (1, 10) if e < end]
    gif = [(boot - 814, boot - 694, 4, trigger), (boot - 694, boot, 26, typing + ", x13")]
    gif += [(*span(dies[0]), 6, text(dies[0], ", x2"))]
    gif += [(*span(e), 10, text(e, ", x3")) for e in dies[1:]]
    gif += [(*span(end), 10, text(end, ", x3"))]
    video = [(boot - 1100, boot - 694, 1, trigger), (boot - 694, boot, 4, typing + ", x4")]
    video += [(*span(e), 1, text(e)) for e in dies + [end]]
    return gif, video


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
    gif, video = scenes(boot, log, lambda e: epsilon(rom.prg, units, e))
    a.no_video |= a.no_pictures or os.name != "nt" or not shutil.which("ffmpeg")
    want = set()
    if not a.no_pictures:
        want |= {r for lo, hi, step, _ in gif for r in range(lo, hi, step)}
    if not a.no_video:
        want |= {r for lo, hi, step, _ in video for r in range(lo, hi, step)}
    print(f"Mesen: {last:,} frames from power-on, {boot:,} of them with input ...", flush=True)
    run = mesen.play(exe, rom.path, rows, want, [last], dict(boot=boot, units=units, episodes=a.episodes))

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

    index = {r: i for i, r in enumerate(sorted(want))}
    pic = lambda r, t: frame(run["pics"][index[r]], t)
    if not a.no_pictures:
        shown = [(r, t, 100 if step == 26 else 70) for lo, hi, step, t in gif for r in range(lo, hi, step)]
        shown[-1] = (*shown[-1][:2], 2500)
        out = ASSETS / "demo.gif"
        write_gif(out, len(shown), lambda i: pic(*shown[i][:2]), [m for *_, m in shown])
        size = out.stat().st_size / 1e6
        print(f"{out.name}: {sum(m for *_, m in shown) / 1000:.0f} s, {size:.2f} MB")
        if size >= 8:
            raise SystemExit("demo.gif is over 8 MB")
    if not a.no_video:
        record_video.record(exe, rom.path, rows[:boot], last, ram, [c[:3] for c in video],
                            (pic(r, t) for lo, hi, step, t in video for r in range(lo, hi, step)), ASSETS / "training_highlights.mp4")


if __name__ == "__main__":
    main()
