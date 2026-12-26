"""Run controller rows through Mesen 2 without a window and get pictures and RAM back."""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LUA = Path(__file__).with_name("mesen_play.lua")
LOCAL = ROOT / ".tools" / "mesen" / "Mesen.exe"
RELEASE = "https://github.com/SourMesen/Mesen2/releases/download/2.1.1/Mesen_2.1.1_Windows.zip"
RELEASE_SHA256 = "23ccc2bc060b663c68dad3a8c5d6da7d23a50f872d04f135bafa2b04ff7d5cbe"

# FM2 row that Mesen's first input poll gets (rows 0 and 1 pass before the first poll).
OFFSET = 2
SETTINGS = {
    "nes.region": "Ntsc",
    "nes.ramPowerOnState": "AllZeros",
    "nes.randomizeCpuPpuAlignment": "false",
    "nes.randomizeMapperPowerOnState": "false",
    "nes.consoleType": "Nes001",
    "nes.disablePpuReset": "false",
    "nes.autoConfigureInput": "false",
    "nes.port1.type": "NesController",
    "nes.port2.type": "NesController",
    "nes.expPort.type": "None",
}


def prepare_window(exe: Path) -> None:
    """Our private copy in .tools/ has no settings yet: give it some, so it skips the setup wizard."""
    cfg = exe.with_name("settings.json")
    if exe.resolve() == LOCAL.resolve() and not cfg.exists():
        cfg.write_text(json.dumps({
            "Preferences": {"AutomaticallyCheckForUpdates": False},
            "Nes": {"Port1": {"Type": "NesController", "Mapping1": dict(Up=24, Down=26, Left=23, Right=25, A=62, B=44)}},
        }, indent=2), encoding="utf-8")


def find(explicit: str | None = None, fetch=False) -> Path:
    if explicit and not Path(explicit).is_file():
        raise SystemExit(f"Mesen not found: {explicit}")
    for c in (explicit, os.environ.get("MESEN"), LOCAL, shutil.which("Mesen")):
        if c and Path(c).is_file():
            return Path(c)
    if fetch and platform.system() == "Windows":
        print("downloading Mesen 2.1.1 ...")
        data = urllib.request.urlopen(RELEASE).read()
        if hashlib.sha256(data).hexdigest() != RELEASE_SHA256:
            raise SystemExit("Mesen download does not match its published SHA-256")
        LOCAL.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            LOCAL.write_bytes(z.read("Mesen.exe"))
        return LOCAL
    raise SystemExit(
        "Mesen 2 not found. Pass --mesen <path>, set $MESEN, or use --fetch-mesen on Windows "
        "(downloads the official 2.1.1 release into .tools/)."
    )


def play(exe: Path, rom: Path, rows, pics=(), ram_rows=(), agent=None, offset=OFFSET, timeout=7200) -> dict:
    """Run a movie from power-on. rows: (pad 1, pad 2) per frame; after the last one nothing is pressed.

    Returns pics (N x 240 x 256 x 3) and ram ({row: 2 KB}). With agent = dict(boot, units, episodes)
    the run goes on until that many episodes are over and the result also has episodes, collisions
    and stack, see mesen_play.lua.
    """
    import ram_map
    pics, ram_rows = sorted(set(pics)), sorted(set(ram_rows))
    with tempfile.TemporaryDirectory(prefix="ace_mesen_") as tmp:
        tmp = Path(tmp)
        # A private home: Mesen reads settings.json beside its executable, so nothing in the
        # user's own Mesen folder is read or changed.
        run = tmp / exe.name
        shutil.copy2(exe, run)
        (tmp / "settings.json").write_text(json.dumps({"Debug": {"ScriptWindow": {"AllowIoOsAccess": True}}}))
        (tmp / "rows.txt").write_text("".join(bytes(r).hex(" ") + "\n" for r in rows))
        (tmp / "pics.txt").write_text("".join(f"{r}\n" for r in pics))
        (tmp / "ramrows.txt").write_text("".join(f"{r}\n" for r in ram_rows))
        env = dict(os.environ, ACE_ROWS=str(tmp / "rows.txt"), ACE_PICS=str(tmp / "pics.txt"),
                   ACE_RAMROWS=str(tmp / "ramrows.txt"), ACE_OUT=str(tmp / "pics.bin"),
                   ACE_RAM=str(tmp / "ram.bin"), ACE_OFFSET=str(offset))
        if agent:
            sym = agent["units"]["agent"]["sym"]
            env |= dict(ACE_LOG=str(tmp / "log.txt"),
                        ACE_AGENT=" ".join(str(v) for v in (agent["boot"], sym["Update"], sym["temp"], sym["prev"], agent["episodes"])),
                        ACE_HOLES=" ".join(f"{a} {b}" for a, b in ram_map.HOLES + [ram_map.HOOK]),
                        ACE_DATA=" ".join(f"{a} {b}" for a, b in ((ram_map.VARS[0], ram_map.VARS[-1]), (ram_map.SPARE,) * 2,
                                                                  (ram_map.QTABLE[0], sum(ram_map.QTABLE) - 1))))
        cmd = [str(run), "--testrunner", f"--timeout={timeout}"]
        cmd += [f"--{k}={v}" for k, v in SETTINGS.items()]
        cmd += [str(LUA), str(Path(rom).resolve())]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout + 30)
        if r.returncode or not (tmp / "ram.bin").exists():
            raise SystemExit(f"Mesen failed ({r.returncode}): {r.stdout}{r.stderr}")
        img = np.fromfile(tmp / "pics.bin", np.uint8).reshape(-1, 240, 256, 3)
        ram = (tmp / "ram.bin").read_bytes()
        log = (tmp / "log.txt").read_text().splitlines() if agent else []
    if len(img) != len(pics) or len(ram) != 2048 * len(ram_rows):
        raise SystemExit("Mesen stopped early")
    out = dict(pics=img, ram={r: ram[i * 2048 : (i + 1) * 2048] for i, r in enumerate(ram_rows)})
    if agent:
        if not log or not log[-1].startswith("end"):
            raise SystemExit("Mesen stopped early")
        keys = "episode max_x total_reward cleared q_updates first_row last_row".split()
        out["episodes"] = [dict(zip(keys, map(int, l.split()))) for l in log if l[0].isdigit()]
        out["last_row"], out["collisions"], out["stack"], out["own_writes"] = map(int, log[-1].split()[1:])
        out["remarks"] = [l for l in log if l[0] == "#"]
    return out
