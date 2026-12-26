"""Locate and validate the user's own SMB1 dump. Nothing here ever writes ROM data."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

# Super Mario Bros. (World): NROM-256, 32 KB PRG + 8 KB CHR, vertical mirroring.
SMB1_BODY_SHA1 = "facee9c577a5262dbe33ac4930bb0b58c8c037f7"


class Rom:
    def __init__(self, path: Path):
        self.path = Path(path)
        data = self.path.read_bytes()
        if data[:4] != b"NES\x1a":
            raise SystemExit(f"{path}: not an iNES file")
        self.header = data[:16]
        self.prg_banks, self.chr_banks = data[4], data[5]
        self.mapper = (data[6] >> 4) | (data[7] & 0xF0)
        self.body = data[16:]
        self.prg = self.body[: self.prg_banks * 0x4000]
        self.chr = self.body[len(self.prg) : len(self.prg) + self.chr_banks * 0x2000]
        self.sha1 = hashlib.sha1(self.body).hexdigest()

    def require_smb1(self) -> "Rom":
        if (self.prg_banks, self.chr_banks, self.mapper) != (2, 1, 0):
            raise SystemExit(f"{self.path}: expected NROM with 32 KB PRG and 8 KB CHR")
        if self.sha1 != SMB1_BODY_SHA1:
            raise SystemExit(
                f"{self.path}: PRG+CHR SHA-1 is {self.sha1}, expected {SMB1_BODY_SHA1} "
                "(Super Mario Bros., World). The ACE needs that exact revision."
            )
        return self


def find_rom(explicit: str | None = None) -> Path:
    """--rom, then $SMB1_ROM, then roms/*.nes, then ./*.nes (first one that is SMB1)."""
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"ROM not found: {p}")
        return p
    if os.environ.get("SMB1_ROM"):
        return find_rom(os.environ["SMB1_ROM"])
    for folder in (ROOT / "roms", Path.cwd(), ROOT):
        for p in sorted(folder.glob("*.nes")):
            if hashlib.sha1(p.read_bytes()[16:]).hexdigest() == SMB1_BODY_SHA1:
                return p
    raise SystemExit("No SMB1 ROM found. Pass --rom <path>, or put your own dump in roms/.")


def load(explicit: str | None = None) -> Rom:
    return Rom(find_rom(explicit)).require_smb1()
