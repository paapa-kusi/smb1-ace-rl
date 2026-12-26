"""A headless NES for the tests: official 6502 opcodes, RAM, controllers, and enough PPU.

It is strict where the payload has to be careful. Unofficial opcodes, BRK, code outside the
allowed range, writes outside RAM and the known registers, reads of cartridge space, and VRAM
access while the picture is being drawn all raise an error. Pictures come from Mesen, not
from here.
"""
from __future__ import annotations

import asm6502

FRAME = 29780.5
VBLANK = 2273.3        # CPU cycles from the vblank flag to the pre-render line
LINE = 341 / 3
MMIO_WRITE = {0x2000, 0x2001, 0x2005, 0x2006, 0x2007, 0x4014, 0x4016} | set(range(0x4000, 0x4010)) | {0x4015}
MMIO_READ = {0x2002, 0x4016, 0x4017}


class Fault(AssertionError):
    pass


_CYC = dict(imp=2, acc=2, imm=2, zp=3, zpx=4, zpy=4, indx=6, indy=5, rel=2, abs=4, absx=4, absy=4, ind=5)
_RMW = {"asl", "lsr", "rol", "ror", "inc", "dec"}
_FIX = dict(jsr=6, rts=6, rti=6, pha=3, php=3, pla=4, plp=4, jmp=3)


def _cycles(name, mode):
    if name in _FIX and not (name == "jmp" and mode == "ind"):
        return _FIX[name]
    c = _CYC[mode]
    if name in _RMW and mode != "acc":
        c += 3 if mode == "absx" else 2
    if name == "sta" and mode in ("absx", "absy", "indy"):
        c += 1
    return c


DECODE = {op: (n, m, asm6502.SIZE[m], _cycles(n, m)) for n, ms in asm6502.OPS.items() for m, op in ms.items()}


class NES:
    def __init__(self, exec_ranges=((0x0300, 0x0800),)):
        self.ram = bytearray(0x800)
        self.vram, self.pal = bytearray(0x800), bytearray(32)
        self.oam = bytearray(256)
        self.a = self.x = self.y = 0
        self.s, self.pc = 0xFF, 0x0300
        self.c = self.z = self.n = self.v = 0
        self.i = 1
        self.cyc, self.frame, self.edge = 0.0, 0, FRAME
        self.vbl = self.sp0 = 0
        self.ctrl = self.mask = self.w = 0
        self.t = self.scroll = 0
        self.scroll_y = 0
        self.pads, self.shift, self.strobe = (0, 0), [0, 0], 0
        self.exec_ranges = exec_ranges
        self.on_frame = None          # called with self at every vblank; returns (p1, p2)
        self.regs = {}                # last value written to each APU register
        self.apu_log = []
        self.low_stack = 0xFF
        self.lost = ()                # frames whose vblank flag never shows, as in the $2002 race
        self.writes = set()

    # ---- bus ----------------------------------------------------------------------------
    def _phase(self):
        return self.cyc - (self.edge - FRAME)

    def _drawing(self):
        return self.mask & 0x18 and self._phase() > VBLANK

    def rd(self, a):
        if a < 0x800:
            return self.ram[a]
        if a not in MMIO_READ:
            raise Fault(f"read of ${a:04X} at PC ${self.pc:04X}")
        if a == 0x2002:
            v = self.vbl << 7 | self._sprite0() << 6
            self.vbl = self.w = 0
            return v
        i = a & 1
        if self.strobe:
            self._latch()
        bit = self.shift[i] >> 15
        self.shift[i] = (self.shift[i] << 1 | 1) & 0xFFFF
        return 0x40 | bit

    def _latch(self):
        """Two controllers, or four on a Four Score: its second pair follows the first."""
        more = self.pads[2:] or (0xFF, 0xFF)
        self.shift = [self.pads[i] << 8 | more[i] for i in (0, 1)]

    def _sprite0(self):
        """Set from the line under OAM entry 0 to the pre-render line; stays set through vblank."""
        if self._phase() < VBLANK:
            return self.sp0
        hit = VBLANK + (self.oam[0] + 3) * LINE
        self.sp0 = int(self.sp0_armed and self._phase() > hit)
        return self.sp0

    def wr(self, a, v):
        if a < 0x800:
            self.ram[a] = v
            self.writes.add(a)
            return
        if a not in MMIO_WRITE:
            raise Fault(f"write of ${v:02X} to ${a:04X} at PC ${self.pc:04X}")
        if a == 0x2000:
            if v & 0x80:
                raise Fault("NMI enabled")
            self.ctrl = v
            self.t = self.t & ~0xC00 | (v & 3) << 10
        elif a == 0x2001:
            self.mask = v
            self.sp0_armed = v & 0x18 == 0x18
        elif a == 0x2005:
            if self.strict_scroll and self._drawing():
                raise Fault(f"$2005 written while drawing, {self._phase():.0f} cycles into the frame")
            if self.w:
                self.scroll_y = v
                self.t = self.t & ~0x73E0 | (v & 7) << 12 | (v & 0xF8) << 2
            else:
                self.t = self.t & ~0x1F | v >> 3
            self.w ^= 1
        elif a == 0x2006:
            if self._drawing():
                raise Fault(f"$2006 written while drawing, {self._phase():.0f} cycles into the frame")
            self.t = self.t & 0xFF | (v & 0x3F) << 8 if not self.w else self.t & 0xFF00 | v
            if self.w:
                self.vaddr = self.t
            self.w ^= 1
        elif a == 0x2007:
            if self._drawing():
                raise Fault("$2007 written while drawing")
            p = self.vaddr & 0x3FFF
            if p >= 0x3F00:
                q = p & 31
                self.pal[q & 15 if q & 19 == 16 else q] = v & 63
            elif p >= 0x2000:
                self.vram[p & 0x7FF] = v
            else:
                raise Fault(f"write to CHR-ROM ${p:04X}")
            self.vaddr = p + (32 if self.ctrl & 4 else 1)
        elif a == 0x4014:
            if v != 2:
                raise Fault("OAM DMA from the wrong page")
            self.oam[:] = self.ram[0x200:0x300]
            self.cyc += 513
        elif a == 0x4016:
            if self.strobe and not v & 1:
                self._latch()
            self.strobe = v & 1
        else:
            self.regs[a] = v
            self.apu_log.append((self.frame, a, v))

    sp0_armed = False
    strict_scroll = False
    vaddr = 0

    # ---- cpu -------------------------------------------------------------------------------
    def _nz(self, v):
        self.z, self.n = int(v == 0), v >> 7
        return v

    def _adc(self, m):
        r = self.a + m + self.c
        self.v = (~(self.a ^ m) & (self.a ^ r)) >> 7 & 1
        self.c, self.a = r >> 8, self._nz(r & 0xFF)

    def _cmp(self, r, m):
        self.c = int(r >= m)
        self._nz(r - m & 0xFF)

    def push(self, v):
        self.ram[0x100 + self.s] = v
        self.s -= 1
        if self.s < 0:
            raise Fault("stack overflow")
        self.low_stack = min(self.low_stack, self.s)

    def pull(self):
        self.s += 1
        if self.s > 0xFF:
            raise Fault(f"stack underflow at ${self.pc:04X}")
        return self.ram[0x100 + self.s]

    def step(self):
        pc, ram = self.pc, self.ram
        for lo, hi in self.exec_ranges:
            if lo <= pc < hi:
                break
        else:
            raise Fault(f"executing at ${pc:04X}")
        d = DECODE.get(ram[pc])
        if d is None or d[0] == "brk":
            raise Fault(f"opcode ${ram[pc]:02X} at ${pc:04X}")
        op, mode, size, cyc = d
        o1 = ram[pc + 1] if size > 1 else 0
        self.pc = pc + size
        a = None
        if mode == "imm":
            a = pc + 1
        elif mode == "zp":
            a = o1
        elif mode in ("zpx", "zpy"):
            a = o1 + (self.x if mode == "zpx" else self.y) & 0xFF
        elif mode in ("abs", "absx", "absy"):
            b = o1 | ram[pc + 2] << 8
            a = b + (self.x if mode == "absx" else self.y if mode == "absy" else 0) & 0xFFFF
            if a >> 8 != b >> 8 and op != "sta":
                cyc += 1
        elif mode == "indy":
            b = ram[o1] | ram[o1 + 1 & 0xFF] << 8
            a = b + self.y & 0xFFFF
        elif mode == "indx":
            z = o1 + self.x & 0xFF
            a = ram[z] | ram[z + 1 & 0xFF] << 8
        self.cyc += cyc
        if op == "bit" and a == 0x2002 and not self.vbl and ram[self.pc] == 0x10 and self._phase() > VBLANK:
            self.cyc = max(self.cyc, self.edge - 7)     # a vblank poll: skip the idle loops
        if self.cyc >= self.edge:
            self._vblank()

        if mode == "rel":
            take = {"bpl": not self.n, "bmi": self.n, "bvc": not self.v, "bvs": self.v,
                    "bcc": not self.c, "bcs": self.c, "bne": not self.z, "beq": self.z}[op]
            if take:
                t = self.pc + (o1 - 256 if o1 > 127 else o1)
                self.cyc += 1 + (t >> 8 != self.pc >> 8)
                self.pc = t
        elif op in ("lda", "ldx", "ldy"):
            setattr(self, op[2], self._nz(self.rd(a)))
        elif op in ("sta", "stx", "sty"):
            self.wr(a, getattr(self, op[2]))
        elif op == "adc":
            self._adc(self.rd(a))
        elif op == "sbc":
            self._adc(self.rd(a) ^ 0xFF)
        elif op in ("and", "ora", "eor"):
            m = self.rd(a)
            self.a = self._nz(self.a & m if op == "and" else self.a | m if op == "ora" else self.a ^ m)
        elif op in ("cmp", "cpx", "cpy"):
            self._cmp(dict(cmp=self.a, cpx=self.x, cpy=self.y)[op], self.rd(a))
        elif op in ("inc", "dec"):
            self.wr(a, self._nz(self.rd(a) + (1 if op == "inc" else -1) & 0xFF))
        elif op in ("asl", "lsr", "rol", "ror"):
            m = self.a if a is None else self.rd(a)
            if op in ("asl", "rol"):
                r, c = (m << 1 | (self.c if op == "rol" else 0)) & 0xFF, m >> 7
            else:
                r, c = m >> 1 | (self.c << 7 if op == "ror" else 0), m & 1
            self.c = c
            self._nz(r)
            if a is None:
                self.a = r
            else:
                self.wr(a, r)
        elif op == "bit":
            m = self.rd(a)
            self.z, self.n, self.v = int(self.a & m == 0), m >> 7, m >> 6 & 1
        elif op == "jmp":
            if mode == "ind":
                raise Fault("indirect jump")
            self.pc = a
        elif op == "jsr":
            self.push(self.pc - 1 >> 8)
            self.push(self.pc - 1 & 0xFF)
            self.pc = a
        elif op == "rts":
            lo = self.pull()
            self.pc = (lo | self.pull() << 8) + 1
        elif op == "pha":
            self.push(self.a)
        elif op == "pla":
            self.a = self._nz(self.pull())
        elif op in ("inx", "dex", "iny", "dey"):
            r = op[2]
            setattr(self, r, self._nz(getattr(self, r) + (1 if op[0] == "i" else -1) & 0xFF))
        elif op in ("tax", "tay", "txa", "tya", "tsx"):
            setattr(self, op[2], self._nz(getattr(self, op[1])))
        elif op == "txs":
            self.s = self.x
        elif op in ("clc", "sec"):
            self.c = int(op == "sec")
        elif op != "nop":
            raise Fault(f"{op} is not expected in the payload")

    def _vblank(self):
        self._sprite0()
        self.edge += FRAME
        self.frame += 1
        self.vbl = int(self.frame not in self.lost)
        if self.on_frame:
            self.pads = self.on_frame(self)

    def run(self, until, limit=20_000_000):
        """Step until until(self) is true."""
        for _ in range(limit):
            if until(self):
                return self
            self.step()
        raise Fault("ran out of steps")
