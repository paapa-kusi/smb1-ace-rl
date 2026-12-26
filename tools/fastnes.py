"""Super Mario Bros. at about thirty thousand frames per second, for statistics over many runs.

Generates a 6502 in C from the opcode table of tools/nes6502.py, adds tools/fastnes.c, compiles
it once into build/ and loads it with ctypes. Needs any C compiler: $CC, cc, gcc, clang, or
`pip install ziglang`. Nothing that ends up in the movie depends on this file.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import nes6502
import romfile

NZ='n->Z=(v)==0;n->N=(v)>>7;'
def _ea(m,store):
    pc='' if store else 'if((b^a)&0xff00)c++;'
    return {'zp':'a=o1;','zpx':'a=(o1+n->x)&255;','zpy':'a=(o1+n->y)&255;','abs':'a=o1|o2<<8;',
     'absx':'b=o1|o2<<8;a=(b+n->x)&0xffff;'+pc,'absy':'b=o1|o2<<8;a=(b+n->y)&0xffff;'+pc,
     'indy':'b=n->ram[o1]|n->ram[(o1+1)&255]<<8;a=(b+n->y)&0xffff;'+pc,'indx':'b=(o1+n->x)&255;a=n->ram[b]|n->ram[(b+1)&255]<<8;'}[m]
def _body(op,m):
    if m=='rel':
        t={'bpl':'!n->N','bmi':'n->N','bvc':'!n->V','bvs':'n->V','bcc':'!n->C','bcs':'n->C','bne':'!n->Z','beq':'n->Z'}[op]
        return f'if({t}){{a=(n->pc+(signed char)o1)&0xffff;c+=1+((a^n->pc)>>8!=0);n->pc=a;}}'
    s=''
    if op in('sta','stx','sty'): return _ea(m,1)+f'n->wpc=pc;wr(n,a,n->{op[2]});'
    if m=='imm': s='v=o1;'
    elif m in('imp','acc'): s=''
    elif op not in('jmp','jsr'): s=_ea(m,op in('asl','lsr','rol','ror','inc','dec'))+'v=rd(n,a);'
    if op in('lda','ldx','ldy'): return s+f'n->{op[2]}=v;'+NZ
    if op in('adc','sbc'): return s+('v^=255;' if op=='sbc' else '')+'r=n->a+v+n->C;n->V=((n->a^r)&(v^r)&0x80)>>7;n->C=r>>8;v=r&255;n->a=v;'+NZ
    if op in('and','ora','eor'): return s+f"v=n->a{dict(ora='|',eor='^')[op] if op!='and' else '&'}v;n->a=v;"+NZ
    if op in('cmp','cpx','cpy'):
        q=dict(cmp='a',cpx='x',cpy='y')[op]; return s+f'n->C=n->{q}>=v;v=(n->{q}-v)&255;'+NZ
    if op in('inc','dec'): return s+f"v=(v{'+' if op=='inc' else '-'}1)&255;n->wpc=pc;wr(n,a,v);"+NZ
    if op in('asl','lsr','rol','ror'):
        if m=='acc': s='v=n->a;'
        e={'asl':'r=v>>7;v=(v<<1)&255;','rol':'r=v>>7;v=((v<<1)|n->C)&255;','lsr':'r=v&1;v>>=1;','ror':'r=v&1;v=(v>>1)|n->C<<7;'}[op]
        return s+e+'n->C=r;'+NZ+('n->a=v;' if m=='acc' else 'n->wpc=pc;wr(n,a,v);')
    if op=='bit': return s+'n->Z=(n->a&v)==0;n->N=v>>7;n->V=(v>>6)&1;'
    if op=='jmp':
        if m=='ind': return 'b=o1|o2<<8;a=rd(n,b)|rd(n,(b&0xff00)|((b+1)&255))<<8;n->pc=a;'
        return 'a=o1|o2<<8;if(a==pc&&n->cyc<29700)n->cyc=29700;n->pc=a;'
    if op=='jsr': return 'a=o1|o2<<8;b=(n->pc-1)&0xffff;push(n,b>>8);push(n,b&255);n->pc=a;'
    if op=='rts': return 'a=pull(n);a|=pull(n)<<8;n->pc=(a+1)&0xffff;'
    if op=='rti': return 'setp(n,pull(n));a=pull(n);a|=pull(n)<<8;n->pc=a;'
    if op=='pha': return 'push(n,n->a);'
    if op=='php': return 'push(n,getp(n)|0x30);'
    if op=='pla': return 'v=pull(n);n->a=v;'+NZ
    if op=='plp': return 'setp(n,pull(n));'
    if op in('inx','iny','dex','dey'):
        q=op[2]; return f"v=(n->{q}{'+' if op[0]=='i' else '-'}1)&255;n->{q}=v;"+NZ
    if op=='txs': return 'n->s=n->x;'
    if op in('tax','tay','txa','tya','tsx'): return f'v=n->{op[1]};n->{op[2]}=v;'+NZ
    f={'clc':'C=0','sec':'C=1','cli':'I=0','sei':'I=1','clv':'V=0','cld':'D=0','sed':'D=1'}
    if op in f: return f'n->{f[op]};'
    if op=='nop': return ''
    if op=='brk': return 'n->fault=3;'
    raise ValueError(op)


def compiler() -> list[str]:
    for c in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if c and shutil.which(c):
            return [c]
    if importlib.util.find_spec("ziglang"):
        return [sys.executable, "-m", "ziglang", "cc"]
    raise SystemExit("no C compiler found: set $CC or run `pip install ziglang`")


def library() -> Path:
    cases = "".join(f"    case 0x{o:02x}: {{ n->pc = pc + {size}; c = {cyc}; {_body(op, mode)} }} break;\n"
                    for o, (op, mode, size, cyc) in sorted(nes6502.DECODE.items()))
    source = Path(__file__).with_name("fastnes.c").read_text(encoding="utf-8").replace("/*CASES*/", cases)
    name = "fastnes_" + hashlib.sha1(source.encode()).hexdigest()[:10]
    lib = romfile.BUILD / f"{name}{'.dll' if os.name == 'nt' else '.so'}"
    if not lib.exists():
        romfile.BUILD.mkdir(exist_ok=True)
        c = lib.with_suffix(".c")
        c.write_text(source, encoding="utf-8")
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([*compiler(), "-O3", "-shared", *([] if os.name == "nt" else ["-fPIC"]), "-o", str(tmp), str(c)], check=True)
        try:
            os.replace(tmp, lib)
        except PermissionError:             # another process was faster and has it loaded
            tmp.unlink()
    return lib


FAULTS = {1: "code outside RAM and ROM", 2: "unknown opcode", 3: "BRK", 4: "endless wait for a sprite-0 hit"}
_lib = None
_lock = threading.Lock()
_ints = ("a x y s pc C Z N V I D cyc frame vbl sp0 ctrl mask pad sh pad2 sh2 nmi half stage "
         "lowsp fault wpc ipc trace oam0").split()


class Nes(C.Structure):
    _fields_ = [(k, C.c_int) for k in _ints] + [
        ("ram", C.c_uint8 * 2048), ("prg", C.c_uint8 * 32768), ("W", C.c_uint32 * 2048), ("Rd", C.c_uint32 * 2048),
        ("WP", C.c_uint16 * 2048), ("RP", C.c_uint16 * 2048), ("X", C.c_uint32 * 2048)]

    def go(self, frames=1, pad=0, stop=-1):
        self.pad = pad
        _lib.nes_run(C.byref(self), frames, stop)
        if self.fault:
            raise RuntimeError(f"{FAULTS[self.fault]} at ${self.pc:04X}")
        return self


def power_on(prg: bytes) -> Nes:
    global _lib
    with _lock:                             # threads share one library
        _lib = _lib or C.CDLL(str(library()))
        assert _lib.nes_size() == C.sizeof(Nes)
    n = Nes()
    _lib.nes_init(C.byref(n), prg)
    return n


def boot(prg: bytes, units: dict) -> Nes:
    """World 1-1, abandoned mid-frame for boot.asm, the way the bootloader does it."""
    n = power_on(prg).go(60)
    while n.ram[0x770] == 0:
        n.go(2, 0x10).go(14)
    n.go(100, 0x41)
    code = units["boot"]["code"]
    n.ram[0x200:0x200 + len(code)] = list(code)
    n.pc, n.ctrl, n.nmi, n.pad = 0x200, 0x10, 0, 0
    return n


FIELDS = ("max_x", "total_reward", "cleared", "q_updates", "frames")


def train(n: Nes, units: dict, episodes=80, max_frames=600_000) -> list[dict]:
    """One row per episode, the same columns that Mesen's log has."""
    sym = units["agent"]["sym"]
    log = (C.c_int32 * (5 * (episodes + 1)))()
    done = _lib.agent_run(C.byref(n), sym["Update"], sym["temp"], sym["prev"], episodes, max_frames, log)
    if n.fault:
        raise RuntimeError(f"{FAULTS[n.fault]} at ${n.pc:04X}")
    return [dict(episode=e + 1, **dict(zip(FIELDS, log[5 * e:5 * e + 5]))) for e in range(done)]
