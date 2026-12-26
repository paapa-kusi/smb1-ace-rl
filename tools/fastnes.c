/* fastnes.c - just enough NES to run Super Mario Bros. at a few hundred times real speed.
 *
 * tools/fastnes.py fills in the 6502 opcodes (generated from the table in tools/nes6502.py)
 * and compiles this file. There is no picture and no sound. Vblank, NMI and the sprite-0 flag
 * come at fixed points of the frame, which is all the game's logic depends on. Mesen 2 is the
 * reference: tools/run_training_and_capture.py compares complete training runs against it.
 */
#include <stdint.h>
#include <string.h>

typedef struct {
    int a, x, y, s, pc, C, Z, N, V, I, D;
    int cyc, frame, vbl, sp0, ctrl, mask, pad, sh, pad2, sh2, nmi, half, stage;
    int lowsp;                       /* lowest value of S since it was last reset */
    int fault, wpc, ipc, trace, oam0; /* oam0: sprite 0 is where it hits the status bar; ipc: address of the instruction being executed */
    uint8_t ram[2048], prg[32768];
    /* with trace on: writes and reads by ROM code, last PC that did it, executions */
    uint32_t W[2048], Rd[2048];
    uint16_t WP[2048], RP[2048];
    uint32_t X[2048];
} Nes;

#define PRE 2273                     /* CPU cycles from vblank to the pre-render line */
#define SP0 5826                     /* ... to the sprite-0 hit under the status bar */

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static inline int rd(Nes *n, int a) {
    if (a >= 0x8000) return n->prg[a - 0x8000];
    if (a < 0x2000) {
        a &= 0x7ff;
        if (n->trace && n->pc >= 0x8000) { n->Rd[a]++; n->RP[a] = n->ipc; }
        return n->ram[a];
    }
    if (a < 0x4000) {
        if ((a & 7) == 2) {
            /* skip the two wait loops of SMB1's NMI handler */
            if (n->pc == 0x8140 && n->stage == 0 && n->cyc < PRE) n->cyc = PRE;
            if (n->pc == 0x8153 && n->stage < 2 && n->cyc < SP0) n->cyc = SP0;
            if (n->pc == 0x8153 && !n->oam0) n->fault = 4;    /* the ROM would wait forever */
            int v = n->vbl << 7 | n->sp0 << 6;
            n->vbl = 0;
            return v;
        }
        return 0;
    }
    if (a == 0x4016) { int b = n->sh >> 7 & 1; n->sh = (n->sh << 1 | 1) & 255; return 0x40 | b; }
    if (a == 0x4017) { int b = n->sh2 >> 7 & 1; n->sh2 = (n->sh2 << 1 | 1) & 255; return 0x40 | b; }
    return 0;
}

/* The two routines that wipe whole pages: $90CC InitializeMemory, $9077 ClearVRLoop. */
static inline int wiping(int pc) { return (pc >= 0x90cc && pc < 0x90e7) || (pc >= 0x9077 && pc < 0x907d); }

static inline void wr(Nes *n, int a, int v) {
    if (a < 0x2000) {
        a &= 0x7ff;
        n->ram[a] = v;
        if (n->trace && n->wpc >= 0x8000 && !(n->trace == 1 && wiping(n->wpc))) { n->W[a]++; n->WP[a] = n->wpc; }
        return;
    }
    if (a < 0x4000) {
        a &= 7;
        if (a == 0) { if ((v & 0x80) && !(n->ctrl & 0x80) && n->vbl) n->nmi = 1; n->ctrl = v; }
        else if (a == 1) n->mask = v;
        return;
    }
    if (a == 0x4014) {
        const uint8_t *s0 = n->ram + 0x200;
        n->oam0 = s0[0] == 0x18 && s0[1] == 0xff && s0[3] == 0x58;
        n->cyc += 513;
    }
    else if (a == 0x4016 && (v & 1)) { n->sh = n->pad; n->sh2 = n->pad2; }
}

static inline void push(Nes *n, int v) {
    n->ram[0x100 + n->s] = v;
    if (n->s < n->lowsp) n->lowsp = n->s;
    n->s = (n->s - 1) & 255;
}
static inline int pull(Nes *n) { n->s = (n->s + 1) & 255; return n->ram[0x100 + n->s]; }
static inline int getp(Nes *n) { return n->N << 7 | n->V << 6 | n->D << 3 | n->I << 2 | n->Z << 1 | n->C; }
static inline void setp(Nes *n, int p) {
    n->N = p >> 7; n->V = p >> 6 & 1; n->D = p >> 3 & 1; n->I = p >> 2 & 1; n->Z = p >> 1 & 1; n->C = p & 1;
}

API int nes_size(void) { return sizeof(Nes); }

API void nes_init(Nes *n, const uint8_t *prg) {
    memset(n, 0, sizeof *n);
    memcpy(n->prg, prg, 32768);
    n->s = n->lowsp = 255;
    n->pc = prg[0x7ffc] | prg[0x7ffd] << 8;
}

static void step(Nes *n) {
    if (n->nmi) {
        n->nmi = 0;
        push(n, n->pc >> 8); push(n, n->pc & 255); push(n, getp(n) | 0x20);
        n->I = 1;
        n->pc = n->prg[0x7ffa] | n->prg[0x7ffb] << 8;
        n->cyc += 7;
    }
    int pc = n->ipc = n->pc;
    const uint8_t *p;
    if (pc >= 0x8000) p = n->prg + pc - 0x8000;
    else if (pc < 0x7fe) { p = n->ram + pc; if (n->trace) n->X[pc]++; }
    else { n->fault = 1; return; }
    int o1 = p[1], o2 = p[2], a = 0, b = 0, v = 0, r = 0, c = 0;
    (void)a; (void)b; (void)r; (void)o2;
    switch (p[0]) {
/*CASES*/
    default: n->fault = 2;
    }
    c += n->cyc;
    if (n->stage == 0 && c >= PRE) { n->stage = 1; n->vbl = n->sp0 = 0; }
    if (n->stage == 1 && c >= SP0) { n->stage = 2; if ((n->mask & 0x18) == 0x18) n->sp0 = 1; }
    if (c >= 29780 + n->half) {
        c -= 29780 + n->half;
        n->half ^= 1; n->stage = 0; n->vbl = 1; n->frame++;
        if (n->ctrl & 0x80) n->nmi = 1;
    }
    n->cyc = c;
}

/* Run a number of frames, or until the program reaches address stop. */
API void nes_run(Nes *n, int frames, int stop) {
    int target = n->frame + frames;
    while (n->frame < target && !n->fault && n->pc != stop) step(n);
}

/* Let the agent play. Every row of log is one episode: max x, total reward, cleared, Q updates
 * and frames. The bookkeeping only watches; it hangs on the agent's own Update routine.
 * Returns the number of finished episodes. */
API int agent_run(Nes *n, int update, int temp, int prev, int episodes, int max_frames, int32_t *log) {
    int ep = -1, start = n->frame, from = start, seen = start;
    int32_t row[5] = {0};
    while (ep < episodes && n->frame - start < max_frames && !n->fault) {
        if (n->pc == update && !n->nmi) {
            int over = n->ram[0x772] == 0;
            if (n->ram[prev]) {
                row[1] += over ? n->a - 128 : ((n->a + n->ram[temp] + 1) & 255) - 16;
                row[3]++;
            }
            if (over) {
                row[2] = n->a >= 128;             /* the prize for the flagpole */
                row[4] = n->frame - from;
                if (ep >= 0) memcpy(log + 5 * ep, row, sizeof row);
                ep++;
                memset(row, 0, sizeof row);
                from = n->frame;
            }
        }
        step(n);
        if (n->frame != seen) {
            seen = n->frame;
            int x = n->ram[0x6d] << 8 | n->ram[0x86];
            if (n->ram[0x772] == 3 && n->ram[0x0e] == 8 && x > row[0]) row[0] = x;
        }
    }
    return ep < 0 ? 0 : ep;
}
