; boot.asm - runs once, from $0200, right after the bootloader has delivered it.
;
; It wipes what World 1-2 and the exploit left behind, copies the agent into its holes, sets a
; handful of SMB1 variables and goes back to the ROM's own idle loop with NMI on. From then on
; nothing here exists any more: SMB1 uses $0200-$03FF for sprites and VRAM updates.

.include "smb1.inc"
.include "agent_ram.inc"

PPUCTRL     = $2000
PPUMASK     = $2001
MirrorCtrl  = $0778             ; what SMB1 believes is in $2000 and $2001
MirrorMask  = $0779

Boot:   ldx #$FF
        txs                     ; the call stack of World 1-2 is gone for good
        inx
        stx PPUMASK             ; picture off; NMI has been off since the bootloader
        txa
Clear:  sta $00,x
        sta $0100,x
        sta $0400,x
        sta $0500,x
        sta $0600,x
        sta $0700,x
        inx
        bne Clear

Chunk:  jsr Get                 ; length, address, bytes ... a length of 0 ends the list
        tay
        beq Ready
        jsr Get
        sta Put+1
        jsr Get
        sta Put+2
        ldx #0
Copy:   jsr Get
Put:    sta $FFFF,x
        inx
        dey
        bne Copy
        beq Chunk

Get:    lda Chunks              ; next byte of the list
        inc Get+1
        bne @done
        inc Get+2
@done:  rts

Ready:  tax                     ; X = 0
@wipe:  sta $0300,x             ; the list is used up, and page 3 holds SMB1's VRAM buffers
        inx
        bne @wipe
        lda #$80
@zero:  sta QTABLE,x            ; every action is worth 0
        inx
        cpx #64
        bne @zero

        lda Seed                ; where this run's luck comes from
        sta Random
        lda Seed+1
        sta Random+1
        lda #$06
        sta MirrorMask
        lda #$F8
        sta $0200               ; sprite 0 below the picture (this overwrites Boot)
        lda #$46
        sta OperMode
        lda #$90                ; the first NMI resets scroll and sound by itself
        sta MirrorCtrl
        sta PPUCTRL             ; NMI on
        jmp EndlessLoop

Seed:   .byte $01, $00          ; asm6502.py can put another one here
Chunks: .incbin "rl_agent_chunks.bin"
