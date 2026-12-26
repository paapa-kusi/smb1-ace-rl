; stage1_loader.asm - controller-port bootloader, runs in zero page during World 1-2.
;
; Stage 0 types these bytes into RAM, one controller-chosen instruction per frame, and then
; jumps here from inside SMB1's NMI handler (so NMI is off until boot.asm switches it on again).
; The foothold is Mikola Lysenko's (ratnes, MIT); the stages after it are not.
;
; It copies two bytes per frame, controller 1 then controller 2, to $0200-$03FF and jumps to
; $0200. This is the only code in the project that looks at a controller port.
;
; A new frame is found by the sprite-0 flag, not the vblank flag: reading $2002 in the very
; cycle vblank starts loses that vblank and would drop data. OAM DMA has stopped together with
; NMI, so sprite 0 stays where the game put it although page 2 is being overwritten.

PPUCTRL     = $2000
PPUSTATUS   = $2002
PPUSCROLL   = $2005
JOY1        = $4016
PAYLOAD     = $0200
PAYLOAD_END = $0400

bits        = $C7               ; shift register for one controller
load_ptr    = $C8

Loader: ldy #0
        sty load_ptr
        lda #>PAYLOAD
        sta load_ptr+1
        sty PPUSCROLL           ; back to the left edge of nametable 0, where the status bar
        lda #$10                ; is: SMB1 normally scrolls away below sprite 0, and it would
        sta PPUCTRL             ; no longer hit. BIT $2002 below resets the write toggle.
Pair:   bit PPUSTATUS           ; wait for the flag to clear (pre-render line) ...
        bvs Pair
@hit:   bit PPUSTATUS           ; ... and to be set again: exactly once per frame
        bvc @hit
        ldx #1                  ; latch both controllers
        stx JOY1
        dex
        stx JOY1
Pad:    lda #1                  ; marker bit: falls out into carry after 8 shifts
        sta bits
@bit:   lda JOY1,x
        lsr a
        rol bits
        bcc @bit
        lda bits
        sta (load_ptr),y
        iny
        bne @next
        inc load_ptr+1
@next:  inx
        cpx #2
        bcc Pad
        lda load_ptr+1
        cmp #>PAYLOAD_END
        bne Pair
        jmp PAYLOAD
LoaderEnd:
