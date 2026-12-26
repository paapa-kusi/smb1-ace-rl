; smb1.inc - the parts of Super Mario Bros. (World) that the agent reads, writes or calls.
; Names follow the public SMB1 disassembly. Addresses were checked against the ROM by
; tests/test_rl_6502.py and tools/find_safe_ram.py.

; ---- game state -------------------------------------------------------------------------
BlockPtr         = $06          ; column pointer left behind by BlockBufferCollision
FrameCounter     = $09
GameEngineSub    = $0E          ; 8 = the player is in control
PlayerState      = $1D          ; 0 = standing on something
PlayerX          = $86          ; low byte, 256 pixels per page
PlayerY          = $CE
DigitModifier    = $0134        ; six signed digits, added to a counter by DigitsMathRoutine
VramBuffer       = $0301        ; first byte of VRAM buffer 1, 0 = empty
VramControl      = $0773        ; which buffer or table the next NMI draws, 0 = buffer 1
PlayerRelX       = $03AD        ; on-screen X of Mario ...
EnemyRelX        = $03AE        ; ... and of the enemy that the game processed last, near or not
SpriteShuffle    = $06E0        ; which of three steps moves the sprites this frame
SavedJoypad1     = $06FC
Lives            = $075A
AreaNumber       = $0760        ; 0 in 1-1, already 1 when the flagpole ends the level
OperMode         = $0770
OperModeTask     = $0772        ; 0 = the game asks for a fresh level
PlayerXFraction  = $0400        ; 1/256 pixels
Random           = $07A7        ; SMB1's own shift register, seven bytes
EpisodeTens      = $07F3        ; Luigi's coin counter: tens and ones
EpisodeOnes      = $07F4

; ---- ROM routines -----------------------------------------------------------------------
EndlessLoop      = $8057
InitScores       = $8307
DigitsMath       = $8F5F
InitArea         = $8FE9        ; InitializeArea, just after its own RAM wipe
WipeDown         = $90D4        ; inner loop of InitializeMemory
ContinueGame     = $9264        ; what the game itself does after a lost life
GameMode         = $AEDC        ; OperMode 1: the whole game
UpdateNumber     = $BC36
BlockCollision   = $E3EE        ; metatile of the level at point Y of a table relative to Mario
