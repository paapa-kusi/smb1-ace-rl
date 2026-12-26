; rl_agent.asm - a Q-learning agent that lives in the RAM Super Mario Bros. does not use.
;
; SMB1 keeps running, unmodified, from its own NMI handler. Only one variable is different:
; OperMode ($0770) holds $46. The game's jump table has four entries and no bounds check, and
; entry $46 happens to read "$076B" out of the ROM. Every frame, after the ROM has polled the
; (idle) controllers, updated its timers and its random numbers, it therefore calls Hook below
; instead of GameMode. Hook overwrites the joypad byte and calls GameMode itself.
;
; This file is written as ordinary linear code. The free RAM is not linear: it is a dozen small
; holes. tools/scatter.py cuts the code into the holes listed in tools/ram_map.py and adds the
; JMPs in between; build/rl_agent_placed.asm is what really runs.
;
; Learning rule (semi-Markov TD(0), gamma = 7/8, alpha = 1/4), once per decision:
;
;       T  = maxQ' - (maxQ' >> 3) + R         R = LIVING + (SLACK + pixels gained since the last one) / 8
;       Q += (T - Q) / 4                      computed as avg(avg(Q,T),Q), which cannot overflow
;
; Q values are stored with an excess of 128, so $80 is zero, $00 is -128 and $FF is +127.

.include "smb1.inc"
.include "tuning.inc"
.include "agent_ram.inc"

; ---- once per frame, called through $076B --------------------------------------------------
Hook:   lda #3
        ldx OperModeTask
        beq Boundary            ; the last life is over: end of the episode
        and FrameCounter
        bne Hold                ; look only every fourth frame

; ---- progress: reward and scoreboard ---------------------------------------------------------
        lda PlayerX
        tay
        sec
        sbc record              ; pixels past the best X of this episode, at most 10
        bmi NoGain              ; he walked back
        sty record
        sta DigitModifier+5
        ldy #$11                ; Luigi's score, which nothing else changes
        jsr DigitsMath
NoGain:
        lda GameEngineSub
        eor #8                  ; dying, sliding down the pole, entering the level ...
        ora PlayerState         ; ... or in the air, where an action is a commitment
        bne Hold

; ---- see: four bits ----------------------------------------------------------------------
; EnemyRelX belongs to the enemy that SMB1 processed last. In a pair the far one can hide the near one.
        lda EnemyRelX           ; (the carry is not worth a byte: one pixel)
        sbc PlayerRelX
        cmp #ENEMY_LOOK         ; carry clear: ENEMY_NEAR
        lda #1                  ; a marker that becomes bit 6 of the index
        rol a
        ldx PlayerY
        cpx #HIGH_LINE          ; carry clear: STANDING_HIGH
        rol a
        sta state
        ldy #WALL_POINT
        jsr BlockCollision
        cmp #1                  ; carry set: WALL_AHEAD
        rol state
        ldy #$B0                ; the same column, row 11: the ground
        lda (BlockPtr),y
        cmp #1                  ; carry clear: PIT_AHEAD
        lda state
        rol a

; ---- best action ----------------------------------------------------------------------------
        asl a
        asl a                   ; $40 | state * 4
        tax
        ldy #3
        lda #0                  ; every stored Q is at least 1, so one of them wins
Scan:   cmp QBASE,x
        bcs Next
        lda QBASE,x
        stx best
Next:   inx
        dey
        bpl Scan                ; A = max over the four actions

; ---- learn ----------------------------------------------------------------------------------
        sta temp
        lsr a
        lsr a
        lsr a
        sbc temp
        sta temp                ; maxQ/8 - maxQ, rounded by the last bit shifted out; clears the carry
        lda PlayerX
        tay
        sbc lastx               ; pixels since the last decision, 1-SLACK to 254-SLACK
        sty lastx
        adc #SLACK              ; with the two carries: pixels + SLACK, or one less
        lsr a
        lsr a
        lsr a                   ; the bit that falls out rounds the sum
        sbc temp                ; always borrows, so the carry is clear again
        adc #LIVING             ; no overflow: max Q settles below 8 times the usual reward
        jsr Update

; ---- act: explore with a probability that falls with the tens digit of EPISODE ----------------
        ldy EpisodeTens
        lda Random
        and Explore,y           ; 2 to 8 bits that all have to be zero
        bne Greedy
        lda Random+1
        and #3
        eor best                ; a random action of the same state
        bne Chosen              ; always: bit 6 is set
Greedy: lda best
Chosen: sta prev
        and #3
        tax
        lda Pads,x              ; four bytes of an enemy list in ROM that make good buttons
        sta pad
        and #$7F                ; let go of A for one frame, or Mario will not jump again
        bpl Drive               ; always

Hold:   lda pad
Drive:  sta SavedJoypad1
        jsr GameMode            ; one frame of Super Mario Bros.
        lda VramBuffer          ; print only if SMB1 has nothing to draw itself
        ora VramControl         ; (and buffer 1 is up next: a late print would hold up a bumped block)
        bne Leave
        lda #$13                ; Luigi's score and Luigi's coins
        jsr UpdateNumber
Leave:  lda #$46                ; the game sets OperMode to 1 when a level starts
        sta OperMode
        rts

; ---- end of an episode ------------------------------------------------------------------------
; AreaNumber is 1 if the flagpole ended it and 0 if Mario died.
Boundary:
        lsr AreaNumber          ; back to 1-1, and the carry tells a victory from a death
        lda #TERMINAL
        ror a                   ; TERMINAL/2, plus 128 for the flagpole
        jsr Update              ; no next state, so the target is the prize alone
        inc DigitModifier+5
        ldy #$1D
        jsr DigitsMath          ; EPISODE + 1; returns A = 0
        ldx #$0B
        jsr InitScores
        sta PlayerXFraction     ; two bytes of pages 1-6 that matter: the same moves should lead to
        sta SpriteShuffle       ; the same jump, and sprites shuffled out of step hit sprite 0
        sta BlockPtr            ; what InitializeMemory does on a new life, minus pages 1-6:
        ldx #1                  ; clear $0700-$075F and page 0, including our variables
        ldy #$5F                ; (BlockPtr+1 is 7: the game came to $076B with JMP ($06))
        jsr WipeDown
        lda #8                  ; shown as 9
        sta Lives               ; never game over
        lda #40
        sta record              ; where Mario starts
        jsr ContinueGame        ; small Mario, fresh timer, pointers for the level
        jsr InitArea            ; ends with INC OperMode_Task: Z is clear
        bne Leave               ; always

; ---- Q[prev] += (A - Q[prev]) / 4 ----------------------------------------------------------------
; prev is 0 at the first decision of a life. QBASE+0 is a spare byte, so nothing is learned then.
; Both callers arrive with the carry clear.
Update: ldx prev
        adc QBASE,x
        ror a
        sec
        adc QBASE,x
        ror a
        sta QBASE,x
        rts
