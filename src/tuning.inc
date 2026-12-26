; tuning.inc - everything that was tuned.
ENEMY_LOOK   = 40               ; pixels in front of Mario
WALL_POINT   = $17              ; ROM table entry: 16 pixels ahead, foot height
HIGH_LINE    = $90              ; above the first step of a staircase
SLACK        = 8                ; pixels the scenery can push him back without wrapping the reward
LIVING       = 8                ; a reward of 16 is neutral, so standing still costs 7 per decision
TERMINAL     = $80              ; prizes: TERMINAL/2 for the flagpole, TERMINAL/2 - 128 for a death

; Tables borrowed from the ROM, where they mean something else.
Pads         = $AC22            ; $E9 RIGHT+B+A, $61 RIGHT+B, $0C nothing, $81 RIGHT+A
                                ; (plus bits that do nothing here: Up, Down, Select)
Explore      = $B42F            ; $90 $0A $09 $FC $FC $FC $FB $FB $FE $FF, Mario's own gravity and
                                ; jump speed tables. AND with a random byte is 0 with P = 1/4, 1/64, 1/128, 1/256
