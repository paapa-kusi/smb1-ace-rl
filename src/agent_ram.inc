; agent_ram.inc - the agent's variables. Zero page bytes that SMB1 never touches in 1-1; the
; game clears page 0 at every new life, and that is exactly when they have to be cleared.
state  = $64
best   = $65
temp   = $66
record = $67
prev   = $69
pad    = $6A
lastx  = $6B

QBASE  = $0100                  ; indexed with $40 | state * 4 | action
QTABLE = $0140                  ; 16 states * 4 actions = 64 bytes, $0140-$017F
