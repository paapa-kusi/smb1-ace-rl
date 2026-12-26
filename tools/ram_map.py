"""Where the agent lives: the CPU RAM that Super Mario Bros. leaves alone while 1-1 is played.

Every range here was derived by tools/find_safe_ram.py from traces of the unmodified game, and
the same tool checks after a complete training run that the ROM never touched one of them.
"""
OPERMODE = 0x46                 # jump table entry that holds the bytes 6B 07 -> $076B
HOOK = (0x076B, 0x076F)         # five free bytes that the game never clears

QTABLE = (0x0140, 64)           # 16 states x 4 actions
SPARE = 0x0100                  # receives the meaningless first update of every life
VARS = range(0x64, 0x6C)        # zero page, cleared by the game at every new life
DIGITS = range(0x07E3, 0x07E9)  # Luigi's score = pixels gained this episode
EPISODE = range(0x07F3, 0x07F5) # Luigi's coins = episode number

# Holes for code: (first, last). The fifth page-1 range ends below the deepest stack byte seen.
HOLES = [
    (0x0180, 0x01E3),
    (0x04D0, 0x04E3), (0x0457, 0x046A), (0x0471, 0x0483), (0x07CB, 0x07DC),
    (0x04F4, 0x04FF), (0x06BD, 0x06C8), (0x0485, 0x048F), (0x040D, 0x0415),
    (0x06AE, 0x06B6), (0x0101, 0x0108), (0x04A2, 0x04A6), (0x042C, 0x0432),
    (0x0449, 0x044F), (0x0761, 0x0767), (0x013A, 0x013F), (0x06D8, 0x06DD),
    (0x0423, 0x0427), (0x0440, 0x0444), (0x0451, 0x0455), (0x07FB, 0x07FF),
    (0x06B8, 0x06BB), (0x077B, 0x077E),
]
STACK_FLOOR = 0x01E4            # nothing of ours at or above this address

# Order of the code runs, and of the holes they are poured into. Found by tools/scatter.py.
LAYOUT = ([0, 1, 3, 2, 4], [
    0x0471, 0x04D0, 0x013A, 0x0761, 0x0180, 0x077B, 0x06AE, 0x0485,
    0x04F4, 0x06B8, 0x042C, 0x07FB, 0x0440, 0x0101, 0x07CB, 0x0449,
    0x04A2, 0x0423, 0x040D, 0x06D8, 0x0457, 0x0451, 0x06BD,
])
