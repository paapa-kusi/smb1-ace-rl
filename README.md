<div align="center">

# smb1-ace-rl

**A Q-learning agent in 254 bytes of 6502 code, typed into an unmodified *Super Mario Bros.* through the controller ports. Then nobody touches the controllers again, and Mario learns World 1-1.**

![Left: the game. Right: both controllers, what the agent sees, its Q values and its Q table. A glitch in World 1-2, the agent being typed in, then Mario alone: episode 1 dies, episode 10 dies, a time lapse of episodes 11 to 79, episode 80 clears the level](assets/demo.gif)

*Left, the game. Right, the agent's own RAM at the same frame: both controllers stay at `$00` from the end of the typing on.*

![Top: the recorded run, episodes start reaching the flagpole every time after about 60 episodes. Bottom: 192 other runs, learning against a frozen Q table](assets/learning_curve.png)

[▶ Highlights with sound](assets/training_highlights.mp4)

</div>

| 0 | 254 | 64 | 16 × 4 | 0 |
| :---: | :---: | :---: | :---: | :---: |
| bytes of ROM patched | bytes of agent code | bytes of Q table | states × actions | buttons pressed after the boot |

The real game keeps running: its level, physics, enemies, sound and random numbers. The agent is
called once per frame from SMB1's own NMI handler, writes the joypad byte that the ROM would have
filled from the controller, and learns from what happens. There is no Lua script and no computer in
the loop. The movie is a plain `.fm2` whose last 215,000 rows are empty.

On screen, **COINS is the episode number** and **SCORE is the progress** in pixels (SMB1 adds a
fixed 0 at the end). Both use Luigi's counters, which a one-player game never touches. While the time
bonus is counted at the castle, SMB1 briefly prints Mario's own score there.

**The panel** is drawn afterwards, from the 2 KB of console RAM that Mesen saved with each picture. Nothing in
the game or the agent knows about it. It shows the controller rows of the movie, the four state bits and the four Q
values of the current decision, the joypad byte the agent writes, and the whole Q table (red bad, green good, the
last updated cell framed). Every Q update of the three full episodes is recomputed and must match, or no picture is written.

## How this differs from running a network on the NES

Projects such as `mario-gpt` show *inference*: weights are trained on a computer, frozen, and
shipped to the console. Here no weight is trained beforehand. The table starts at zero, and every
weight is learned by the 6502, from Mario's own deaths, in the RAM that SMB1 leaves free. Power
the console off and it is gone.

## Reproduce it

You need your own dump of *Super Mario Bros. (World)*: NROM, 40,976 bytes, SHA-1 of PRG+CHR
`facee9c577a5262dbe33ac4930bb0b58c8c037f7`. There is no ROM here, and Git ignores ROM files.

1. Put the ROM in `roms/` as `smb1.nes`, and install Python 3.10+ with
   `pip install numpy pillow matplotlib ziglang` (ziglang only if you have no C compiler).
2. `./build.ps1 -Play -FetchMesen` builds everything and opens Mesen 2. It plays the exploit for
   69 seconds; after that the script sends nothing. Leave it running and watch.
3. `./build.ps1` tests everything, trains 80 episodes in headless Mesen, and writes
   `build/training_log.csv` and the pictures above. The MP4 also needs `ffmpeg`.

`build/smb1_ace_rl.fm2` is a standard two-controller movie, so it should also play in FCEUX
(*File > Movie > Play*). Everything here was recorded and checked in Mesen 2.1.1 only.

## Does it really learn?

| | first 10 episodes | episodes 61-80 |
| --- | ---: | ---: |
| The recorded run (seed `$0001`) | 2 of 10 clear the level | 20 of 20 |
| 192 other seeds, learning | 13% | 84% |
| The same 192 seeds, Q table frozen at zero | 18% | 1% |

- **The recorded run is a good one, not an average one.** I looked at eight seeds and took one that
  ends well. Of the 192 other runs, the median clears 95% of episodes 61-80, and 6% never clears one
  of them: those got stuck with a bad habit when exploration ran low.
- **It learns this level, by heart.** Every episode is 1-1 from the start; only the length of the loading
  screen varies, by up to 20 frames. The final policy mostly repeats itself: the last 20 episodes of the
  recorded run are three different playthroughs, not 20. Nothing here says that the table would play another level well.
- **The table starts empty, the design does not.** The four state bits, their thresholds, the reward and the
  exploration table were chosen by hand and by trying variants on this level, on some of the same seeds. It matters: with the
  STANDING_HIGH line at `$70` instead of `$90`, learning fails.
- **Early wins are luck.** With a quarter of all actions random, about one episode in seven gets
  through. The frozen agent has the same luck, and loses it when exploration stops.
- The 192 runs are simulated on `tools/fastnes.c`, a small NES core made for this. On the recorded run it
  agrees with Mesen in every episode: furthest x, reward, result, number of updates.

## The agent

**State** (4 bits, looked at when Mario stands on something, every fourth frame):

| bit | set when | where it comes from |
| --- | --- | --- |
| ENEMY_NEAR | the enemy that SMB1 processed last is less than 40 pixels ahead | the game's relative sprite positions |
| STANDING_HIGH | Mario's Y is above `$90` | `$CE` |
| WALL_AHEAD | something solid 16 pixels ahead at foot height | the ROM's own collision routine |
| PIT_AHEAD | no ground in that column | the same column, upper ground row |

ENEMY_NEAR is half blind: when enemies come in pairs, the far one often hides the near one, and about 40% of the
close enemies go unseen. Looping over all five would have cost bytes that are not there.

**Actions**: run and jump, run, wait, walk and jump. The four joypad bytes are borrowed from an
enemy list in ROM (`$AC22: E9 61 0C 81`); the extra bits in them do nothing here. "Wait" holds
Down, so Mario can enter a pipe; that ends the episode as a failure.

**When it decides.** A jump is a commitment. While Mario is in the air the buttons stay as they
are, and the next decision comes at landing. So one Q update spans a whole jump (a semi-Markov
decision process), and there is no AIRBORNE state to waste table rows on.

**Learning** is TD(0) with shifts instead of multiplications:

```
R  = 8 + (8 + pixels gained) / 8                  neutral is 16, so standing still costs 7
T  = maxQ' - (maxQ' >> 3) + R                     gamma = 7/8
Q  = avg(avg(Q, T), Q)                            alpha = 1/4: Q += (T - Q) / 4

death:     T = -64        flagpole:  T = +64      no next state
```

Q values are bytes with an excess of 128 (`$80` is zero), and `maxQ - maxQ/8` is taken from the byte
itself. That makes every reward look 16 smaller, which is the living cost, for free. `avg` is
`ADC` and `ROR`: the ninth bit of the sum goes through the carry, so an update cannot wrap around and
needs no clamp.

**Exploration**: a random action when `Random & table[tens digit of EPISODE]` is zero, with SMB1's
random register `$07A7`. The table is ten bytes of Mario's jump physics (`$B42F`), whose
growing number of set bits gives 25% up to episode 29, 1.6% up to 59, 0.8% up to 89 and 0.4% up to 99.
The episode counter has two digits. After 99 it shows 00, and exploration starts over with the table kept.

**The end of an episode** is a death or a flagpole. The agent then takes the ROM's own path for a lost life,
`ContinueGame` and `InitializeArea`, minus the RAM wipe that would erase the agent, and
sets the lives back to 9.

What the recorded run knew after 80 episodes (`build/policy.txt`; the seven states without a single update are left out):

```
enemy  high  wall  pit      run+jump       run      wait walk+jump   best
 yes   yes    -     -            -11         7        -1         0   run
 yes    -     -     -             43        -6       -17       -18   run+jump
 yes    -    yes    -             16         0         0         0   run+jump
  -    yes    -    yes            59         0       -16         0   run+jump
  -    yes    -     -              3         2         0        55   walk+jump
  -    yes   yes    -             -6        -1        -3        42   walk+jump
  -     -     -    yes             3         0         0        13   walk+jump
  -     -     -     -             54         4        -1        -5   run+jump
  -     -    yes    -             39         0         6         5   run+jump
```

## How it stays alive inside SMB1

**The hook** is one byte. SMB1 jumps through a four-entry table indexed by `OperMode` (`$0770`), and
never checks the index. Entry `$46` reads the bytes `6B 07` from the ROM code further on, so with
`OperMode = $46` every frame ends up at `$076B`, five free bytes in RAM. From there the agent writes the
joypad byte `$06FC` and calls the ROM's `GameMode` (`$AEDC`), which runs the level as always.

**The RAM** is what is left over. The agent's code is cut into 24 holes joined by 20 jumps;
`src/rl_agent.asm` is ordinary linear code, and `tools/scatter.py` does the cutting.

| address | bytes | use |
| --- | ---: | --- |
| `$0064-$006B` | 8 | variables; cleared by the game at a new life, as the agent needs |
| `$0100` | 1 | takes the meaningless first update of each life |
| `$0101-$0108`, `$013A-$013F` | 14 | code |
| `$0140-$017F` | 64 | **the Q table** |
| `$0180-$01E3` | 100 | code; the stack never comes below `$01E7` |
| `$0400-$04FF`, 12 holes | 125 | code between the object arrays |
| `$06AE-$06DD`, 4 holes | 31 | code |
| `$0761-$0767`, `$076B-$076F`, `$077B-$077E` | 16 | code, the hook |
| `$07CB-$07DC`, `$07FB-$07FF` | 23 | code; includes the TOP score, see below |
| `$07E3-$07E8`, `$07F3-$07F4` | 8 | Luigi's score and coins: the display |

Nothing is in `$0200-$03FF` (sprites, VRAM buffers) and nothing is in video memory. The TOP score at
`$07D7` is only written when a score beats it, and the code there reads as a number too large to beat;
the build checks that.

`tools/find_safe_ram.py` provides the evidence: 2.2 million frames of unmodified SMB1 in 1-1, 1-2 and
1-3 with random input, then 4.6 million frames with the agent inside. With the agent
inside, the ROM never wrote to any of its bytes. Without it, SMB1 writes to seven of them in 1-1 and 1-2, all for reasons that cannot occur
later: the TOP score, and `$0764` when Start is pressed on the title screen. **1-3 also writes to
`$0483` and `$06DC`**, so this build must stay out of 1-3, and it does: every episode is 1-1.

## How it gets in

| frames | what happens |
| --- | --- |
| 0-3449 | [Mikola Lysenko's World 1-2 exploit](https://github.com/mikolalysenko/ratnes), unchanged. It ends with SMB1 executing the joypad bytes at `$06FC` as code. |
| 3450-3887 | one 6502 instruction per frame, typed on both controllers, writes a 70-byte loader |
| 3888-4143 | the loader reads 2 bytes per frame: 512 bytes to `$0200` |
| 4143 | `src/boot.asm` clears RAM, puts the agent into its holes, and returns to SMB1's idle loop |
| 4144 on | both controllers are empty |

## What has been tested

`python tests/test_rl_6502.py` runs the assembled bytes, not a port of them:

- the Q update for all 65,536 pairs of old value and target; the target; the best action; exploration for
  every random byte in every decade
- the four state bits against the level data and the enemy position they read, at 3,000 decisions of a real run
- 2,000 consecutive updates of a real run and every death and flagpole in between, recomputed in Python: table,
  choices and scoreboard equal
- **SMB1 plays as if the agent were a player.** The machine is forked at the start of an episode. One side keeps the
  agent; the other is plain SMB1 with the agent erased and the same buttons on controller 1. All other RAM
  is compared after every frame, and stays equal. Left out are the agent's own bytes, `OperMode`, the stack,
  `$00-$07`, the two counters and their VRAM update, and copies of the joypad and `$2000`.
- no ROM write into the agent, and the stack stays above it
- it learns, and with a frozen table it does not

One known inaccuracy: a flight of more than 246 pixels wraps the 8-bit reward. That is about one decision in 5,000.

The sources are valid ca65; `tools/asm6502.py --crosscheck` compares the bytes with the real one.

## Files

| | |
| --- | --- |
| `src/rl_agent.asm` | the agent |
| `src/boot.asm`, `src/stage1_loader.asm` | how it gets into place |
| `src/tuning.inc`, `tools/ram_map.py` | constants; holes and layout |
| `tools/asm6502.py`, `tools/scatter.py` | assembler, linker for memory with holes |
| `tools/encode_ace_inputs.py` | the `.fm2` |
| `tools/find_safe_ram.py` | RAM traces |
| `tools/run_training_and_capture.py` | training in Mesen, log, plot, GIF, video |
| `tools/panel.py` | the panel beside the game |

## Credits

- **Mikola Lysenko**: [ratnes](https://github.com/mikolalysenko/ratnes) (MIT), the World 1-2
  arbitrary code execution run that everything here stands on. See `third_party/ratnes/` for the
  license, and its run notes for the people it builds on.
- The authors of the public SMB1 disassembly, for the names of things.
- [Mesen 2](https://github.com/SourMesen/Mesen2) by Sour.

MIT license. *Super Mario Bros.* belongs to Nintendo; this project contains no ROM and is not
affiliated with Nintendo.
