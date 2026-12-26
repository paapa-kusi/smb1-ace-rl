-- play_in_mesen.lua - the movie for Mesen 2's window, which cannot open .fm2 files.
-- tools/run_training_and_capture.py fills in the rows and writes build/smb1_ace_rl.lua.
--
-- It presses the buttons of the movie and then nothing, ever. It does not read or write memory.
local ROWS = "@ROWS@"           -- two bytes per frame, controllers 1 and 2, in hex
local BOOT = #ROWS // 4         -- the first row after the last input
local NAMES = { "right", "left", "down", "up", "start", "select", "b", "a" }

local function pad(v)
  local t = {}
  for i = 1, 8 do t[NAMES[i]] = (v >> (i - 1)) & 1 == 1 end
  return t
end

local last, running, resets = -1, false, 0
emu.addEventCallback(function()
  local row = emu.getState()["ppu.frameCount"]      -- FM2 row n is frame n
  if row < last then running = false end            -- a restart
  last = row
  if not running then
    if row > 3 then                                 -- in the middle of a game: press reset
      resets = resets + 1
      if resets <= 3 then emu.reset() end
      return
    end
    running, resets = true, 0
  end
  for p = 0, 1 do
    local at = row * 4 + p * 2 + 1
    emu.setInput(pad(tonumber(ROWS:sub(at, at + 1), 16) or 0), 0, p)
  end
  if row < BOOT then
    emu.drawString(8, 229, string.format("typing the agent: %d", BOOT - row), 0xFFFFFF, 0x40000000)
  end
end, emu.eventType.inputPolled)
