-- mesen_play.lua - headless Mesen 2: feed a movie, watch the agent, record pictures and RAM.
-- Driven by tools/mesen.py. It only presses the movie's buttons and reads; nothing here writes memory.
--   ACE_ROWS     text file, one "p1 p2" in hex per frame, from power-on; after its end nothing is pressed
--   ACE_PICS     text file, picture frames to keep, one row number per line
--   ACE_OUT      output: 61,440 RGB triples per kept picture
--   ACE_RAMROWS  text file, row numbers
--   ACE_RAM      output: the 2,048 bytes of RAM after each of those rows
-- and, only when the agent is being watched:
--   ACE_LOG      output: one line per episode, see `finish`
--   ACE_AGENT    addresses "boot_row update temp prev episodes", decimal
--   ACE_HOLES    "first last first last ..." decimal: RAM that no instruction may write to
--   ACE_DATA     the same for RAM that only the agent may write to (and the page-0 wipe at $90CC)
local NAMES = { "right", "left", "down", "up", "start", "select", "b", "a" }
local MEM = emu.memType.nesInternalRam

local function numbers(path)
  local set, last = {}, -1
  for line in io.lines(path) do
    local n = tonumber(line)
    if n then set[n] = true; last = math.max(last, n) end
  end
  return set, last
end
local function split(s)
  local t = {}
  for v in s:gmatch("%d+") do t[#t + 1] = tonumber(v) end
  return t
end

local rows = {}
for line in io.lines(os.getenv("ACE_ROWS")) do
  local a, b = line:match("(%x+) (%x+)")
  rows[#rows + 1] = { tonumber(a, 16), tonumber(b, 16) }
end
local pics, last_pic = numbers(os.getenv("ACE_PICS"))
local ramrows, last_ram = numbers(os.getenv("ACE_RAMROWS"))
local last = math.max(last_pic, last_ram)
local out = assert(io.open(os.getenv("ACE_OUT"), "wb"))
local ram = assert(io.open(os.getenv("ACE_RAM"), "wb"))
local OFFSET = tonumber(os.getenv("ACE_OFFSET"))

local function pad(v)
  local t = {}
  for i = 1, 8 do t[NAMES[i]] = (v >> (i - 1)) & 1 == 1 end
  return t
end
local function peek(a) return emu.read(a, MEM) end

local row = OFFSET - 1

-- ---- watching the agent -----------------------------------------------------------------------
local log = os.getenv("ACE_LOG") and assert(io.open(os.getenv("ACE_LOG"), "w"))
local done, ep, cur = false, 0, nil
local collisions, owner, stack = 0, 0, 0x1EC            -- stack: lowest address pushed to, $1EC = never below that
if log then
  local A = split(os.getenv("ACE_AGENT"))
  local BOOT, UPDATE, TEMP, PREV, EPISODES = A[1], A[2], A[3], A[4], A[5]
  local function fresh() return { x = 0, reward = 0, updates = 0, row = row } end
  local function finish(won)
    log:write(string.format("%d %d %d %d %d %d %d\n", ep, cur.x, cur.reward, won and 1 or 0, cur.updates, cur.row, row))
    log:flush()
  end
  -- Update is entered with the target T in A, once per decision and once more when an episode ends.
  emu.addMemoryCallback(function()
    if row < BOOT then return end
    local t, over = emu.getState()["cpu.a"], peek(0x772) == 0
    if cur and peek(PREV) ~= 0 then
      cur.reward = cur.reward + (over and t - 128 or ((t + peek(TEMP) + 1) & 255) - 16)
      cur.updates = cur.updates + 1
    end
    if over then
      if cur then finish(t >= 128) end
      if ep == EPISODES then done = true end
      ep, cur = ep + 1, fresh()
    end
  end, emu.callbackType.exec, UPDATE, UPDATE)
  local H = split(os.getenv("ACE_HOLES"))
  for i = 1, #H, 2 do
    emu.addMemoryCallback(function(a)
      if row < BOOT + 1 or not cur then return end
      collisions = collisions + 1
      if collisions < 20 then log:write(string.format("# row %d: $%04X written by $%04X\n", row, a, emu.getState()["cpu.pc"])) end
    end, emu.callbackType.write, H[i], H[i + 1])
  end
  local V = split(os.getenv("ACE_DATA"))
  for i = 1, #V, 2 do
    emu.addMemoryCallback(function(a)
      if row < BOOT + 1 or not cur then return end
      local pc = emu.getState()["cpu.pc"]
      if pc < 0x8000 then owner = owner + 1; return end                 -- the agent itself
      if a < 0x100 and pc >= 0x90CC and pc < 0x90E7 then return end
      collisions = collisions + 1
      if collisions < 20 then log:write(string.format("# row %d: $%04X written near $%04X\n", row, a, pc)) end
    end, emu.callbackType.write, V[i], V[i + 1])
  end
  -- Only the bytes just above the agent: this fires on every push. Below them is a hole, watched above.
  emu.addMemoryCallback(function(a)
    if cur and a < stack then stack = a end
  end, emu.callbackType.write, 0x1E4, 0x1EB)
end

-- inputPolled fires once per frame at the start of vblank, before the NMI. What is in RAM
-- and on screen at that moment is the result of the previous row.
emu.addEventCallback(function()
  if pics[row] then
    local px, part = emu.getScreenBuffer(), {}
    for i = 1, #px do part[i] = string.pack(">I3", px[i] & 0xFFFFFF) end
    out:write(table.concat(part))
  end
  if ramrows[row] then
    local part = {}
    for a = 0, 2047 do part[a + 1] = string.char(peek(a)) end
    ram:write(table.concat(part))
  end
  if cur and peek(0x772) == 3 and peek(0x0E) == 8 then
    cur.x = math.max(cur.x, peek(0x6D) * 256 + peek(0x86))
  end
  if log and done or not log and row >= last then
    if log then log:write(string.format("end %d %d %d %d\n", row, collisions, stack, owner)); log:close() end
    out:close(); ram:close(); emu.stop(0)
    return
  end
  row = row + 1
  local r = rows[row + 1] or { 0, 0 }
  -- Mesen 2.1.1 reads (state, anything, port), not the three arguments it documents.
  for i = 1, 2 do emu.setInput(pad(r[i]), 0, i - 1) end
end, emu.eventType.inputPolled)
