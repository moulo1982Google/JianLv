-- B3: Flat struct / fixed-array batch scan benchmark (1,024 entries x 1,000 rounds)
-- Idiomatic Lua 5.4 array-of-tables scan with local-variable caching.

local function build_desk()
    local entries = {}
    local seed = 246813579
    for i = 1, 1024 do
        seed = (seed * 48271) % 2147483647
        local px_whole = 3000 + (seed % 2000)
        local qty_whole = 1 + ((seed // 2000) % 50)
        local side = ((seed // 100000) % 2 == 0) and 0 or 1
        local active = (seed % 3) ~= 0
        entries[i] = {
            id = i,
            px = px_whole * 100000000,
            qty = qty_whole * 100000000,
            side = side,
            active = active,
        }
    end
    return {
        entries = entries,
        threshold = 380000000000,
    }
end

local function scan_desk(book, rounds)
    local entries = book.entries
    local threshold = book.threshold
    local acc = 0
    for _ = 1, rounds do
        for i = 1, 1024 do
            local entry = entries[i]
            if entry.active and entry.px >= threshold then
                acc = (acc + entry.id + (entry.px // 10000) + (entry.qty // 10000)) % 1000000007
            end
        end
    end
    return acc
end

local book = build_desk()
local checksum = scan_desk(book, 1000)
print("CHECKSUM=" .. checksum)
