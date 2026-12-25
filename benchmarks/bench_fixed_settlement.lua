-- B1: 64-bit fixed-point intensive settlement benchmark (2,000,000 iterations)
-- Uses idiomatic high-performance PUC-Lua 5.4 native 64-bit integer arithmetic (zero float drift).

local function run_settlement(iters)
    local seed = 123456789
    local acc = 0
    for _ = 1, iters do
        seed = (seed * 48271) % 2147483647
        local px_whole = 3000 + (seed % 1500)
        local sub = (seed // 100) % 4
        local px_frac = sub * 25000000
        local px_raw = px_whole * 100000000 + px_frac
        local qty_whole = 1 + ((seed // 1500) % 20)
        local half = (seed // 30000) % 2
        local qty_raw = qty_whole * 100000000 + half * 50000000
        local notional = px_whole * qty_raw + (px_frac * qty_raw) // 100000000
        local fee = (notional * 5) // 10000
        local rounded = (px_raw // 25000000) * 25000000
        acc = (acc + notional + fee + rounded) % 1000000007
    end
    return acc
end

local checksum = run_settlement(2000000)
print("CHECKSUM=" .. checksum)
