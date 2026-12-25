-- B2: 5-state 6-event state machine 1,000,000 .step() benchmark
-- Idiomatic Lua 5.4 table-based state machine with local-variable dispatch caching.

local S_DRAFT = 0
local S_ACTIVE = 1
local S_CANCELING = 2
local S_FILLED = 3
local S_CANCELED = 4

local E_SUBMIT = 0
local E_PARTIAL = 1
local E_REQ_CANCEL = 2
local E_CANCEL_REJ = 3
local E_CANCEL_ACK = 4
local E_FULL_FILL = 5

local function step_order(st, ev_kind, ev_q)
    local s = st.state
    if s == S_DRAFT then
        if ev_kind == E_SUBMIT then
            return true, { state = S_ACTIVE, target = st.qty, filled = 0 }
        elseif ev_kind == E_CANCEL_ACK then
            return true, { state = S_CANCELED, filled = 0 }
        else
            return false, nil
        end
    elseif s == S_ACTIVE then
        if ev_kind == E_PARTIAL then
            local nf = st.filled + ev_q
            if nf >= st.target then
                return true, { state = S_FILLED, total = nf }
            elseif ev_q > 0 then
                return true, { state = S_ACTIVE, target = st.target, filled = nf }
            else
                return false, nil
            end
        elseif ev_kind == E_FULL_FILL then
            if ev_q > 0 then
                return true, { state = S_FILLED, total = st.filled + ev_q }
            else
                return false, nil
            end
        elseif ev_kind == E_REQ_CANCEL then
            return true, { state = S_CANCELING, target = st.target, filled = st.filled }
        else
            return false, nil
        end
    elseif s == S_CANCELING then
        if ev_kind == E_CANCEL_REJ then
            return true, { state = S_ACTIVE, target = st.target, filled = st.filled }
        elseif ev_kind == E_CANCEL_ACK then
            return true, { state = S_CANCELED, filled = st.filled }
        elseif ev_kind == E_FULL_FILL then
            if ev_q > 0 then
                return true, { state = S_FILLED, total = st.filled + ev_q }
            else
                return false, nil
            end
        else
            return false, nil
        end
    end
    return false, nil
end

local function run_sm_steps(iters)
    local seed = 987654321
    local ord = { state = S_DRAFT, qty = 1000000000 }
    local filled_cnt = 0
    local canceled_cnt = 0
    local denied_cnt = 0
    local total_filled_raw = 0

    for _ = 1, iters do
        local s = ord.state
        if s == S_FILLED or s == S_CANCELED then
            ord = { state = S_DRAFT, qty = 1000000000 }
        end
        seed = (seed * 48271) % 2147483647
        local kind = seed % 6
        local q = 0
        if kind == E_PARTIAL then
            q = 400000000
        elseif kind == E_FULL_FILL then
            q = 600000000
        end
        local ok, next_ord = step_order(ord, kind, q)
        if ok then
            local ns = next_ord.state
            if ns == S_FILLED then
                filled_cnt = filled_cnt + 1
                total_filled_raw = (total_filled_raw + (next_ord.total // 100000000)) % 1000000007
            elseif ns == S_CANCELED then
                canceled_cnt = canceled_cnt + 1
                total_filled_raw = (total_filled_raw + (next_ord.filled // 100000000)) % 1000000007
            end
            ord = next_ord
        else
            denied_cnt = denied_cnt + 1
            ord = { state = S_DRAFT, qty = 1000000000 }
        end
    end

    return (filled_cnt * 1000003 + canceled_cnt * 1009 + denied_cnt * 37 + total_filled_raw) % 1000000007
end

local checksum = run_sm_steps(1000000)
print("CHECKSUM=" .. checksum)
