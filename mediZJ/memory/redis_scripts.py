"""短期记忆使用的单实例 Redis 脚本。多键脚本的 KEYS 顺序为 wm、summary、lock。"""

_RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""

_RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""

# 清空或重建会话有权撤销旧会话的锁。只撤销本次原子操作开始时观察到的持有者。
_RESET_SESSION = """
local function reset_session()
    local owner = redis.call('GET', KEYS[3])
    redis.call('DEL', KEYS[1], KEYS[2])
    if owner and redis.call('GET', KEYS[3]) == owner then
        redis.call('DEL', KEYS[3])
    end
end
"""

_CLEAR_LUA = _RESET_SESSION + """
reset_session()
return 1
"""

# 原子判断回填是否必要，避免两个 Worker 同时回填。正常追加不访问压缩锁。
_WRITE_LUA = _RESET_SESSION + """
local ttl = tonumber(ARGV[1])
if not ttl or ttl < 1 or ttl > 2147483647 or ttl ~= math.floor(ttl) or #ARGV < 3 then
    return redis.error_reply('invalid memory write')
end
if redis.call('EXISTS', KEYS[1]) == 0 then
    reset_session()
elseif ARGV[2] == 'restore' then
    return 0
end
for i = 3, #ARGV do
    redis.call('LPUSH', KEYS[1], ARGV[i])
end
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('EXPIRE', KEYS[2], ttl)
return 1
"""

_COMPRESS_LUA = r"""
local wm, summary, lock = KEYS[1], KEYS[2], KEYS[3]
if redis.call('TYPE', lock).ok ~= 'string' or redis.call('GET', lock) ~= ARGV[1] then
    return 'LOCK_LOST'
end
local kind = redis.call('TYPE', wm).ok
if kind == 'none' then return 'SESSION_NOT_FOUND' end
local summary_kind = redis.call('TYPE', summary).ok
if kind ~= 'list' or (summary_kind ~= 'none' and summary_kind ~= 'string') then
    return 'INVALID_KEY_TYPE'
end

local count, recent, ttl = tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4])
if not count or count < 1 or count ~= math.floor(count) or
   not recent or recent < 1 or recent ~= math.floor(recent) then
    return 'INVALID_MESSAGE_COUNT'
end
local keep = redis.call('LLEN', wm) - count
if keep < recent then return 'INVALID_MESSAGE_COUNT' end
-- 合法 LPUSH 不会改变从右侧计数的两个边界。额外防御绕开项目入口的重建。
if redis.call('LINDEX', wm, -1) ~= ARGV[6] or redis.call('LINDEX', wm, -count) ~= ARGV[7] then
    return 'SESSION_CHANGED'
end
if not ttl or ttl < 1 or ttl > 2147483647 or ttl ~= math.floor(ttl) then
    return 'INVALID_TTL'
end

-- 每次 LLM 生成一条 JSON，禁止破坏已有 JSON Lines 的行边界。
local line = ARGV[5]
local ok, msg = pcall(cjson.decode, line)
if not ok or type(msg) ~= 'table' or msg.role ~= 'assistant' or
   type(msg.content) ~= 'string' or not string.find(msg.content, '^%[语义摘要%]%s+%S') or
   string.find(line, '[\r\n]') then
    return 'INVALID_SUMMARY'
end
local previous = redis.call('GET', summary)
if previous and previous ~= '' then
    line = previous .. '\n' .. line
end

-- Redis 脚本运行时错误不会回滚。所有可预检的错误均在首次写入前返回。
redis.call('SETEX', summary, ttl, line)
redis.call('LTRIM', wm, 0, keep - 1)
redis.call('EXPIRE', wm, ttl)
redis.call('DEL', lock)
return 'SUCCESS'
"""
