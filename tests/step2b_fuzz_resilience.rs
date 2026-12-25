//! Step 2B L3 模糊韧性测试矩阵（T6-01 ~ T6-03）：
//! - T6-01：1,000 轮确定性种子畸形 `.jian` 源码模糊测试（聚焦 `async`/`await`/`with`/截断 token），断言 0 panic；
//! - T6-02：1,000 轮确定性种子 `.jbc` v0.2 字节突变模糊测试（覆盖 `IS_ASYNC`/`Await*`/`PushHandler`/`PopHandler`/配额炸弹），断言 0 panic、0 OOM；
//! - T6-03：500 轮确定性种子 `JWAL_V1` 与 `JIAN_EXE_V1` 随机突变测试，断言 0 panic。

use jian::exe_pack::{
    encode_trailer, parse_embedded_jbc_from_slice, strip_verified_trailer_len, EXE_TRAILER_LEN,
    EXE_TRAILER_MAGIC,
};
use jian::jbc::{decode_jbc, JBC_HEADER_LEN};
use jian::jbc_verify::verify_jbc_bytes;
use jian::sha256::sha256_bytes;
use jian::vm::{HostHandler, HostVal, Vm, VmConfig};
use jian::{check_source, compile_to_jbc};
use jian_vm::wal::{decode_wal, encode_wal, WalEvent};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }
}

struct FuzzHost;
impl HostHandler for FuzzHost {
    fn call_effect(
        &mut self,
        _eff: &str,
        _method: &str,
        _args: &[HostVal],
    ) -> Result<HostVal, String> {
        Ok(HostVal::I64(0))
    }
}

#[test]
fn t6_01_fuzz_malformed_jian_source_1000_rounds() {
    let seeds: [&str; 6] = [
        r#"import std::host::{Http, HttpReq, Timer};
async fn main() -> I64 uses [Http, Timer] {
    let tid: U64 = Timer.schedule_ms(1_u64, 2_u64);
    let _: U64 = await Timer.next_expired();
    return 0;
}
"#,
        r#"effect Clock { fn now() -> I64; }
fn run(base: I64) -> I64 uses [] {
    let v: I64 = with Clock {
        fn now() -> I64 { return base + 1; }
    } in {
        Clock.now()
    };
    return v;
}
"#,
        r#"effect Net { async fn fetch(x: I64) -> Result<I64, Str>; }
async fn nested(a: I64) -> Result<I64, Str> uses [Net] {
    let x: I64 = await Net.fetch(a)?;
    return Result::Ok(x + 1);
}
"#,
        r#"state module;
pub state Book { x: I64 }
pub fn step(mut b: Book) -> Book uses [] {
    b.x = b.x + 1;
    return b;
}
"#,
        r#"struct Pair { a: I64, b: Str }
enum Opt { None, Some(Pair) }
fn main() -> I64 uses [] {
    let p: Opt = Opt::Some(Pair { a: 1, b: "hi" });
    match p {
        Opt::Some(v) => { return v.a; }
        Opt::None => { return 0; }
    }
}
"#,
        r#"hotfix module;
import std::host::Process;
fn bad() -> I64 uses [Process] { return 0; }
"#,
    ];

    let tokens: [&str; 24] = [
        "async ",
        "await ",
        "with ",
        "effect ",
        "fn ",
        "uses [",
        "] ",
        "{ ",
        "} ",
        "( ",
        ") ",
        "; ",
        "? ",
        "!",
        "::",
        "std::host::Http",
        "Timer.sleep(1)",
        "return ",
        "let mut ",
        "state machine ",
        "match ",
        "\"unterminated",
        "9999999999999999999999999999999",
        "->",
    ];

    let mut rng = XorShift64::new(0x5EED_2B61_1000_0001);
    for round in 0..1000 {
        let mut src = seeds[rng.next_usize(seeds.len())].to_string();
        let ops = 1 + rng.next_usize(6);
        for _ in 0..ops {
            match rng.next_usize(5) {
                0 => {
                    // 截断（按字符边界安全切分）
                    if !src.is_empty() {
                        let cut = rng.next_usize(src.len());
                        let boundary = src
                            .char_indices()
                            .map(|(i, _)| i)
                            .take_while(|&i| i <= cut)
                            .last()
                            .unwrap_or(0);
                        src.truncate(boundary);
                    }
                }
                1 => {
                    // 在随机字符边界注入关键字/符号碎片
                    let tok = tokens[rng.next_usize(tokens.len())];
                    let pos = if src.is_empty() {
                        0
                    } else {
                        let raw = rng.next_usize(src.len());
                        src.char_indices()
                            .map(|(i, _)| i)
                            .take_while(|&i| i <= raw)
                            .last()
                            .unwrap_or(0)
                    };
                    src.insert_str(pos, tok);
                }
                2 => {
                    // 随机删除一段字符区间
                    if src.len() > 4 {
                        let indices: Vec<usize> = src.char_indices().map(|(i, _)| i).collect();
                        if indices.len() >= 2 {
                            let a = rng.next_usize(indices.len() - 1);
                            let b = a + 1 + rng.next_usize(indices.len() - a - 1);
                            src.replace_range(indices[a]..indices[b], "");
                        }
                    }
                }
                3 => {
                    // 拼接另一份种子片段
                    let other = seeds[rng.next_usize(seeds.len())];
                    src.push('\n');
                    src.push_str(other);
                }
                _ => {
                    // 注入深层嵌套 await / with
                    let depth = 1 + rng.next_usize(8);
                    for _ in 0..depth {
                        src.push_str("await with Clock { fn now() -> I64 { ");
                    }
                }
            }
        }
        let fname = format!("fuzz_{round}.jian");
        let out = check_source(&fname, &src);
        if !out.has_errors() {
            // 若碰巧产出合法源码，进一步走 MIR/.jbc 编解码校验确保同样 0 panic
            let _ = compile_to_jbc(&fname, &src);
        }
    }
}

/// 在修改 payload 后重算头部 `payload_len` 与 `payload_sha256`，以深入击穿头部并直测 P1–P6 语义校验器。
fn recompute_jbc_header_sha(buf: &mut [u8]) {
    if buf.len() < JBC_HEADER_LEN {
        return;
    }
    let payload_len = (buf.len() - JBC_HEADER_LEN) as u64;
    buf[80..88].copy_from_slice(&payload_len.to_le_bytes());
    let sha = sha256_bytes(&buf[JBC_HEADER_LEN..]);
    buf[88..120].copy_from_slice(&sha);
}

#[test]
fn t6_02_fuzz_mutated_jbc_v02_1000_rounds() {
    let (seed_async_with, _) = compile_to_jbc(
        "seed_async.jian",
        r#"effect Clock {
    fn now() -> I64;
}
effect Io {
    async fn read(x: I64) -> I64;
}
async fn worker(k: I64) -> I64 uses [Io] {
    let v: I64 = with Clock {
        fn now() -> I64 { return k + 3; }
    } in {
        Clock.now()
    };
    let r: I64 = await Io.read(v);
    return r + v;
}
fn main() -> I64 uses [] {
    let mut s: I64 = 0;
    for i in 0..5 {
        s = s + i;
    }
    return s;
}
"#,
    )
    .expect("compile seed_async");

    let (seed_sync, _) = compile_to_jbc(
        "seed_sync.jian",
        r#"struct Pair { a: I64, b: I64 }
fn calc(x: I64) -> I64 uses [] {
    let p: Pair = Pair { a: x, b: x + 1 };
    return p.a + p.b;
}
fn main() -> I64 uses [] {
    return calc(20);
}
"#,
    )
    .expect("compile seed_sync");

    let seeds = [&seed_async_with, &seed_sync];
    let mut rng = XorShift64::new(0x5EED_2B62_1000_0002);

    for round in 0..1000 {
        let mut buf = seeds[rng.next_usize(seeds.len())].clone();
        match rng.next_usize(6) {
            0 => {
                // 随机截断到任意长度（覆盖 0..120 头部截断与段内截断）
                let new_len = rng.next_usize(buf.len().saturating_add(1));
                buf.truncate(new_len);
            }
            1 => {
                // 载荷位翻转 + 重算头 SHA-256（穿透校验和直击解码器与 6 阶段 Verifier）
                let flips = 1 + rng.next_usize(8);
                for _ in 0..flips {
                    let idx = rng.next_usize(buf.len());
                    buf[idx] ^= 1u8 << (rng.next_usize(8));
                }
                if round % 2 == 0 {
                    recompute_jbc_header_sha(&mut buf);
                }
            }
            2 => {
                // 长度配额炸弹：在段内随机偏移写入 0xFFFFFFFF 检验零 OOM abort
                if buf.len() > JBC_HEADER_LEN + 8 {
                    let idx = JBC_HEADER_LEN + rng.next_usize(buf.len() - JBC_HEADER_LEN - 4);
                    buf[idx..idx + 4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                    recompute_jbc_header_sha(&mut buf);
                }
            }
            3 => {
                // 篡改 format_minor / flags / entry_fn_id
                if buf.len() >= JBC_HEADER_LEN {
                    let minor_choices: [u16; 5] = [0, 1, 2, 3, 255];
                    let m = minor_choices[rng.next_usize(minor_choices.len())];
                    buf[6..8].copy_from_slice(&m.to_le_bytes());
                    let flags = rng.next_u64() as u32;
                    buf[8..12].copy_from_slice(&flags.to_le_bytes());
                    let entry = (rng.next_u64() % 16) as u32;
                    buf[12..16].copy_from_slice(&entry.to_le_bytes());
                }
            }
            4 => {
                // 在代码段区域注入 v0.2 指令字节（0xA7..=0xAA）并重算头 SHA-256
                if buf.len() > JBC_HEADER_LEN + 16 {
                    let ops: [u8; 4] = [0xA7, 0xA8, 0xA9, 0xAA];
                    for _ in 0..3 {
                        let idx = JBC_HEADER_LEN + rng.next_usize(buf.len() - JBC_HEADER_LEN);
                        buf[idx] = ops[rng.next_usize(ops.len())];
                    }
                    recompute_jbc_header_sha(&mut buf);
                }
            }
            _ => {
                // 纯随机垃圾字节
                let len = rng.next_usize(512);
                buf = (0..len).map(|_| rng.next_u8()).collect();
            }
        }

        let name = format!("fuzz_{round}.jbc");
        let _ = decode_jbc(&name, &buf);
        if let Ok(verified) = verify_jbc_bytes(&name, &buf) {
            // 若畸变后仍通过全部 6 阶段校验，须在有界 Fuel 下安全执行且 0 panic
            let cfg = VmConfig {
                fuel_limit: Some(5_000),
                max_cold_bytes: 64 * 1024,
                ..VmConfig::default()
            };
            if let Ok(mut vm) = Vm::new(verified, cfg) {
                let mut host = FuzzHost;
                let _ = vm.run_main(&mut host);
            }
        }
    }
}

#[test]
fn t6_03_fuzz_wal_and_exe_pack_500_rounds() {
    // 1. 构造合法 JWAL_V1 种子
    let seed_events = vec![
        WalEvent::SyncCall {
            seq: 0,
            effect_id: "std::host::Clock".to_string(),
            method: "now_ms".to_string(),
            args_sha256: [0x11; 32],
            outcome: Ok(HostVal::U64(1_700_000_000_000)),
        },
        WalEvent::AsyncCallPending {
            seq: 1,
            effect_id: "std::host::Http".to_string(),
            method: "next_req".to_string(),
            args_sha256: [0x22; 32],
            wait_token: 9,
        },
        WalEvent::AsyncResume {
            seq: 2,
            wait_token: 9,
            outcome: Ok(HostVal::Record(vec![
                HostVal::U64(1),
                HostVal::Str("GET".to_string()),
                HostVal::Str("/hello".to_string()),
                HostVal::Str(String::new()),
            ])),
        },
    ];
    let wal_seed = encode_wal([0xAA; 32], [0xBB; 32], &seed_events).expect("encode wal seed");

    // 2. 构造合法 JIAN_EXE_V1 种子
    let fake_payload = vec![0x5Au8; 256];
    let trailer = encode_trailer(&fake_payload);
    let mut exe_seed = vec![0x4Du8, 0x5Au8, 0x90, 0x00, 0x03, 0x00, 0x00, 0x00];
    exe_seed.extend_from_slice(&fake_payload);
    exe_seed.extend_from_slice(&trailer);

    let mut rng = XorShift64::new(0x5EED_2B63_0500_0003);
    for round in 0..500 {
        // JWAL_V1 突变测试
        let mut wbuf = wal_seed.clone();
        match rng.next_usize(5) {
            0 => {
                let cut = rng.next_usize(wbuf.len().saturating_add(1));
                wbuf.truncate(cut);
            }
            1 => {
                let flips = 1 + rng.next_usize(6);
                for _ in 0..flips {
                    let i = rng.next_usize(wbuf.len());
                    wbuf[i] ^= 1u8 << rng.next_usize(8);
                }
            }
            2 => {
                // 写入 0xFFFFFFFF 长度炸弹
                if wbuf.len() > 76 {
                    let i = 72 + rng.next_usize(wbuf.len() - 76);
                    wbuf[i..i + 4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                }
            }
            3 => {
                // 追加截断残余字节
                let extra = 1 + rng.next_usize(16);
                for _ in 0..extra {
                    wbuf.push(rng.next_u8());
                }
            }
            _ => {
                let len = rng.next_usize(128);
                wbuf = (0..len).map(|_| rng.next_u8()).collect();
            }
        }
        let _ = decode_wal(&wbuf);

        // JIAN_EXE_V1 突变测试
        let mut ebuf = exe_seed.clone();
        match rng.next_usize(5) {
            0 => {
                // 覆盖 < 52B 短切片与截断
                let cut = rng.next_usize(ebuf.len().saturating_add(1));
                ebuf.truncate(cut);
            }
            1 => {
                // 保留魔数但篡改 jbc_len 为极端边界（0 / 119 / u64::MAX / 超总长）
                let lens: [u64; 5] = [0, 119, 64 * 1024 * 1024 + 1, u64::MAX, 999_999];
                let bad_len = lens[rng.next_usize(lens.len())];
                let off = ebuf.len() - EXE_TRAILER_LEN;
                ebuf[off..off + 8].copy_from_slice(&bad_len.to_le_bytes());
                ebuf[off + 40..off + 52].copy_from_slice(&EXE_TRAILER_MAGIC);
            }
            2 => {
                // 翻转内嵌载荷位 -> 必报 E_EXE_PACK_INVALID
                let flips = 1 + rng.next_usize(4);
                for _ in 0..flips {
                    let i = rng.next_usize(ebuf.len());
                    ebuf[i] ^= 1u8 << rng.next_usize(8);
                }
            }
            3 => {
                // 尾标拼接随机前缀
                let prefix_len = rng.next_usize(64);
                let mut tmp: Vec<u8> = (0..prefix_len).map(|_| rng.next_u8()).collect();
                tmp.extend_from_slice(&ebuf);
                ebuf = tmp;
            }
            _ => {
                let len = rng.next_usize(128);
                ebuf = (0..len).map(|_| rng.next_u8()).collect();
            }
        }
        let _ = parse_embedded_jbc_from_slice(&format!("fuzz_exe_{round}"), &ebuf);
        let prefix = strip_verified_trailer_len(&ebuf);
        assert!(prefix <= ebuf.len());
    }
}
