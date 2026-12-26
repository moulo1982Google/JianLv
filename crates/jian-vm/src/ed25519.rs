//! 纯 Rust 零外部依赖 FIPS 180-4 SHA-512 与严格无余因子 RFC 8032 Ed25519 实现。
//!
//! 安全与设计约束：
//! - 全程零 `unsafe`、零外部第三方 Cargo 依赖；
//! - 严格无余因子验签：校验 `A` 与 `R` 满足规范点编码（`y < p`、曲线平方根存在、拒绝 `x == 0 && sign == 1`）、
//!   拒绝 8 个小阶挠点公钥（`[8]A != O`）、严格校验标量 `S < L`，并直接验证 `[S]B == R + [k]A`
//!   （绝不乘以余因子 `[8]`，从数学上根除 `R' = R + T` 可塑性）；
//! - 跨平台密码学随机种子生成：`unix` 读取 `/dev/urandom`（失败即报错，绝不退化为时间戳）；
//!   非 `unix` 平台派生 8 条独立 OS 线程各调用两次 `RandomState::new()` 并结合纳秒抖动经 `Sha512` 折叠提取 32B 种子。

#[cfg(not(unix))]
use std::collections::hash_map::RandomState;
#[cfg(unix)]
use std::fs::File;
#[cfg(not(unix))]
use std::hash::{BuildHasher, Hasher};
#[cfg(unix)]
use std::io::Read;
use std::sync::OnceLock;
#[cfg(not(unix))]
use std::thread;
#[cfg(not(unix))]
use std::time::Instant;

// ============================================================================
// FIPS 180-4 SHA-512 流式哈希器
// ============================================================================

const SHA512_H0: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const SHA512_K: [u64; 80] = [
    0x428a_2f98_d728_ae22,
    0x7137_4491_23ef_65cd,
    0xb5c0_fbcf_ec4d_3b2f,
    0xe9b5_dba5_8189_dbbc,
    0x3956_c25b_f348_b538,
    0x59f1_11f1_b605_d019,
    0x923f_82a4_af19_4f9b,
    0xab1c_5ed5_da6d_8118,
    0xd807_aa98_a303_0242,
    0x1283_5b01_4570_6fbe,
    0x2431_85be_4ee4_b28c,
    0x550c_7dc3_d5ff_b4e2,
    0x72be_5d74_f27b_896f,
    0x80de_b1fe_3b16_96b1,
    0x9bdc_06a7_25c7_1235,
    0xc19b_f174_cf69_2694,
    0xe49b_69c1_9ef1_4ad2,
    0xefbe_4786_384f_25e3,
    0x0fc1_9dc6_8b8c_d5b5,
    0x240c_a1cc_77ac_9c65,
    0x2de9_2c6f_592b_0275,
    0x4a74_84aa_6ea6_e483,
    0x5cb0_a9dc_bd41_fbd4,
    0x76f9_88da_8311_53b5,
    0x983e_5152_ee66_dfab,
    0xa831_c66d_2db4_3210,
    0xb003_27c8_98fb_213f,
    0xbf59_7fc7_beef_0ee4,
    0xc6e0_0bf3_3da8_8fc2,
    0xd5a7_9147_930a_a725,
    0x06ca_6351_e003_826f,
    0x1429_2967_0a0e_6e70,
    0x27b7_0a85_46d2_2ffc,
    0x2e1b_2138_5c26_c926,
    0x4d2c_6dfc_5ac4_2aed,
    0x5338_0d13_9d95_b3df,
    0x650a_7354_8baf_63de,
    0x766a_0abb_3c77_b2a8,
    0x81c2_c92e_47ed_aee6,
    0x9272_2c85_1482_353b,
    0xa2bf_e8a1_4cf1_0364,
    0xa81a_664b_bc42_3001,
    0xc24b_8b70_d0f8_9791,
    0xc76c_51a3_0654_be30,
    0xd192_e819_d6ef_5218,
    0xd699_0624_5565_a910,
    0xf40e_3585_5771_202a,
    0x106a_a070_32bb_d1b8,
    0x19a4_c116_b8d2_d0c8,
    0x1e37_6c08_5141_ab53,
    0x2748_774c_df8e_eb99,
    0x34b0_bcb5_e19b_48a8,
    0x391c_0cb3_c5c9_5a63,
    0x4ed8_aa4a_e341_8acb,
    0x5b9c_ca4f_7763_e373,
    0x682e_6ff3_d6b2_b8a3,
    0x748f_82ee_5def_b2fc,
    0x78a5_636f_4317_2f60,
    0x84c8_7814_a1f0_ab72,
    0x8cc7_0208_1a64_39ec,
    0x90be_fffa_2363_1e28,
    0xa450_6ceb_de82_bde9,
    0xbef9_a3f7_b2c6_7915,
    0xc671_78f2_e372_532b,
    0xca27_3ece_ea26_619c,
    0xd186_b8c7_21c0_c207,
    0xeada_7dd6_cde0_eb1e,
    0xf57d_4f7f_ee6e_d178,
    0x06f0_67aa_7217_6fba,
    0x0a63_7dc5_a2c8_98a6,
    0x113f_9804_bef9_0dae,
    0x1b71_0b35_131c_471b,
    0x28db_77f5_2304_7d84,
    0x32ca_ab7b_40c7_2493,
    0x3c9e_be0a_15c9_bebc,
    0x431d_67c4_9c10_0d4c,
    0x4cc5_d4be_cb3e_42b6,
    0x597f_299c_fc65_7e2a,
    0x5fcb_6fab_3ad6_faec,
    0x6c44_198c_4a47_5817,
];

/// FIPS 180-4 64-bit 流式 SHA-512 哈希器。
#[derive(Clone, Debug)]
pub struct Sha512 {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_bits: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    /// 创建初始 SHA-512 哈希状态。
    pub const fn new() -> Self {
        Self {
            state: SHA512_H0,
            buf: [0u8; 128],
            buf_len: 0,
            total_bits: 0,
        }
    }

    /// 增量喂入消息字节切片。
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self
            .total_bits
            .wrapping_add((data.len() as u128).wrapping_mul(8));

        if self.buf_len > 0 {
            let need = 128 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..128].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            data = &data[need..];
        }

        while data.len() >= 128 {
            let mut block = [0u8; 128];
            block.copy_from_slice(&data[..128]);
            self.compress(&block);
            data = &data[128..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// 结束填充并输出 64 字节摘要。
    pub fn finalize(mut self) -> [u8; 64] {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 112 {
            for b in &mut self.buf[self.buf_len..128] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf = [0u8; 128];
        } else {
            for b in &mut self.buf[self.buf_len..112] {
                *b = 0;
            }
        }

        self.buf[112..128].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 64];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                block[i * 8],
                block[i * 8 + 1],
                block[i * 8 + 2],
                block[i * 8 + 3],
                block[i * 8 + 4],
                block[i * 8 + 5],
                block[i * 8 + 6],
                block[i * 8 + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// 一次性计算输入切片的 SHA-512 64 字节摘要。
pub fn sha512_bytes(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(data);
    h.finalize()
}

// ============================================================================
// GF(2^255 - 19) 域算术（5 肢基 2^51，全程恒时无分支）
// ============================================================================

const MASK51: u64 = (1u64 << 51) - 1;
// 4*p 用于无下溢恒时减法：每个肢均严格大于单个未完全归约肢上界 2^52
const FOUR_P: [u64; 5] = [
    4 * (MASK51 - 18),
    4 * MASK51,
    4 * MASK51,
    4 * MASK51,
    4 * MASK51,
];

#[derive(Clone, Copy, Debug)]
struct Fe([u64; 5]);

impl Fe {
    const fn zero() -> Self {
        Self([0; 5])
    }

    const fn one() -> Self {
        Self([1, 0, 0, 0, 0])
    }

    const fn from_u64(v: u64) -> Self {
        Self([v & MASK51, v >> 51, 0, 0, 0])
    }

    #[inline]
    fn carry(mut h: [u64; 5]) -> Self {
        let mut c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c;
        c = h[4] >> 51;
        h[4] &= MASK51;
        h[0] += c * 19;
        c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        Self(h)
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::carry([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::carry([
            self.0[0] + FOUR_P[0] - rhs.0[0],
            self.0[1] + FOUR_P[1] - rhs.0[1],
            self.0[2] + FOUR_P[2] - rhs.0[2],
            self.0[3] + FOUR_P[3] - rhs.0[3],
            self.0[4] + FOUR_P[4] - rhs.0[4],
        ])
    }

    #[inline]
    fn neg(self) -> Self {
        Self::zero().sub(self)
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let a0 = self.0[0] as u128;
        let a1 = self.0[1] as u128;
        let a2 = self.0[2] as u128;
        let a3 = self.0[3] as u128;
        let a4 = self.0[4] as u128;

        let b0 = rhs.0[0] as u128;
        let b1 = rhs.0[1] as u128;
        let b2 = rhs.0[2] as u128;
        let b3 = rhs.0[3] as u128;
        let b4 = rhs.0[4] as u128;

        let b1_19 = b1 * 19;
        let b2_19 = b2 * 19;
        let b3_19 = b3 * 19;
        let b4_19 = b4 * 19;

        let t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let c0 = t0 >> 51;
        let r0 = (t0 as u64) & MASK51;
        let t1 = t1 + c0;
        let c1 = t1 >> 51;
        let r1 = (t1 as u64) & MASK51;
        let t2 = t2 + c1;
        let c2 = t2 >> 51;
        let r2 = (t2 as u64) & MASK51;
        let t3 = t3 + c2;
        let c3 = t3 >> 51;
        let r3 = (t3 as u64) & MASK51;
        let t4 = t4 + c3;
        let c4 = t4 >> 51;
        let r4 = (t4 as u64) & MASK51;

        let r0_full = (r0 as u128) + c4 * 19;
        let c5 = (r0_full >> 51) as u64;
        let r0 = (r0_full as u64) & MASK51;
        let r1 = r1 + c5;

        Self([r0, r1, r2, r3, r4])
    }

    #[inline]
    fn sq(self) -> Self {
        self.mul(self)
    }

    fn pow2k(self, k: u32) -> Self {
        let mut r = self;
        for _ in 0..k {
            r = r.sq();
        }
        r
    }

    /// 计算 `self^(2^252 - 3) mod p`，用于求曲线平方根与 $\sqrt{-1}$。
    fn pow22523(self) -> Self {
        let t0 = self.sq(); // z^2
        let t1 = t0.sq().sq(); // z^8
        let t1 = self.mul(t1); // z^9
        let t0 = t0.mul(t1); // z^11
        let t2 = t0.sq(); // z^22
        let t1 = t1.mul(t2); // z^(2^5 - 1)
        let t2 = t1.pow2k(5).mul(t1); // z^(2^10 - 1)
        let t3 = t2.pow2k(10).mul(t2); // z^(2^20 - 1)
        let t4 = t3.pow2k(20).mul(t3); // z^(2^40 - 1)
        let t4 = t4.pow2k(10).mul(t2); // z^(2^50 - 1)
        let t5 = t4.pow2k(50).mul(t4); // z^(2^100 - 1)
        let t6 = t5.pow2k(100).mul(t5); // z^(2^200 - 1)
        let t6 = t6.pow2k(50).mul(t4); // z^(2^250 - 1)
        t6.pow2k(2).mul(self) // z^(2^252 - 3)
    }

    /// 费马小定理求逆 `self^(p - 2) = self^(2^255 - 21) mod p`。
    fn invert(self) -> Self {
        let t0 = self.sq();
        let t1 = t0.sq().sq();
        let t1 = self.mul(t1);
        let t0 = t0.mul(t1);
        let t2 = t0.sq();
        let t1 = t1.mul(t2);
        let t2 = t1.pow2k(5).mul(t1);
        let t3 = t2.pow2k(10).mul(t2);
        let t4 = t3.pow2k(20).mul(t3);
        let t4 = t4.pow2k(10).mul(t2);
        let t5 = t4.pow2k(50).mul(t4);
        let t6 = t5.pow2k(100).mul(t5);
        let t6 = t6.pow2k(50).mul(t4); // z^(2^250 - 1)
        t6.pow2k(5).mul(t0) // z^(2^255 - 32 + 11) = z^(2^255 - 21)
    }

    /// 恒时完全归约至 `[0, p - 1]` 唯一规范肢表示。
    fn reduce_canonical(self) -> [u64; 5] {
        let mut h = self.0;
        for _ in 0..2 {
            let mut c = h[0] >> 51;
            h[0] &= MASK51;
            h[1] += c;
            c = h[1] >> 51;
            h[1] &= MASK51;
            h[2] += c;
            c = h[2] >> 51;
            h[2] &= MASK51;
            h[3] += c;
            c = h[3] >> 51;
            h[3] &= MASK51;
            h[4] += c;
            c = h[4] >> 51;
            h[4] &= MASK51;
            h[0] += c * 19;
        }
        let c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;

        // 若 h >= p (= 2^255 - 19)，则 h + 19 >= 2^255，进位 q == 1
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;

        h[0] += 19 * q;
        let mut c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c;
        h[4] &= MASK51;
        h
    }

    fn to_bytes(self) -> [u8; 32] {
        let h = self.reduce_canonical();
        let w0 = h[0] | (h[1] << 51);
        let w1 = (h[1] >> 13) | (h[2] << 38);
        let w2 = (h[2] >> 26) | (h[3] << 25);
        let w3 = (h[3] >> 39) | (h[4] << 12);

        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    /// 严格解码 255-bit 编码的域元素（最高 bit 已掩码清零），仅接受 `y < p`。
    fn from_255bit_canonical(y_bytes: &[u8; 32]) -> Option<Self> {
        let w0 = u64::from_le_bytes([
            y_bytes[0], y_bytes[1], y_bytes[2], y_bytes[3], y_bytes[4], y_bytes[5], y_bytes[6],
            y_bytes[7],
        ]);
        let w1 = u64::from_le_bytes([
            y_bytes[8], y_bytes[9], y_bytes[10], y_bytes[11], y_bytes[12], y_bytes[13], y_bytes[14],
            y_bytes[15],
        ]);
        let w2 = u64::from_le_bytes([
            y_bytes[16], y_bytes[17], y_bytes[18], y_bytes[19], y_bytes[20], y_bytes[21],
            y_bytes[22], y_bytes[23],
        ]);
        let w3 = u64::from_le_bytes([
            y_bytes[24], y_bytes[25], y_bytes[26], y_bytes[27], y_bytes[28], y_bytes[29],
            y_bytes[30], y_bytes[31],
        ]);

        let h0 = w0 & MASK51;
        let h1 = ((w0 >> 51) | (w1 << 13)) & MASK51;
        let h2 = ((w1 >> 38) | (w2 << 26)) & MASK51;
        let h3 = ((w2 >> 25) | (w3 << 39)) & MASK51;
        let h4 = (w3 >> 12) & MASK51;

        let ge_p = h4 == MASK51
            && h3 == MASK51
            && h2 == MASK51
            && h1 == MASK51
            && h0 >= MASK51 - 18;
        if ge_p {
            return None;
        }
        Some(Self([h0, h1, h2, h3, h4]))
    }

    #[inline]
    fn ct_eq(self, other: Self) -> bool {
        ct_eq_32(&self.to_bytes(), &other.to_bytes())
    }

    #[inline]
    fn ct_select(a: Self, b: Self, choose_b: u64) -> Self {
        let mask = 0u64.wrapping_sub(choose_b & 1);
        let nmask = !mask;
        Self([
            (a.0[0] & nmask) | (b.0[0] & mask),
            (a.0[1] & nmask) | (b.0[1] & mask),
            (a.0[2] & nmask) | (b.0[2] & mask),
            (a.0[3] & nmask) | (b.0[3] & mask),
            (a.0[4] & nmask) | (b.0[4] & mask),
        ])
    }
}

// ============================================================================
// 曲线常量与扩展扭曲爱德华兹点 `(X, Y, Z, T)`
// ============================================================================

struct CurveConsts {
    d: Fe,
    d2: Fe,
    sqrt_m1: Fe,
    base: Point,
}

static CURVE_CONSTS: OnceLock<CurveConsts> = OnceLock::new();

fn curve_consts() -> &'static CurveConsts {
    CURVE_CONSTS.get_or_init(|| {
        // d = -121665 / 121666 mod (2^255 - 19)
        let d = Fe::from_u64(121665).neg().mul(Fe::from_u64(121666).invert());
        let d2 = d.add(d);
        // sqrt(-1) = 2^((p - 1) / 4) = 2^(2^253 - 5) = (2^(2^252 - 3))^2 * 2
        let two = Fe::from_u64(2);
        let sqrt_m1 = two.pow22523().sq().mul(two);
        // 基点 B: y = 4 / 5 mod p, x 为正（偶数最低位）
        let by = Fe::from_u64(4).mul(Fe::from_u64(5).invert());
        let mut bx = decode_x_from_y_with_consts(by, 0, d, sqrt_m1)
            .expect("RFC 8032 basepoint B must decode cleanly");
        if (bx.to_bytes()[0] & 1) != 0 {
            bx = bx.neg();
        }
        let base = Point {
            x: bx,
            y: by,
            z: Fe::one(),
            t: bx.mul(by),
        };
        CurveConsts {
            d,
            d2,
            sqrt_m1,
            base,
        }
    })
}

fn decode_x_from_y_with_consts(y: Fe, sign_bit: u8, d: Fe, sqrt_m1: Fe) -> Option<Fe> {
    let y2 = y.sq();
    let u = y2.sub(Fe::one()); // u = y^2 - 1
    let v = y2.mul(d).add(Fe::one()); // v = d*y^2 + 1
    let v3 = v.sq().mul(v);
    let v7 = v3.sq().mul(v);
    let mut x = u.mul(v3).mul(u.mul(v7).pow22523());
    let vx2 = v.mul(x.sq());
    if vx2.ct_eq(u) {
        // 无需乘以 sqrt(-1)
    } else if vx2.ct_eq(u.neg()) {
        x = x.mul(sqrt_m1);
    } else {
        return None;
    }

    let x_bytes = x.to_bytes();
    let x_is_zero = x_bytes.iter().all(|&b| b == 0);
    // RFC 8032 §5.1.3 严格规范编码：禁止 x == 0 且 sign_bit == 1 的负零编码
    if x_is_zero && sign_bit == 1 {
        return None;
    }
    if (x_bytes[0] & 1) != sign_bit {
        x = x.neg();
    }
    Some(x)
}

#[derive(Clone, Copy, Debug)]
struct Point {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl Point {
    const fn identity() -> Self {
        Self {
            x: Fe::zero(),
            y: Fe::one(),
            z: Fe::one(),
            t: Fe::zero(),
        }
    }

    /// 完整统一扩展加法（`add-2008-hwcd-3`，适用于 `a = -1` 扭曲爱德华兹曲线全群）。
    fn add(&self, other: &Self) -> Self {
        let d2 = curve_consts().d2;
        let a = self.y.sub(self.x).mul(other.y.sub(other.x));
        let b = self.y.add(self.x).mul(other.y.add(other.x));
        let c = self.t.mul(d2).mul(other.t);
        let d = self.z.add(self.z).mul(other.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    /// 专用倍点（`dbl-2008-hwcd`）。
    fn dbl(&self) -> Self {
        let a = self.x.sq();
        let b = self.y.sq();
        let z2 = self.z.sq();
        let c = z2.add(z2);
        let d = a.neg();
        let e = self.x.add(self.y).sq().sub(a).sub(b);
        let g = d.add(b);
        let f = g.sub(c);
        let h = d.sub(b);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn ct_select(a: &Self, b: &Self, choose_b: u64) -> Self {
        Self {
            x: Fe::ct_select(a.x, b.x, choose_b),
            y: Fe::ct_select(a.y, b.y, choose_b),
            z: Fe::ct_select(a.z, b.z, choose_b),
            t: Fe::ct_select(a.t, b.t, choose_b),
        }
    }

    /// 4-bit 固定窗口恒时标量乘法 `[s] * self`。
    fn scalar_mul(&self, s: &[u64; 4]) -> Self {
        let mut table = [Self::identity(); 16];
        table[1] = *self;
        for i in 2..16 {
            table[i] = if i % 2 == 0 {
                table[i / 2].dbl()
            } else {
                table[i - 1].add(self)
            };
        }

        let mut acc = Self::identity();
        for word_idx in (0..4).rev() {
            let w = s[word_idx];
            for nib_idx in (0..16).rev() {
                acc = acc.dbl().dbl().dbl().dbl();
                let nibble = ((w >> (nib_idx * 4)) & 0x0f) as usize;
                let mut picked = table[0];
                for (idx, entry) in table.iter().enumerate() {
                    let eq = (((idx ^ nibble) as u64).wrapping_sub(1) >> 63) & 1;
                    picked = Self::ct_select(&picked, entry, eq);
                }
                acc = acc.add(&picked);
            }
        }
        acc
    }

    /// 严格规范点解码：拒绝 `y >= p`、曲线无解及 `x == 0 && sign == 1`。
    fn decode_strict(bytes: &[u8; 32]) -> Option<Self> {
        let sign_bit = (bytes[31] >> 7) & 1;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7f;
        let y = Fe::from_255bit_canonical(&y_bytes)?;
        let c = curve_consts();
        let x = decode_x_from_y_with_consts(y, sign_bit, c.d, c.sqrt_m1)?;
        Some(Self {
            x,
            y,
            z: Fe::one(),
            t: x.mul(y),
        })
    }

    fn to_bytes(self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(z_inv);
        let y = self.y.mul(z_inv);
        let mut out = y.to_bytes();
        out[31] |= (x.to_bytes()[0] & 1) << 7;
        out
    }

    fn is_identity(&self) -> bool {
        // O = (0, 1, 1, 0) => X == 0 且 Y == Z（Z 永不为 0）
        self.x.ct_eq(Fe::zero()) && self.y.ct_eq(self.z)
    }
}

// ============================================================================
// 标量算术 mod L（L = 2^252 + 27742317777372353535851937790883648493）
// ============================================================================

const L_LOW: u128 = 27_742_317_777_372_353_535_851_937_790_883_648_493;
const L_U64: [u64; 4] = [L_LOW as u64, (L_LOW >> 64) as u64, 0, 1u64 << 60];

fn bytes_to_u64x4_le(b: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
        u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
    ]
}

fn u64x4_to_bytes_le(s: [u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&s[0].to_le_bytes());
    out[8..16].copy_from_slice(&s[1].to_le_bytes());
    out[16..24].copy_from_slice(&s[2].to_le_bytes());
    out[24..32].copy_from_slice(&s[3].to_le_bytes());
    out
}

/// 恒时校验 32 字节小端标量是否严格小于群阶 `L`。
fn is_canonical_scalar(s: &[u8; 32]) -> bool {
    let s_u64 = bytes_to_u64x4_le(s);
    let mut borrow: u128 = 0;
    for i in 0..4 {
        let t = (s_u64[i] as u128)
            .wrapping_sub(L_U64[i] as u128)
            .wrapping_sub(borrow);
        borrow = (t >> 64) & 1;
    }
    borrow == 1
}

/// 恒时标量模加：要求 `a < L, b < L`，返回 `(a + b) mod L`。
fn sc_add(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut sum = [0u64; 4];
    let mut carry: u128 = 0;
    for i in 0..4 {
        let t = (a[i] as u128) + (b[i] as u128) + carry;
        sum[i] = t as u64;
        carry = t >> 64;
    }
    let mut diff = [0u64; 4];
    let mut borrow: u128 = 0;
    for i in 0..4 {
        let t = (sum[i] as u128)
            .wrapping_sub(L_U64[i] as u128)
            .wrapping_sub(borrow);
        diff[i] = t as u64;
        borrow = (t >> 64) & 1;
    }
    // sum < L 时 borrow == 1（选 sum）；否则选 diff
    let mask = 0u64.wrapping_sub(borrow as u64);
    let nmask = !mask;
    [
        (sum[0] & mask) | (diff[0] & nmask),
        (sum[1] & mask) | (diff[1] & nmask),
        (sum[2] & mask) | (diff[2] & nmask),
        (sum[3] & mask) | (diff[3] & nmask),
    ]
}

/// 恒时标量模乘：要求 `a < L, b < L`，返回 `(a * b) mod L`。
fn sc_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut acc = [0u64; 4];
    for word_idx in (0..4).rev() {
        let w = b[word_idx];
        for bit_idx in (0..64).rev() {
            acc = sc_add(acc, acc);
            let bit = (w >> bit_idx) & 1;
            let mask = 0u64.wrapping_sub(bit);
            let addend = [a[0] & mask, a[1] & mask, a[2] & mask, a[3] & mask];
            acc = sc_add(acc, addend);
        }
    }
    acc
}

/// 将 64 字节小端 SHA-512 输出恒时归约到 `[0, L - 1]`。
fn sc_reduce512(h: &[u8; 64]) -> [u64; 4] {
    let mut acc = [0u64; 4];
    for byte_idx in (0..64).rev() {
        let byte = h[byte_idx];
        for bit_idx in (0..8).rev() {
            acc = sc_add(acc, acc);
            let bit = ((byte >> bit_idx) & 1) as u64;
            acc = sc_add(acc, [bit, 0, 0, 0]);
        }
    }
    acc
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn expand_seed(seed: &[u8; 32]) -> ([u64; 4], [u8; 32]) {
    let h = sha512_bytes(seed);
    let mut a_bytes = [0u8; 32];
    a_bytes.copy_from_slice(&h[0..32]);
    // RFC 8032 §5.1.5 密钥裁剪（clamping）
    a_bytes[0] &= 248;
    a_bytes[31] &= 127;
    a_bytes[31] |= 64;

    let mut prefix = [0u8; 32];
    prefix.copy_from_slice(&h[32..64]);
    (bytes_to_u64x4_le(&a_bytes), prefix)
}

// ============================================================================
// RFC 8032 Ed25519 公开接口与跨平台 CSPRNG 种子生成
// ============================================================================

/// 由 32 字节私钥种子推导对应的 32 字节 Ed25519 公钥。
pub fn ed25519_public_key_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    let (a, _) = expand_seed(seed);
    let base = curve_consts().base;
    base.scalar_mul(&a).to_bytes()
}

/// 按 RFC 8032 §5.1.6 确定性生成 64 字节 Ed25519 签名（`R || S`）。
pub fn ed25519_sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let (a, prefix) = expand_seed(seed);
    let base = curve_consts().base;
    let a_pub = base.scalar_mul(&a).to_bytes();

    // r = SHA-512(prefix || msg) mod L
    let mut hr = Sha512::new();
    hr.update(&prefix);
    hr.update(msg);
    let r = sc_reduce512(&hr.finalize());

    // R = [r]B
    let r_bytes = base.scalar_mul(&r).to_bytes();

    // k = SHA-512(R || A || msg) mod L
    let mut hk = Sha512::new();
    hk.update(&r_bytes);
    hk.update(&a_pub);
    hk.update(msg);
    let k = sc_reduce512(&hk.finalize());

    // S = (r + k * a) mod L（注：a 的取值范围 <= 2^254 + ... 可能略超 L，先归约一次保证 sc_mul 不变式）
    let mut a_padded = [0u8; 64];
    a_padded[0..32].copy_from_slice(&u64x4_to_bytes_le(a));
    let a_mod_l = sc_reduce512(&a_padded);
    let s = sc_add(r, sc_mul(k, a_mod_l));
    let s_bytes = u64x4_to_bytes_le(s);

    let mut sig = [0u8; 64];
    sig[0..32].copy_from_slice(&r_bytes);
    sig[32..64].copy_from_slice(&s_bytes);
    sig
}

/// 严格无余因子验签：校验 `A`/`R` 规范编码(`y < p` 且禁 `x==0 && sign==1`)、`[8]A != O`、`S < L`、严格 `[S]B == R + [k]A`。
pub fn ed25519_verify(pubkey: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let Some(a_point) = Point::decode_strict(pubkey) else {
        return false;
    };
    // 排除全部 8 个小阶挠点作为公钥：[8]A == O 则拒绝
    let a8 = a_point.dbl().dbl().dbl();
    if a8.is_identity() {
        return false;
    }

    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&sig[0..32]);
    let Some(r_point) = Point::decode_strict(&r_bytes) else {
        return false;
    };

    let mut s_bytes = [0u8; 32];
    s_bytes.copy_from_slice(&sig[32..64]);
    if !is_canonical_scalar(&s_bytes) {
        return false;
    }
    let s = bytes_to_u64x4_le(&s_bytes);

    let mut hk = Sha512::new();
    hk.update(&r_bytes);
    hk.update(pubkey);
    hk.update(msg);
    let k = sc_reduce512(&hk.finalize());

    let base = curve_consts().base;
    let lhs = base.scalar_mul(&s).to_bytes();
    let rhs = r_point.add(&a_point.scalar_mul(&k)).to_bytes();
    ct_eq_32(&lhs, &rhs)
}

/// 跨平台生成 32 字节密码学高熵私钥种子。
///
/// - `unix`：直接读取 `/dev/urandom`（失败返回 `Err`，绝不降级到时间戳）；
/// - 非 `unix`（如 Windows）：派生 8 条独立 OS 线程各调用两次 `RandomState::new()`
///   触发独立线程 OS CSPRNG 注入，结合纳秒耗时差送入 `Sha512` 折叠提取 32 字节。
pub fn ed25519_generate_seed() -> Result<[u8; 32], String> {
    #[cfg(unix)]
    {
        let mut f = File::open("/dev/urandom")
            .map_err(|e| format!("failed to open /dev/urandom for Ed25519 seed: {e}"))?;
        let mut seed = [0u8; 32];
        f.read_exact(&mut seed)
            .map_err(|e| format!("failed to read 32 bytes from /dev/urandom: {e}"))?;
        Ok(seed)
    }

    #[cfg(not(unix))]
    {
        let t_start = Instant::now();
        let mut handles = Vec::with_capacity(8);
        for tid in 0u64..8 {
            handles.push(thread::spawn(move || {
                let t0 = Instant::now();
                let rs1 = RandomState::new();
                let mut h1 = rs1.build_hasher();
                h1.write_u64(tid ^ 0x9e37_79b9_7f4a_7c15);
                let v1 = h1.finish();

                let rs2 = RandomState::new();
                let mut h2 = rs2.build_hasher();
                h2.write_u64(v1 ^ 0xbf58_476d_1ce4_e5b9);
                let v2 = h2.finish();

                let dt = t0.elapsed().as_nanos() as u64;
                (tid, v1, v2, dt)
            }));
        }

        let mut mixer = Sha512::new();
        mixer.update(b"JIAN_ED25519_SEED_V1\0");
        mixer.update(&std::process::id().to_le_bytes());

        for handle in handles {
            let (tid, v1, v2, dt) = handle
                .join()
                .map_err(|_| "entropy worker thread panicked during seed generation".to_string())?;
            mixer.update(&tid.to_le_bytes());
            mixer.update(&v1.to_le_bytes());
            mixer.update(&v2.to_le_bytes());
            mixer.update(&dt.to_le_bytes());
        }
        mixer.update(&(t_start.elapsed().as_nanos() as u64).to_le_bytes());

        let digest = mixer.finalize();
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&digest[0..32]);
        Ok(seed)
    }
}

// ============================================================================
// 单元测试：NIST SHA-512、RFC 8032 §7.1 TV1..TV4、严格无余因子抗攻击矩阵
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_hex(hex: &str) -> Vec<u8> {
        assert_eq!(hex.len() % 2, 0);
        let bytes = hex.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.as_chunks::<2>().0 {
            let hi = (pair[0] as char).to_digit(16).expect("hex hi") as u8;
            let lo = (pair[1] as char).to_digit(16).expect("hex lo") as u8;
            out.push((hi << 4) | lo);
        }
        out
    }

    fn decode_hex_32(hex: &str) -> [u8; 32] {
        let v = decode_hex(hex);
        assert_eq!(v.len(), 32);
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&v);
        arr
    }

    fn decode_hex_64(hex: &str) -> [u8; 64] {
        let v = decode_hex(hex);
        assert_eq!(v.len(), 64);
        let mut arr = [0u8; 64];
        arr.copy_from_slice(&v);
        arr
    }

    #[test]
    fn sha512_nist_vectors() {
        assert_eq!(
            sha512_bytes(b""),
            decode_hex_64(
                "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
            )
        );
        assert_eq!(
            sha512_bytes(b"abc"),
            decode_hex_64(
                "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
            )
        );
        let mut h = Sha512::new();
        h.update(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno");
        h.update(b"ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu");
        assert_eq!(
            h.finalize(),
            decode_hex_64(
                "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"
            )
        );
    }

    #[test]
    fn rfc8032_section_7_1_tv1_through_tv4() {
        let vectors = [
            // TV1: 空消息
            (
                "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
                "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
                "",
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
            ),
            // TV2: 1 字节消息
            (
                "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
                "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
                "72",
                "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
            ),
            // TV3: 2 字节消息
            (
                "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
                "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
                "af82",
                "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
            ),
            // TV4: TEST SHA(abc)（64 字节）
            (
                "833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
                "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
                "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
                "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704",
            ),
        ];

        for (idx, (sk_hex, pk_hex, msg_hex, sig_hex)) in vectors.iter().enumerate() {
            let sk = decode_hex_32(sk_hex);
            let expected_pk = decode_hex_32(pk_hex);
            let msg = decode_hex(msg_hex);
            let expected_sig = decode_hex_64(sig_hex);

            let derived_pk = ed25519_public_key_from_seed(&sk);
            assert_eq!(derived_pk, expected_pk, "TV{} pubkey mismatch", idx + 1);

            let sig = ed25519_sign(&sk, &msg);
            assert_eq!(sig, expected_sig, "TV{} signature mismatch", idx + 1);

            assert!(
                ed25519_verify(&expected_pk, &msg, &sig),
                "TV{} verify failed",
                idx + 1
            );
        }
    }

    fn find_order_8_torsion_point() -> Point {
        // 寻找任一不在素阶 L 子群的点 P，则 T = [L]P 落在 8 阶挠子群且大概率为本原 8 阶点
        for y_val in 2u64..128 {
            let mut bytes = [0u8; 32];
            bytes[0..8].copy_from_slice(&y_val.to_le_bytes());
            if let Some(p) = Point::decode_strict(&bytes) {
                let t = p.scalar_mul(&L_U64);
                let t4 = t.dbl().dbl();
                let t8 = t4.dbl();
                if !t4.is_identity() && t8.is_identity() {
                    return t;
                }
            }
        }
        panic!("failed to locate an order-8 torsion point");
    }

    #[test]
    fn strict_cofactorless_rejects_malleability_and_invalid_encodings() {
        let sk = decode_hex_32("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        let pk = ed25519_public_key_from_seed(&sk);
        let msg = b"jian-hotfix-strict-ed25519";
        let sig = ed25519_sign(&sk, msg);
        assert!(ed25519_verify(&pk, msg, &sig));

        // 1. 拒绝 y >= p（p = 2^255 - 19 => 小端首字节 0xed, 其余 0xff, 末字节 0x7f）
        let mut p_bytes = [0xffu8; 32];
        p_bytes[0] = 0xed;
        p_bytes[31] = 0x7f;
        assert!(!ed25519_verify(&p_bytes, msg, &sig));
        let mut bad_r_sig = sig;
        bad_r_sig[0..32].copy_from_slice(&p_bytes);
        assert!(!ed25519_verify(&pk, msg, &bad_r_sig));

        // 2. 拒绝非规范负零编码（x == 0 && sign_bit == 1）
        // y = 1 => x = 0；设置 sign_bit = 1
        let mut neg_zero_1 = [0u8; 32];
        neg_zero_1[0] = 1;
        neg_zero_1[31] = 0x80;
        assert!(Point::decode_strict(&neg_zero_1).is_none());
        assert!(!ed25519_verify(&neg_zero_1, msg, &sig));
        let mut bad_r_neg0 = sig;
        bad_r_neg0[0..32].copy_from_slice(&neg_zero_1);
        assert!(!ed25519_verify(&pk, msg, &bad_r_neg0));
        // y = p - 1 => x = 0；设置 sign_bit = 1
        let mut neg_zero_m1 = [0xffu8; 32];
        neg_zero_m1[0] = 0xec;
        neg_zero_m1[31] = 0xff;
        assert!(Point::decode_strict(&neg_zero_m1).is_none());
        assert!(!ed25519_verify(&neg_zero_m1, msg, &sig));

        // 3. 拒绝 S >= L（S == L 与 S == L + 1）
        let mut bad_s_sig = sig;
        bad_s_sig[32..64].copy_from_slice(&u64x4_to_bytes_le(L_U64));
        assert!(!ed25519_verify(&pk, msg, &bad_s_sig));
        let mut l_plus_1 = L_U64;
        l_plus_1[0] += 1;
        bad_s_sig[32..64].copy_from_slice(&u64x4_to_bytes_le(l_plus_1));
        assert!(!ed25519_verify(&pk, msg, &bad_s_sig));

        // 4. 拒绝全部 8 个小阶挠点作为公钥（含构造出的 [8]R == [8]kA 伪造签名）
        let t8_gen = find_order_8_torsion_point();
        let mut cur_t = Point::identity();
        let zero_s_sig = {
            let mut s = [0u8; 64];
            s[0..32].copy_from_slice(&t8_gen.to_bytes());
            s
        };
        for order_step in 0..8 {
            let t_bytes = cur_t.to_bytes();
            assert!(
                !ed25519_verify(&t_bytes, msg, &zero_s_sig),
                "small-order pubkey step {} must be rejected",
                order_step
            );
            cur_t = cur_t.add(&t8_gen);
        }

        // 5. 对合法签名 R 叠加全部 7 个非零 8 阶挠点 T：R' = R + T 必须严格被拒
        let mut r_bytes = [0u8; 32];
        r_bytes.copy_from_slice(&sig[0..32]);
        let r_pt = Point::decode_strict(&r_bytes).unwrap();
        let mut t_cur = t8_gen;
        for step in 1..8 {
            let r_malleated = r_pt.add(&t_cur).to_bytes();
            let mut forged = sig;
            forged[0..32].copy_from_slice(&r_malleated);
            assert!(
                !ed25519_verify(&pk, msg, &forged),
                "malleated R + [{}]T must be strictly rejected",
                step
            );
            t_cur = t_cur.add(&t8_gen);
        }
    }

    #[test]
    fn generate_seed_produces_non_trivial_distinct_keys() {
        let s1 = ed25519_generate_seed().expect("seed 1");
        let s2 = ed25519_generate_seed().expect("seed 2");
        assert_ne!(s1, [0u8; 32]);
        assert_ne!(s2, [0u8; 32]);
        assert_ne!(s1, s2);

        let pk1 = ed25519_public_key_from_seed(&s1);
        let msg = b"roundtrip-generated-seed";
        let sig = ed25519_sign(&s1, msg);
        assert!(ed25519_verify(&pk1, msg, &sig));
    }
}
