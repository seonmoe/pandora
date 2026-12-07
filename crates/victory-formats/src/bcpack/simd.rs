//! Rounds over a structure of arrays, with 12 or 16 participating lanes.
//! The lane masks advance the original byte schedule and carry across strips.
//! Adapted from ReVictory-RDNA3, crates/victory-formats/src/bcpack/avx2.rs
//! and crates/victory-formats/src/bcpack.rs at 89a8e2b (GPL-3.0-or-later).

use super::{Error, LOW, ROUND_BYTES, Tables};
use std::arch::x86_64::*;

pub(super) struct Lanes {
    x: [u32; 16],
    left: [u32; 16],
    latch: [u32; 16],
    out: [u32; 16],
    latched: u16,
    holding: u16,
    need: u16,
    stalled: u16,
    payload: u16,
    reset: u16,
    phase: [u8; 16],
    model: Models,
    next: usize,
}

#[derive(Default)]
struct Models {
    // One vector per bucket. Entries for bucket zero start at slot one,
    // with an implicit zero quotient even when its effective frequency is zero.
    bound: [[u16; 16]; 8],
    freq: [[u16; 16]; 9],
    recip: [[u16; 16]; 9],
}

impl Models {
    fn set(&mut self, t: &Tables, model: u8, j: usize) {
        let model = &t.models[usize::from(model)];
        for b in 0..8 {
            self.bound[b][j] = model.buckets[b].last_slot ^ 0x8000;
            let entry = &model.buckets[b + 1];
            self.freq[b + 1][j] = entry.eff_freq;
            // Taking the high word of ceil(2^32 / f) yields floor(2^16 / f).
            // For f == 1, use 65535 so the estimate still fits in one word.
            self.recip[b + 1][j] = (entry.recip >> 16).min(u64::from(u16::MAX)) as u16;
        }
        self.freq[0][j] = model.buckets[0].eff_freq;
    }
}

impl Lanes {
    #[cfg(test)]
    pub(super) fn consumed(&self) -> usize {
        self.next
    }

    pub(super) fn new() -> Self {
        Self {
            x: [0; 16],
            left: [0; 16],
            latch: [0; 16],
            out: [0; 16],
            latched: 0,
            holding: 0,
            need: u16::MAX,
            stalled: 0,
            payload: 0,
            reset: 0,
            phase: [0; 16],
            model: Models::default(),
            next: 0,
        }
    }

    fn header(&mut self, t: &Tables, widths: &[u8], mut headers: u16, mut latched: u16) -> u16 {
        while headers != 0 {
            let j = headers.trailing_zeros() as usize;
            let bit = 1u16 << j;
            headers &= !bit;
            latched &= !bit;
            let byte = self.latch[j] as u8;
            match self.phase[j] {
                0 => {
                    let model = (widths[j] - (byte >> 6)) * 16 + (byte & 15);
                    self.model.set(t, model, j);
                    self.left[j] = 0;
                    self.reset = (self.reset & !bit) | (u16::from(byte & 0x10 != 0) << j);
                    self.phase[j] = if byte & 0x20 != 0 { 2 } else { 1 };
                }
                1 => {
                    self.left[j] = u32::from(byte) + 1;
                    self.payload |= bit;
                    self.phase[j] = 0;
                }
                2 => {
                    self.left[j] = u32::from(byte);
                    self.phase[j] = 3;
                }
                _ => {
                    self.left[j] = (u32::from(byte) << 8 | self.left[j]) + 257;
                    self.payload |= bit;
                    self.phase[j] = 0;
                }
            }
        }
        latched
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn lookup(models: &Models, slot: __m256i) -> (__m256i, __m256i, __m256i, __m256i) {
    // SAFETY: all model rows contain 16 u16, and the loads allow unaligned addresses.
    unsafe {
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let sign = _mm256_set1_epi16(i16::MIN);
        let signed_slot = _mm256_xor_si256(slot, sign);
        let mut bound_before = sign;
        let mut freq = _mm256_loadu_si256(models.freq[0].as_ptr().cast());
        let mut recip = zero;
        let mut count = zero;
        for b in 0..8 {
            let bound = _mm256_loadu_si256(models.bound[b].as_ptr().cast());
            let passed = _mm256_cmpgt_epi16(signed_slot, bound);
            bound_before = _mm256_blendv_epi8(bound_before, bound, passed);
            freq = _mm256_blendv_epi8(
                freq,
                _mm256_loadu_si256(models.freq[b + 1].as_ptr().cast()),
                passed,
            );
            recip = _mm256_blendv_epi8(
                recip,
                _mm256_loadu_si256(models.recip[b + 1].as_ptr().cast()),
                passed,
            );
            count = _mm256_sub_epi16(count, passed);
        }
        let start = _mm256_add_epi16(_mm256_xor_si256(bound_before, sign), ones);
        finish_lookup(slot, start, freq, recip, count)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn finish_lookup(
    slot: __m256i,
    start: __m256i,
    freq: __m256i,
    recip: __m256i,
    count: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let zero = _mm256_setzero_si256();
    let offset = _mm256_sub_epi16(slot, start);
    // The Q16 reciprocal rounds down. The estimate undercounts by at most
    // one for a 16-bit offset. Correct it by comparing the residual to freq.
    let estimate = _mm256_mulhi_epu16(offset, recip);
    let remaining = _mm256_sub_epi16(offset, _mm256_mullo_epi16(estimate, freq));
    let correct = _mm256_cmpeq_epi16(_mm256_max_epu16(remaining, freq), remaining);
    let nonzero = _mm256_cmpgt_epi16(count, zero);
    let quotient = _mm256_sub_epi16(estimate, _mm256_and_si256(correct, nonzero));
    (start, freq, count, quotient)
}

macro_rules! run {
    ($features:literal) => {
        #[cfg(test)]
        #[target_feature(enable = $features)]
        pub(super) fn check_model_slots(t: &Tables) {
            for group in (0..128).step_by(16) {
                let mut models = Models::default();
                for j in 0..16 {
                    models.set(t, (group + j) as u8, j);
                }
                for slot in 0..=u32::from(u16::MAX) {
                    let x = std::array::from_fn(|j| {
                        let j = j as u32;
                        let high = (slot.wrapping_mul(17_057) ^ (j * 631)).max(257) & 0xFFFF;
                        ((high | 0x0100) << 16) | ((slot + j * 40503) & 0xFFFF)
                    });
                    let (sym, next) = V::load(&x).rans(&models);
                    let (mut symbols, mut states) = ([0; 16], [0; 16]);
                    sym.store(&mut symbols);
                    next.store(&mut states);
                    for j in 0..16 {
                        let (symbol, state) =
                            super::super::Lane::decode_symbol(&t.models[group + j], x[j]);
                        assert_eq!(
                            (symbols[j], states[j]),
                            (u32::from(symbol), state),
                            "model {}, state {:08x}",
                            group + j,
                            x[j]
                        );
                    }
                }
            }
        }

        #[target_feature(enable = $features)]
        pub(in crate::bcpack) fn strip<const N: usize, const PER: usize, const S: usize>(
            lanes: &mut Lanes,
            t: &Tables,
            widths: &[u8; N],
            src: &[u8],
            records: &mut [[u8; S]],
        ) -> Result<(), Error> {
            let live = ((1u32 << N) - 1) as u16;
            let (mut x, mut left, mut latch, mut out) = (
                V::load(&lanes.x),
                V::load(&lanes.left),
                V::load(&lanes.latch),
                V::load(&lanes.out),
            );
            let (mut latched, mut holding, mut need, mut stalled) =
                (lanes.latched, lanes.holding, lanes.need, lanes.stalled);
            let (mut payload, mut reset) = (lanes.payload, lanes.reset);
            let mut next = lanes.next;
            let mut idle = 0;
            let mut done = 0;
            let mut symbols = V::splat(0);
            let mut even = _mm_setzero_si128();
            let positions = records.len() * PER;
            let mut pos = 0;
            while pos < positions {
                let active = !stalled & live;
                let pl = active & payload;
                let headers = active & !payload & latched;
                if headers != 0 {
                    latch.store(&mut lanes.latch);
                    left.store(&mut lanes.left);
                    (lanes.payload, lanes.reset) = (payload, reset);
                    latched = lanes.header(t, widths, headers, latched);
                    (payload, reset) = (lanes.payload, lanes.reset);
                    need |= headers;
                    left = V::load(&lanes.left);
                }
                let before = x;
                let read = x.below(LOW) & pl & latched;
                x = x.select(x.shift_byte(latch), read);
                left = left.decrement(read);
                latched &= !read;

                let decoded = x.above(LOW) & pl;
                let drained = left.is_zero();
                let (symbol, state) = x.rans(&lanes.model);
                x = x.select(state, decoded);
                out = out.select(symbol, decoded);
                holding |= decoded;
                need = (need & !pl) | (pl & !drained & !latched);
                let ends = pl & !decoded & drained;
                x = x.select(before, ends).select(V::splat(0), ends & reset);
                payload &= !ends;
                need |= ends & !latched;

                let waiting = holding & done;
                let asking = need & !waiting & live;
                let available = (src.len() - next).min(ROUND_BYTES);
                let fetch = _pdep_u32((1 << available) - 1, u32::from(asking)) as u16;
                let taken = fetch.count_ones() as usize;
                let late = if taken == ROUND_BYTES {
                    !((u32::from(u16::MAX) >> fetch.leading_zeros()) as u16)
                } else {
                    0
                };
                stalled = (need & late) | waiting;
                if taken != 0 {
                    let remaining = &src[next..];
                    let input = if remaining.len() >= 8 {
                        // SAFETY: the source has eight bytes and the load permits unaligned input.
                        unsafe { _mm_loadl_epi64(remaining.as_ptr().cast()) }
                    } else {
                        let mut bytes = [0; 8];
                        bytes[..remaining.len()].copy_from_slice(remaining);
                        _mm_cvtsi64_si128(i64::from_le_bytes(bytes))
                    };
                    latch = latch.spread(input, fetch);
                    latched |= fetch;
                    next += taken;
                }

                let deliver = !stalled & holding & live;
                symbols = symbols.select(out, deliver);
                holding &= !deliver;
                done |= deliver;
                let completed = done == live;
                if completed {
                    let row = symbols.bytes();
                    let record = &mut records[pos / PER];
                    if PER == 1 {
                        let bytes: [u8; 16] = row_bytes(row);
                        record.copy_from_slice(&bytes[..N]);
                    } else if pos % PER == 0 {
                        even = row;
                    } else {
                        let lo = row_bytes(_mm_unpacklo_epi8(even, row));
                        let hi = row_bytes(_mm_unpackhi_epi8(even, row));
                        record[..16].copy_from_slice(&lo);
                        record[16..].copy_from_slice(&hi[..S - 16]);
                    }
                    pos += 1;
                    done = 0;
                }
                idle = if taken != 0 || deliver != 0 {
                    0
                } else {
                    idle + 1
                };
                if idle > 3 {
                    return Err(Error("the stream ends early or is corrupt"));
                }
            }
            x.store(&mut lanes.x);
            left.store(&mut lanes.left);
            latch.store(&mut lanes.latch);
            out.store(&mut lanes.out);
            (lanes.latched, lanes.holding, lanes.need, lanes.stalled) =
                (latched, holding, need, stalled);
            (lanes.payload, lanes.reset) = (payload, reset);
            lanes.next = next;
            Ok(())
        }
    };
}

fn row_bytes(row: __m128i) -> [u8; 16] {
    // SAFETY: both representations have 16 bytes and all bit patterns are valid.
    unsafe { std::mem::transmute(row) }
}

pub(super) mod avx2 {
    use super::*;

    #[derive(Clone, Copy)]
    struct V(__m256i, __m256i);

    macro_rules! each {
        ($f:expr, $($a:expr),+) => {
            V($f($($a.0),+), $f($($a.1),+))
        };
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn widen(x: __m256i) -> V {
        V(
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)),
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(x)),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn mask(bits: u16) -> V {
        let value = _mm256_set1_epi32(i32::from(bits));
        let lo = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let hi = _mm256_slli_epi32::<8>(lo);
        V(
            _mm256_cmpeq_epi32(_mm256_and_si256(value, lo), lo),
            _mm256_cmpeq_epi32(_mm256_and_si256(value, hi), hi),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn bits(v: V) -> u16 {
        let lo = _mm256_movemask_ps(_mm256_castsi256_ps(v.0)) as u16;
        let hi = _mm256_movemask_ps(_mm256_castsi256_ps(v.1)) as u16;
        lo | hi << 8
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn pack(v: V) -> __m256i {
        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(v.0, v.1))
    }

    // Shuffle ranks route incoming bytes to set lanes in ascending order.
    static RANKS: [[u8; 8]; 256] = {
        let mut ranks = [[0x80; 8]; 256];
        let mut mask = 0;
        while mask < 256 {
            let mut lane = 0;
            let mut rank = 0;
            while lane < 8 {
                if mask & (1 << lane) != 0 {
                    ranks[mask][lane] = rank;
                    rank += 1;
                }
                lane += 1;
            }
            mask += 1;
        }
        ranks
    };

    impl V {
        #[target_feature(enable = "avx2")]
        #[inline]
        fn load(a: &[u32; 16]) -> Self {
            // SAFETY: two unaligned loads of eight u32 each, fully inside a.
            unsafe {
                Self(
                    _mm256_loadu_si256(a.as_ptr().cast()),
                    _mm256_loadu_si256(a.as_ptr().add(8).cast()),
                )
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn store(self, a: &mut [u32; 16]) {
            // SAFETY: both eight-lane stores lie inside a and allow unaligned addresses.
            unsafe {
                _mm256_storeu_si256(a.as_mut_ptr().cast(), self.0);
                _mm256_storeu_si256(a.as_mut_ptr().add(8).cast(), self.1);
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn splat(value: u32) -> Self {
            let value = _mm256_set1_epi32(value as i32);
            Self(value, value)
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn select(self, new: Self, where_: u16) -> Self {
            each!(_mm256_blendv_epi8, self, new, mask(where_))
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn above(self, other: u32) -> u16 {
            let sign = Self::splat(1 << 31);
            bits(each!(
                _mm256_cmpgt_epi32,
                each!(_mm256_xor_si256, self, sign),
                Self::splat(other ^ (1 << 31))
            ))
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn below(self, other: u32) -> u16 {
            let sign = Self::splat(1 << 31);
            bits(each!(
                _mm256_cmpgt_epi32,
                Self::splat(other ^ (1 << 31)),
                each!(_mm256_xor_si256, self, sign)
            ))
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn is_zero(self) -> u16 {
            bits(each!(_mm256_cmpeq_epi32, self, Self::splat(0)))
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn shift_byte(self, latch: Self) -> Self {
            each!(_mm256_or_si256, each!(_mm256_slli_epi32::<8>, self), latch)
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn decrement(self, lanes: u16) -> Self {
            each!(_mm256_add_epi32, self, mask(lanes))
        }

        #[target_feature(enable = "avx2,popcnt")]
        #[inline]
        fn spread(self, input: __m128i, fetch: u16) -> Self {
            let lo = u64::from_le_bytes(RANKS[usize::from(fetch & 255)]);
            let high = u64::from_le_bytes(RANKS[usize::from(fetch >> 8)])
                + 0x0101_0101_0101_0101 * u64::from((fetch & 255).count_ones());
            let spread = _mm_shuffle_epi8(input, _mm_set_epi64x(high as i64, lo as i64));
            self.select(
                Self(
                    _mm256_cvtepu8_epi32(spread),
                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(spread)),
                ),
                fetch,
            )
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn bytes(self) -> __m128i {
            let packed = pack(self);
            _mm_packus_epi16(
                _mm256_castsi256_si128(packed),
                _mm256_extracti128_si256::<1>(packed),
            )
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        fn rans(self, models: &Models) -> (Self, Self) {
            let slot = each!(_mm256_and_si256, self, Self::splat(65535));
            let (start, freq, count, q) = lookup(models, pack(slot));
            let (freq, q) = (widen(freq), widen(q));
            let base = each!(
                _mm256_srli_epi32::<1>,
                each!(_mm256_sllv_epi32, Self::splat(1), widen(count))
            );
            let high = each!(_mm256_sub_epi32, each!(_mm256_srli_epi32::<16>, self), q);
            let next = each!(
                _mm256_add_epi32,
                each!(_mm256_mullo_epi32, high, freq),
                each!(_mm256_sub_epi32, slot, widen(start))
            );
            (each!(_mm256_add_epi32, base, q), next)
        }
    }

    run!("avx2,bmi2,popcnt");
}

pub(super) mod avx512 {
    use super::*;

    #[derive(Clone, Copy)]
    struct V(__m512i);

    impl V {
        #[target_feature(enable = "avx512f")]
        #[inline]
        fn load(a: &[u32; 16]) -> Self {
            // SAFETY: a contains sixteen u32 and the load allows unaligned addresses.
            Self(unsafe { _mm512_loadu_si512(a.as_ptr().cast()) })
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn store(self, a: &mut [u32; 16]) {
            // SAFETY: a contains sixteen u32 and the store allows unaligned addresses.
            unsafe { _mm512_storeu_si512(a.as_mut_ptr().cast(), self.0) };
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn splat(value: u32) -> Self {
            Self(_mm512_set1_epi32(value as i32))
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn select(self, new: Self, where_: u16) -> Self {
            Self(_mm512_mask_mov_epi32(self.0, where_, new.0))
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn above(self, other: u32) -> u16 {
            _mm512_cmpgt_epu32_mask(self.0, Self::splat(other).0)
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn below(self, other: u32) -> u16 {
            _mm512_cmplt_epu32_mask(self.0, Self::splat(other).0)
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn is_zero(self) -> u16 {
            _mm512_cmpeq_epi32_mask(self.0, _mm512_setzero_si512())
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn shift_byte(self, latch: Self) -> Self {
            Self(_mm512_or_si512(_mm512_slli_epi32::<8>(self.0), latch.0))
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn decrement(self, lanes: u16) -> Self {
            Self(_mm512_mask_sub_epi32(
                self.0,
                lanes,
                self.0,
                Self::splat(1).0,
            ))
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn spread(self, input: __m128i, fetch: u16) -> Self {
            Self(_mm512_mask_expand_epi32(
                self.0,
                fetch,
                _mm512_cvtepu8_epi32(input),
            ))
        }

        #[target_feature(enable = "avx512f")]
        #[inline]
        fn bytes(self) -> __m128i {
            _mm512_cvtepi32_epi8(self.0)
        }

        #[target_feature(enable = "avx512f,avx2")]
        #[inline]
        fn rans(self, models: &Models) -> (Self, Self) {
            let slot = _mm512_cvtepi32_epi16(self.0);
            let (start, freq, count, q) = lookup(models, slot);
            let q = _mm512_cvtepu16_epi32(q);
            let base = _mm512_srli_epi32::<1>(_mm512_sllv_epi32(
                Self::splat(1).0,
                _mm512_cvtepu16_epi32(count),
            ));
            let high = _mm512_sub_epi32(_mm512_srli_epi32::<16>(self.0), q);
            let state = _mm512_add_epi32(
                _mm512_mullo_epi32(high, _mm512_cvtepu16_epi32(freq)),
                _mm512_sub_epi32(_mm512_cvtepu16_epi32(slot), _mm512_cvtepu16_epi32(start)),
            );
            (Self(_mm512_add_epi32(base, q)), Self(state))
        }
    }

    run!("avx512f,avx2,bmi2,popcnt");
}

#[cfg(test)]
#[test]
fn vector_rans_matches_scalar_for_every_model_and_slot() {
    use super::{BUCKETS, Backend, tests};

    let builtin = Tables::builtin().unwrap();
    let mut biased = tests::tables();
    biased[..4].copy_from_slice(&[0x01, 0x00, 0xff, 0xff]);
    let second = BUCKETS * 2;
    biased[second..second + 4].copy_from_slice(&[0xff, 0xff, 0x01, 0x00]);
    let biased = Tables::parse(&biased).unwrap();
    for tables in [&builtin, &biased] {
        match Backend::detected() {
            Backend::Scalar => {}
            Backend::Avx2 => {
                // SAFETY: detection checked the AVX2 backend's features.
                unsafe { avx2::check_model_slots(tables) }
            }
            Backend::Avx512 => {
                // SAFETY: detection checked the features needed by both backends.
                unsafe {
                    avx2::check_model_slots(tables);
                    avx512::check_model_slots(tables);
                }
            }
        }
    }
}
