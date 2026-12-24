//! Canonical arithmetic modulo `2^64 - 59` and in its extension by a root of `x^2 - 2`.

use cuda_device::warp;

const C: u64 = 59;
pub const Q: u64 = C.wrapping_neg();

#[inline(always)]
fn canonical(a: u64) -> u64 {
    let b = a.wrapping_add(C);
    if b < a { b } else { a }
}

#[inline(always)]
pub fn add(a: u64, b: u64) -> u64 {
    let s = a.wrapping_add(b);
    canonical(if s < a { s.wrapping_add(C) } else { s })
}

#[inline(always)]
pub fn sub(a: u64, b: u64) -> u64 {
    let d = a.wrapping_sub(b);
    if a < b { d.wrapping_sub(C) } else { d }
}

/// The word of a small signed number.
#[inline(always)]
pub fn signed(value: i32) -> u64 {
    signed_wide(value as i64)
}

/// The word of a signed number below `2^63` in magnitude.
#[inline(always)]
pub fn signed_wide(value: i64) -> u64 {
    (value as u64).wrapping_sub(C & (value >> 63) as u64)
}

/// Four balanced 16-bit digits of a canonical word.
#[inline(always)]
pub fn balanced_digits(a: u64) -> [i32; 4] {
    let wrap = if a > 0x7fff_7fff_7fff_7fff { C } else { 0 };
    let bias = a.wrapping_add(0x8000_8000_8000_8000).wrapping_add(wrap);
    [
        (bias & 0xffff) as i32 - 32768,
        ((bias >> 16) & 0xffff) as i32 - 32768,
        ((bias >> 32) & 0xffff) as i32 - 32768,
        (bias >> 48) as i32 - 32768,
    ]
}

/// The residue of any `high * 2^64 + low`.
#[inline(always)]
fn reduce(low: u64, high: u64) -> u64 {
    let product = high as u128 * C as u128;
    let t = low.wrapping_add(product as u64);
    let h = (product >> 64) as u64 + (t < low) as u64;
    let f = t.wrapping_add(C * h);
    canonical(if f < t { f.wrapping_add(C) } else { f })
}

#[inline(always)]
pub fn mul(a: u64, b: u64) -> u64 {
    let product = a as u128 * b as u128;
    reduce(product as u64, (product >> 64) as u64)
}

/// A sum of fewer than `2^32` products.
#[derive(Clone, Copy)]
pub struct Sum {
    low: u64,
    high: u64,
    carry: u64,
}

impl Sum {
    pub const ZERO: Self = Self {
        low: 0,
        high: 0,
        carry: 0,
    };

    #[inline(always)]
    pub fn add_product(&mut self, a: u64, b: u64) {
        let product = a as u128 * b as u128;
        let low = self.low.wrapping_add(product as u64);
        // The high word of a product is at most 2^64 - 2, so the carry fits.
        let addend = (product >> 64) as u64 + (low < self.low) as u64;
        let high = self.high.wrapping_add(addend);
        self.carry += (high < self.high) as u64;
        self.low = low;
        self.high = high;
    }

    #[inline(always)]
    pub fn reduce(self) -> u64 {
        add(reduce(self.low, self.high), self.carry * (C * C))
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub struct Ext(pub u64, pub u64);

impl Ext {
    pub const ZERO: Self = Self(0, 0);

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.0 | self.1 == 0
    }

    #[inline(always)]
    pub fn add(self, b: Self) -> Self {
        Self(add(self.0, b.0), add(self.1, b.1))
    }

    #[inline(always)]
    pub fn sub(self, b: Self) -> Self {
        Self(sub(self.0, b.0), sub(self.1, b.1))
    }

    #[inline(always)]
    pub fn mul(self, b: Self) -> Self {
        let (ac, bd) = (mul(self.0, b.0), mul(self.1, b.1));
        Self(
            add(ac, add(bd, bd)),
            add(mul(self.0, b.1), mul(self.1, b.0)),
        )
    }

    #[inline(always)]
    pub fn square(self) -> Self {
        let (a, b, c) = (
            mul(self.0, self.0),
            mul(self.1, self.1),
            mul(self.0, self.1),
        );
        Self(add(a, add(b, b)), add(c, c))
    }

    /// `self + r * (b - self)`.
    #[inline(always)]
    pub fn fold(self, b: Self, r: Self) -> Self {
        self.add(b.sub(self).mul(r))
    }

    /// The sum over each aligned group of `2 * first` lanes, in every lane of the group.
    #[inline(always)]
    pub fn sum_lanes(mut self, first: u32) -> Self {
        let mut distance = first;
        while distance != 0 {
            let other = Self(
                warp::shuffle_xor_u64(self.0, distance),
                warp::shuffle_xor_u64(self.1, distance),
            );
            self = self.add(other);
            distance >>= 1;
        }
        self
    }
}

/// A sum of fewer than `2^31` products in the extension.
#[derive(Clone, Copy)]
pub struct ExtSum(Sum, Sum);

impl ExtSum {
    pub const ZERO: Self = Self(Sum::ZERO, Sum::ZERO);

    #[inline(always)]
    pub fn add_scaled(&mut self, a: Ext, scale: u64) {
        self.0.add_product(a.0, scale);
        self.1.add_product(a.1, scale);
    }

    #[inline(always)]
    pub fn add_product(&mut self, a: Ext, b: Ext) {
        self.0.add_product(a.0, b.0);
        self.0.add_product(add(a.1, a.1), b.1);
        self.1.add_product(a.0, b.1);
        self.1.add_product(a.1, b.0);
    }

    #[inline(always)]
    pub fn reduce(self) -> Ext {
        Ext(self.0.reduce(), self.1.reduce())
    }
}
