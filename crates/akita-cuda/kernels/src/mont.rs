//! Montgomery arithmetic of Akita's 30-bit NTT primes, as in `akita_algebra::ntt`.

#[derive(Clone, Copy)]
pub struct Prime {
    pub p: i32,
    pub pinv: i32,
    pub montsq: i32,
}

#[inline(always)]
fn high(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 32) as i32
}

impl Prime {
    /// From `p`, `p^-1`, `2^32` and `2^64`, the last two modulo `p`.
    #[inline(always)]
    pub fn new([p, pinv, _, montsq]: [i32; 4]) -> Self {
        Self { p, pinv, montsq }
    }

    #[inline(always)]
    pub fn mul(self, a: i32, b: i32) -> i32 {
        let t = a.wrapping_mul(b).wrapping_mul(self.pinv);
        high(a, b).wrapping_sub(high(t, self.p))
    }

    #[inline(always)]
    pub fn reduce_range(self, a: i32) -> i32 {
        let a = if a >= self.p {
            a.wrapping_sub(self.p)
        } else {
            a
        };
        a.wrapping_add((a >> 31) & self.p)
    }

    #[inline(always)]
    pub fn add(self, a: i32, b: i32) -> i32 {
        self.reduce_range(a.wrapping_add(b))
    }

    #[inline(always)]
    pub fn sub(self, a: i32, b: i32) -> i32 {
        self.reduce_range(a.wrapping_sub(b))
    }

    /// The representative of a Montgomery residue that is nearest to zero.
    #[inline(always)]
    pub fn centered(self, a: i32) -> i32 {
        let a = self.mul(a, 1);
        let a = a.wrapping_add((a >> 31) & self.p);
        let a = if a >= self.p { a - self.p } else { a };
        a.wrapping_sub(((self.p / 2 - a) >> 31) & self.p)
    }
}
