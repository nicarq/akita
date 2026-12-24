//! The coefficients of a polynomial, read cell by cell.

use crate::field::signed;

/// Canonical field elements. Cells past the end are zero.
pub trait Cells: Copy {
    /// # Safety
    ///
    /// The memory behind `self` is live.
    unsafe fn get(self, cell: u64) -> u64;

    /// How many 16-bit digits of the ring of 2,048 cells at `first` can differ from zero.
    ///
    /// # Safety
    ///
    /// As for [`Self::get`].
    unsafe fn digits(self, first: u64) -> u32;
}

#[derive(Clone, Copy)]
pub struct Words {
    pub words: *const u64,
    pub len: u64,
}

impl Cells for Words {
    #[inline(always)]
    unsafe fn get(self, cell: u64) -> u64 {
        if cell >= self.len {
            return 0;
        }
        unsafe { *self.words.add(cell as usize) }
    }

    #[inline(always)]
    unsafe fn digits(self, first: u64) -> u32 {
        if first < self.len { 4 } else { 0 }
    }
}

/// The lengths of [`Codes`], in the host's order.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CodeShape {
    pub cells: u32,
    pub width_log: u32,
    pub codes: u32,
    pub table_len: u32,
}

/// Columns of `1 << width_log` cells that share one code for each cell. Each
/// column looks its codes up in its own table. A code past the table is zero.
#[derive(Clone, Copy)]
pub struct Codes {
    pub codes: *const u16,
    pub tables: *const u64,
    pub shape: CodeShape,
}

impl Cells for Codes {
    #[inline(always)]
    unsafe fn get(self, cell: u64) -> u64 {
        let CodeShape {
            cells,
            width_log,
            codes,
            table_len,
        } = self.shape;
        if cell >= cells as u64 {
            return 0;
        }
        let cell = cell as u32;
        let offset = cell & ((1 << width_log) - 1);
        if offset >= codes {
            return 0;
        }
        let code = unsafe { *self.codes.add(offset as usize) } as u32;
        if code >= table_len {
            return 0;
        }
        unsafe {
            *self
                .tables
                .add(((cell >> width_log) * table_len + code) as usize)
        }
    }

    #[inline(always)]
    unsafe fn digits(self, first: u64) -> u32 {
        if first < self.shape.cells as u64 { 4 } else { 0 }
    }
}

const PAGE_LOG: u32 = 16;

/// Cells in pages of `2^16`, most of them absent. A page holds signed 16-bit
/// cells, or words.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Pages {
    directory: *const u32,
    small: *const i16,
    words: *const u64,
    /// Entries of the directory. Each is a page's place, plus [`Self::WORDS`] in `words`.
    count: u64,
}

impl Pages {
    const ABSENT: u32 = u32::MAX;
    const WORDS: u32 = 1 << 31;

    #[inline(always)]
    unsafe fn place(self, cell: u64) -> u32 {
        let page = cell >> PAGE_LOG;
        if page >= self.count {
            return Self::ABSENT;
        }
        unsafe { *self.directory.add(page as usize) }
    }
}

impl Cells for Pages {
    #[inline(always)]
    unsafe fn get(self, cell: u64) -> u64 {
        let place = unsafe { self.place(cell) };
        if place == Self::ABSENT {
            return 0;
        }
        let page = ((place & !Self::WORDS) as u64) << PAGE_LOG;
        let at = (page | (cell & ((1 << PAGE_LOG) - 1))) as usize;
        if place & Self::WORDS != 0 {
            unsafe { *self.words.add(at) }
        } else {
            signed(unsafe { *self.small.add(at) } as i32)
        }
    }

    #[inline(always)]
    unsafe fn digits(self, first: u64) -> u32 {
        let place = unsafe { self.place(first) };
        if place == Self::ABSENT {
            0
        } else if place & Self::WORDS != 0 {
            4
        } else {
            1
        }
    }
}
