//! Memory bus trait and a flat (identity-mapped) bus for user-mode use.
//!
//! The `MemoryBus` trait is the only way the CPU touches memory: every
//! access returns `Result<_, Trap>`, so alignment and permission faults
//! surface as traps and never panic. Sv39 translation hooks onto this
//! trait in Round 6 (`fetch_u32`/`fetch_u16` are the fetch-side hooks;
//! the walk itself lives here too) — the trait shape is already the one
//! the full-system bus will implement.

/// RISC-V exception causes (the `cause` values from the privileged spec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapKind {
    InstructionAddressMisaligned,
    InstructionAccessFault,
    IllegalInstruction,
    Breakpoint,
    LoadAddressMisaligned,
    LoadAccessFault,
    StoreAddressMisaligned,
    StoreAccessFault,
    EcallU,
    EcallS,
    EcallM,
    InstructionPageFault,
    LoadPageFault,
    StorePageFault,
}

impl TrapKind {
    /// The `mcause`/`scause` code for this exception (interrupt bit clear).
    pub fn cause(&self) -> u64 {
        match self {
            TrapKind::InstructionAddressMisaligned => 0,
            TrapKind::InstructionAccessFault => 1,
            TrapKind::IllegalInstruction => 2,
            TrapKind::Breakpoint => 3,
            TrapKind::LoadAddressMisaligned => 4,
            TrapKind::LoadAccessFault => 5,
            TrapKind::StoreAddressMisaligned => 6,
            TrapKind::StoreAccessFault => 7,
            TrapKind::EcallU => 8,
            TrapKind::EcallS => 9,
            TrapKind::EcallM => 11,
            TrapKind::InstructionPageFault => 12,
            TrapKind::LoadPageFault => 13,
            TrapKind::StorePageFault => 15,
        }
    }
}

/// A synchronous exception: its kind plus the faulting value (`mtval`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trap {
    pub kind: TrapKind,
    pub tval: u64,
}

impl Trap {
    pub fn new(kind: TrapKind, tval: u64) -> Self {
        Self { kind, tval }
    }
}

/// The memory bus: byte-addressable, little-endian, fault-returning.
///
/// Reads take `&mut self` because a later device bus mutates on read
/// (e.g. popping a UART receive byte). Implementations must fault —
/// never panic — on misaligned, unmapped, or permission-violating
/// accesses.
pub trait MemoryBus {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap>;
    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap>;
    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap>;
    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap>;
    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap>;
    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap>;
    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap>;
    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap>;

    /// Instruction fetch. Default is a plain read; Round 6 overrides
    /// this with an X-permission check and Sv39 translation, so the CPU
    /// never needs a second fetch path.
    fn fetch_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.read_u32(addr)
    }

    /// Instruction fetch of one halfword. The CPU fetches in 16-bit
    /// halves (RVC: a 32-bit instruction may start on any 2-byte
    /// boundary), so this is the fetch-side hook alongside
    /// `fetch_u32`; Round 6 overrides both.
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.read_u16(addr)
    }
}

/// Page permissions for [`FlatMemory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Perms {
    pub read: bool,
    pub write: bool,
    pub exec: bool,
}

impl Perms {
    pub const NONE: Self = Self {
        read: false,
        write: false,
        exec: false,
    };
    pub const R: Self = Self {
        read: true,
        write: false,
        exec: false,
    };
    pub const RW: Self = Self {
        read: true,
        write: true,
        exec: false,
    };
    pub const RX: Self = Self {
        read: true,
        write: false,
        exec: true,
    };
    pub const RWX: Self = Self {
        read: true,
        write: true,
        exec: true,
    };

    pub const fn new(read: bool, write: bool, exec: bool) -> Self {
        Self { read, write, exec }
    }
}

const PAGE_SIZE: u64 = 4096;

/// Flat, identity-mapped memory for user-mode use.
///
/// A `Vec`-backed region `[base, base + size)` with page-granular
/// R/W/X permissions. Unmapped accesses fault with an access fault;
/// multi-byte accesses to a misaligned address fault with an address-
/// misaligned trap. (The proven core instead handled unaligned loads
/// byte-wise; user-mode Linux binaries are normally aligned, and
/// faulting matches the strict-RISC-V behaviour the syscall bridge
/// will rely on. Revisit if a real binary trips it.)
pub struct FlatMemory {
    base: u64,
    data: Vec<u8>,
    perms: Vec<Perms>,
}

impl FlatMemory {
    /// Create a region of `size` bytes at `base`, mapped RWX throughout.
    pub fn new(base: u64, size: usize) -> Self {
        let pages = size.div_ceil(PAGE_SIZE as usize);
        Self {
            base,
            data: vec![0; size],
            perms: vec![Perms::RWX; pages],
        }
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Set permissions for the pages overlapping `[addr, addr + len)`.
    /// Returns false if any part lies outside the region.
    pub fn map(&mut self, addr: u64, len: u64, perms: Perms) -> bool {
        if !self.in_range(addr, len) {
            return false;
        }
        for page in self.pages(addr, len) {
            self.perms[page] = perms;
        }
        true
    }

    /// Unmap the pages overlapping `[addr, addr + len)` (no permissions).
    /// Returns false if any part lies outside the region.
    pub fn unmap(&mut self, addr: u64, len: u64) -> bool {
        self.map(addr, len, Perms::NONE)
    }

    /// Raw byte copy into the region, bypassing permissions (loader use).
    /// Returns false if any part lies outside the region.
    pub fn write_bytes(&mut self, addr: u64, data: &[u8]) -> bool {
        let Some(off) = self.offset(addr, data.len() as u64) else {
            return false;
        };
        self.data[off..off + data.len()].copy_from_slice(data);
        true
    }

    /// Raw byte copy out of the region. Returns false if out of range.
    pub fn read_bytes(&self, addr: u64, out: &mut [u8]) -> bool {
        let Some(off) = self.offset(addr, out.len() as u64) else {
            return false;
        };
        out.copy_from_slice(&self.data[off..off + out.len()]);
        true
    }

    fn in_range(&self, addr: u64, len: u64) -> bool {
        self.offset(addr, len).is_some()
    }

    fn offset(&self, addr: u64, len: u64) -> Option<usize> {
        let start = addr.checked_sub(self.base)?;
        let end = start.checked_add(len)?;
        if (end as usize) > self.data.len() {
            return None;
        }
        Some(start as usize)
    }

    fn pages(&self, addr: u64, len: u64) -> Vec<usize> {
        let first = (addr - self.base) / PAGE_SIZE;
        let last = (addr - self.base + len - 1) / PAGE_SIZE;
        (first as usize..=last as usize).collect()
    }

    /// Alignment + permission check for an access of `len` bytes.
    fn check(&self, addr: u64, len: u64, write: bool) -> Result<(), Trap> {
        if len > 1 && !addr.is_multiple_of(len) {
            return Err(Trap::new(
                if write {
                    TrapKind::StoreAddressMisaligned
                } else {
                    TrapKind::LoadAddressMisaligned
                },
                addr,
            ));
        }
        let Some(_) = self.offset(addr, len) else {
            return Err(Trap::new(
                if write {
                    TrapKind::StoreAccessFault
                } else {
                    TrapKind::LoadAccessFault
                },
                addr,
            ));
        };
        for page in self.pages(addr, len) {
            let p = self.perms[page];
            let ok = if write { p.write } else { p.read };
            if !ok {
                return Err(Trap::new(
                    if write {
                        TrapKind::StoreAccessFault
                    } else {
                        TrapKind::LoadAccessFault
                    },
                    addr,
                ));
            }
        }
        Ok(())
    }

    fn load<const N: usize>(&self, addr: u64) -> Result<[u8; N], Trap> {
        self.check(addr, N as u64, false)?;
        let off = (addr - self.base) as usize;
        let mut buf = [0u8; N];
        buf.copy_from_slice(&self.data[off..off + N]);
        Ok(buf)
    }

    fn store<const N: usize>(&mut self, addr: u64, bytes: [u8; N]) -> Result<(), Trap> {
        self.check(addr, N as u64, true)?;
        let off = (addr - self.base) as usize;
        self.data[off..off + N].copy_from_slice(&bytes);
        Ok(())
    }
}

impl MemoryBus for FlatMemory {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap> {
        Ok(self.load::<1>(addr)?[0])
    }

    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        Ok(u16::from_le_bytes(self.load::<2>(addr)?))
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        Ok(u32::from_le_bytes(self.load::<4>(addr)?))
    }

    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap> {
        Ok(u64::from_le_bytes(self.load::<8>(addr)?))
    }

    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap> {
        self.store::<1>(addr, [value])
    }

    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap> {
        self.store::<2>(addr, value.to_le_bytes())
    }

    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap> {
        self.store::<4>(addr, value.to_le_bytes())
    }

    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap> {
        self.store::<8>(addr, value.to_le_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem() -> FlatMemory {
        FlatMemory::new(0x1000, 0x10000)
    }

    #[test]
    fn unmapped_access_faults() {
        let mut m = mem();
        assert_eq!(
            m.read_u32(0x0),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x0))
        );
        assert_eq!(
            m.read_u32(0x11000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x11000))
        );
        assert_eq!(
            m.write_u32(0x0, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x0))
        );
    }

    #[test]
    fn read_only_page_rejects_stores() {
        let mut m = mem();
        assert!(m.map(0x2000, 0x1000, Perms::R));
        assert!(m.write_bytes(0x2000, &[0xaa, 0xbb, 0xcc, 0xdd]));
        assert_eq!(m.read_u32(0x2000), Ok(0xddccbbaa));
        assert_eq!(
            m.write_u32(0x2000, 0),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x2000))
        );
        // A no-permission page faults on reads too.
        assert!(m.map(0x3000, 0x1000, Perms::NONE));
        assert_eq!(
            m.read_u8(0x3000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x3000))
        );
    }

    #[test]
    fn misaligned_access_faults() {
        let mut m = mem();
        assert_eq!(
            m.read_u32(0x1002),
            Err(Trap::new(TrapKind::LoadAddressMisaligned, 0x1002))
        );
        assert_eq!(
            m.read_u16(0x1001),
            Err(Trap::new(TrapKind::LoadAddressMisaligned, 0x1001))
        );
        assert_eq!(
            m.write_u64(0x1004, 0),
            Err(Trap::new(TrapKind::StoreAddressMisaligned, 0x1004))
        );
        // Single bytes are always aligned.
        assert_eq!(m.read_u8(0x1001), Ok(0));
        assert_eq!(m.write_u8(0x1001, 0x5a), Ok(()));
    }

    #[test]
    fn map_unmap_round_trip() {
        let mut m = mem();
        assert!(m.map(0x4000, 0x2000, Perms::R));
        assert_eq!(
            m.write_u8(0x4000, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x4000))
        );
        assert!(m.unmap(0x4000, 0x2000));
        assert_eq!(
            m.read_u8(0x4000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x4000))
        );
        // Out-of-range map fails and changes nothing.
        assert!(!m.map(0x11000, 0x1000, Perms::RWX));
        assert_eq!(m.read_u8(0x1000), Ok(0));
    }

    #[test]
    fn write_bytes_round_trip() {
        let mut m = mem();
        assert!(m.write_bytes(0x5000, b"hello"));
        let mut buf = [0u8; 5];
        assert!(m.read_bytes(0x5000, &mut buf));
        assert_eq!(&buf, b"hello");
        assert!(!m.write_bytes(0x10fff, b"overflow"));
        assert_eq!(m.read_u64(0x5000), Ok(u64::from_le_bytes(*b"hello\0\0\0")));
    }

    #[test]
    fn trap_cause_codes() {
        assert_eq!(TrapKind::IllegalInstruction.cause(), 2);
        assert_eq!(TrapKind::EcallU.cause(), 8);
        assert_eq!(TrapKind::EcallM.cause(), 11);
        assert_eq!(TrapKind::LoadPageFault.cause(), 13);
        assert_eq!(TrapKind::StorePageFault.cause(), 15);
    }
}
