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

    /// Update the virtual-memory state used for translation: `satp`,
    /// the current privilege (WARL encoding: 0 = U, 1 = S, 3 = M),
    /// and the mstatus SUM/MXR bits. Default: no-op — only
    /// translating buses ([`Sv39Memory`]) use it. The CPU calls this
    /// at the top of every step, so state changed by the previous
    /// instruction (a CSR write, trap entry, or trap return) is
    /// visible to the next fetch.
    fn set_vm_state(&mut self, _satp: u64, _privilege: u64, _sum: bool, _mxr: bool) {}

    /// Register an LR/SC reservation for `hart` at `addr` in the
    /// shared bus. Default: no-op — a private bus (e.g.
    /// [`FlatMemory`]) has one hart, and the CPU's own
    /// `reservation` field is the whole story there. A shared bus
    /// (the system bus) records it so another hart's store to the
    /// same address can invalidate it (see
    /// [`MemoryBus::reservation_valid`]).
    fn register_reservation(&mut self, _hart: usize, _addr: u64) {}

    /// Drop `hart`'s reservation in the shared bus (on SC, trap, or
    /// interrupt). Default: no-op.
    fn clear_reservation(&mut self, _hart: usize) {}

    /// Is `hart`'s reservation at `addr` still valid — i.e. has no
    /// other hart stored to that address since the LR? Default:
    /// true — a private bus has no other hart to invalidate it.
    fn reservation_valid(&mut self, _hart: usize, _addr: u64) -> bool {
        true
    }

    /// Atomic read-modify-write (AMO.*): read the value at `addr`,
    /// apply `op` with `operand`, write the result back, and return
    /// the ORIGINAL value — atomically with respect to other harts.
    /// `size` is 4 (W, 32-bit with sign extension) or 8 (D). Default:
    /// plain read + compute + write — a private bus has one hart, so
    /// nothing can interleave. A shared bus must hold its atomicity
    /// lock across the whole operation.
    fn amo(&mut self, addr: u64, size: u64, op: AmoOp, operand: u64) -> Result<u64, Trap> {
        let (old, new_val) = if size == 4 {
            let old32 = self.read_u32(addr)?;
            let n32 = amo_apply32(op, old32, operand as u32);
            (crate::decode::sext32(old32), n32 as u64)
        } else {
            let old = self.read_u64(addr)?;
            (old, amo_apply64(op, old, operand))
        };
        if size == 4 {
            self.write_u32(addr, new_val as u32)?;
        } else {
            self.write_u64(addr, new_val)?;
        }
        Ok(old)
    }

    /// Load-reserved: read the value at `addr` and register the
    /// reservation for `hart`. Default: read + `register_reservation`.
    fn lr(&mut self, hart: usize, addr: u64, size: u64) -> Result<u64, Trap> {
        let value = if size == 4 {
            crate::decode::sext32(self.read_u32(addr)?)
        } else {
            self.read_u64(addr)?
        };
        self.register_reservation(hart, addr);
        Ok(value)
    }

    /// Store-conditional: write `value` at `addr` only when `hart`'s
    /// reservation is still valid, and always clear the reservation
    /// (success or failure). Returns true on success. Default: check
    /// + conditional write. A shared bus must make the check+write
    /// atomic with respect to other harts' stores.
    fn sc(&mut self, hart: usize, addr: u64, size: u64, value: u64) -> Result<bool, Trap> {
        if !self.reservation_valid(hart, addr) {
            self.clear_reservation(hart);
            return Ok(false);
        }
        self.clear_reservation(hart);
        if size == 4 {
            self.write_u32(addr, value as u32)?;
        } else {
            self.write_u64(addr, value)?;
        }
        Ok(true)
    }

    /// The shared wall-clock time (CLINT mtime) when this bus has
    /// one. Default: None — the CPU then uses its own cycle counter
    /// for the TIME CSR, as today. A shared system bus returns
    /// Some(mtime) so `time` and `mtime` agree exactly on every
    /// hart (the kernel's scheduler starves when a deadline read
    /// from `time` lands behind `mtime`).
    fn shared_time(&self) -> Option<u64> {
        None
    }
}

/// One AMO operation (funct5), as decoded by the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmoOp {
    Add,
    Swap,
    Xor,
    Or,
    And,
    Min,
    Max,
    Minu,
    Maxu,
}

/// Apply an AMO operation to 32-bit operands.
pub fn amo_apply32(op: AmoOp, old: u32, operand: u32) -> u32 {
    match op {
        AmoOp::Add => old.wrapping_add(operand),
        AmoOp::Swap => operand,
        AmoOp::Xor => old ^ operand,
        AmoOp::Or => old | operand,
        AmoOp::And => old & operand,
        AmoOp::Min => (old as i32).min(operand as i32) as u32,
        AmoOp::Max => (old as i32).max(operand as i32) as u32,
        AmoOp::Minu => old.min(operand),
        AmoOp::Maxu => old.max(operand),
    }
}

/// Apply an AMO operation to 64-bit operands.
pub fn amo_apply64(op: AmoOp, old: u64, operand: u64) -> u64 {
    match op {
        AmoOp::Add => old.wrapping_add(operand),
        AmoOp::Swap => operand,
        AmoOp::Xor => old ^ operand,
        AmoOp::Or => old | operand,
        AmoOp::And => old & operand,
        AmoOp::Min => (old as i64).min(operand as i64) as u64,
        AmoOp::Max => (old as i64).max(operand as i64) as u64,
        AmoOp::Minu => old.min(operand),
        AmoOp::Maxu => old.max(operand),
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

    /// A fetch is not a load: an unmapped or misaligned fetch faults
    /// as an instruction access / instruction address-misaligned trap,
    /// not a load trap. (The CPU used to do this mapping itself and
    /// discarded the bus trap; now the bus reports the right kind and
    /// the CPU propagates it, so an Sv39 fetch page fault survives.)
    /// Permission is still the read permission — a fetch does not
    /// demand the exec bit here (unchanged from Round 1: code pages
    /// are mapped R+X by the loader, and user-mode behaviour is
    /// identical).
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.read_u16(addr).map_err(|t| match t.kind {
            TrapKind::LoadAccessFault => Trap::new(TrapKind::InstructionAccessFault, t.tval),
            TrapKind::LoadAddressMisaligned => {
                Trap::new(TrapKind::InstructionAddressMisaligned, t.tval)
            }
            _ => t,
        })
    }

    fn fetch_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.read_u32(addr).map_err(|t| match t.kind {
            TrapKind::LoadAccessFault => Trap::new(TrapKind::InstructionAccessFault, t.tval),
            TrapKind::LoadAddressMisaligned => {
                Trap::new(TrapKind::InstructionAddressMisaligned, t.tval)
            }
            _ => t,
        })
    }
}

/// What an access is for: selects the fault kind and the permission
/// checks in the Sv39 walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AccessKind {
    Load,
    Store,
    Fetch,
}

impl AccessKind {
    /// The page-fault kind for this access.
    fn page_fault(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadPageFault,
            AccessKind::Store => TrapKind::StorePageFault,
            AccessKind::Fetch => TrapKind::InstructionPageFault,
        }
    }

    /// The access-fault kind for this access (a PTE read that faults,
    /// or a physical access that faults after translation).
    fn access_fault(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadAccessFault,
            AccessKind::Store => TrapKind::StoreAccessFault,
            AccessKind::Fetch => TrapKind::InstructionAccessFault,
        }
    }

    /// The address-misaligned kind for this access.
    fn misaligned(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadAddressMisaligned,
            AccessKind::Store => TrapKind::StoreAddressMisaligned,
            AccessKind::Fetch => TrapKind::InstructionAddressMisaligned,
        }
    }
}

/// Sv39 translation over a physical bus.
///
/// `Sv39Memory<B>` wraps a physical [`MemoryBus`] and translates
/// every access through the 3-level page tables named by `satp`
/// (mode 8 = Sv39; mode 0 = Bare passthrough). The translation state
/// (satp, privilege, SUM/MXR) is pushed in by the CPU via
/// [`MemoryBus::set_vm_state`] at the top of every step; until then
/// the wrapper starts in Bare M-mode (identity, no translation).
///
/// Walk (ported from the proven core's `translate`, with the fixes
/// and additions below):
/// * A PTE is invalid if V=0, or if W=1 but R=0 (reserved). A
///   non-leaf (pointer) PTE has R=W=X=0 and V=1 — that is VALID and
///   must descend, not fault (proven-core fix #17: the old check
///   `!v || (!r && !w)` faulted on every non-leaf PTE).
/// * 1 GiB (level 2) and 2 MiB (level 1) superpages: the low PPN bits
///   must be 0 (18 bits for 1 GiB, 9 for 2 MiB) or the walk faults —
///   the proven core computed the address but never checked.
/// * Permission rules: U-mode can only touch U pages; S-mode cannot
///   touch U pages unless SUM (loads/stores only — an S-mode fetch
///   from a U page always faults); execute needs X; store needs W;
///   MXR allows loads from X pages. The proven core checked none of
///   the U/SUM/MXR rules.
/// * A/D bits are set in the PTE on access (A on any access, D on
///   stores) and written back through the bus; a missing A bit never
///   faults (as in the proven core).
/// * A faulting PTE read, or a physical access that faults after
///   translation, becomes an access fault with `tval` = the faulting
///   virtual address; a bad PTE or permission becomes a page fault
///   with `tval` = the VA. Non-canonical VAs (bits [63:39] != bit 38)
///   fault as page faults.
pub struct Sv39Memory<B: MemoryBus> {
    inner: B,
    satp: u64,
    /// WARL privilege encoding: 0 = U, 1 = S, 3 = M.
    privilege: u64,
    sum: bool,
    mxr: bool,
}

impl<B: MemoryBus> Sv39Memory<B> {
    pub fn new(inner: B) -> Self {
        Self {
            inner,
            satp: 0,
            privilege: 3,
            sum: false,
            mxr: false,
        }
    }

    /// The wrapped physical bus.
    pub fn inner(&mut self) -> &mut B {
        &mut self.inner
    }

    /// Unwrap, returning the physical bus.
    pub fn into_inner(self) -> B {
        self.inner
    }

    fn vm_enabled(&self) -> bool {
        self.privilege != 3 && (self.satp >> 60) & 0xf == 8
    }

    /// Alignment check on the virtual address, before translation
    /// (so `tval` is the VA, not the translated PA).
    fn check_align(&self, addr: u64, len: u64, kind: AccessKind) -> Result<(), Trap> {
        if len > 1 && !addr.is_multiple_of(len) {
            return Err(Trap::new(kind.misaligned(), addr));
        }
        Ok(())
    }

    /// Translate `va` for `kind`, or return the page fault.
    fn translate(&mut self, va: u64, kind: AccessKind) -> Result<u64, Trap> {
        if !self.vm_enabled() {
            return Ok(va);
        }
        // Sv39 canonical-address check: bits [63:39] must equal bit 38.
        if crate::decode::sext(va, 39) != va {
            return Err(Trap::new(kind.page_fault(), va));
        }
        // Sv39: 3 levels, 9 bits each, 4 KiB pages.
        let ppn = self.satp & 0x0000_00ff_ffff_ffff;
        let mut pte_addr = ppn * 4096;
        let vpn = [(va >> 12) & 0x1ff, (va >> 21) & 0x1ff, (va >> 30) & 0x1ff];
        let mut level = 2i32;
        loop {
            let pte = match self.inner.read_u64(pte_addr + vpn[level as usize] * 8) {
                Ok(p) => p,
                Err(_) => return Err(Trap::new(kind.access_fault(), va)),
            };
            let v = pte & 1 != 0;
            let r = pte & 2 != 0;
            let w = pte & 4 != 0;
            let x = pte & 8 != 0;
            let u = pte & 16 != 0;
            // A PTE is invalid if V=0, or if W=1 but R=0 (reserved).
            // A non-leaf (pointer) PTE has R=W=X=0 and V=1 — valid.
            if !v || (!r && w) {
                return Err(Trap::new(kind.page_fault(), va));
            }
            if r || x {
                // Leaf PTE.
                let ppn_leaf = (pte >> 10) & 0x00ff_ffff_ffff;
                let pa = match level {
                    2 => {
                        // 1 GiB superpage: low 18 PPN bits must be 0.
                        if ppn_leaf & 0x3ffff != 0 {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                        ((ppn_leaf & !0x3ffff) << 12) | (va & 0x3fff_ffff)
                    }
                    1 => {
                        // 2 MiB superpage: low 9 PPN bits must be 0.
                        if ppn_leaf & 0x1ff != 0 {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                        ((ppn_leaf & !0x1ff) << 12) | (va & 0x1f_ffff)
                    }
                    _ => (ppn_leaf << 12) | (va & 0xfff),
                };
                // Permission checks.
                match kind {
                    AccessKind::Fetch => {
                        if !x {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                        // S-mode may never fetch from a U page (SUM
                        // covers loads/stores only).
                        if self.privilege == 1 && u {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                        if self.privilege == 0 && !u {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                    }
                    AccessKind::Load => {
                        // MXR allows loads from X-only pages.
                        if !r && !(x && self.mxr) {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                        if self.privilege == 0 && !u {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                        if self.privilege == 1 && u && !self.sum {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                    }
                    AccessKind::Store => {
                        if !w {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                        if self.privilege == 0 && !u {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                        if self.privilege == 1 && u && !self.sum {
                            return Err(Trap::new(kind.page_fault(), va));
                        }
                    }
                }
                // A/D bits: set them (never fault on a missing A bit).
                let mut new_pte = pte | 0x40;
                if kind == AccessKind::Store {
                    new_pte |= 0x80;
                }
                if new_pte != pte {
                    let _ = self
                        .inner
                        .write_u64(pte_addr + vpn[level as usize] * 8, new_pte);
                }
                return Ok(pa);
            }
            // Non-leaf: descend; a non-leaf at level 0 is a fault.
            if level == 0 {
                return Err(Trap::new(kind.page_fault(), va));
            }
            pte_addr = ((pte >> 10) & 0x00ff_ffff_ffff) * 4096;
            level -= 1;
        }
    }
}

impl<B: MemoryBus> MemoryBus for Sv39Memory<B> {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap> {
        self.check_align(addr, 1, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        self.inner
            .read_u8(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.check_align(addr, 2, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        self.inner
            .read_u16(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.check_align(addr, 4, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        self.inner
            .read_u32(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap> {
        self.check_align(addr, 8, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        self.inner
            .read_u64(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap> {
        self.check_align(addr, 1, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.inner
            .write_u8(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap> {
        self.check_align(addr, 2, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.inner
            .write_u16(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap> {
        self.check_align(addr, 4, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.inner
            .write_u32(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap> {
        self.check_align(addr, 8, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.inner
            .write_u64(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    /// Fetch translates with the fetch permission check (X required)
    /// and reports instruction faults, not load faults.
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.check_align(addr, 2, AccessKind::Fetch)?;
        let pa = self.translate(addr, AccessKind::Fetch)?;
        self.inner
            .fetch_u16(pa)
            .map_err(|_| Trap::new(TrapKind::InstructionAccessFault, addr))
    }

    fn fetch_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.check_align(addr, 4, AccessKind::Fetch)?;
        let pa = self.translate(addr, AccessKind::Fetch)?;
        self.inner
            .fetch_u32(pa)
            .map_err(|_| Trap::new(TrapKind::InstructionAccessFault, addr))
    }

    fn set_vm_state(&mut self, satp: u64, privilege: u64, sum: bool, mxr: bool) {
        self.satp = satp;
        self.privilege = privilege;
        self.sum = sum;
        self.mxr = mxr;
    }

    /// LR/SC reservations are a property of the shared physical
    /// bus, not of the translation layer: forward them to the inner
    /// bus (a translating bus must not answer them itself, or two
    /// harts translating through different Sv39 wrappers would
    /// never see each other's reservations).
    fn register_reservation(&mut self, hart: usize, addr: u64) {
        self.inner.register_reservation(hart, addr);
    }

    fn clear_reservation(&mut self, hart: usize) {
        self.inner.clear_reservation(hart);
    }

    fn reservation_valid(&mut self, hart: usize, addr: u64) -> bool {
        self.inner.reservation_valid(hart, addr)
    }

    /// AMO/LR/SC translate once, then run atomically on the physical
    /// bus. The default trait implementations would call the inner
    /// bus's read/write separately, which is NOT atomic across harts
    /// — the whole point of these operations. Traps keep the virtual
    /// address as `tval` (the inner bus reports the physical one).
    fn amo(&mut self, addr: u64, size: u64, op: AmoOp, operand: u64) -> Result<u64, Trap> {
        self.check_align(addr, size, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.inner
            .amo(pa, size, op, operand)
            .map_err(|t| Trap::new(t.kind, addr))
    }

    fn lr(&mut self, hart: usize, addr: u64, size: u64) -> Result<u64, Trap> {
        self.check_align(addr, size, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.inner.lr(hart, pa, size).map_err(|t| Trap::new(t.kind, addr))
    }

    fn sc(&mut self, hart: usize, addr: u64, size: u64, value: u64) -> Result<bool, Trap> {
        self.check_align(addr, size, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.inner
            .sc(hart, pa, size, value)
            .map_err(|t| Trap::new(t.kind, addr))
    }

    /// The shared wall-clock time comes from the physical bus.
    fn shared_time(&self) -> Option<u64> {
        self.inner.shared_time()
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

    // ------------------------------------------------------------------
    // Round 6a: Sv39
    // ------------------------------------------------------------------

    const PTE_V: u64 = 1;
    const PTE_R: u64 = 2;
    const PTE_W: u64 = 4;
    const PTE_X: u64 = 8;
    const PTE_U: u64 = 16;

    fn pte(ppn: u64, flags: u64) -> u64 {
        (ppn << 10) | flags
    }

    /// Physical memory (base 0, 64 KiB) with page tables built:
    /// root @0x3000, L1 @0x4000, L0 @0x5000.
    /// * VA 0x1000 -> PA 0x1000, V|R|W|X|U (full perms)
    /// * VA 0x2000 -> PA 0x2000, V|R|W|U (no X)
    /// * VA 0x3000 -> PA 0x9000, V|R|U (no W)
    /// * VA 0x4000 -> PA 0xa000, V|X|U (X-only)
    /// * VA 0x5000 -> PA 0xb000, V|R|W (no U)
    /// * VA 0x4000_0000 -> PA 0x2000, V|R|W|U (via root[1] -> L1
    ///   @0x6000 -> L0 @0x7000)
    /// * VA 0x8000_0000: 2 MiB superpage, PPN 0 (via root[2] -> L1
    ///   @0x8000, leaf at L1[0])
    /// * VA 0xc000_0000: 1 GiB superpage, PPN 0 (leaf at root[3])
    ///
    /// PTEs start with A=D=0. satp = Sv39, root PPN 3.
    fn sv39_setup() -> Sv39Memory<FlatMemory> {
        let mut phys = FlatMemory::new(0, 0x10000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        w(&mut phys, 0x3000, pte(4, PTE_V)); // root[0] -> L1
        w(&mut phys, 0x3008, pte(6, PTE_V)); // root[1] -> L1b
        w(&mut phys, 0x3010, pte(8, PTE_V)); // root[2] -> L1c
        w(
            &mut phys,
            0x3018,
            pte(0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U),
        ); // root[3] 1 GiB leaf
        w(&mut phys, 0x4000, pte(5, PTE_V)); // L1[0] -> L0
        w(
            &mut phys,
            0x5008,
            pte(1, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U),
        ); // L0[1]
        w(&mut phys, 0x5010, pte(2, PTE_V | PTE_R | PTE_W | PTE_U)); // L0[2] no X
        w(&mut phys, 0x5018, pte(9, PTE_V | PTE_R | PTE_U)); // L0[3] no W
        w(&mut phys, 0x5020, pte(10, PTE_V | PTE_X | PTE_U)); // L0[4] X-only
        w(&mut phys, 0x5028, pte(11, PTE_V | PTE_R | PTE_W)); // L0[5] no U
        w(&mut phys, 0x6000, pte(7, PTE_V)); // L1b[0] -> L0b
        w(&mut phys, 0x7000, pte(2, PTE_V | PTE_R | PTE_W | PTE_U)); // L0b[0]
        w(
            &mut phys,
            0x8000,
            pte(0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U),
        ); // L1c[0] 2 MiB leaf
        Sv39Memory::new(phys)
    }

    fn sv39_satp() -> u64 {
        (8u64 << 60) | 3
    }

    #[test]
    fn sv39_bare_passthrough() {
        // Fresh wrapper starts in Bare M-mode: identity, no walk.
        let mut mem = sv39_setup();
        assert_eq!(mem.write_u64(0x1000, 0xabcd), Ok(()));
        assert_eq!(mem.read_u64(0x1000), Ok(0xabcd));
        // Explicit Bare satp in S-mode is still identity.
        mem.set_vm_state(0, 1, false, false);
        assert_eq!(mem.read_u64(0x1000), Ok(0xabcd));
        // And an unmapped VA is just an unmapped physical access.
        assert_eq!(
            mem.read_u64(0x4000_0000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x4000_0000))
        );
    }

    #[test]
    fn sv39_three_level_walk_round_trip() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false); // U-mode, Sv39
                                                        // VA 0x1000 -> PA 0x1000 (3 levels: root -> L1 -> L0).
        assert_eq!(mem.write_u64(0x1000, 0x1122_3344_5566_7788), Ok(()));
        assert_eq!(mem.read_u64(0x1000), Ok(0x1122_3344_5566_7788));
        // VA 0x4000_0000 -> PA 0x2000 (a second 3-level chain).
        assert_eq!(mem.write_u32(0x4000_0000, 0xdead_beef), Ok(()));
        assert_eq!(mem.inner().read_u32(0x2000), Ok(0xdead_beef));
        assert_eq!(mem.read_u32(0x4000_0000), Ok(0xdead_beef));
        // Unmapped VA (L0[0] is 0, V=0) faults as a page fault.
        assert_eq!(
            mem.read_u64(0x0),
            Err(Trap::new(TrapKind::LoadPageFault, 0x0))
        );
    }

    #[test]
    fn sv39_superpages_2mib_and_1gib() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // 2 MiB leaf (PPN 0): VA 0x8000_1000 -> PA 0x1000.
        assert_eq!(mem.write_u64(0x8000_1000, 0x55), Ok(()));
        assert_eq!(mem.inner().read_u64(0x1000), Ok(0x55));
        assert_eq!(mem.read_u64(0x8000_1000), Ok(0x55));
        // 1 GiB leaf (PPN 0): VA 0xc000_2000 -> PA 0x2000.
        assert_eq!(mem.write_u64(0xc000_2000, 0x66), Ok(()));
        assert_eq!(mem.inner().read_u64(0x2000), Ok(0x66));
        assert_eq!(mem.read_u64(0xc000_2000), Ok(0x66));
    }

    #[test]
    fn sv39_misaligned_superpage_faults() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // 2 MiB leaf with PPN low 9 bits set (PPN 1): fault.
        mem.inner()
            .write_u64(0x8000, pte(1, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U))
            .unwrap();
        assert_eq!(
            mem.read_u64(0x8000_1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x8000_1000))
        );
        assert_eq!(
            mem.write_u64(0x8000_1000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x8000_1000))
        );
        // 1 GiB leaf with PPN low 18 bits set (PPN 0x200): fault.
        mem.inner()
            .write_u64(0x3018, pte(0x200, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U))
            .unwrap();
        assert_eq!(
            mem.read_u64(0xc000_2000),
            Err(Trap::new(TrapKind::LoadPageFault, 0xc000_2000))
        );
    }

    #[test]
    fn sv39_permission_faults() {
        let mut mem = sv39_setup();
        // U-mode.
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // Fetch from a no-X page faults as an instruction page fault.
        assert_eq!(
            mem.fetch_u16(0x2000),
            Err(Trap::new(TrapKind::InstructionPageFault, 0x2000))
        );
        // ...but fetch from an X page works.
        assert_eq!(mem.fetch_u16(0x1000), Ok(0));
        // Store to a no-W page faults.
        assert_eq!(
            mem.write_u64(0x3000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x3000))
        );
        // U-mode load from a no-U page faults.
        assert_eq!(
            mem.read_u64(0x5000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x5000))
        );
        // Load from an X-only page faults without MXR...
        assert_eq!(
            mem.read_u64(0x4000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x4000))
        );
        // ...and succeeds with MXR.
        mem.set_vm_state(sv39_satp(), 0, false, true);
        assert_eq!(mem.read_u64(0x4000), Ok(0));
        // S-mode, no SUM: load/store from a U page fault...
        mem.set_vm_state(sv39_satp(), 1, false, false);
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x1000))
        );
        assert_eq!(
            mem.write_u64(0x1000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x1000))
        );
        // ...but with SUM they succeed...
        mem.set_vm_state(sv39_satp(), 1, true, false);
        assert_eq!(mem.write_u64(0x1000, 0x77), Ok(()));
        assert_eq!(mem.read_u64(0x1000), Ok(0x77));
        // ...while an S-mode fetch from a U page faults even with SUM.
        assert_eq!(
            mem.fetch_u16(0x1000),
            Err(Trap::new(TrapKind::InstructionPageFault, 0x1000))
        );
    }

    #[test]
    fn sv39_ad_bits_written_back() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // L0[1] (VA 0x1000) starts with A=D=0.
        let pte_addr = 0x5008;
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f));
        // A load sets A, not D.
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f | 0x40));
        // A store sets D too.
        assert_eq!(mem.write_u64(0x1000, 1), Ok(()));
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f | 0x40 | 0x80));
    }

    #[test]
    fn sv39_invalid_pte_forms_fault() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // W=1 but R=0 is a reserved PTE: fault.
        mem.inner()
            .write_u64(0x5008, pte(1, PTE_V | PTE_W))
            .unwrap();
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x1000))
        );
        // A non-leaf PTE at level 0 (R=W=X=0, V=1): fault.
        mem.inner().write_u64(0x5008, pte(1, PTE_V)).unwrap();
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x1000))
        );
        // A PTE read that faults (root PPN outside physical memory)
        // becomes an access fault with tval = the VA.
        mem.set_vm_state((8u64 << 60) | 0x100, 0, false, false);
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
    }

    #[test]
    fn sv39_noncanonical_va_faults() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // Bit 39 set but bit 38 clear: not a canonical Sv39 address.
        assert_eq!(
            mem.read_u64(0x0000_0080_0000_0000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x0000_0080_0000_0000))
        );
        // A canonical high VA (sign-extended) walks normally and
        // faults on the unmapped root entry instead.
        assert_eq!(
            mem.read_u64(0xffff_ffff_8000_0000),
            Err(Trap::new(TrapKind::LoadPageFault, 0xffff_ffff_8000_0000))
        );
    }

    #[test]
    fn sv39_misaligned_va_reports_va_tval() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // Misaligned through a mapped VA: tval is the VA, not the PA.
        assert_eq!(
            mem.read_u32(0x4000_0002),
            Err(Trap::new(TrapKind::LoadAddressMisaligned, 0x4000_0002))
        );
        assert_eq!(
            mem.write_u64(0x4000_0004, 1),
            Err(Trap::new(TrapKind::StoreAddressMisaligned, 0x4000_0004))
        );
    }

    // ------------------------------------------------------------------
    // Round 2 (Linux hang, MMU-on): the real kernel's early page
    // tables, exactly as Linux 7.x builds them in setup_vm().
    //
    // The DTB is NOT read through the kernel-image mapping. It is
    // mapped with two 2 MiB PMD leaves in fixmap_pmd, at
    // fix_fdt_va = __fix_to_virt(FIX_FDT), and used as
    // dtb_early_va = fix_fdt_va + (dtb_pa & (PMD_SIZE - 1))
    // (arch/riscv/mm/init.c: create_fdt_early_page_table).
    // For 64-bit Sv39 (see arch/riscv/include/asm/pgtable.h):
    //   MAX_FDT_SIZE = PMD_SIZE, FIX_FDT_SIZE = 4 MiB,
    //   FIX_FDT = 1024, FIXADDR_TOP = PCI_IO_START,
    //   FIXADDR_SIZE = 6 MiB, VMEMMAP_SIZE = 4 GiB
    //   (VA_BITS 39, STRUCT_PAGE_MAX_SHIFT 6).
    // With dtb_pa = 0x87f00000 this gives
    //   fix_fdt_va   = 0xffffffee7ec00000 (vpn2 441, vpn1 502)
    //   dtb_early_va = 0xffffffee7ed00000 (vpn2 441, vpn1 502, vpn0 256)
    // i.e. a DIFFERENT PGD entry (441) from the kernel image (510),
    // reached PGD -> fixmap_pmd -> 2 MiB PMD leaf (PAGE_KERNEL).
    // The repro's phase 2 only ever exercised a 2 MiB leaf under
    // PGD 510, so this test pins the fixmap shape the real kernel
    // actually uses.
    // ------------------------------------------------------------------

    const FIX_FDT_VA: u64 = 0xffff_ffee_7ec0_0000;
    const DTB_EARLY_VA: u64 = 0xffff_ffee_7ed0_0000;
    const DTB_PA: u64 = 0x87f0_0000;
    const RAM_BASE: u64 = 0x8000_0000;

    /// 128 MiB RAM at 0x80000000 holding the kernel's early page
    /// tables (PGD @0x81000000, kernel PMD @0x81001000, fixmap_pmd
    /// @0x81002000, fixmap_pte @0x81003000) and a DTB at 0x87f00000.
    fn kernel_early_tables() -> Sv39Memory<FlatMemory> {
        let mut phys = FlatMemory::new(RAM_BASE, 0x800_0000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        // DTB: magic + bootargs string at the same offset the real
        // DTB uses (bootargs ptr 0x87f000b0).
        assert!(phys.write_bytes(DTB_PA, &[0xd0, 0x0d, 0xfe, 0xed]));
        assert!(phys.write_bytes(DTB_PA + 0xb0, b"console=ttyS0 root=/dev/vda rw\0"));
        // Kernel image marker at the image start.
        assert!(phys.write_bytes(0x8020_0000, &[0x11, 0x22, 0x33, 0x44]));
        // PGD: [510] -> kernel PMD, [441] -> fixmap_pmd (V-only).
        w(&mut phys, 0x8100_0000 + 510 * 8, pte(0x81001, PTE_V));
        w(&mut phys, 0x8100_0000 + 441 * 8, pte(0x81002, PTE_V));
        // Kernel PMD: [0] 2 MiB leaf -> 0x80200000, PAGE_KERNEL_EXEC.
        w(
            &mut phys,
            0x8100_1000,
            pte(0x80200, PTE_V | PTE_R | PTE_W | PTE_X | 0x20 | 0x40 | 0x80),
        );
        // fixmap_pmd: [501] -> fixmap_pte (V-only pointer),
        // [502] 2 MiB leaf -> 0x87e00000, [503] 2 MiB leaf ->
        // 0x88000000, both PAGE_KERNEL (V|R|W|G|A|D).
        w(&mut phys, 0x8100_2000 + 501 * 8, pte(0x81003, PTE_V));
        w(
            &mut phys,
            0x8100_2000 + 502 * 8,
            pte(0x87e00, PTE_V | PTE_R | PTE_W | 0x20 | 0x40 | 0x80),
        );
        w(
            &mut phys,
            0x8100_2000 + 503 * 8,
            pte(0x88000, PTE_V | PTE_R | PTE_W | 0x20 | 0x40 | 0x80),
        );
        Sv39Memory::new(phys)
    }

    #[test]
    fn sv39_kernel_fixmap_dtb_read() {
        let mut mem = kernel_early_tables();
        mem.set_vm_state((8u64 << 60) | (0x81000), 1, false, false); // S-mode
                                                                     // The DTB magic through the fixmap address.
        assert_eq!(mem.read_u8(DTB_EARLY_VA), Ok(0xd0));
        assert_eq!(mem.read_u8(DTB_EARLY_VA + 1), Ok(0x0d));
        assert_eq!(mem.read_u8(DTB_EARLY_VA + 2), Ok(0xfe));
        assert_eq!(mem.read_u8(DTB_EARLY_VA + 3), Ok(0xed));
        // The bootargs string at DTB offset 0xb0, NUL-terminated.
        let mut got = [0u8; 30];
        for (i, b) in got.iter_mut().enumerate() {
            *b = mem.read_u8(DTB_EARLY_VA + 0xb0 + i as u64).unwrap();
        }
        assert_eq!(&got, b"console=ttyS0 root=/dev/vda rw");
        assert_eq!(mem.read_u8(DTB_EARLY_VA + 0xb0 + 30), Ok(0));
        // The fixmap base itself is a different 2 MiB page
        // (0x87e00000, all zero) — the offset math is not aliased.
        assert_eq!(mem.read_u8(FIX_FDT_VA), Ok(0));
        // The kernel image mapping next to it still works (the
        // marker is in the first 2 MiB chunk, PMD[0]).
        assert_eq!(mem.read_u32(0xffff_ffff_8000_0000), Ok(0x4433_2211));
    }
}
