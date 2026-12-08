//! CSR file + Zicsr register behaviour.
//!
//! Ported from the proven `rv64emu` core's `csr_read` / `csr_write`
//! (`riscv-emulator-android/crates/rv64emu/src/cpu.rs`), including the
//! fixes the Debian kernel boot forced:
//!
//! * `satp` is WARL: only Bare (mode 0) and Sv39 (mode 8) are accepted.
//!   A write with an unsupported mode is ignored, so a kernel probing
//!   Sv57/Sv48 reads back the old mode and falls back. (Without this the
//!   kernel enabled Sv57 and faulted on its first virtual fetch.)
//! * `sstatus` is a masked view of `mstatus` (`SSTATUS_MASK`); `sie` /
//!   `sip` are masked views of `mie` / `mip`.
//! * `fcsr` is the packed view of `fflags` + `frm`.
//! * `misa`, `mhartid`, `mvendorid`, `marchid`, `mimpid` ignore writes.
//! * `cycle` / `time` / `instret` read the live counters, never the array.
//!
//! Full trap delegation (`medeleg` / `mideleg` consulted by the trap
//! handler) and Sv39 behaviour land in Round 6; the registers exist and
//! store values sanely now.

// CSR addresses.
pub const CSR_FFLAGS: u16 = 0x001;
pub const CSR_FRM: u16 = 0x002;
pub const CSR_FCSR: u16 = 0x003;
pub const CSR_SSTATUS: u16 = 0x100;
pub const CSR_SIE: u16 = 0x104;
pub const CSR_STVEC: u16 = 0x105;
pub const CSR_SCOUNTEREN: u16 = 0x106;
pub const CSR_SSCRATCH: u16 = 0x140;
pub const CSR_SEPC: u16 = 0x141;
pub const CSR_SCAUSE: u16 = 0x142;
pub const CSR_STVAL: u16 = 0x143;
pub const CSR_SIP: u16 = 0x144;
pub const CSR_SATP: u16 = 0x180;
pub const CSR_MSTATUS: u16 = 0x300;
pub const CSR_MISA: u16 = 0x301;
pub const CSR_MEDELEG: u16 = 0x302;
pub const CSR_MIDELEG: u16 = 0x303;
pub const CSR_MIE: u16 = 0x304;
pub const CSR_MTVEC: u16 = 0x305;
pub const CSR_MCOUNTEREN: u16 = 0x306;
pub const CSR_MSCRATCH: u16 = 0x340;
pub const CSR_MEPC: u16 = 0x341;
pub const CSR_MCAUSE: u16 = 0x342;
pub const CSR_MTVAL: u16 = 0x343;
pub const CSR_MIP: u16 = 0x344;
pub const CSR_MVENDORID: u16 = 0xf11;
pub const CSR_MARCHID: u16 = 0xf12;
pub const CSR_MIMPID: u16 = 0xf13;
pub const CSR_MHARTID: u16 = 0xf14;
pub const CSR_CYCLE: u16 = 0xc00;
pub const CSR_TIME: u16 = 0xc01;
pub const CSR_INSTRET: u16 = 0xc02;

/// OpenSBI-style delegation handoff values (proven core, README fix
/// #15): the relocate trampoline's expected page fault must trap to S
/// (stvec), not to M (mtvec=0). `medeleg` 0xb159 delegates exceptions
/// 0, 3, 4, 6, 8, 12, 13, 15 (instr-misaligned, breakpoint,
/// load-misaligned, store-misaligned, ecall-U, instr/load/store page
/// fault); `mideleg` delegates interrupts 1, 5, 9 (SSI, STI, SEI).
/// Bits 4 and 6 (load/store address misaligned) are delegated on
/// purpose: real OpenSBI leaves them clear (0xb109) but emulates
/// misaligned loads and stores in M-mode itself; this emulator has
/// no M-mode misaligned emulation, so a misaligned access in S
/// would trap to M with mtvec=0 and kill the guest (Linux 7.4.0-rc6
/// faulted exactly this way at 1.299B instructions, pc=0 — first a
/// misaligned store, then, after bit 6 was delegated, a misaligned
/// load from the same unaligned-access probe). The S-mode OS has
/// misaligned-access handlers (CONFIG_RISCV_SCALAR_MISALIGNED), so
/// delegating bits 4 and 6 hands the access to the OS instead.
/// Note EcallS (9) and EcallM (11) are deliberately NOT delegated:
/// SBI calls must reach M-mode firmware.
pub const MEDELEG_HANDOFF: u64 = 0xb159;
pub const MIDELEG_HANDOFF: u64 = 0x222;
/// (counters 0xc00..0xcff, M-mode ID registers 0xf11..0xf14, ...);
/// the CPU faults a write attempt to any of them (see `execute_csr`).
/// CSRRW/CSRRWI to them is an illegal instruction. CSRRS/CSRRC to
/// them is a plain read only when the source is zero.
//
// mstatus fields.
pub const MSTATUS_SIE: u64 = 1 << 1;
pub const MSTATUS_MIE: u64 = 1 << 3;
pub const MSTATUS_SPIE: u64 = 1 << 5;
pub const MSTATUS_MPIE: u64 = 1 << 7;
pub const MSTATUS_SPP_SHIFT: u64 = 8;
pub const MSTATUS_MPP_SHIFT: u64 = 11;
pub const MSTATUS_MPP_MASK: u64 = 0b11 << MSTATUS_MPP_SHIFT;
pub const MSTATUS_FS_SHIFT: u64 = 13;
pub const MSTATUS_FS_MASK: u64 = 0b11 << MSTATUS_FS_SHIFT;
pub const MSTATUS_FS_OFF: u64 = 0b00 << MSTATUS_FS_SHIFT;
pub const MSTATUS_FS_DIRTY: u64 = 0b11 << MSTATUS_FS_SHIFT;
pub const MSTATUS_SUM: u64 = 1 << 18;
pub const MSTATUS_MXR: u64 = 1 << 19;

/// The sstatus view of mstatus: SIE, SPIE, SPP, FS, XS, SUM, MXR, UXL, SD.
///
/// Bits: SIE 1, SPIE 5, SPP 8, FS 13-14, XS 15-16, SUM 18, MXR 19,
/// UXL 32-33, SD 63. The old value (0x8000_0000_0000_603f) was
/// wrong in both directions: it exposed MIE (bit 3) and the
/// reserved low bits, and it dropped SPP, SUM, MXR, XS and UXL.
/// That broke two things the RustOS kernel relies on: `csrs
/// sstatus, SUM` never set SUM, so its userspace loader faulted
/// on the first copy into a U-page; and `csrr sstatus` never
/// showed SPP, so its trap entry took every S-mode fault down
/// the U-mode path (sp = kernel_sp of the zeroed boot frame = 0)
/// and looped in the handler prologue forever.
pub const SSTATUS_MASK: u64 = 0x8000_0003_000D_E122;

// mip/mie interrupt bits.
pub const MIP_SSIP: u64 = 1 << 1;
pub const MIP_MSIP: u64 = 1 << 3;
pub const MIP_STIP: u64 = 1 << 5;
pub const MIP_MTIP: u64 = 1 << 7;
pub const MIP_SEIP: u64 = 1 << 9;
pub const MIP_MEIP: u64 = 1 << 11;

/// The 4096-entry CSR file. Most entries are plain storage; the
/// masked / WARL / read-only behaviour lives in [`CsrFile::read`] and
/// [`CsrFile::write`].
#[derive(Debug, Clone)]
pub struct CsrFile {
    regs: [u64; 4096],
}

impl Default for CsrFile {
    fn default() -> Self {
        Self::new()
    }
}

impl CsrFile {
    pub fn new() -> Self {
        Self { regs: [0; 4096] }
    }

    /// Read a CSR. `cycles`, `instret`, and `time` are the live counters
    /// (the CPU passes its own cycle count as `time` — and the CLINT
    /// ticks `mtime` 1:1 with cycles, so `time` == `mtime`, which is
    /// what a guest needs to arm SBI timer deadlines against).
    pub fn read(&self, csr: u16, cycles: u64, instret: u64, time: u64) -> u64 {
        match csr {
            CSR_SSTATUS => self.regs[CSR_MSTATUS as usize] & SSTATUS_MASK,
            CSR_SIE => self.regs[CSR_MIE as usize] & (MIP_SSIP | MIP_STIP | MIP_SEIP),
            CSR_SIP => {
                // SSIP is writable; STIP/SEIP are read-only mirrors of MIP.
                let sip_w = self.regs[CSR_SIP as usize] & MIP_SSIP;
                sip_w | (self.regs[CSR_MIP as usize] & (MIP_STIP | MIP_SEIP))
            }
            CSR_CYCLE => cycles,
            CSR_TIME => time,
            CSR_INSTRET => instret,
            CSR_FCSR => {
                ((self.regs[CSR_FRM as usize] & 0x7) << 5) | (self.regs[CSR_FFLAGS as usize] & 0x1f)
            }
            _ => self.regs[csr as usize],
        }
    }

    /// Write a CSR, applying the read/write masking above.
    pub fn write(&mut self, csr: u16, value: u64) {
        match csr {
            CSR_SSTATUS => {
                let cur = self.regs[CSR_MSTATUS as usize];
                self.regs[CSR_MSTATUS as usize] = (cur & !SSTATUS_MASK) | (value & SSTATUS_MASK);
            }
            CSR_SIE => {
                let cur = self.regs[CSR_MIE as usize];
                self.regs[CSR_MIE as usize] = (cur & !(MIP_SSIP | MIP_STIP | MIP_SEIP))
                    | (value & (MIP_SSIP | MIP_STIP | MIP_SEIP));
            }
            CSR_SIP => {
                self.regs[CSR_SIP as usize] = value & MIP_SSIP;
            }
            CSR_FCSR => {
                self.regs[CSR_FFLAGS as usize] = value & 0x1f;
                self.regs[CSR_FRM as usize] = (value >> 5) & 0x7;
            }
            CSR_FFLAGS => self.regs[CSR_FFLAGS as usize] = value & 0x1f,
            CSR_FRM => self.regs[CSR_FRM as usize] = value & 0x7,
            CSR_SATP => {
                // WARL: only Bare (0) and Sv39 (8). See the module docs.
                let mode = (value >> 60) & 0xf;
                if mode == 0 || mode == 8 {
                    self.regs[CSR_SATP as usize] = value;
                }
            }
            // Read-only in practice: writes are ignored, not faults.
            CSR_MISA | CSR_MHARTID | CSR_MVENDORID | CSR_MARCHID | CSR_MIMPID => {}
            // Counters read the live values; writes to the array would be
            // invisible, so ignore them outright.
            CSR_CYCLE | CSR_TIME | CSR_INSTRET => {}
            _ => self.regs[csr as usize] = value,
        }
    }

    /// Set medeleg/mideleg to the OpenSBI-style handoff values
    /// ([`MEDELEG_HANDOFF`] / [`MIDELEG_HANDOFF`]). Applied by the
    /// machine-mode firmware handoff (Round 6b's boot code) — NOT at
    /// reset: a reset CPU leaves both at 0 (every trap to M), which
    /// is what the user-mode emulator relies on (it has no S-mode
    /// handler, so a delegated ECALL-U would strand it in S-mode).
    pub fn apply_handoff_delegation(&mut self) {
        self.regs[CSR_MEDELEG as usize] = MEDELEG_HANDOFF;
        self.regs[CSR_MIDELEG as usize] = MIDELEG_HANDOFF;
    }

    /// Mark the FS field Dirty (an FP instruction touched FP state).
    pub fn set_fs_dirty(&mut self) {
        let cur = self.regs[CSR_MSTATUS as usize];
        self.regs[CSR_MSTATUS as usize] = (cur & !MSTATUS_FS_MASK) | MSTATUS_FS_DIRTY;
    }

    /// Raw array read, for tests and for code that needs the stored value
    /// rather than the masked view (e.g. `mstatus` itself).
    pub fn raw(&self, csr: u16) -> u64 {
        self.regs[csr as usize]
    }

    /// Raw array write, for CPU reset / handoff setup only.
    pub fn raw_write(&mut self, csr: u16, value: u64) {
        self.regs[csr as usize] = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sstatus_is_masked_view_of_mstatus() {
        let mut csrs = CsrFile::new();
        csrs.raw_write(CSR_MSTATUS, u64::MAX);
        assert_eq!(csrs.read(CSR_SSTATUS, 0, 0, 0), SSTATUS_MASK);
        // Writing sstatus only touches the S bits; M-only bits stay.
        csrs.raw_write(CSR_MSTATUS, 0);
        csrs.write(CSR_SSTATUS, u64::MAX);
        assert_eq!(csrs.raw(CSR_MSTATUS), SSTATUS_MASK);
        csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        csrs.write(CSR_SSTATUS, u64::MAX);
        assert_eq!(csrs.raw(CSR_MSTATUS), MSTATUS_MIE | SSTATUS_MASK);
        // Writing sstatus must not touch the M-only bits.
        csrs.raw_write(CSR_MSTATUS, 0);
        csrs.write(CSR_SSTATUS, 1 << 7); // MPIE is not in sstatus
        assert_eq!(csrs.raw(CSR_MSTATUS), 0);
        // SUM (bit 18) and SPP (bit 8) round-trip through sstatus:
        // the RustOS boot sets SUM this way before loading
        // userspace, and its trap entry reads SPP this way to
        // tell S-mode traps from U-mode ones. The old mask
        // dropped both, which stalled the RustOS boot in a
        // trap-entry loop.
        csrs.raw_write(CSR_MSTATUS, 0);
        csrs.write(CSR_SSTATUS, MSTATUS_SUM | (1 << 8));
        assert_eq!(csrs.raw(CSR_MSTATUS), MSTATUS_SUM | (1 << 8));
        assert_eq!(csrs.read(CSR_SSTATUS, 0, 0, 0), MSTATUS_SUM | (1 << 8));
        // MIE (bit 3) is M-only: not visible in sstatus, and not
        // settable through it (the old mask wrongly included it).
        csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        assert_eq!(csrs.read(CSR_SSTATUS, 0, 0, 0) & MSTATUS_MIE, 0);
        csrs.raw_write(CSR_MSTATUS, 0);
        csrs.write(CSR_SSTATUS, MSTATUS_MIE);
        assert_eq!(csrs.raw(CSR_MSTATUS), 0);
    }

    #[test]
    fn sie_and_sip_masks() {
        let mut csrs = CsrFile::new();
        csrs.raw_write(CSR_MIE, u64::MAX);
        assert_eq!(csrs.read(CSR_SIE, 0, 0, 0), MIP_SSIP | MIP_STIP | MIP_SEIP);
        // Writing sie only touches the S bits.
        csrs.raw_write(CSR_MIE, 0);
        csrs.write(CSR_SIE, u64::MAX);
        assert_eq!(csrs.raw(CSR_MIE), MIP_SSIP | MIP_STIP | MIP_SEIP);
        // M-only bits survive a sie write.
        csrs.raw_write(CSR_MIE, MIP_MSIP | MIP_MTIP | MIP_MEIP);
        csrs.write(CSR_SIE, u64::MAX);
        assert_eq!(
            csrs.raw(CSR_MIE),
            MIP_MSIP | MIP_MTIP | MIP_MEIP | MIP_SSIP | MIP_STIP | MIP_SEIP
        );
        // SIP: only SSIP is stored; STIP/SEIP mirror MIP.
        csrs.raw_write(CSR_MIP, MIP_STIP | MIP_SEIP);
        csrs.write(CSR_SIP, u64::MAX);
        assert_eq!(csrs.raw(CSR_SIP), MIP_SSIP);
        assert_eq!(csrs.read(CSR_SIP, 0, 0, 0), MIP_SSIP | MIP_STIP | MIP_SEIP);
    }

    #[test]
    fn satp_warl_rejects_unsupported_modes() {
        let mut csrs = CsrFile::new();
        // Sv39 accepted.
        csrs.write(CSR_SATP, (8u64 << 60) | 0x1234);
        assert_eq!(csrs.raw(CSR_SATP), (8u64 << 60) | 0x1234);
        // Sv48 (mode 9) and Sv57 (mode 10) ignored — old value stays.
        csrs.write(CSR_SATP, 9u64 << 60);
        assert_eq!(csrs.raw(CSR_SATP), (8u64 << 60) | 0x1234);
        csrs.write(CSR_SATP, 10u64 << 60);
        assert_eq!(csrs.raw(CSR_SATP), (8u64 << 60) | 0x1234);
        // Bare accepted.
        csrs.write(CSR_SATP, 0);
        assert_eq!(csrs.raw(CSR_SATP), 0);
    }

    #[test]
    fn fcsr_splits_fflags_and_frm() {
        let mut csrs = CsrFile::new();
        csrs.write(CSR_FCSR, 0b101_10011);
        assert_eq!(csrs.raw(CSR_FFLAGS), 0b10011);
        assert_eq!(csrs.raw(CSR_FRM), 0b101);
        assert_eq!(csrs.read(CSR_FCSR, 0, 0, 0), 0b101_10011);
        // Masks: only 5 fflags bits and 3 frm bits survive.
        csrs.write(CSR_FFLAGS, u64::MAX);
        assert_eq!(csrs.raw(CSR_FFLAGS), 0x1f);
        csrs.write(CSR_FRM, u64::MAX);
        assert_eq!(csrs.raw(CSR_FRM), 0x7);
    }

    #[test]
    fn read_only_csrs_ignore_writes() {
        let mut csrs = CsrFile::new();
        csrs.raw_write(CSR_MISA, 0xdead);
        csrs.write(CSR_MISA, 0);
        assert_eq!(csrs.raw(CSR_MISA), 0xdead);
        csrs.raw_write(CSR_MHARTID, 3);
        csrs.write(CSR_MHARTID, 9);
        assert_eq!(csrs.raw(CSR_MHARTID), 3);
    }

    #[test]
    fn counters_read_live_values() {
        let csrs = CsrFile::new();
        assert_eq!(csrs.read(CSR_CYCLE, 111, 222, 333), 111);
        assert_eq!(csrs.read(CSR_TIME, 111, 222, 333), 333);
        assert_eq!(csrs.read(CSR_INSTRET, 111, 222, 333), 222);
    }

    #[test]
    fn fs_dirty_sets_mstatus_fs() {
        let mut csrs = CsrFile::new();
        csrs.set_fs_dirty();
        assert_eq!(csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK, MSTATUS_FS_DIRTY);
    }

    #[test]
    fn handoff_delegation_sets_opensbi_values() {
        // Reset leaves both at 0 (all traps to M).
        let mut csrs = CsrFile::new();
        assert_eq!(csrs.raw(CSR_MEDELEG), 0);
        assert_eq!(csrs.raw(CSR_MIDELEG), 0);
        csrs.apply_handoff_delegation();
        assert_eq!(csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(csrs.raw(CSR_MIDELEG), 0x222);
    }
}
