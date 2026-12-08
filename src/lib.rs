//! `rv-core` — the RV64 CPU core for `rv64-emu`.
//!
//! Pure Rust, zero dependencies. Round 1 implemented RV64I and Zicsr;
//! Round 3 adds the M and A extensions and RVC (compressed
//! instructions); Round 4a adds the F extension (single-precision
//! floating point): a table-driven decoder ([`decode`], plus
//! [`expand_compressed`] for 16-bit instructions), the CSR file
//! ([`CsrFile`]), a flat identity-mapped memory bus ([`FlatMemory`]),
//! and the CPU itself ([`Cpu`]).
//!
//! The core is seeded from the proven `rv64emu` core
//! (`riscv-emulator-android/crates/rv64emu/`), which booted a real
//! Debian kernel and had 17 CPU bugs found and fixed in the process.
//! The fixes that apply here are carried over (see the module docs in
//! `csr.rs` and `decode.rs`); F/D slot into the same decoder and
//! executor in Round 4. One deliberate difference: MULH/MULHSU use
//! architecturally correct signed semantics — the proven core
//! zero-extended both operands (MULHU semantics for both); see
//! `ROUNDLOG.md`.

pub mod cpu;
pub mod csr;
pub mod decode;
pub mod mmu;

pub use cpu::{Cpu, PrivilegeMode, RunOutcome, StepOutcome};
pub use csr::{
    CsrFile, CSR_CYCLE, CSR_FCSR, CSR_FFLAGS, CSR_FRM, CSR_INSTRET, CSR_MCAUSE, CSR_MEDELEG,
    CSR_MEPC, CSR_MIDELEG, CSR_MIE, CSR_MIP, CSR_MISA, CSR_MSCRATCH, CSR_MSTATUS, CSR_MTVAL,
    CSR_MTVEC, CSR_SATP, CSR_SCAUSE, CSR_SEPC, CSR_SIE, CSR_SIP, CSR_SSCRATCH, CSR_SSTATUS,
    CSR_STVAL, CSR_STVEC, CSR_TIME, MEDELEG_HANDOFF, MIDELEG_HANDOFF, MIP_MEIP, MIP_MSIP, MIP_MTIP,
    MIP_SEIP, MIP_SSIP, MIP_STIP, MSTATUS_FS_DIRTY, MSTATUS_FS_MASK, MSTATUS_FS_OFF,
    MSTATUS_FS_SHIFT, MSTATUS_MIE, MSTATUS_MPIE, MSTATUS_MPP_MASK, MSTATUS_MPP_SHIFT, MSTATUS_MXR,
    MSTATUS_SIE, MSTATUS_SPIE, MSTATUS_SPP_SHIFT, MSTATUS_SUM, SSTATUS_MASK,
};
pub use decode::{
    decode, expand_compressed, extract_fields, sext, sext32, CsrOp, CsrSrc, Fields, Instruction,
};
pub use mmu::{amo_apply32, amo_apply64, AmoOp, FlatMemory, MemoryBus, Perms, Sv39Memory, Trap, TrapKind};
