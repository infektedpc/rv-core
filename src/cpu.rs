//! RV64IMAFD CPU: architectural state and execution.
//!
//! Ported from the proven `rv64emu` core
//! (`riscv-emulator-android/crates/rv64emu/src/cpu.rs`), RV64IMAFD +
//! Zicsr. The D port carries the same fixes Round 4a made to the F
//! port: the FMA opcode mapping (0x47 negates c, 0x4b negates a, 0x4f
//! negates both — the proven core negated the wrong operand and read
//! fmt off the opcode), rm-aware conversions (the proven core always
//! truncated), live fflags, and bit-op FSGNJ (the proven core used
//! float arithmetic). FMV.D.X does not exist — the proven core's
//! 0x79 arm is deliberately NOT ported.
//!
//! Pure semantics: [`Cpu::step`] returns a [`StepOutcome`]; no I/O
//! happens inside instruction handlers. Traps are *taken* (Round 6a):
//! a synchronous exception writes `*epc` / `*cause` / `*tval`, saves
//! the interrupted privilege in MPP/SPP, and jumps to `*tvec` (direct
//! for exceptions, vectored for interrupts); `medeleg` / `mideleg`
//! delegate to S-mode when the current privilege is below the target.
//! Interrupts are checked at instruction boundaries, in the spec
//! priority order. Sv39 translation lives in the bus
//! ([`Sv39Memory`](crate::mmu::Sv39Memory)); the CPU pushes
//! satp/privilege/SUM/MXR into it at the top of every step.
//
//! Compressed instructions (RVC) fetch in 16-bit halves: IALIGN=16,
//! so any 2-byte-aligned pc is a valid fetch address and a 32-bit
//! instruction may start on a 2-byte boundary. A compressed
//! instruction expands to its 32-bit equivalent (`decode::
//! expand_compressed`) and executes with a 2-byte fall-through.

use crate::csr::{
    CsrFile, CSR_FCSR, CSR_FFLAGS, CSR_FRM, CSR_MCAUSE, CSR_MEDELEG, CSR_MEPC, CSR_MIDELEG,
    CSR_MIE, CSR_MIP, CSR_MISA, CSR_MSTATUS, CSR_MTVAL, CSR_MTVEC, CSR_SATP, CSR_SCAUSE, CSR_SEPC,
    CSR_SIP, CSR_STVAL, CSR_STVEC, MIP_MEIP, MIP_MSIP, MIP_MTIP, MIP_SEIP, MIP_SSIP, MIP_STIP,
    MSTATUS_MIE, MSTATUS_MPIE, MSTATUS_MPP_MASK, MSTATUS_MPP_SHIFT, MSTATUS_MXR, MSTATUS_SIE,
    MSTATUS_SPIE, MSTATUS_SPP_SHIFT, MSTATUS_SUM,
};
use crate::decode::{decode, expand_compressed, CsrOp, CsrSrc, Instruction};
use crate::mmu::{MemoryBus, Trap, TrapKind};

/// Privilege modes (WARL encoding: U=0, S=1, M=3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PrivilegeMode {
    User = 0,
    Supervisor = 1,
    Machine = 3,
}

/// Outcome of a single [`Cpu::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// One instruction executed.
    Ran,
    /// A synchronous exception was raised and taken: `*epc` /
    /// `*cause` / `*tval` are written and `pc` is now the handler
    /// (`*tvec`). The faulting instruction did not retire.
    Trapped(Trap),
    /// ECALL executed and taken as a trap (like any other exception:
    /// `*epc` is the ECALL's own address, `*cause` is 8/9/11 by mode,
    /// `*tval` is 0, `pc` is now the handler). The ECALL retired.
    Ecall(TrapKind),
    /// EBREAK executed and taken as a trap (`*cause` 3, `*tval` the
    /// EBREAK's address, `pc` now the handler). The EBREAK retired.
    Ebreak,
    /// An interrupt was taken at this instruction boundary: `*epc` is
    /// the next instruction to execute, `*cause` is the interrupt
    /// code (interrupt bit clear here; bit 63 set in the CSR), `pc`
    /// is now the handler. No instruction retired.
    Interrupt(u64),
    /// The CPU is asleep in WFI: no enabled pending interrupt has
    /// arrived, so no instruction executed or retired.
    Waiting,
    /// The CPU is halted; `step()` is a no-op.
    Halted,
}

/// Outcome of [`Cpu::run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunOutcome {
    /// Ran the requested number of steps.
    Completed,
    /// Stopped on a trap (already taken: `pc` is the handler).
    Trapped(Trap),
    /// Stopped on an ECALL (already taken as a trap).
    Ecall(TrapKind),
    /// Stopped on an EBREAK (already taken as a trap).
    Ebreak,
    /// Stopped on a taken interrupt.
    Interrupted(u64),
    /// Stopped because the CPU fell asleep in WFI.
    Waiting,
    /// The CPU halted.
    Halted,
}

/// Result of executing one decoded instruction.
enum ExecResult {
    /// Continue at this PC.
    Next(u64),
    /// ECALL from the current privilege mode.
    Ecall(TrapKind),
    /// EBREAK.
    Ebreak,
}

pub struct Cpu<B: MemoryBus> {
    /// Integer registers; x0 is hardwired to 0 (see [`Cpu::set_reg`]).
    pub regs: [u64; 32],
    /// Floating-point registers, raw bits. f32 values are NaN-boxed
    /// (see [`Cpu::set_f32`]); f64 values are stored raw
    /// (see [`Cpu::set_f64`]).
    pub fregs: [u64; 32],
    pub pc: u64,
    pub privilege: PrivilegeMode,
    /// This hart's id (0 for a single-hart CPU; the system runner
    /// sets it per hart). It names this CPU in the shared bus's
    /// LR/SC reservation registry and in SBI calls (TIME/IPI/HSM),
    /// and it is what `mhartid` reads. `Cpu::new` leaves it 0.
    pub hart_id: usize,
    /// LR/SC reservation address (used in Round 3; present now).
    pub reservation: Option<u64>,
    pub csrs: CsrFile,
    pub bus: B,
    pub cycles: u64,
    pub instret: u64,
    pub halted: bool,
    /// Set by WFI: the CPU is asleep until an enabled pending
    /// interrupt arrives (see [`Cpu::step`]).
    pub wfi: bool,
}

impl<B: MemoryBus> Cpu<B> {
    pub fn new(bus: B) -> Self {
        let mut csrs = CsrFile::new();
        // misa: MXL=2 (64-bit) | A | C | D | F | I | M | S | U.
        let misa: u64 = (2u64 << 62)
            | (1 << 0)
            | (1 << 2)
            | (1 << 3)
            | (1 << 5)
            | (1 << 8)
            | (1 << 12)
            | (1 << 18)
            | (1 << 20);
        csrs.raw_write(CSR_MISA, misa);
        Self {
            regs: [0; 32],
            fregs: [0; 32],
            pc: 0,
            privilege: PrivilegeMode::Machine,
            hart_id: 0,
            reservation: None,
            csrs,
            bus,
            cycles: 0,
            instret: 0,
            halted: false,
            wfi: false,
        }
    }

    /// Read an integer register (x0 reads 0).
    pub fn reg(&self, i: usize) -> u64 {
        if i == 0 {
            0
        } else {
            self.regs[i]
        }
    }

    /// Write an integer register (writes to x0 are ignored).
    pub fn set_reg(&mut self, i: usize, value: u64) {
        if i != 0 {
            self.regs[i] = value;
        }
    }

    /// The packed `fcsr` view (fflags + frm).
    pub fn fcsr(&self) -> u64 {
        self.csrs
            .read(CSR_FCSR, self.cycles, self.instret, self.cycles)
    }

    /// Read an FP register as f32 (low 32 bits; NaN-boxing is ignored on read).
    pub fn f32_of(&self, i: usize) -> f32 {
        f32::from_bits(self.fregs[i] as u32)
    }

    /// Read an FP register as f64 (raw bits).
    pub fn f64_of(&self, i: usize) -> f64 {
        f64::from_bits(self.fregs[i])
    }

    /// Store an f32, NaN-boxed: upper 32 bits all 1s. This is the
    /// proven core's exact convention — a canonical NaN `0x7fc00000`
    /// boxes to `0xffff_ffff_7fc00000`.
    pub fn set_f32(&mut self, i: usize, value: f32) {
        self.fregs[i] = (value.to_bits() as u64) | 0xffff_ffff_0000_0000;
        self.csrs.set_fs_dirty();
    }

    /// Store an f64 (raw bits).
    pub fn set_f64(&mut self, i: usize, value: f64) {
        self.fregs[i] = value.to_bits();
        self.csrs.set_fs_dirty();
    }

    /// Execute one instruction (fetch, decode, execute), taking any
    /// trap or interrupt. Returns [`StepOutcome::Halted`] if the CPU
    /// is already halted.
    ///
    /// Fetch is in 16-bit halves: a halfword with low bits `!= 0b11`
    /// is a compressed instruction (expanded, executed with a 2-byte
    /// fall-through); otherwise the second half is fetched and the
    /// two halves form a 32-bit instruction. Any synchronous
    /// exception — fetch fault, illegal instruction, ECALL/EBREAK, or
    /// an execution trap — is *taken* (see [`Cpu::take_trap`):
    /// `*epc` / `*cause` / `*tval` written, `pc` redirected to
    /// `*tvec`) and clears the LR/SC reservation. A pending enabled
    /// interrupt is taken at the instruction boundary instead of
    /// executing (see [`Cpu::check_interrupts`]). While `wfi` is set
    /// the CPU sleeps: it returns [`StepOutcome::Waiting`] until an
    /// enabled pending interrupt arrives.
    pub fn step(&mut self) -> StepOutcome {
        if self.halted {
            return StepOutcome::Halted;
        }
        self.cycles = self.cycles.wrapping_add(1);
        // A translating bus (Sv39) needs this step's satp / privilege
        // / SUM / MXR before the first fetch.
        self.sync_vm_state();
        if self.wfi {
            // Wake on an enabled pending interrupt (mip & mie); if
            // none, stay asleep without executing (or retiring) an
            // instruction.
            if self.pending_enabled_interrupt() {
                self.wfi = false;
            } else {
                return StepOutcome::Waiting;
            }
        }
        if let Some(cause) = self.check_interrupts() {
            self.clear_reservation();
            return StepOutcome::Interrupt(cause);
        }
        let pc = self.pc;
        // IALIGN=16 with RVC: any 2-byte-aligned pc is a valid fetch
        // address; odd pcs still fault.
        if !pc.is_multiple_of(2) {
            self.clear_reservation();
            let trap = Trap::new(TrapKind::InstructionAddressMisaligned, pc);
            self.take_trap(trap, pc);
            return StepOutcome::Trapped(trap);
        }
        let outcome = self.step_inner(pc);
        if !matches!(outcome, StepOutcome::Ran) {
            self.clear_reservation();
        }
        outcome
    }

    fn step_inner(&mut self, pc: u64) -> StepOutcome {
        let lo = match self.bus.fetch_u16(pc) {
            Ok(half) => half,
            Err(trap) => {
                // The bus reports the right kind (an Sv39 fetch page
                // fault survives; see FlatMemory::fetch_u16).
                self.take_trap(trap, pc);
                return StepOutcome::Trapped(trap);
            }
        };
        let (instr, raw, len) = if lo & 0x3 != 0x3 {
            // Compressed instruction: expand to its 32-bit equivalent.
            // A reserved expansion traps with the halfword as tval.
            let Some(expanded) = expand_compressed(lo) else {
                let trap = Trap::new(TrapKind::IllegalInstruction, lo as u64);
                self.take_trap(trap, pc);
                return StepOutcome::Trapped(trap);
            };
            let instr = decode(expanded);
            if let Instruction::Illegal(_) = instr {
                let trap = Trap::new(TrapKind::IllegalInstruction, lo as u64);
                self.take_trap(trap, pc);
                return StepOutcome::Trapped(trap);
            }
            (instr, expanded, 2)
        } else {
            let hi = match self.bus.fetch_u16(pc.wrapping_add(2)) {
                Ok(half) => half,
                Err(trap) => {
                    self.take_trap(trap, pc);
                    return StepOutcome::Trapped(trap);
                }
            };
            let raw = (lo as u32) | ((hi as u32) << 16);
            (decode(raw), raw, 4)
        };
        match self.execute(instr, pc, raw, len) {
            Ok(ExecResult::Next(next_pc)) => {
                self.pc = next_pc;
                self.instret = self.instret.wrapping_add(1);
                StepOutcome::Ran
            }
            Ok(ExecResult::Ecall(kind)) => {
                // ECALL is a taken trap like any other: *epc is the
                // ECALL's own address (the handler advances it past
                // the instruction before returning), *tval is 0.
                self.instret = self.instret.wrapping_add(1);
                let trap = Trap::new(kind, 0);
                self.take_trap(trap, pc);
                StepOutcome::Ecall(kind)
            }
            Ok(ExecResult::Ebreak) => {
                self.instret = self.instret.wrapping_add(1);
                let trap = Trap::new(TrapKind::Breakpoint, pc);
                self.take_trap(trap, pc);
                StepOutcome::Ebreak
            }
            Err(trap) => {
                self.take_trap(trap, pc);
                StepOutcome::Trapped(trap)
            }
        }
    }

    /// Run up to `max_steps` instructions, stopping early on any
    /// trap, ECALL, EBREAK, interrupt, WFI sleep, or halt. Traps are
    /// already taken when the run stops, so the caller can inspect
    /// `*epc` / `*cause` / `*tval` and `pc` (the handler). A
    /// full-system loop that keeps executing through traps should
    /// call [`Cpu::step`] directly instead.
    pub fn run(&mut self, max_steps: u64) -> RunOutcome {
        for _ in 0..max_steps {
            match self.step() {
                StepOutcome::Ran => {}
                StepOutcome::Trapped(trap) => return RunOutcome::Trapped(trap),
                StepOutcome::Ecall(kind) => return RunOutcome::Ecall(kind),
                StepOutcome::Ebreak => return RunOutcome::Ebreak,
                StepOutcome::Interrupt(cause) => return RunOutcome::Interrupted(cause),
                StepOutcome::Waiting => return RunOutcome::Waiting,
                StepOutcome::Halted => return RunOutcome::Halted,
            }
        }
        RunOutcome::Completed
    }

    // ------------------------------------------------------------------
    // Traps and interrupts (Round 6a). Ported from the proven core's
    // `take_trap` / `take_interrupt` / `check_interrupts`, with two
    // deliberate fixes:
    // * Interrupts are taken when the current privilege is *below*
    //   the target's, regardless of the target's global enable bit
    //   (the proven core required MIE/SIE in S/U mode too). The
    //   spec rule: an interrupt is taken when its target privilege
    //   is above the current one, or equal to it with xIE set.
    // * SSIP written through `sip` feeds the pending set (see
    //   `effective_mip`); the proven core's check read raw MIP only,
    //   so an SSIP set via sip never fired.
    // ------------------------------------------------------------------

    /// Push the current satp / privilege / SUM / MXR into the bus so
    /// a translating bus (Sv39) sees this step's state.
    fn sync_vm_state(&mut self) {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        self.bus.set_vm_state(
            self.csrs.raw(CSR_SATP),
            self.privilege as u64,
            mstatus & MSTATUS_SUM != 0,
            mstatus & MSTATUS_MXR != 0,
        );
    }

    /// Pending interrupts: raw MIP, plus SSIP from the SIP register
    /// (sip.SSIP is the writable supervisor software-interrupt
    /// pending bit; mip.SSIP mirrors it).
    fn effective_mip(&self) -> u64 {
        self.csrs.raw(CSR_MIP) | (self.csrs.raw(CSR_SIP) & MIP_SSIP)
    }

    /// True when any interrupt is both pending and enabled
    /// (mip & mie). This is the WFI wake condition: it does not
    /// require the interrupt to be takeable right now (e.g. in
    /// M-mode with MIE=0, WFI still wakes — it just resumes without
    /// taking the interrupt).
    fn pending_enabled_interrupt(&self) -> bool {
        self.effective_mip() & self.csrs.raw(CSR_MIE) != 0
    }

    /// Drop this hart's LR/SC reservation, in the CPU and in the
    /// shared bus's registry (a trap, interrupt, or SC ends the
    /// reservation; a stale registry entry would let a later SC
    /// consult a dead reservation).
    pub fn clear_reservation(&mut self) {
        self.reservation = None;
        self.bus.clear_reservation(self.hart_id);
    }

    /// Set or clear pending-interrupt bits in MIP (the hook the CLINT
    /// drives in Round 6b: MTIP when mtime reaches mtimecmp, MSIP
    /// for IPIs; the PLIC drives MEIP/SEIP). `mask` is one or more
    /// `MIP_*` bits.
    pub fn set_interrupt_pending(&mut self, mask: u64, pending: bool) {
        let mip = self.csrs.raw(CSR_MIP);
        self.csrs
            .raw_write(CSR_MIP, if pending { mip | mask } else { mip & !mask });
    }

    /// Take a synchronous exception: write `*epc` / `*cause` /
    /// `*tval`, save the interrupted privilege in MPP/SPP, save the
    /// interrupt-enable bit in MPIE/SPIE and clear it, switch to M
    /// (or S if delegated), and jump to `*tvec` (direct — exceptions
    /// never use the vectored offset). `instr_pc` is the faulting
    /// instruction's address — for ECALL/EBREAK too: the handler
    /// advances `*epc` past the instruction before returning.
    fn take_trap(&mut self, trap: Trap, instr_pc: u64) {
        let cause = trap.kind.cause();
        let delegated = self.privilege != PrivilegeMode::Machine
            && (self.csrs.raw(CSR_MEDELEG) >> cause) & 1 == 1;
        if delegated {
            self.csrs.raw_write(CSR_SEPC, instr_pc);
            self.csrs.raw_write(CSR_SCAUSE, cause);
            self.csrs.raw_write(CSR_STVAL, trap.tval);
            let mstatus = self.csrs.raw(CSR_MSTATUS);
            let sie = mstatus & MSTATUS_SIE != 0;
            let mut ns = mstatus & !MSTATUS_SIE;
            if sie {
                ns |= MSTATUS_SPIE;
            } else {
                ns &= !MSTATUS_SPIE;
            }
            let spp = if self.privilege == PrivilegeMode::Supervisor {
                1
            } else {
                0
            };
            ns = (ns & !(1 << MSTATUS_SPP_SHIFT)) | (spp << MSTATUS_SPP_SHIFT);
            self.csrs.raw_write(CSR_MSTATUS, ns);
            self.privilege = PrivilegeMode::Supervisor;
            self.pc = self.csrs.raw(CSR_STVEC) & !0x3;
        } else {
            self.csrs.raw_write(CSR_MEPC, instr_pc);
            self.csrs.raw_write(CSR_MCAUSE, cause);
            self.csrs.raw_write(CSR_MTVAL, trap.tval);
            let mstatus = self.csrs.raw(CSR_MSTATUS);
            let mie = mstatus & MSTATUS_MIE != 0;
            let mut nm = mstatus & !MSTATUS_MIE;
            if mie {
                nm |= MSTATUS_MPIE;
            } else {
                nm &= !MSTATUS_MPIE;
            }
            nm = (nm & !MSTATUS_MPP_MASK) | ((self.privilege as u64) << MSTATUS_MPP_SHIFT);
            self.csrs.raw_write(CSR_MSTATUS, nm);
            self.privilege = PrivilegeMode::Machine;
            self.pc = self.csrs.raw(CSR_MTVEC) & !0x3;
        }
        self.clear_reservation();
    }

    /// Take an interrupt of `cause` (without the interrupt bit):
    /// `*epc` is the next instruction to execute, `*cause` has bit 63
    /// set, `*tval` is 0, and `*tvec` uses the vectored offset
    /// (base + 4*cause) when the mode bits are 1. Delegation via
    /// mideleg, as in [`Cpu::take_trap`].
    fn take_interrupt(&mut self, cause: u64) {
        let stored = cause | (1u64 << 63);
        let delegated = self.privilege != PrivilegeMode::Machine
            && (self.csrs.raw(CSR_MIDELEG) >> cause) & 1 == 1;
        if delegated {
            self.csrs.raw_write(CSR_SEPC, self.pc);
            self.csrs.raw_write(CSR_SCAUSE, stored);
            self.csrs.raw_write(CSR_STVAL, 0);
            let mstatus = self.csrs.raw(CSR_MSTATUS);
            let sie = mstatus & MSTATUS_SIE != 0;
            let mut ns = mstatus & !MSTATUS_SIE;
            if sie {
                ns |= MSTATUS_SPIE;
            } else {
                ns &= !MSTATUS_SPIE;
            }
            let spp = if self.privilege == PrivilegeMode::Supervisor {
                1
            } else {
                0
            };
            ns = (ns & !(1 << MSTATUS_SPP_SHIFT)) | (spp << MSTATUS_SPP_SHIFT);
            self.csrs.raw_write(CSR_MSTATUS, ns);
            self.privilege = PrivilegeMode::Supervisor;
            let tvec = self.csrs.raw(CSR_STVEC);
            self.pc = if tvec & 0x3 == 1 {
                (tvec & !0x3).wrapping_add(4 * cause)
            } else {
                tvec & !0x3
            };
        } else {
            self.csrs.raw_write(CSR_MEPC, self.pc);
            self.csrs.raw_write(CSR_MCAUSE, stored);
            self.csrs.raw_write(CSR_MTVAL, 0);
            let mstatus = self.csrs.raw(CSR_MSTATUS);
            let mie = mstatus & MSTATUS_MIE != 0;
            let mut nm = mstatus & !MSTATUS_MIE;
            if mie {
                nm |= MSTATUS_MPIE;
            } else {
                nm &= !MSTATUS_MPIE;
            }
            nm = (nm & !MSTATUS_MPP_MASK) | ((self.privilege as u64) << MSTATUS_MPP_SHIFT);
            self.csrs.raw_write(CSR_MSTATUS, nm);
            self.privilege = PrivilegeMode::Machine;
            let tvec = self.csrs.raw(CSR_MTVEC);
            self.pc = if tvec & 0x3 == 1 {
                (tvec & !0x3).wrapping_add(4 * cause)
            } else {
                tvec & !0x3
            };
        }
        self.clear_reservation();
    }

    /// Take the highest-priority pending enabled interrupt, if one
    /// can be taken now. Priority (spec): MEI > MSI > MTI > SEI >
    /// SSI > STI. An interrupt is enabled when its bit is set in
    /// both mip and mie. It is taken when its target privilege (S if
    /// delegated and the hart is not in M-mode, else M) is above the
    /// current privilege, or equal to it with the target's global
    /// enable bit (SIE/MIE) set. Returns the taken cause, or None.
    fn check_interrupts(&mut self) -> Option<u64> {
        let pending = self.effective_mip() & self.csrs.raw(CSR_MIE);
        if pending == 0 {
            return None;
        }
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        let mideleg = self.csrs.raw(CSR_MIDELEG);
        const ORDER: [(u64, u64); 6] = [
            (MIP_MEIP, 11),
            (MIP_MSIP, 3),
            (MIP_MTIP, 7),
            (MIP_SEIP, 9),
            (MIP_SSIP, 1),
            (MIP_STIP, 5),
        ];
        for (bit, cause) in ORDER {
            if pending & bit == 0 {
                continue;
            }
            let to_s = self.privilege != PrivilegeMode::Machine && (mideleg >> cause) & 1 == 1;
            let takeable = match self.privilege {
                // Delegation never applies in M-mode; only MIE gates.
                PrivilegeMode::Machine => mstatus & MSTATUS_MIE != 0,
                // An M-target interrupt is taken from S regardless of
                // MIE; an S-target one needs SIE.
                PrivilegeMode::Supervisor => {
                    if to_s {
                        mstatus & MSTATUS_SIE != 0
                    } else {
                        true
                    }
                }
                // U-mode is below both targets: any enabled pending
                // interrupt is taken, regardless of SIE/MIE.
                PrivilegeMode::User => true,
            };
            if takeable {
                self.wfi = false;
                self.take_interrupt(cause);
                return Some(cause);
            }
        }
        None
    }

    /// Perform an MRET: restore the privilege from MPP (and MIE from
    /// MPIE), set MPIE=1 and MPP=U, and jump to MEPC. This is the
    /// MRET instruction's body (which additionally requires M-mode)
    /// and the user-mode syscall bridge's return path after a taken
    /// ECALL (see [`Cpu::return_from_ecall`]).
    pub fn mret(&mut self) {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        let mpp = (mstatus & MSTATUS_MPP_MASK) >> MSTATUS_MPP_SHIFT;
        let mpie = mstatus & MSTATUS_MPIE != 0;
        let mut nm = mstatus & !(MSTATUS_MPIE | MSTATUS_MPP_MASK);
        nm |= MSTATUS_MPIE;
        if mpie {
            nm |= MSTATUS_MIE;
        } else {
            nm &= !MSTATUS_MIE;
        }
        self.csrs.raw_write(CSR_MSTATUS, nm);
        self.privilege = match mpp {
            0 => PrivilegeMode::User,
            1 => PrivilegeMode::Supervisor,
            3 => PrivilegeMode::Machine,
            _ => PrivilegeMode::User, // MPP=2 is reserved; treat as U (proven core)
        };
        self.pc = self.csrs.raw(CSR_MEPC);
    }

    /// Perform an SRET: restore the privilege from SPP (and SIE from
    /// SPIE), set SPIE=1 and SPP=U, and jump to SEPC. The SRET
    /// instruction additionally requires S-mode or M-mode.
    pub fn sret(&mut self) {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        let spie = mstatus & MSTATUS_SPIE != 0;
        let spp = (mstatus >> MSTATUS_SPP_SHIFT) & 1;
        let mut ns = mstatus & !MSTATUS_SPIE;
        ns |= MSTATUS_SPIE;
        if spie {
            ns |= MSTATUS_SIE;
        } else {
            ns &= !MSTATUS_SIE;
        }
        ns &= !(1 << MSTATUS_SPP_SHIFT);
        self.csrs.raw_write(CSR_MSTATUS, ns);
        self.privilege = if spp == 1 {
            PrivilegeMode::Supervisor
        } else {
            PrivilegeMode::User
        };
        self.pc = self.csrs.raw(CSR_SEPC);
    }

    /// Return from a taken ECALL the way the user-mode syscall bridge
    /// needs: advance MEPC past the 4-byte ECALL, then MRET (which
    /// restores the pre-trap privilege from MPP and jumps to MEPC).
    pub fn return_from_ecall(&mut self) {
        let mepc = self.csrs.raw(CSR_MEPC);
        self.csrs.raw_write(CSR_MEPC, mepc.wrapping_add(4));
        self.mret();
    }

    fn illegal(&self, raw: u32) -> Trap {
        Trap::new(TrapKind::IllegalInstruction, raw as u64)
    }

    fn execute(
        &mut self,
        instr: Instruction,
        pc: u64,
        raw: u32,
        len: u64,
    ) -> Result<ExecResult, Trap> {
        let next = pc.wrapping_add(len);
        match instr {
            Instruction::Lui { rd, imm } => {
                self.set_reg(rd, imm);
                Ok(ExecResult::Next(next))
            }
            Instruction::Auipc { rd, imm } => {
                self.set_reg(rd, pc.wrapping_add(imm));
                Ok(ExecResult::Next(next))
            }
            Instruction::Jal { rd, imm } => {
                self.set_reg(rd, next);
                Ok(ExecResult::Next(pc.wrapping_add(imm as u64)))
            }
            Instruction::Jalr { rd, rs1, imm } => {
                // JALR clears bit 0 of the target.
                let target = (self.reg(rs1).wrapping_add(imm as u64)) & !1;
                self.set_reg(rd, next);
                Ok(ExecResult::Next(target))
            }
            Instruction::Branch {
                funct3,
                rs1,
                rs2,
                imm,
            } => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let taken = match funct3 {
                    0 => a == b,                   // BEQ
                    1 => a != b,                   // BNE
                    4 => (a as i64) < (b as i64),  // BLT
                    5 => (a as i64) >= (b as i64), // BGE
                    6 => a < b,                    // BLTU
                    7 => a >= b,                   // BGEU
                    _ => return Err(self.illegal(raw)),
                };
                Ok(ExecResult::Next(if taken {
                    pc.wrapping_add(imm as u64)
                } else {
                    next
                }))
            }
            Instruction::Load {
                funct3,
                rd,
                rs1,
                imm,
            } => {
                let addr = self.reg(rs1).wrapping_add(imm as u64);
                let value = match funct3 {
                    0 => crate::decode::sext(self.bus.read_u8(addr)? as u64, 8),
                    1 => crate::decode::sext(self.bus.read_u16(addr)? as u64, 16),
                    2 => crate::decode::sext(self.bus.read_u32(addr)? as u64, 32),
                    3 => self.bus.read_u64(addr)?,
                    4 => self.bus.read_u8(addr)? as u64,
                    5 => self.bus.read_u16(addr)? as u64,
                    6 => self.bus.read_u32(addr)? as u64,
                    _ => unreachable!("decoder validates load funct3"),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::Store {
                funct3,
                rs1,
                rs2,
                imm,
            } => {
                let addr = self.reg(rs1).wrapping_add(imm as u64);
                let value = self.reg(rs2);
                match funct3 {
                    0 => self.bus.write_u8(addr, value as u8)?,
                    1 => self.bus.write_u16(addr, value as u16)?,
                    2 => self.bus.write_u32(addr, value as u32)?,
                    3 => self.bus.write_u64(addr, value)?,
                    _ => unreachable!("decoder validates store funct3"),
                }
                // A store to the reserved address invalidates the
                // LR/SC reservation (exact-address granularity),
                // in this hart and — through the shared bus — in
                // every other hart that reserved it.
                if self.reservation == Some(addr) {
                    self.clear_reservation();
                }
                Ok(ExecResult::Next(next))
            }
            Instruction::OpImm {
                funct3,
                funct7,
                rd,
                rs1,
                imm,
            } => {
                let a = self.reg(rs1);
                let shamt = (imm as u64) & 0x3f;
                let value = match funct3 {
                    0 => a.wrapping_add(imm as u64), // ADDI
                    1 => a << shamt,                 // SLLI
                    2 => {
                        if (a as i64) < imm {
                            1
                        } else {
                            0
                        }
                    } // SLTI
                    3 => {
                        if a < imm as u64 {
                            1
                        } else {
                            0
                        }
                    } // SLTIU
                    4 => a ^ (imm as u64),           // XORI
                    5 => {
                        if funct7 & 0x20 != 0 {
                            ((a as i64) >> shamt) as u64 // SRAI
                        } else {
                            a >> shamt // SRLI
                        }
                    }
                    6 => a | (imm as u64), // ORI
                    7 => a & (imm as u64), // ANDI
                    _ => unreachable!("decoder validates op-imm funct3"),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::OpImmW {
                funct3,
                funct7,
                rd,
                rs1,
                imm,
            } => {
                let a = self.reg(rs1);
                let shamt = (imm as u64) & 0x1f;
                let value = match funct3 {
                    0 => crate::decode::sext32((a as u32).wrapping_add(imm as u32)), // ADDIW
                    1 => crate::decode::sext32((a as u32) << shamt),                 // SLLIW
                    5 => {
                        if funct7 & 0x20 != 0 {
                            crate::decode::sext32(((a as i32) >> shamt) as u32) // SRAIW
                        } else {
                            crate::decode::sext32((a as u32) >> shamt) // SRLIW
                        }
                    }
                    _ => unreachable!("decoder validates op-imm-w funct3"),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::Op {
                funct3,
                funct7,
                rd,
                rs1,
                rs2,
            } => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let value = match (funct7, funct3) {
                    (0x00, 0) => a.wrapping_add(b),
                    (0x00, 1) => a << (b & 63),
                    (0x00, 2) => {
                        if (a as i64) < (b as i64) {
                            1
                        } else {
                            0
                        }
                    }
                    (0x00, 3) => {
                        if a < b {
                            1
                        } else {
                            0
                        }
                    }
                    (0x00, 4) => a ^ b,
                    (0x00, 5) => a >> (b & 63),
                    (0x00, 6) => a | b,
                    (0x00, 7) => a & b,
                    (0x20, 0) => a.wrapping_sub(b),
                    (0x20, 5) => ((a as i64) >> (b & 63)) as u64,
                    // M extension. MULH is signed x signed, MULHSU is
                    // signed rs1 x unsigned rs2, MULHU is unsigned x
                    // unsigned — all via 128-bit products. (The proven
                    // core zero-extended both operands for MULH and
                    // MULHSU, i.e. MULHU semantics for both; see
                    // ROUNDLOG.md.)
                    (0x01, 0) => a.wrapping_mul(b), // MUL (low 64)
                    (0x01, 1) => {
                        (((a as i64 as i128).wrapping_mul(b as i64 as i128) >> 64) as i64) as u64
                    } // MULH
                    (0x01, 2) => (((a as i64 as i128).wrapping_mul(b as i128) >> 64) as i64) as u64, // MULHSU
                    (0x01, 3) => ((a as u128).wrapping_mul(b as u128) >> 64) as u64, // MULHU
                    (0x01, 4) => {
                        // DIV: /0 -> -1; INT64_MIN / -1 -> INT64_MIN.
                        if b == 0 {
                            u64::MAX
                        } else if a == i64::MIN as u64 && b == u64::MAX {
                            a
                        } else {
                            ((a as i64).wrapping_div(b as i64)) as u64
                        }
                    }
                    (0x01, 5) => {
                        // DIVU: /0 -> all 1s.
                        if b == 0 {
                            u64::MAX
                        } else {
                            a.wrapping_div(b)
                        }
                    }
                    (0x01, 6) => {
                        // REM: %0 -> dividend; INT64_MIN % -1 -> 0.
                        if b == 0 {
                            a
                        } else if a == i64::MIN as u64 && b == u64::MAX {
                            0
                        } else {
                            ((a as i64).wrapping_rem(b as i64)) as u64
                        }
                    }
                    (0x01, 7) => {
                        // REMU: %0 -> dividend.
                        if b == 0 {
                            a
                        } else {
                            a.wrapping_rem(b)
                        }
                    }
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::OpW {
                funct3,
                funct7,
                rd,
                rs1,
                rs2,
            } => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let value = match (funct7, funct3) {
                    (0x00, 0) => crate::decode::sext32((a as u32).wrapping_add(b as u32)),
                    (0x00, 1) => crate::decode::sext32((a as u32) << (b & 31)),
                    (0x00, 5) => crate::decode::sext32((a as u32) >> (b & 31)),
                    (0x20, 0) => crate::decode::sext32((a as u32).wrapping_sub(b as u32)),
                    (0x20, 5) => crate::decode::sext32(((a as i32) >> (b & 31)) as u32),
                    // M extension, W variants: 32-bit operation, result
                    // sign-extended. Same /0 and overflow rules as the
                    // 64-bit forms, on i32/u32 operands.
                    (0x01, 0) => crate::decode::sext32((a as u32).wrapping_mul(b as u32)), // MULW
                    (0x01, 4) => {
                        // DIVW
                        let (x, y) = (a as i32, b as i32);
                        if y == 0 {
                            u64::MAX
                        } else if x == i32::MIN && y == -1 {
                            crate::decode::sext32(x as u32)
                        } else {
                            crate::decode::sext32(x.wrapping_div(y) as u32)
                        }
                    }
                    (0x01, 5) => {
                        // DIVUW
                        if b as u32 == 0 {
                            u64::MAX
                        } else {
                            crate::decode::sext32((a as u32).wrapping_div(b as u32))
                        }
                    }
                    (0x01, 6) => {
                        // REMW
                        let (x, y) = (a as i32, b as i32);
                        if y == 0 {
                            crate::decode::sext32(a as u32)
                        } else if x == i32::MIN && y == -1 {
                            0
                        } else {
                            crate::decode::sext32(x.wrapping_rem(y) as u32)
                        }
                    }
                    (0x01, 7) => {
                        // REMUW
                        if b as u32 == 0 {
                            crate::decode::sext32(a as u32)
                        } else {
                            crate::decode::sext32((a as u32).wrapping_rem(b as u32))
                        }
                    }
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::Fence | Instruction::FenceI => {
                // No-op on a single-core interpreter.
                Ok(ExecResult::Next(next))
            }
            Instruction::Ecall => {
                let kind = match self.privilege {
                    PrivilegeMode::User => TrapKind::EcallU,
                    PrivilegeMode::Supervisor => TrapKind::EcallS,
                    PrivilegeMode::Machine => TrapKind::EcallM,
                };
                Ok(ExecResult::Ecall(kind))
            }
            Instruction::Ebreak => Ok(ExecResult::Ebreak),
            Instruction::Mret => {
                if self.privilege != PrivilegeMode::Machine {
                    return Err(self.illegal(raw));
                }
                self.mret();
                Ok(ExecResult::Next(self.pc))
            }
            Instruction::Sret => {
                // SRET needs S-mode or M-mode (mstatus.TSR is 0 here,
                // so no extra restriction in S-mode).
                if self.privilege == PrivilegeMode::User {
                    return Err(self.illegal(raw));
                }
                self.sret();
                Ok(ExecResult::Next(self.pc))
            }
            Instruction::Wfi => {
                // Legal in any mode here (mstatus.TW is 0). Sleep
                // until an enabled pending interrupt arrives; step()
                // handles the wake.
                self.wfi = true;
                Ok(ExecResult::Next(next))
            }
            Instruction::SfenceVma { .. } => {
                // SFENCE.VMA needs S-mode or M-mode. No TLB is
                // cached, so it is a no-op; rs1/rs2 are ignored.
                if self.privilege == PrivilegeMode::User {
                    return Err(self.illegal(raw));
                }
                Ok(ExecResult::Next(next))
            }
            Instruction::Csr { op, csr, rd, src } => {
                self.execute_csr(op, csr, rd, src)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::Amo {
                funct3,
                funct5,
                aq: _,
                rl: _,
                rd,
                rs1,
                rs2,
            } => {
                // aq/rl are accepted by the decoder and ignored here:
                // ordering is a no-op on this single-hart in-order
                // emulator.
                self.execute_amo(funct3, funct5, rd, rs1, rs2, raw)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::FloatLoad {
                rd,
                rs1,
                imm,
                is_double,
            } => {
                let addr = self.reg(rs1).wrapping_add(imm as u64);
                if is_double {
                    let v = self.bus.read_u64(addr)?;
                    self.set_f64(rd, f64::from_bits(v));
                } else {
                    let v = self.bus.read_u32(addr)?;
                    self.set_f32(rd, f32::from_bits(v));
                }
                Ok(ExecResult::Next(next))
            }
            Instruction::FloatStore {
                rs1,
                rs2,
                imm,
                is_double,
            } => {
                let addr = self.reg(rs1).wrapping_add(imm as u64);
                if is_double {
                    self.bus.write_u64(addr, self.fregs[rs2])?;
                } else {
                    self.bus.write_u32(addr, self.fregs[rs2] as u32)?;
                }
                Ok(ExecResult::Next(next))
            }
            Instruction::Fma {
                opcode,
                rm: _,
                rd,
                rs1,
                rs2,
                rs3,
                is_double,
            } => {
                self.execute_fma(opcode, rd, [rs1, rs2, rs3], is_double, raw)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::FloatOp {
                funct7,
                funct3,
                rd,
                rs1,
                rs2,
            } => {
                self.execute_fp_op(funct7, funct3, rd, rs1, rs2, raw)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::Illegal(raw) => Err(self.illegal(raw)),
        }
    }

    /// Execute one AMO / LR / SC instruction (opcode 0x2f).
    ///
    /// All accesses go through the [`MemoryBus`], so permission and
    /// alignment faults surface as traps. Misaligned AMO/LR/SC
    /// addresses fault as Store/AMO address misaligned (cause 6),
    /// per the spec. LR sets [`Cpu::reservation`]; SC succeeds only
    /// while the reservation still names this address, and always
    /// clears it (success or failure).
    fn execute_amo(
        &mut self,
        funct3: u32,
        funct5: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        let addr = self.reg(rs1);
        let is_w = match funct3 {
            2 => true,
            3 => false,
            _ => return Err(self.illegal(raw)),
        };
        let size: u64 = if is_w { 4 } else { 8 };
        if !addr.is_multiple_of(size) {
            return Err(Trap::new(TrapKind::StoreAddressMisaligned, addr));
        }
        let b = self.reg(rs2);
        match funct5 {
            2 => {
                // LR: load and set the reservation, in this CPU
                // and in the shared bus (so another hart's store
                // to this address invalidates it — see
                // `MemoryBus::reservation_valid`).
                let value = if is_w {
                    crate::decode::sext32(self.bus.read_u32(addr)?)
                } else {
                    self.bus.read_u64(addr)?
                };
                self.reservation = Some(addr);
                self.bus.register_reservation(self.hart_id, addr);
                self.set_reg(rd, value);
                Ok(())
            }
            3 => {
                // SC: store only if the reservation is still valid —
                // this hart's field AND the shared registry (a
                // store by another hart clears the registry entry
                // even though this hart's field still names it).
                let ok = self.reservation == Some(addr)
                    && self.bus.reservation_valid(self.hart_id, addr);
                self.clear_reservation();
                if ok {
                    if is_w {
                        self.bus.write_u32(addr, b as u32)?;
                    } else {
                        self.bus.write_u64(addr, b)?;
                    }
                    self.set_reg(rd, 0);
                } else {
                    self.set_reg(rd, 1);
                }
                Ok(())
            }
            _ => {
                // AMO: read old, compute the new value, store it,
                // return the old value (sign-extended for W).
                let (old, new_val) = if is_w {
                    let old32 = self.bus.read_u32(addr)?;
                    let b32 = b as u32;
                    let n32 = match funct5 {
                        0 => old32.wrapping_add(b32),                // AMOADD
                        1 => b32,                                    // AMOSWAP
                        4 => old32 ^ b32,                            // AMOXOR
                        8 => old32 | b32,                            // AMOOR
                        12 => old32 & b32,                           // AMOAND
                        16 => (old32 as i32).min(b32 as i32) as u32, // AMOMIN
                        20 => (old32 as i32).max(b32 as i32) as u32, // AMOMAX
                        24 => old32.min(b32),                        // AMOMINU
                        28 => old32.max(b32),                        // AMOMAXU
                        _ => return Err(self.illegal(raw)),
                    };
                    (crate::decode::sext32(old32), n32 as u64)
                } else {
                    let old = self.bus.read_u64(addr)?;
                    let n = match funct5 {
                        0 => old.wrapping_add(b),                // AMOADD
                        1 => b,                                  // AMOSWAP
                        4 => old ^ b,                            // AMOXOR
                        8 => old | b,                            // AMOOR
                        12 => old & b,                           // AMOAND
                        16 => (old as i64).min(b as i64) as u64, // AMOMIN
                        20 => (old as i64).max(b as i64) as u64, // AMOMAX
                        24 => old.min(b),                        // AMOMINU
                        28 => old.max(b),                        // AMOMAXU
                        _ => return Err(self.illegal(raw)),
                    };
                    (old, n)
                };
                if is_w {
                    self.bus.write_u32(addr, new_val as u32)?;
                } else {
                    self.bus.write_u64(addr, new_val)?;
                }
                // A store to the reserved address invalidates it
                // (the bus write above already cleared the shared
                // registry entry for every hart, including this one).
                if self.reservation == Some(addr) {
                    self.clear_reservation();
                }
                self.set_reg(rd, old);
                Ok(())
            }
        }
    }

    // ------------------------------------------------------------------
    // F extension (single-precision). Ported from the proven core's
    // `execute_fp` (its f32 paths), with three deliberate fixes:
    // * FMA opcode mapping: the proven core negated the wrong operand
    //   for FMSUB/FNMSUB and treated FNMSUB/FNMADD (0x4b/0x4f) as
    //   double. Here 0x43=a*b+c, 0x47=a*b-c, 0x4b=-(a*b)+c,
    //   0x4f=-(a*b)-c, with fmt (bits [26:25]) selecting S (0) vs D
    //   (1, illegal here). The decoder enforces fmt=0.
    // * Rounding: RNE is real (Rust f32/f64 ops and `mul_add` are RNE,
    //   single-rounding for FMA); rm=1 (RTZ) truncates on conversions,
    //   other modes are accepted and treated as RNE; rm=7 (DYN) reads
    //   `frm` from fcsr. The proven core ignored rm entirely (its
    //   float-to-int conversions always truncated).
    // * fflags are actually accumulated (NV/DZ/OF/UF/NX) — the proven
    //   core's `set_fflags` was dead code — and signaling NaNs are
    //   canonicalized to quiet with NV set.
    // ------------------------------------------------------------------

    /// OR `flags` into `fcsr.fflags` (accumulating, per the spec).
    fn set_fflags(&mut self, flags: u64) {
        let cur = self.csrs.raw(CSR_FFLAGS);
        self.csrs.write(CSR_FFLAGS, cur | (flags & 0x1f));
    }

    /// Effective rounding for `rm`: DYN (7) reads `frm` from fcsr.
    /// Returns true for RTZ (truncate); every other mode is RNE.
    fn rm_is_rtz(&self, rm: u32) -> bool {
        let r = if rm == 7 {
            self.csrs.raw(CSR_FRM) & 0x7
        } else {
            rm as u64
        };
        r == 1
    }

    /// fflags for an f32 arithmetic result. The exact value is given as
    /// an unevaluated f64 pair (`hi` + `lo`, exact — see [`two_sum`]):
    /// a plain f64 intermediate is NOT exact enough, because its own
    /// rounding can cross an f32 midpoint and set NX spuriously (the
    /// FMA test pins such a case). `invalid` covers signaling-NaN
    /// inputs and NaN results produced from non-NaN inputs (0*inf,
    /// sqrt(-1), ...). DZ is set by the caller (FDIV only).
    fn arith_fflags(&mut self, result: f32, hi: f64, lo: f64, invalid: bool) {
        let mut flags = 0u64;
        if invalid {
            flags |= FF_NV;
        }
        if result.is_nan() {
            // A NaN result carries no OF/UF/NX of its own.
        } else if result.is_infinite() {
            if hi.is_finite() {
                flags |= FF_OF | FF_NX;
            }
        } else {
            // `hi - result` is exact (Sterbenz: hi is within a few
            // f32 ulps of result), so inexactness is exact here.
            let d = hi - result as f64;
            if (d + lo) != 0.0 {
                flags |= FF_NX;
                if result == 0.0 || result.abs() < f32::MIN_POSITIVE {
                    flags |= FF_UF;
                }
            }
        }
        if flags != 0 {
            self.set_fflags(flags);
        }
    }

    /// Execute one FMA instruction (opcodes 0x43/0x47/0x4b/0x4f).
    /// Rounding is RNE (single-rounding via `mul_add`); the decoded
    /// `rm` is accepted and otherwise ignored, per the rounding policy
    /// in the F section. `is_double` selects S (f32) vs D (f64).
    /// `rs` is [rs1, rs2, rs3].
    fn execute_fma(
        &mut self,
        opcode: u32,
        rd: usize,
        rs: [usize; 3],
        is_double: bool,
        raw: u32,
    ) -> Result<(), Trap> {
        // The opcode selects which operand is negated — 0x47 negates
        // c (FMSUB: a*b-c), 0x4b negates a (FNMSUB: -(a*b)+c), 0x4f
        // negates both (FNMADD: -(a*b)-c). This is the Round 4a fix
        // to the proven core, which negated the wrong operand and
        // read fmt off the opcode instead of the fmt bits.
        if is_double {
            let (orig_a, orig_b, orig_c) =
                (self.f64_of(rs[0]), self.f64_of(rs[1]), self.f64_of(rs[2]));
            let (mut a, b, mut c) = (orig_a, orig_b, orig_c);
            match opcode {
                0x43 => {}      // FMADD:  a*b + c
                0x47 => c = -c, // FMSUB:  a*b - c
                0x4b => a = -a, // FNMSUB: -(a*b) + c
                0x4f => {
                    a = -a;
                    c = -c;
                } // FNMADD: -(a*b) - c
                _ => return Err(self.illegal(raw)),
            }
            let any_nan = orig_a.is_nan() || orig_b.is_nan() || orig_c.is_nan();
            let any_snan = f64_is_signaling_nan(orig_a)
                || f64_is_signaling_nan(orig_b)
                || f64_is_signaling_nan(orig_c);
            let result = canon_f64(a.mul_add(b, c));
            // Exact value as (hi, lo): the product is exact via
            // TwoProd, and TwoSum gives the exact rounding error of
            // adding c (lo = e + e2; see the f64 notes in ROUNDLOG).
            let (p, e) = two_prod(a, b);
            let (hi, e2) = two_sum(p, c);
            // Exactness only from finite operands: an infinite
            // operand makes the (infinite) result exact.
            let inexact = orig_a.is_finite()
                && orig_b.is_finite()
                && orig_c.is_finite()
                && (hi != result || (e + e2) != 0.0);
            let invalid = any_snan || (result.is_nan() && !any_nan);
            self.set_fp_flags_f64(result, inexact, invalid);
            self.set_f64(rd, result);
            return Ok(());
        }
        let (orig_a, orig_b, orig_c) = (self.f32_of(rs[0]), self.f32_of(rs[1]), self.f32_of(rs[2]));
        let (mut a, b, mut c) = (orig_a, orig_b, orig_c);
        match opcode {
            0x43 => {}      // FMADD:  a*b + c
            0x47 => c = -c, // FMSUB:  a*b - c
            0x4b => a = -a, // FNMSUB: -(a*b) + c
            0x4f => {
                a = -a;
                c = -c;
            } // FNMADD: -(a*b) - c
            _ => return Err(self.illegal(raw)),
        }
        let any_nan = orig_a.is_nan() || orig_b.is_nan() || orig_c.is_nan();
        let any_snan = f32_is_signaling_nan(orig_a)
            || f32_is_signaling_nan(orig_b)
            || f32_is_signaling_nan(orig_c);
        let result = canon_f32(a.mul_add(b, c));
        // Exact value as (hi, lo): the product is exact in f64, and
        // TwoSum gives the exact rounding error of adding c.
        let (hi, lo) = two_sum((a as f64) * (b as f64), c as f64);
        let invalid = any_snan || (result.is_nan() && !any_nan);
        self.arith_fflags(result, hi, lo, invalid);
        self.set_f32(rd, result);
        Ok(())
    }

    /// Execute one FP-OP instruction (opcode 0x53, single-precision).
    /// Double-precision forms (odd funct7, plus FCVT.S.D 0x22) go to
    /// [`Self::execute_fp_op_d`].
    fn execute_fp_op(
        &mut self,
        funct7: u32,
        funct3: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        if funct7 & 1 == 1 || funct7 == 0x22 {
            return self.execute_fp_op_d(funct7, funct3, rd, rs1, rs2, raw);
        }
        match funct7 {
            0x00 | 0x04 | 0x08 | 0x0c => {
                // FADD / FSUB / FMUL / FDIV (funct3 is rm, RNE here).
                let a = self.f32_of(rs1);
                let b = self.f32_of(rs2);
                let any_nan = a.is_nan() || b.is_nan();
                let any_snan = f32_is_signaling_nan(a) || f32_is_signaling_nan(b);
                let (result, hi, lo) = match funct7 {
                    0x00 => {
                        let (hi, lo) = two_sum(a as f64, b as f64);
                        (a + b, hi, lo)
                    }
                    0x04 => {
                        let (hi, lo) = two_sum(a as f64, -(b as f64));
                        (a - b, hi, lo)
                    }
                    0x08 => (a * b, (a as f64) * (b as f64), 0.0),
                    _ => {
                        // FDIV: finite nonzero / ±0 sets DZ. The f64
                        // quotient is correctly rounded, not exact, so
                        // NX here can miss a pathological double
                        // rounding — accepted (see ROUNDLOG).
                        if b == 0.0 && a.is_finite() && a != 0.0 {
                            self.set_fflags(FF_DZ);
                        }
                        (a / b, (a as f64) / (b as f64), 0.0)
                    }
                };
                let result = canon_f32(result);
                let invalid = any_snan || (result.is_nan() && !any_nan);
                self.arith_fflags(result, hi, lo, invalid);
                self.set_f32(rd, result);
                Ok(())
            }
            0x2c => {
                // FSQRT (rs2 == 0, decoder-checked). Same f64
                // correctly-rounded caveat as FDIV.
                let a = self.f32_of(rs1);
                let result = canon_f32(a.sqrt());
                let invalid = f32_is_signaling_nan(a) || (result.is_nan() && !a.is_nan());
                self.arith_fflags(result, (a as f64).sqrt(), 0.0, invalid);
                self.set_f32(rd, result);
                Ok(())
            }
            0x10 => {
                // FSGNJ / FSGNJN / FSGNJX: pure bit manipulation, no
                // flags, NaN payloads preserved (unlike arithmetic).
                let a = self.f32_of(rs1);
                let b = self.f32_of(rs2);
                let sign = match funct3 {
                    0 => b.to_bits() >> 31,
                    1 => !(b.to_bits() >> 31) & 1,
                    2 => (a.to_bits() ^ b.to_bits()) >> 31,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f32(
                    rd,
                    f32::from_bits((a.to_bits() & 0x7fff_ffff) | (sign << 31)),
                );
                Ok(())
            }
            0x14 => {
                // FMIN / FMAX: a signaling NaN sets NV and yields the
                // canonical NaN; a quiet NaN yields the other operand.
                let a = self.f32_of(rs1);
                let b = self.f32_of(rs2);
                if f32_is_signaling_nan(a) || f32_is_signaling_nan(b) {
                    self.set_fflags(FF_NV);
                    self.set_f32(rd, F32_QNAN);
                    return Ok(());
                }
                let r = match funct3 {
                    0 => fmin_f32(a, b),
                    1 => fmax_f32(a, b),
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f32(rd, r);
                Ok(())
            }
            0x20 => {
                // FCVT.W / FCVT.WU / FCVT.L / FCVT.LU.S (rs2 selects,
                // funct3 is rm).
                let a = self.f32_of(rs1);
                let v = self.fcvt_int_f32(a, rs2, funct3)?;
                self.set_reg(rd, v);
                Ok(())
            }
            0x50 => {
                // FLE / FLT / FEQ: NaN compares false; a signaling
                // NaN sets NV.
                let a = self.f32_of(rs1);
                let b = self.f32_of(rs2);
                if f32_is_signaling_nan(a) || f32_is_signaling_nan(b) {
                    self.set_fflags(FF_NV);
                }
                let r = match funct3 {
                    0 => (a <= b) as u64,
                    1 => (a < b) as u64,
                    2 => (a == b) as u64,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, r);
                Ok(())
            }
            0x60 => {
                // FCVT.S.W / FCVT.S.WU / FCVT.S.L / FCVT.S.LU (rs2
                // selects, funct3 is rm).
                let x = self.reg(rs1);
                let rtz = self.rm_is_rtz(funct3);
                let (exact, r) = match rs2 {
                    0 => (x as i32 as f64, fcvt_f32_from_int(x as i32 as f64, rtz)),
                    1 => (x as u32 as f64, fcvt_f32_from_int(x as u32 as f64, rtz)),
                    2 => (x as i64 as f64, fcvt_f32_from_int(x as i64 as f64, rtz)),
                    3 => (x as f64, fcvt_f32_from_int(x as f64, rtz)),
                    _ => return Err(self.illegal(raw)),
                };
                if (r as f64) != exact {
                    self.set_fflags(FF_NX);
                }
                self.set_f32(rd, r);
                Ok(())
            }
            0x70 => {
                // FMV.X.W (rs2 0) / FCLASS.S (rs2 1). No flags.
                match rs2 {
                    0 => {
                        self.set_reg(rd, crate::decode::sext32(self.fregs[rs1] as u32));
                    }
                    1 => {
                        self.set_reg(rd, fclass_f32(self.f32_of(rs1)));
                    }
                    _ => return Err(self.illegal(raw)),
                }
                Ok(())
            }
            0x78 => {
                // FMV.W.X (decoder guarantees rs2 == 0, funct3 == 0).
                self.set_f32(rd, f32::from_bits(self.reg(rs1) as u32));
                Ok(())
            }
            _ => Err(self.illegal(raw)),
        }
    }

    /// Execute one FP-OP instruction (opcode 0x53, double-precision:
    /// odd funct7, plus FCVT.S.D 0x22). Mirrors the S executor, on
    /// f64 with raw-bit storage (no NaN-boxing for doubles).
    ///
    /// Ported from the proven core's double paths, with the same
    /// fixes as the S port: FSGNJ is a bit op (the proven core used
    /// float arithmetic, which mangles NaN payloads and -0), FMIN /
    /// FMAX use the spec's NaN / signed-zero rules (not Rust's
    /// `min`/`max`), conversions are rm-aware (the proven core always
    /// truncated), fflags are accumulated, and signaling NaNs
    /// canonicalize with NV. FMV.D.X (0x79) does not exist and never
    /// reaches here (the decoder rejects it).
    fn execute_fp_op_d(
        &mut self,
        funct7: u32,
        funct3: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        match funct7 {
            0x01 | 0x05 | 0x09 | 0x0d => {
                // FADD.D / FSUB.D / FMUL.D / FDIV.D (funct3 is rm,
                // RNE here).
                let a = self.f64_of(rs1);
                let b = self.f64_of(rs2);
                let any_nan = a.is_nan() || b.is_nan();
                let any_snan = f64_is_signaling_nan(a) || f64_is_signaling_nan(b);
                let (result, inexact) = match funct7 {
                    0x01 => {
                        // TwoSum is exact only for finite operands;
                        // an infinite operand makes the result exact
                        // (inf, or NaN for inf-inf via `invalid`).
                        let (_, lo) = two_sum(a, b);
                        (a + b, a.is_finite() && b.is_finite() && lo != 0.0)
                    }
                    0x05 => {
                        let (_, lo) = two_sum(a, -b);
                        (a - b, a.is_finite() && b.is_finite() && lo != 0.0)
                    }
                    0x09 => {
                        // Exact via integer mantissas: TwoProd
                        // degrades for subnormal products (its
                        // intermediates round), but the 106-bit
                        // mantissa product is always exact. Non-finite
                        // operands and zero operands give exact
                        // results (inf, or an exact 0 product).
                        let inexact = if !(a.is_finite() && b.is_finite()) || a == 0.0 || b == 0.0 {
                            false
                        } else {
                            let r = a * b;
                            r.is_infinite() || !exact_mul_eq(a, b, r)
                        };
                        (a * b, inexact)
                    }
                    _ => {
                        // FDIV.D: finite nonzero / ±0 sets DZ.
                        // Inexactness is exact: a/b is exact iff
                        // result*b == a exactly (integer mantissas).
                        // Division by zero and infinite operands are
                        // exact (DZ / NV cover them).
                        if b == 0.0 && a.is_finite() && a != 0.0 {
                            self.set_fflags(FF_DZ);
                        }
                        let q = a / b;
                        let inexact = if !(a.is_finite() && b.is_finite()) || b == 0.0 {
                            false
                        } else if q == 0.0 {
                            a != 0.0
                        } else {
                            !exact_mul_eq(q, b, a)
                        };
                        (q, inexact)
                    }
                };
                let result = canon_f64(result);
                let invalid = any_snan || (result.is_nan() && !any_nan);
                self.set_fp_flags_f64(result, inexact, invalid);
                self.set_f64(rd, result);
                Ok(())
            }
            0x2d => {
                // FSQRT.D (rs2 == 0, decoder-checked). Inexact iff
                // result*result != a exactly (TwoProd).
                let a = self.f64_of(rs1);
                let result = canon_f64(a.sqrt());
                // sqrt(inf) = inf is exact; only finite inputs can
                // be inexact (result*result != a exactly, via
                // integer mantissas — TwoProd degrades subnormally).
                let inexact = if !a.is_finite() {
                    false
                } else if result == 0.0 {
                    a != 0.0
                } else {
                    !exact_mul_eq(result, result, a)
                };
                let invalid = f64_is_signaling_nan(a) || (result.is_nan() && !a.is_nan());
                self.set_fp_flags_f64(result, inexact, invalid);
                self.set_f64(rd, result);
                Ok(())
            }
            0x11 => {
                // FSGNJ.D / FSGNJN.D / FSGNJX.D: pure bit
                // manipulation, no flags, NaN payloads preserved.
                let a = self.f64_of(rs1);
                let b = self.f64_of(rs2);
                let sign = match funct3 {
                    0 => b.to_bits() >> 63,
                    1 => !(b.to_bits() >> 63) & 1,
                    2 => (a.to_bits() ^ b.to_bits()) >> 63,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f64(
                    rd,
                    f64::from_bits((a.to_bits() & 0x7fff_ffff_ffff_ffff) | (sign << 63)),
                );
                Ok(())
            }
            0x15 => {
                // FMIN.D / FMAX.D: a signaling NaN sets NV and yields
                // the canonical NaN; a quiet NaN yields the other
                // operand.
                let a = self.f64_of(rs1);
                let b = self.f64_of(rs2);
                if f64_is_signaling_nan(a) || f64_is_signaling_nan(b) {
                    self.set_fflags(FF_NV);
                    self.set_f64(rd, F64_QNAN);
                    return Ok(());
                }
                let r = match funct3 {
                    0 => fmin_f64(a, b),
                    1 => fmax_f64(a, b),
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f64(rd, r);
                Ok(())
            }
            0x21 => {
                // FCVT.W / FCVT.WU / FCVT.L / FCVT.LU.D (rs2 selects,
                // funct3 is rm).
                let a = self.f64_of(rs1);
                let v = self.fcvt_int_f64(a, rs2, funct3)?;
                self.set_reg(rd, v);
                Ok(())
            }
            0x22 => {
                // FCVT.S.D (decoder guarantees rs2 == 1): f64 -> f32.
                let a = self.f64_of(rs1);
                let rtz = self.rm_is_rtz(funct3);
                let r = if a.is_nan() {
                    if f64_is_signaling_nan(a) {
                        self.set_fflags(FF_NV);
                    }
                    F32_QNAN
                } else {
                    let r = fcvt_f32_from_f64(a, rtz);
                    // OF/UF/NX via the f32 result: reuse the f32
                    // flag helper with the exact f64 value (hi = a).
                    self.arith_fflags(r, a, 0.0, false);
                    r
                };
                self.set_f32(rd, r);
                Ok(())
            }
            0x23 => {
                // FCVT.D.S (decoder guarantees rs2 == 0): f32 -> f64,
                // always exact; a NaN canonicalizes (sNaN sets NV).
                let a = self.f32_of(rs1);
                if a.is_nan() {
                    if f32_is_signaling_nan(a) {
                        self.set_fflags(FF_NV);
                    }
                    self.set_f64(rd, F64_QNAN);
                } else {
                    self.set_f64(rd, a as f64);
                }
                Ok(())
            }
            0x51 => {
                // FLE.D / FLT.D / FEQ.D: NaN compares false; a
                // signaling NaN sets NV.
                let a = self.f64_of(rs1);
                let b = self.f64_of(rs2);
                if f64_is_signaling_nan(a) || f64_is_signaling_nan(b) {
                    self.set_fflags(FF_NV);
                }
                let r = match funct3 {
                    0 => (a <= b) as u64,
                    1 => (a < b) as u64,
                    2 => (a == b) as u64,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, r);
                Ok(())
            }
            0x61 => {
                // FCVT.D.W / FCVT.D.WU / FCVT.D.L / FCVT.D.LU (rs2
                // selects, funct3 is rm).
                let x = self.reg(rs1);
                let rtz = self.rm_is_rtz(funct3);
                let (r, inexact) = match rs2 {
                    0 => {
                        let v = x as i32 as i64;
                        (v as f64, false) // i32 is always exact in f64
                    }
                    1 => {
                        let v = x as u32 as u64;
                        (v as f64, false) // u32 is always exact in f64
                    }
                    2 => fcvt_f64_from_i64(x as i64, rtz),
                    3 => fcvt_f64_from_u64(x, rtz),
                    _ => return Err(self.illegal(raw)),
                };
                if inexact {
                    self.set_fflags(FF_NX);
                }
                self.set_f64(rd, r);
                Ok(())
            }
            0x71 => {
                // FMV.X.D (rs2 0) / FCLASS.D (rs2 1). No flags.
                // FMV.X.D moves the full 64 bits (no sign extension).
                match rs2 {
                    0 => {
                        self.set_reg(rd, self.fregs[rs1]);
                    }
                    1 => {
                        self.set_reg(rd, fclass_f64(self.f64_of(rs1)));
                    }
                    _ => return Err(self.illegal(raw)),
                }
                Ok(())
            }
            _ => Err(self.illegal(raw)),
        }
    }

    /// fflags for an f64 arithmetic result, given whether the exact
    /// value differs from `result` (`inexact`) and whether the
    /// operation was invalid (`invalid`: signaling-NaN input, or a
    /// NaN result from non-NaN inputs). OF is set when a finite exact
    /// value overflows to infinity (so `inexact` is true there);
    /// UF when an inexact result is zero or subnormal.
    fn set_fp_flags_f64(&mut self, result: f64, inexact: bool, invalid: bool) {
        let mut flags = 0u64;
        if invalid {
            flags |= FF_NV;
        }
        if !result.is_nan() {
            if result.is_infinite() {
                if inexact {
                    flags |= FF_OF | FF_NX;
                }
            } else if inexact {
                flags |= FF_NX;
                if result == 0.0 || result.abs() < f64::MIN_POSITIVE {
                    flags |= FF_UF;
                }
            }
        }
        if flags != 0 {
            self.set_fflags(flags);
        }
    }

    /// Float-to-int conversion (FCVT.W/WU/L/LU.D): NaN and overflow
    /// saturate to the target max/min with NV set; otherwise the value
    /// is rounded per `rm` (RNE, or RTZ when `rm` is 1 / DYN-to-1)
    /// and NX is set if rounding changed it. Mirrors
    /// [`Self::fcvt_int_f32`] with f64 bounds.
    fn fcvt_int_f64(&mut self, a: f64, rs2: usize, rm: u32) -> Result<u64, Trap> {
        if a.is_nan() {
            self.set_fflags(FF_NV);
            return Ok(match rs2 {
                0 => crate::decode::sext32(i32::MAX as u32),
                1 => crate::decode::sext32(u32::MAX),
                2 => i64::MAX as u64,
                3 => u64::MAX,
                _ => unreachable!("decoder validates FCVT.W/WU/L/LU.D rs2"),
            });
        }
        let rtz = self.rm_is_rtz(rm);
        let rounded = if rtz { a.trunc() } else { a.round_ties_even() };
        let r = rounded;
        let (value, overflow) = match rs2 {
            0 => {
                if r >= 2_147_483_648.0 {
                    (crate::decode::sext32(i32::MAX as u32), true)
                } else if r < -2_147_483_648.0 {
                    (crate::decode::sext32(i32::MIN as u32), true)
                } else {
                    (crate::decode::sext32(r as i32 as u32), false)
                }
            }
            1 => {
                if r < 0.0 || r >= 4_294_967_296.0 {
                    (crate::decode::sext32(u32::MAX), true)
                } else {
                    (crate::decode::sext32(r as u32), false)
                }
            }
            2 => {
                if r >= 9_223_372_036_854_775_808.0 {
                    (i64::MAX as u64, true)
                } else if r < -9_223_372_036_854_775_808.0 {
                    (i64::MIN as u64, true)
                } else {
                    (r as i64 as u64, false)
                }
            }
            3 => {
                if r < 0.0 || r >= 18_446_744_073_709_551_616.0 {
                    (u64::MAX, true)
                } else {
                    (r as u64, false)
                }
            }
            _ => unreachable!("decoder validates FCVT.W/WU/L/LU.D rs2"),
        };
        if overflow {
            self.set_fflags(FF_NV);
        } else if r != a {
            self.set_fflags(FF_NX);
        }
        Ok(value)
    }

    /// Float-to-int conversion (FCVT.W/WU/L/LU.S): NaN and overflow
    /// saturate to the target max/min with NV set; otherwise the value
    /// is rounded per `rm` (RNE, or RTZ when `rm` is 1 / DYN-to-1)
    /// and NX is set if rounding changed it.
    fn fcvt_int_f32(&mut self, a: f32, rs2: usize, rm: u32) -> Result<u64, Trap> {
        if a.is_nan() {
            self.set_fflags(FF_NV);
            return Ok(match rs2 {
                0 => crate::decode::sext32(i32::MAX as u32),
                1 => crate::decode::sext32(u32::MAX),
                2 => i64::MAX as u64,
                3 => u64::MAX,
                _ => unreachable!("decoder validates FCVT.W/WU/L/LU.S rs2"),
            });
        }
        let rtz = self.rm_is_rtz(rm);
        let rounded = if rtz { a.trunc() } else { a.round_ties_even() };
        let r = rounded as f64;
        let (value, overflow) = match rs2 {
            0 => {
                if r >= 2_147_483_648.0 {
                    (crate::decode::sext32(i32::MAX as u32), true)
                } else if r < -2_147_483_648.0 {
                    (crate::decode::sext32(i32::MIN as u32), true)
                } else {
                    (crate::decode::sext32(r as i32 as u32), false)
                }
            }
            1 => {
                if r < 0.0 || r >= 4_294_967_296.0 {
                    (crate::decode::sext32(u32::MAX), true)
                } else {
                    (crate::decode::sext32(r as u32), false)
                }
            }
            2 => {
                if r >= 9_223_372_036_854_775_808.0 {
                    (i64::MAX as u64, true)
                } else if r < -9_223_372_036_854_775_808.0 {
                    (i64::MIN as u64, true)
                } else {
                    (r as i64 as u64, false)
                }
            }
            3 => {
                if r < 0.0 || r >= 18_446_744_073_709_551_616.0 {
                    (u64::MAX, true)
                } else {
                    (r as u64, false)
                }
            }
            _ => unreachable!("decoder validates FCVT.W/WU/L/LU.S rs2"),
        };
        if overflow {
            self.set_fflags(FF_NV);
        } else if r != a as f64 {
            self.set_fflags(FF_NX);
        }
        Ok(value)
    }

    fn execute_csr(&mut self, op: CsrOp, csr: u16, rd: usize, src: CsrSrc) -> Result<(), Trap> {
        // A CSR may only be accessed from its minimum privilege level or
        // above (bits [9:8] of the address). The proven core did not
        // check this; it is spec behaviour, added here.
        let required = ((csr >> 8) & 0x3) as u64;
        if (self.privilege as u64) < required {
            return Err(Trap::new(TrapKind::IllegalInstruction, csr as u64));
        }
        let src_value = match src {
            CsrSrc::Reg(rs1) => self.reg(rs1),
            CsrSrc::Imm(zimm) => zimm,
        };
        let old = self.csrs.read(csr, self.cycles, self.instret, self.cycles);
        // CSRRS/CSRRC with a zero source never writes (read-only access).
        let writes = !(matches!(op, CsrOp::Set | CsrOp::Clear) && src_value == 0);
        // Writes to a read-only CSR (bits [11:10] == 0b11) fault. This
        // covers the counters (0xc00..0xc80) and the M-mode ID
        // registers (0xf11..0xf14), for CSRRW and for CSRRS/CSRRC
        // with a nonzero source. (Round 5: CSRRS to a counter with a
        // nonzero rs1 used to slip through silently, because only the
        // CSRRW form was checked.)
        if writes && (csr >> 10) & 0x3 == 0x3 {
            return Err(Trap::new(TrapKind::IllegalInstruction, csr as u64));
        }
        let new_value = match op {
            CsrOp::Write => src_value,
            CsrOp::Set => old | src_value,
            CsrOp::Clear => old & !src_value,
        };
        if writes {
            self.csrs.write(csr, new_value);
        }
        self.set_reg(rd, old);
        Ok(())
    }
}

// Keep the FP helpers live: F execution lands in a later round, but
// the state accessors must not rot. They are exercised by tests below.

/// fflags bits (fcsr[4:0]): NV invalid, DZ divide-by-zero, OF overflow,
/// UF underflow, NX inexact.
const FF_NV: u64 = 0x10;
const FF_DZ: u64 = 0x08;
const FF_OF: u64 = 0x04;
const FF_UF: u64 = 0x02;
const FF_NX: u64 = 0x01;

/// Exact error of an f64 addition (Knuth TwoSum, round-to-nearest):
/// returns `(s, e)` with `s + e == a + b` exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Canonical quiet NaN — every NaN produced by FP arithmetic is
/// canonicalized to this.
const F32_QNAN: f32 = f32::from_bits(0x7fc0_0000);

/// True for a signaling NaN: exponent all 1s, nonzero mantissa, quiet
/// bit (bit 22) clear.
fn f32_is_signaling_nan(v: f32) -> bool {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x7f_ffff;
    exp == 0xff && mant != 0 && mant & 0x40_0000 == 0
}

/// Canonicalize any NaN to the canonical quiet NaN; other values pass
/// through unchanged (including -0.0 and infinities).
fn canon_f32(v: f32) -> f32 {
    if v.is_nan() {
        F32_QNAN
    } else {
        v
    }
}

/// FMIN with the spec's signed-zero rule (FMIN(-0, +0) = -0) and NaN
/// rule (a NaN operand yields the other operand; both NaN yields NaN).
/// Signaling NaNs are handled by the caller.
fn fmin_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        if a == 0.0 && (a.is_sign_negative() || b.is_sign_negative()) {
            -0.0
        } else {
            a
        }
    } else if a < b {
        a
    } else {
        b
    }
}

/// FMAX with the spec's signed-zero rule (FMAX(-0, +0) = +0) and NaN
/// rule (a NaN operand yields the other operand; both NaN yields NaN).
fn fmax_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        if a == 0.0 && (!a.is_sign_negative() || !b.is_sign_negative()) {
            0.0
        } else {
            a
        }
    } else if a > b {
        a
    } else {
        b
    }
}

/// Convert an exact integer (as f64) to f32: RNE by default, RTZ
/// truncates toward zero (one ulp step when RNE rounded away from zero).
fn fcvt_f32_from_int(exact: f64, rtz: bool) -> f32 {
    let r = exact as f32;
    if !rtz {
        return r;
    }
    if (r as f64) > exact {
        r.next_down()
    } else if (r as f64) < exact {
        r.next_up()
    } else {
        r
    }
}

/// FCLASS.S bit mask, ported from the proven core: bit 0 -inf, 1
/// -normal, 2 -subnormal, 3 -0, 4 +0, 5 +subnormal, 6 +normal,
/// 7 +inf, 8 signaling NaN, 9 quiet NaN.
fn fclass_f32(a: f32) -> u64 {
    let bits = a.to_bits();
    let sign = bits >> 31;
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return if sign == 1 { 1 } else { 1 << 7 };
        }
        if mant & 0x40_0000 != 0 {
            return 1 << 9;
        }
        return 1 << 8;
    }
    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { 1 << 3 } else { 1 << 4 };
        }
        return if sign == 1 { 1 << 2 } else { 1 << 5 };
    }
    if sign == 1 {
        1 << 1
    } else {
        1 << 6
    }
}

// ------------------------------------------------------------------
// D extension (double-precision) helpers. Mirror the f32 helpers
// above, on f64 with raw-bit storage (no NaN-boxing for doubles).
// ------------------------------------------------------------------

/// Canonical quiet NaN for f64 arithmetic results.
const F64_QNAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);

/// True for a signaling NaN: exponent all 1s, nonzero mantissa, quiet
/// bit (bit 51) clear.
fn f64_is_signaling_nan(v: f64) -> bool {
    let bits = v.to_bits();
    let exp = (bits >> 52) & 0x7ff;
    let mant = bits & 0xf_ffff_ffff_ffff;
    exp == 0x7ff && mant != 0 && mant & (1 << 51) == 0
}

/// Canonicalize any NaN to the canonical quiet NaN; other values pass
/// through unchanged (including -0.0 and infinities).
fn canon_f64(v: f64) -> f64 {
    if v.is_nan() {
        F64_QNAN
    } else {
        v
    }
}

/// Split an f64 into (integer mantissa, exponent) with
/// value == mant * 2^exp, mant holding the implicit bit for normals
/// (53 bits) and the raw subnormal mantissa otherwise.
fn f64_parts(v: f64) -> (u64, i32) {
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let mant = bits & 0xf_ffff_ffff_ffff;
    if exp == 0 {
        (mant, -1074)
    } else {
        (mant | (1 << 52), exp - 1023 - 52)
    }
}

/// True iff `a * b == t` exactly, for finite nonzero `a`, `b` and
/// finite nonzero `t`. The 106-bit integer mantissa product is exact,
/// unlike Dekker TwoProd, whose intermediates round for subnormal
/// operands; normalizing both sides to 53-bit mantissas makes the
/// comparison exact.
fn exact_mul_eq(a: f64, b: f64, t: f64) -> bool {
    let (ma, ea) = f64_parts(a);
    let (mb, eb) = f64_parts(b);
    let (mt, et) = f64_parts(t);
    let (mut m, mut e) = (ma as u128 * mb as u128, ea + eb);
    // Normalize the product to a 53-bit mantissa; any nonzero dropped
    // bit means it is not exactly representable — hence != t.
    let bl = 128 - m.leading_zeros();
    if bl > 53 {
        let s = bl - 53;
        if m & ((1u128 << s) - 1) != 0 {
            return false;
        }
        m >>= s;
        e += s as i32;
    } else {
        let s = 53 - bl;
        m <<= s;
        e -= s as i32;
    }
    // Normalize t to a 53-bit mantissa the same way (subnormals shift
    // left; no bits are ever dropped — t is an f64).
    let blt = 64 - mt.leading_zeros();
    let (mut mt2, mut et2) = (mt as u128, et);
    if blt < 53 {
        let s = 53 - blt;
        mt2 <<= s;
        et2 -= s as i32;
    }
    m == mt2 && e == et2
}
/// (Dekker split, constant 2^27 + 1). Exact for finite values whose
/// magnitude is not near overflow/underflow.
fn split_f64(a: f64) -> (f64, f64) {
    const C: f64 = 134217729.0; // 2^27 + 1
    let t = C * a;
    let hi = t - (t - a);
    (hi, a - hi)
}

/// Exact error of an f64 product (Dekker TwoProd): returns `(p, e)`
/// with `p + e == a * b` exactly, for finite operands away from
/// overflow/underflow. The error term is what pins NX for FMUL.D,
/// FDIV.D (via the quotient), FSQRT.D (via the root) and FMA.D.
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split_f64(a);
    let (bh, bl) = split_f64(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, e)
}

/// FMIN.D with the spec's signed-zero rule (FMIN(-0, +0) = -0) and
/// NaN rule (a NaN operand yields the other operand; both NaN yields
/// NaN). Signaling NaNs are handled by the caller.
fn fmin_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        if a == 0.0 && (a.is_sign_negative() || b.is_sign_negative()) {
            -0.0
        } else {
            a
        }
    } else if a < b {
        a
    } else {
        b
    }
}

/// FMAX.D with the spec's signed-zero rule (FMAX(-0, +0) = +0) and
/// NaN rule (a NaN operand yields the other operand; both NaN yields
/// NaN).
fn fmax_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        if a == 0.0 && (!a.is_sign_negative() || !b.is_sign_negative()) {
            0.0
        } else {
            a
        }
    } else if a > b {
        a
    } else {
        b
    }
}

/// Convert an f64 to f32: RNE by default, RTZ truncates toward zero
/// (one ulp step when RNE rounded away from zero). Mirrors
/// [`fcvt_f32_from_int`]; NaN/infinite inputs are handled by the
/// caller.
fn fcvt_f32_from_f64(exact: f64, rtz: bool) -> f32 {
    let r = exact as f32;
    if !rtz {
        return r;
    }
    if (r as f64) > exact {
        r.next_down()
    } else if (r as f64) < exact {
        r.next_up()
    } else {
        r
    }
}

/// Convert an i64 to f64, returning `(value, inexact)`. Exactness is
/// checked on the integer value: the f64 result is an integer-valued
/// float, so truncating it back must reproduce the input. RTZ
/// truncates toward zero (one ulp step when RNE rounded away).
fn fcvt_f64_from_i64(x: i64, rtz: bool) -> (f64, bool) {
    let r = x as f64;
    let inexact = (r as i128) != (x as i128);
    if !rtz || !inexact {
        return (r, inexact);
    }
    if (r as i128) > (x as i128) {
        (r.next_down(), true)
    } else {
        (r.next_up(), true)
    }
}

/// Convert a u64 to f64, returning `(value, inexact)`. Same integer
/// exactness check as [`fcvt_f64_from_i64`]; a result of 2^64 (from
/// rounding u64::MAX up) truncates back to 2^64, which is != x, so
/// it still reports inexact.
fn fcvt_f64_from_u64(x: u64, rtz: bool) -> (f64, bool) {
    let r = x as f64;
    let inexact = (r as u128) != (x as u128);
    if !rtz || !inexact {
        return (r, inexact);
    }
    if (r as u128) > (x as u128) {
        (r.next_down(), true)
    } else {
        (r.next_up(), true)
    }
}

/// FCLASS.D bit mask, ported from the proven core: bit 0 -inf, 1
/// -normal, 2 -subnormal, 3 -0, 4 +0, 5 +subnormal, 6 +normal,
/// 7 +inf, 8 signaling NaN, 9 quiet NaN.
fn fclass_f64(a: f64) -> u64 {
    let bits = a.to_bits();
    let sign = bits >> 63;
    let exp = (bits >> 52) & 0x7ff;
    let mant = bits & 0xf_ffff_ffff_ffff;
    if exp == 0x7ff {
        if mant == 0 {
            return if sign == 1 { 1 } else { 1 << 7 };
        }
        if mant & (1 << 51) != 0 {
            return 1 << 9;
        }
        return 1 << 8;
    }
    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { 1 << 3 } else { 1 << 4 };
        }
        return if sign == 1 { 1 << 2 } else { 1 << 5 };
    }
    if sign == 1 {
        1 << 1
    } else {
        1 << 6
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{
        CSR_FCSR, CSR_FRM, CSR_MCAUSE, CSR_MEDELEG, CSR_MEPC, CSR_MIDELEG, CSR_MIE, CSR_MISA,
        CSR_MSTATUS, CSR_MTVAL, CSR_MTVEC, CSR_SATP, CSR_SCAUSE, CSR_SEPC, CSR_SSTATUS, CSR_STVAL,
        CSR_STVEC, MSTATUS_FS_MASK, MSTATUS_MIE, MSTATUS_MPIE, MSTATUS_MPP_MASK, MSTATUS_MPP_SHIFT,
        MSTATUS_SIE, MSTATUS_SPIE, MSTATUS_SPP_SHIFT,
    };
    use crate::mmu::{FlatMemory, Perms, Sv39Memory};

    fn enc_i(imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
        (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    }

    fn enc_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    }

    fn enc_s(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
        let imm = (imm as u32) & 0xfff;
        ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((imm & 0x1f) << 7) | 0x23
    }

    fn enc_b(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
        let imm = imm as u32;
        (((imm >> 12) & 1) << 31)
            | (((imm >> 5) & 0x3f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (((imm >> 1) & 0xf) << 8)
            | (((imm >> 11) & 1) << 7)
            | 0x63
    }

    fn enc_j(imm: i32, rd: u32) -> u32 {
        let imm = imm as u32;
        (((imm >> 20) & 1) << 31)
            | (((imm >> 1) & 0x3ff) << 21)
            | (((imm >> 11) & 1) << 20)
            | (((imm >> 12) & 0xff) << 12)
            | (rd << 7)
            | 0x6f
    }

    fn enc_u(imm20: u32, rd: u32, opcode: u32) -> u32 {
        ((imm20 & 0xfffff) << 12) | (rd << 7) | opcode
    }

    /// A CPU with `code` loaded at 0x1000, pc = 0x1000, data pages RWX.
    fn cpu_with(code: &[u32]) -> Cpu<FlatMemory> {
        let mut mem = FlatMemory::new(0x1000, 0x10000);
        let mut bytes = Vec::new();
        for word in code {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        assert!(mem.write_bytes(0x1000, &bytes));
        let mut cpu = Cpu::new(mem);
        cpu.pc = 0x1000;
        cpu
    }

    /// A CPU with raw `bytes` loaded at 0x1000, pc = 0x1000.
    /// For mixed 16/32-bit (compressed) programs.
    fn cpu_with_bytes(bytes: &[u8]) -> Cpu<FlatMemory> {
        let mut mem = FlatMemory::new(0x1000, 0x10000);
        assert!(mem.write_bytes(0x1000, bytes));
        let mut cpu = Cpu::new(mem);
        cpu.pc = 0x1000;
        cpu
    }

    /// Pack halfwords (16-bit instructions) into little-endian bytes.
    fn halves_to_bytes(halves: &[u16]) -> Vec<u8> {
        let mut v = Vec::new();
        for h in halves {
            v.extend_from_slice(&h.to_le_bytes());
        }
        v
    }

    /// Pack 32-bit words into little-endian bytes.
    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut v = Vec::new();
        for w in words {
            v.extend_from_slice(&w.to_le_bytes());
        }
        v
    }

    fn enc_amo(funct5: u32, aqrl: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32) -> u32 {
        (((funct5 << 2) | aqrl) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (rd << 7)
            | 0x2f
    }

    /// FP-OP (opcode 0x53): R-format with funct7 / funct3.
    fn enc_fp(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32) -> u32 {
        enc_r(funct7, rs2, rs1, funct3, rd, 0x53)
    }

    /// FMA.S (opcodes 0x43/0x47/0x4b/0x4f): rs3 in bits [31:27],
    /// rm in funct3.
    fn enc_fma(opcode: u32, rs3: u32, rs2: u32, rs1: u32, rm: u32, rd: u32) -> u32 {
        (rs3 << 27) | (rs2 << 20) | (rs1 << 15) | (rm << 12) | (rd << 7) | opcode
    }

    /// FLW (opcode 0x07, funct3 2).
    fn enc_flw(imm: i32, rs1: u32, rd: u32) -> u32 {
        enc_i(imm, rs1, 2, rd, 0x07)
    }

    /// FSW (opcode 0x27, funct3 2).
    fn enc_fsw(imm: i32, rs2: u32, rs1: u32) -> u32 {
        (enc_s(imm, rs2, rs1, 2) & !0x7f) | 0x27
    }

    /// FLD (opcode 0x07, funct3 3).
    fn enc_fld(imm: i32, rs1: u32, rd: u32) -> u32 {
        enc_i(imm, rs1, 3, rd, 0x07)
    }

    /// FSD (opcode 0x27, funct3 3).
    fn enc_fsd(imm: i32, rs2: u32, rs1: u32) -> u32 {
        (enc_s(imm, rs2, rs1, 3) & !0x7f) | 0x27
    }

    /// fflags (low 5 bits of fcsr) for assertions.
    fn fflags(cpu: &Cpu<FlatMemory>) -> u64 {
        cpu.fcsr() & 0x1f
    }

    // --- Compressed (RVC) encoders, used by the Round 3 tests. Each
    // takes the semantic values (register numbers, immediates) and
    // builds the halfword per the spec layouts. ---

    /// CI format (quadrant 1 for c.addi/c.addiw/c.li/c.lui, quadrant 2
    /// for c.slli/c.lwsp/c.ldsp use their own helpers below).
    /// `imm6` is the raw 6-bit field (sign bit at bit 5).
    fn c_ci(funct3: u16, rd: u16, imm6: u16, op: u16) -> u16 {
        ((funct3 & 7) << 13)
            | (((imm6 >> 5) & 1) << 12)
            | ((rd & 0x1f) << 7)
            | ((imm6 & 0x1f) << 2)
            | (op & 3)
    }

    /// CL format, LD/SD-style offsets (uimm[5:3]@[12:10], uimm[7:6]@[6:5]).
    fn c_cl(funct3: u16, rd_p: u16, rs1_p: u16, uimm: u16) -> u16 {
        ((funct3 & 7) << 13)
            | (((uimm >> 3) & 7) << 10)
            | ((rs1_p & 7) << 7)
            | (((uimm >> 6) & 3) << 5)
            | ((rd_p & 7) << 2)
    }

    /// CL format, LW/SW-style offsets (uimm[5:3]@[12:10], uimm[2]@[6],
    /// uimm[6]@[5]).
    fn c_clw(funct3: u16, rd_p: u16, rs1_p: u16, uimm: u16) -> u16 {
        ((funct3 & 7) << 13)
            | (((uimm >> 3) & 7) << 10)
            | ((rs1_p & 7) << 7)
            | (((uimm >> 2) & 1) << 6)
            | (((uimm >> 6) & 1) << 5)
            | ((rd_p & 7) << 2)
    }

    /// CIW format: c.addi4spn.
    fn c_addi4spn(rd_p: u16, nzuimm: u16) -> u16 {
        (((nzuimm >> 4) & 3) << 11)
            | (((nzuimm >> 6) & 0xf) << 7)
            | (((nzuimm >> 2) & 1) << 6)
            | (((nzuimm >> 3) & 1) << 5)
            | ((rd_p & 7) << 2)
    }

    /// c.addi16sp (quadrant 1, funct3 3, rd=x2).
    fn c_addi16sp(imm: i16) -> u16 {
        let imm = imm as u16;
        (3 << 13)
            | (((imm >> 9) & 1) << 12)
            | (2 << 7)
            | (((imm >> 4) & 1) << 6)
            | (((imm >> 6) & 1) << 5)
            | (((imm >> 7) & 3) << 3)
            | (((imm >> 5) & 1) << 2)
            | 1
    }

    /// CB shift format: c.srli (funct2 0), c.srai (funct2 1).
    fn c_cb_shift(funct2: u16, rd_p: u16, shamt: u16) -> u16 {
        (4 << 13)
            | (((shamt >> 5) & 1) << 12)
            | ((funct2 & 3) << 10)
            | ((rd_p & 7) << 7)
            | ((shamt & 0x1f) << 2)
            | 1
    }

    /// c.andi (CB format, funct2 2).
    fn c_andi(rd_p: u16, imm6: u16) -> u16 {
        (4 << 13)
            | (((imm6 >> 5) & 1) << 12)
            | (2 << 10)
            | ((rd_p & 7) << 7)
            | ((imm6 & 0x1f) << 2)
            | 1
    }

    /// CA format: c.sub/c.xor/c.or/c.and (bit12 0) and c.subw/c.addw
    /// (bit12 1). `sub` is bits[6:5]: 0=sub, 1=xor/addw, 2=or, 3=and;
    /// funct2=3 (bits[11:10]) marks the CA arithmetic group.
    fn c_ca(sub: u16, bit12: u16, rd_p: u16, rs2_p: u16) -> u16 {
        (4 << 13)
            | ((bit12 & 1) << 12)
            | (3 << 10)
            | ((rd_p & 7) << 7)
            | ((sub & 3) << 5)
            | ((rs2_p & 7) << 2)
            | 1
    }

    /// CJ format: c.j (funct3 5).
    fn c_cj(funct3: u16, imm: i16) -> u16 {
        let imm = imm as u16;
        ((funct3 & 7) << 13)
            | (((imm >> 11) & 1) << 12)
            | (((imm >> 4) & 1) << 11)
            | (((imm >> 8) & 3) << 9)
            | (((imm >> 10) & 1) << 8)
            | (((imm >> 6) & 1) << 7)
            | (((imm >> 7) & 1) << 6)
            | (((imm >> 1) & 7) << 3)
            | (((imm >> 5) & 1) << 2)
            | 1
    }

    /// CB branch format: c.beqz (funct3 6), c.bnez (funct3 7).
    fn c_cb_branch(funct3: u16, rs1_p: u16, imm: i16) -> u16 {
        let imm = imm as u16;
        ((funct3 & 7) << 13)
            | (((imm >> 8) & 1) << 12)
            | (((imm >> 3) & 3) << 10)
            | ((rs1_p & 7) << 7)
            | (((imm >> 6) & 3) << 5)
            | (((imm >> 1) & 3) << 3)
            | (((imm >> 5) & 1) << 2)
            | 1
    }

    /// CR format (quadrant 2, funct3 4): c.jr/c.mv/c.ebreak/c.jalr/c.add.
    fn c_cr(rd: u16, rs2: u16, bit12: u16) -> u16 {
        (4 << 13) | ((bit12 & 1) << 12) | ((rd & 0x1f) << 7) | ((rs2 & 0x1f) << 2) | 2
    }

    /// c.lwsp (CI format, quadrant 2).
    fn c_lwsp(rd: u16, uimm: u16) -> u16 {
        (2 << 13)
            | (((uimm >> 5) & 1) << 12)
            | ((rd & 0x1f) << 7)
            | (((uimm >> 2) & 7) << 4)
            | (((uimm >> 6) & 3) << 2)
            | 2
    }

    /// c.ldsp (CI format, quadrant 2).
    fn c_ldsp(rd: u16, uimm: u16) -> u16 {
        (3 << 13)
            | (((uimm >> 5) & 1) << 12)
            | ((rd & 0x1f) << 7)
            | (((uimm >> 3) & 3) << 5)
            | (((uimm >> 6) & 7) << 2)
            | 2
    }

    /// c.swsp (CSS format).
    fn c_swsp(rs2: u16, uimm: u16) -> u16 {
        (6 << 13) | (((uimm >> 2) & 0xf) << 9) | (((uimm >> 6) & 3) << 7) | ((rs2 & 0x1f) << 2) | 2
    }

    /// c.sdsp (CSS format).
    fn c_sdsp(rs2: u16, uimm: u16) -> u16 {
        (7 << 13) | (((uimm >> 3) & 7) << 10) | (((uimm >> 6) & 7) << 7) | ((rs2 & 0x1f) << 2) | 2
    }

    #[test]
    fn lui_and_auipc() {
        let mut cpu = cpu_with(&[enc_u(0x12345, 1, 0x37), enc_u(0xfffff, 2, 0x17)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 0x1234_5000);
        // auipc x2, 0xfffff at pc 0x1004: sext(0xfffff)<<12 = -0x1000,
        // so x2 = 0x1004 - 0x1000 = 4.
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 4);
    }

    #[test]
    fn addi_negative_immediate() {
        let mut cpu = cpu_with(&[enc_i(-42, 0, 0, 1, 0x13)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), (-42i64) as u64);
    }

    #[test]
    fn x0_is_hardwired() {
        let mut cpu = cpu_with(&[
            enc_i(7, 0, 0, 0, 0x13), // addi x0, x0, 7 (no-op)
            enc_u(0x12345, 0, 0x37), // lui x0, ... (no-op)
        ]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(0), 0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(0), 0);
        assert_eq!(cpu.regs[0], 0);
    }

    #[test]
    fn jal_sets_link_and_jumps() {
        let mut cpu = cpu_with(&[
            enc_j(8, 1),
            enc_i(1, 0, 0, 2, 0x13),
            enc_i(2, 0, 0, 3, 0x13),
        ]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 0x1004); // link = pc + 4
        assert_eq!(cpu.pc, 0x1008); // skipped the middle instruction
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(2), 0); // skipped
    }

    #[test]
    fn jalr_clears_bit_zero() {
        let mut cpu = cpu_with(&[enc_i(0, 2, 0, 1, 0x67)]);
        cpu.set_reg(2, 0x1003);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1002); // 0x1003 & !1
        assert_eq!(cpu.reg(1), 0x1004); // link
    }

    #[test]
    fn branches_taken_and_not_taken() {
        // beq x1, x2, +8 ; addi x3, x0, 1 ; addi x3, x0, 2
        let code = [
            enc_b(8, 2, 1, 0),
            enc_i(1, 0, 0, 3, 0x13),
            enc_i(2, 0, 0, 3, 0x13),
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 5);
        cpu.set_reg(2, 5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1008);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 2);

        // Not taken when unequal.
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 5);
        cpu.set_reg(2, 6);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
    }

    #[test]
    fn blt_signed_vs_bltu_unsigned() {
        // blt x1, x2, +8 with x1 = -1, x2 = 1: taken (signed).
        let mut cpu = cpu_with(&[enc_b(8, 2, 1, 4)]);
        cpu.set_reg(1, u64::MAX);
        cpu.set_reg(2, 1);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1008);
        // bltu x1, x2, +8 with the same values: NOT taken (unsigned).
        let mut cpu = cpu_with(&[enc_b(8, 2, 1, 6)]);
        cpu.set_reg(1, u64::MAX);
        cpu.set_reg(2, 1);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
    }

    #[test]
    fn loads_sign_extend() {
        let mut cpu = cpu_with(&[
            enc_u(0x2, 10, 0x37),     // lui x10, 0x2 -> 0x2000
            enc_i(0, 10, 0, 1, 0x03), // lb x1, 0(x10)
            enc_i(0, 10, 4, 2, 0x03), // lbu x2, 0(x10)
            enc_i(0, 10, 2, 3, 0x03), // lw x3, 0(x10)
            enc_i(0, 10, 3, 4, 0x03), // ld x4, 0(x10)
            enc_i(0, 10, 6, 5, 0x03), // lwu x5, 0(x10)
        ]);
        cpu.bus
            .write_bytes(0x2000, &[0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0xffff_ffff_ffff_ff80); // lb 0x80 -> -128
        assert_eq!(cpu.reg(2), 0x80); // lbu 0x80 -> 128
        assert_eq!(cpu.reg(3), 0xffff_ffff_ffff_ff80); // lw sign-extends
        assert_eq!(cpu.reg(4), 0xffff_ffff_ffff_ff80); // ld
        assert_eq!(cpu.reg(5), 0xffff_ff80); // lwu zero-extends
    }

    #[test]
    fn stores_round_trip() {
        let mut cpu = cpu_with(&[
            enc_u(0x2, 10, 0x37),     // lui x10, 0x2 -> 0x2000
            enc_i(-1, 0, 0, 1, 0x13), // addi x1, x0, -1
            enc_s(0, 1, 10, 0),       // sb x1, 0(x10)
            enc_s(2, 1, 10, 1),       // sh x1, 2(x10)
            enc_s(4, 1, 10, 2),       // sw x1, 4(x10)
            enc_s(8, 1, 10, 3),       // sd x1, 8(x10)
        ]);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        let mut buf = [0u8; 16];
        assert!(cpu.bus.read_bytes(0x2000, &mut buf));
        assert_eq!(&buf[0..2], &[0xff, 0x00]);
        assert_eq!(&buf[2..4], &[0xff, 0xff]);
        assert_eq!(&buf[4..8], &[0xff, 0xff, 0xff, 0xff]);
        assert_eq!(&buf[8..16], &[0xff; 8]);
    }

    #[test]
    fn w_variants_sign_extend() {
        let mut cpu = cpu_with(&[
            enc_i(0x7ff, 0, 0, 1, 0x13), // addi x1, x0, 0x7ff
            enc_i(1, 1, 0, 1, 0x1b),     // addiw x1, x1, 1 -> 0x800 (positive)
            enc_i(1, 1, 0, 1, 0x1b),     // addiw x1, x1, 1 -> 0x801
            enc_i(0x7ff, 1, 0, 1, 0x1b), // addiw x1, x1, 0x7ff -> 0x1000
        ]);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0x1000);
        // addiw that overflows 32 bits sign-extends: 0x7fffffff + 1.
        let mut cpu = cpu_with(&[
            enc_u(0x7ffff, 1, 0x37),    // lui x1, 0x7ffff -> 0x7ffff000
            enc_i(2047, 1, 0, 1, 0x1b), // addiw x1, x1, 2047 -> 0x7ffff7ff
            enc_i(2047, 1, 0, 1, 0x1b), // addiw x1, x1, 2047 -> 0x7ffffffe
            enc_i(1, 1, 0, 1, 0x1b),    // addiw x1, x1, 1 -> 0x7fffffff
            enc_i(1, 1, 0, 1, 0x1b),    // addiw x1, x1, 1 -> 0x80000000 -> sext
        ]);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0xffff_ffff_8000_0000);
    }

    #[test]
    fn shifts_and_logic() {
        let mut cpu = cpu_with(&[
            enc_i(1, 0, 0, 1, 0x13),       // addi x1, x0, 1
            enc_i(63, 1, 1, 1, 0x13),      // slli x1, x1, 63
            enc_i(63, 1, 5, 1, 0x13),      // srli x1, x1, 63 -> 1
            enc_i(0, 1, 0, 2, 0x13),       // addi x2, x1, 0
            enc_r(0, 2, 1, 5, 3, 0x33),    // srl x3, x1, x2 (shift by 1)
            enc_r(0x20, 2, 1, 5, 4, 0x33), // sra x4, x1, x2
        ]);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 1);
        assert_eq!(cpu.reg(3), 0); // 1 >> 1
        assert_eq!(cpu.reg(4), 0); // arithmetic same for positive
                                   // srai on a negative value keeps the sign.
        let mut cpu = cpu_with(&[
            enc_i(-8, 0, 0, 1, 0x13),              // addi x1, x0, -8
            enc_i((0x20 << 5) | 2, 1, 5, 1, 0x13), // srai x1, x1, 2 -> -2
        ]);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), (-2i64) as u64);
    }

    #[test]
    fn slti_and_sltiu() {
        let mut cpu = cpu_with(&[
            enc_i(-1, 0, 0, 1, 0x13), // addi x1, x0, -1
            enc_i(0, 1, 2, 2, 0x13),  // slti x2, x1, 0 -> 1 (-1 < 0 signed)
            enc_i(0, 1, 3, 3, 0x13),  // sltiu x3, x1, 0 -> 0 (huge unsigned)
            enc_i(1, 1, 3, 4, 0x13),  // sltiu x4, x1, 1 -> 0
        ]);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(2), 1);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(cpu.reg(4), 0);
    }

    #[test]
    fn fence_is_a_noop() {
        let mut cpu = cpu_with(&[0x0000_000f, 0x0000_100f]); // fence, fence.i
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.pc, 0x1008);
    }

    #[test]
    fn ecall_reports_privilege() {
        // Round 6a: an ECALL is a taken trap now — mepc is the ECALL's
        // own address, mcause is 8/9/11 by mode, pc is the handler
        // (mtvec, 0 by default), and the privilege is M with MPP
        // saving the mode the ECALL came from.
        let mut cpu = cpu_with(&[0x0000_0073]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallU));
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 8);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0);
        assert_eq!(cpu.pc, 0);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(
            cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_MPP_MASK,
            (PrivilegeMode::User as u64) << MSTATUS_MPP_SHIFT
        );
        let mut cpu = cpu_with(&[0x0000_0073]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallS));
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 9);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        let mut cpu = cpu_with(&[0x0000_0073]);
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallM));
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 11);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
    }

    #[test]
    fn ebreak_reports_event() {
        // Round 6a: an EBREAK is a taken trap — mepc/mtval are the
        // EBREAK's address, mcause is 3, pc is the handler.
        let mut cpu = cpu_with(&[0x0010_0073]);
        assert_eq!(cpu.step(), StepOutcome::Ebreak);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 3);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0x1000);
        assert_eq!(cpu.pc, 0);
    }

    #[test]
    fn illegal_instruction_traps() {
        // fmv.d.x f1, x2 (funct7 0x79) does not exist — permanently
        // illegal. (FLD used to be the example here; D landed in
        // Round 4b.)
        let fmvdx = enc_fp(0x79, 0, 2, 0, 1);
        let mut cpu = cpu_with(&[fmvdx]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
        // Round 6a: the trap is taken — mepc is the faulting
        // instruction, pc is the handler (mtvec, 0 by default).
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 2);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), fmvdx as u64);
        assert_eq!(cpu.pc, 0);
        // run() stops on the trap
        let mut cpu = cpu_with(&[fmvdx]);
        assert_eq!(
            cpu.run(10),
            RunOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
    }

    #[test]
    fn misaligned_and_unmapped_faults() {
        // lw from a misaligned address
        let mut cpu = cpu_with(&[
            enc_u(0x2, 10, 0x37),     // lui x10, 0x2 -> 0x2000
            enc_i(2, 10, 2, 1, 0x03), // lw x1, 2(x10)
        ]);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2002))
        );
        // lw from unmapped memory (0x0 is outside the FlatMemory region)
        let mut cpu = cpu_with(&[enc_i(0, 0, 2, 1, 0x03)]);
        assert_eq!(
            cpu.run(1),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAccessFault, 0))
        );
        // store to a read-only page
        let mut cpu = cpu_with(&[
            enc_u(0x2, 10, 0x37), // lui x10, 0x2 -> 0x2000
            enc_s(0, 0, 10, 3),   // sd x0, 0(x10)
        ]);
        cpu.bus.map(0x2000, 0x1000, Perms::R);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAccessFault, 0x2000))
        );
    }

    #[test]
    fn fetch_from_unmapped_memory_faults() {
        let mut cpu = Cpu::new(FlatMemory::new(0x1000, 0x10000));
        cpu.pc = 0x0; // outside the FlatMemory region
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::InstructionAccessFault, 0))
        );
    }

    #[test]
    fn misaligned_pc_traps() {
        // An odd pc still faults (IALIGN=16: 2-byte alignment only).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.pc = 0x1001;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::InstructionAddressMisaligned, 0x1001))
        );
        // ...but a 2-byte-aligned pc is a valid fetch address now: the
        // upper half of this word is c.nop (0x0001).
        let mut cpu = cpu_with(&[0x0001_0095]);
        cpu.pc = 0x1002;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
    }

    #[test]
    fn csr_read_write_set_clear() {
        // csrrw x1, mtvec, x2 ; csrrs x3, mtvec, x4 ; csrrc x5, mtvec, x6
        let mut cpu = cpu_with(&[
            enc_i(CSR_MTVEC as i32, 2, 1, 1, 0x73), // csrrw
            enc_i(CSR_MTVEC as i32, 4, 2, 3, 0x73), // csrrs
            enc_i(CSR_MTVEC as i32, 6, 3, 5, 0x73), // csrrc
        ]);
        cpu.set_reg(2, 0x1000);
        cpu.set_reg(4, 0x00f0);
        cpu.set_reg(6, 0x00f0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        // csrrw returned old (0), wrote 0x1000
        assert_eq!(cpu.reg(1), 0);
        // csrrs returned 0x1000, set 0x00f0 -> 0x10f0
        assert_eq!(cpu.reg(3), 0x1000);
        // csrrc returned 0x10f0, cleared 0x00f0 -> 0x1000
        assert_eq!(cpu.reg(5), 0x10f0);
        assert_eq!(cpu.csrs.raw(CSR_MTVEC), 0x1000);
    }

    #[test]
    fn csr_immediate_forms_and_zero_source_no_write() {
        // csrrwi x1, mtvec, 7 ; csrrsi x2, mtvec, 0 (no write) ; csrrci x3, mtvec, 0
        let mut cpu = cpu_with(&[
            enc_i(CSR_MTVEC as i32, 7, 5, 1, 0x73), // csrrwi
            enc_i(CSR_MTVEC as i32, 0, 6, 2, 0x73), // csrrsi x2, mtvec, 0
            enc_i(CSR_MTVEC as i32, 0, 7, 3, 0x73), // csrrci x3, mtvec, 0
        ]);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0); // old mtvec
        assert_eq!(cpu.reg(2), 7); // read back 7, no write happened
        assert_eq!(cpu.reg(3), 7);
        assert_eq!(cpu.csrs.raw(CSR_MTVEC), 7);
    }

    #[test]
    fn csr_read_only_counter_write_faults() {
        // csrrw x1, cycle, x2 faults; csrrs x1, cycle, x0 reads fine.
        let mut cpu = cpu_with(&[enc_i(0xc00, 2, 1, 1, 0x73)]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0xc00))
        );
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.cycles = 40; // step() increments first, so the read sees 41
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 41); // cycle read
    }

    #[test]
    fn csr_read_only_write_faults_for_all_write_forms() {
        // Round 5: CSRRS/CSRRC with a nonzero source is a write, so
        // it faults on a read-only CSR just like CSRRW does.
        // csrrs x1, cycle, x2 (rs1 = x2 != 0) faults.
        let mut cpu = cpu_with(&[enc_i(0xc00, 2, 2, 1, 0x73)]);
        cpu.set_reg(2, 1);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0xc00))
        );
        // csrrc x1, cycle, x2 faults too.
        let mut cpu = cpu_with(&[enc_i(0xc00, 2, 3, 1, 0x73)]);
        cpu.set_reg(2, 1);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0xc00))
        );
        // csrrsi x1, cycle, 1 (immediate form, nonzero) faults.
        let mut cpu = cpu_with(&[enc_i(0xc00, 1, 6, 1, 0x73)]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0xc00))
        );
        // csrrs x1, cycle, x0 (zero source) is a pure read: fine.
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.cycles = 40;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 41);
        // csrrw to mhartid (0xf14, read-only, M-level) faults in
        // M-mode too — not just the counters.
        let mut cpu = cpu_with(&[enc_i(0xf14, 2, 1, 1, 0x73)]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0xf14))
        );
        // ...but csrrs mhartid, x0 still reads fine.
        let mut cpu = cpu_with(&[enc_i(0xf14, 0, 2, 1, 0x73)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 0);
    }

    #[test]
    fn csr_privilege_check() {
        // U-mode may not touch mstatus (0x300 needs M).
        let mut cpu = cpu_with(&[enc_i(0x300, 0, 2, 1, 0x73)]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0x300))
        );
        // ...but may read fflags (0x001, U-level).
        let mut cpu = cpu_with(&[enc_i(0x001, 0, 2, 1, 0x73)]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(cpu.step(), StepOutcome::Ran);
    }

    #[test]
    fn csr_sstatus_and_satp_behaviour() {
        // csrrw sstatus, then csrrw satp, from M-mode.
        let mut cpu = cpu_with(&[
            enc_i(CSR_SSTATUS as i32, 2, 1, 1, 0x73),
            enc_i(CSR_SATP as i32, 2, 1, 1, 0x73),
        ]);
        cpu.set_reg(2, u64::MAX);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK, MSTATUS_FS_MASK);
        // satp: Sv39 accepted, Sv57 ignored (via csrrw).
        cpu.set_reg(2, 8u64 << 60);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.csrs.raw(CSR_SATP), 8u64 << 60);
        let mut cpu = cpu_with(&[enc_i(CSR_SATP as i32, 2, 1, 1, 0x73)]);
        cpu.set_reg(2, 10u64 << 60); // Sv57
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.csrs.raw(CSR_SATP), 0); // write ignored
    }

    #[test]
    fn fcsr_and_nan_boxing() {
        let mut cpu = cpu_with(&[enc_i(CSR_FCSR as i32, 2, 1, 1, 0x73)]);
        cpu.set_reg(2, 0b101_10011);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.fcsr(), 0b101_10011);
        // NaN-boxing: canonical f32 NaN boxes with all-ones upper half.
        cpu.set_f32(1, f32::from_bits(0x7fc0_0000));
        assert_eq!(cpu.fregs[1], 0xffff_ffff_7fc0_0000);
        assert_eq!(cpu.f32_of(1).to_bits(), 0x7fc0_0000);
        // A plain f32 value boxes the same way.
        cpu.set_f32(2, 1.5);
        assert_eq!(cpu.fregs[2], 0xffff_ffff_3fc0_0000);
        // FP state marks FS dirty in mstatus.
        assert_eq!(cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK, MSTATUS_FS_MASK);
        // f64 stores raw bits.
        cpu.set_f64(3, 2.5);
        assert_eq!(cpu.fregs[3], 2.5f64.to_bits());
        assert_eq!(cpu.f64_of(3), 2.5);
    }

    #[test]
    fn run_executes_a_small_program() {
        // x1 = 0; loop: x1 += 1; x2 += 1; blt x2, 5, loop; ebreak
        // addi x1, x0, 0 @0x1000
        // addi x2, x0, 0 @0x1004
        // addi x1, x1, 1 @0x1008
        // addi x2, x2, 1 @0x100c
        // addi x3, x0, 5 @0x1010
        // blt x2, x3, -12 @0x1014 (back to 0x1008)
        // ebreak @0x1018
        let code = [
            enc_i(0, 0, 0, 1, 0x13),
            enc_i(0, 0, 0, 2, 0x13),
            enc_i(1, 1, 0, 1, 0x13),
            enc_i(1, 2, 0, 2, 0x13),
            enc_i(5, 0, 0, 3, 0x13),
            enc_b(-12, 3, 2, 4),
            0x0010_0073,
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(100), RunOutcome::Ebreak);
        assert_eq!(cpu.reg(1), 5);
        assert_eq!(cpu.reg(2), 5);
        // 2 setup + 5 iterations x 4 instructions + ebreak.
        assert_eq!(cpu.instret, 2 + 5 * 4 + 1);
    }

    // ------------------------------------------------------------------
    // Round 3: M extension
    // ------------------------------------------------------------------

    #[test]
    fn mul_and_mulh_variants() {
        // x1 = INT64_MIN (lui 0x80000, then slli 32), x2 = -1.
        // MUL low = INT64_MIN * -1 = 2^63 -> 0x8000...0.
        // MULH (signed x signed): product 2^63, high = 0.
        // MULHSU (signed x unsigned): INT64_MIN * (2^64-1) = -2^127+2^63,
        //   high = -2^63 = 0x8000...0 — this is what distinguishes it
        //   from MULH (0) and from the proven core's zero-extended
        //   MULH (which would give MULHU's 0x7fff...f).
        // MULHU (unsigned x unsigned): 2^63 * (2^64-1), high = 2^63-1.
        let code = [
            enc_u(0x80000, 1, 0x37),       // lui x1, 0x80000
            enc_i(32, 1, 1, 1, 0x13),      // slli x1, x1, 32 -> INT64_MIN
            enc_i(-1, 0, 0, 2, 0x13),      // addi x2, x0, -1
            enc_r(0x01, 2, 1, 0, 3, 0x33), // mul x3, x1, x2
            enc_r(0x01, 2, 1, 1, 4, 0x33), // mulh x4, x1, x2
            enc_r(0x01, 2, 1, 2, 5, 0x33), // mulhsu x5, x1, x2
            enc_r(0x01, 2, 1, 3, 6, 0x33), // mulhu x6, x1, x2
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(7), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 0x8000_0000_0000_0000);
        assert_eq!(cpu.reg(4), 0);
        assert_eq!(cpu.reg(5), 0x8000_0000_0000_0000);
        assert_eq!(cpu.reg(6), 0x7fff_ffff_ffff_ffff);
        // A small positive product: 6 * 7 = 42, high 0 in all forms.
        let code = [
            enc_i(6, 0, 0, 1, 0x13),
            enc_i(7, 0, 0, 2, 0x13),
            enc_r(0x01, 2, 1, 0, 3, 0x33),
            enc_r(0x01, 2, 1, 1, 4, 0x33),
            enc_r(0x01, 2, 1, 3, 5, 0x33),
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 42);
        assert_eq!(cpu.reg(4), 0);
        assert_eq!(cpu.reg(5), 0);
    }

    #[test]
    fn div_and_rem_edge_cases() {
        // x1 = -7, x2 = 2, x3 = 0, x4 = INT64_MIN, x5 = -1.
        let code = [
            enc_i(-7, 0, 0, 1, 0x13),
            enc_i(2, 0, 0, 2, 0x13),
            enc_u(0x80000, 4, 0x37),  // lui x4, 0x80000
            enc_i(32, 4, 1, 4, 0x13), // slli x4, x4, 32 -> INT64_MIN
            enc_i(-1, 0, 0, 5, 0x13),
            enc_r(0x01, 2, 1, 4, 6, 0x33),  // div x6, x1, x2 -> -3
            enc_r(0x01, 2, 1, 6, 7, 0x33),  // rem x7, x1, x2 -> -1
            enc_r(0x01, 3, 1, 4, 8, 0x33),  // div x8, x1, x0 -> -1
            enc_r(0x01, 3, 1, 6, 9, 0x33),  // rem x9, x1, x0 -> -7
            enc_r(0x01, 2, 1, 5, 10, 0x33), // divu x10, x1, x2 -> (2^64-7)/2
            enc_r(0x01, 2, 1, 7, 11, 0x33), // remu x11, x1, x2 -> 1
            enc_r(0x01, 5, 4, 4, 12, 0x33), // div x12, x4, x5 -> INT64_MIN
            enc_r(0x01, 5, 4, 6, 13, 0x33), // rem x13, x4, x5 -> 0
            enc_r(0x01, 3, 1, 5, 14, 0x33), // divu x14, x1, x0 -> MAX
            enc_r(0x01, 3, 1, 7, 15, 0x33), // remu x15, x1, x0 -> -7
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(15), RunOutcome::Completed);
        assert_eq!(cpu.reg(6), (-3i64) as u64);
        assert_eq!(cpu.reg(7), (-1i64) as u64);
        assert_eq!(cpu.reg(8), u64::MAX);
        assert_eq!(cpu.reg(9), (-7i64) as u64);
        assert_eq!(cpu.reg(10), (u64::MAX - 6) / 2);
        assert_eq!(cpu.reg(11), 1);
        assert_eq!(cpu.reg(12), i64::MIN as u64);
        assert_eq!(cpu.reg(13), 0);
        assert_eq!(cpu.reg(14), u64::MAX);
        assert_eq!(cpu.reg(15), (-7i64) as u64);
    }

    #[test]
    fn mulw_divw_remw() {
        // x1 = -1 (low32 0xffffffff), x2 = 2, x3 = INT32_MIN.
        let code = [
            enc_i(-1, 0, 0, 1, 0x13),
            enc_i(2, 0, 0, 2, 0x13),
            enc_u(0x80000, 3, 0x37), // lui x3, 0x80000 -> sext(0x80000000)
            enc_r(0x01, 2, 1, 0, 6, 0x3b), // mulw x6, x1, x2 -> sext(0xfffffffe)
            enc_r(0x01, 2, 1, 4, 7, 0x3b), // divw x7, x1, x2 -> 0
            enc_r(0x01, 2, 1, 6, 8, 0x3b), // remw x8, x1, x2 -> -1
            enc_r(0x01, 0, 1, 4, 9, 0x3b), // divw x9, x1, x0 -> -1
            enc_r(0x01, 0, 1, 6, 10, 0x3b), // remw x10, x1, x0 -> -1
            enc_r(0x01, 1, 3, 4, 11, 0x3b), // divw x11, x3, x1 -> INT32_MIN
            enc_r(0x01, 1, 3, 6, 12, 0x3b), // remw x12, x3, x1 -> 0
            enc_r(0x01, 2, 1, 5, 13, 0x3b), // divuw x13, x1, x2 -> 0x7fffffff
            enc_r(0x01, 2, 1, 7, 14, 0x3b), // remuw x14, x1, x2 -> 1
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(12), RunOutcome::Completed);
        assert_eq!(cpu.reg(6), 0xffff_ffff_ffff_fffe);
        assert_eq!(cpu.reg(7), 0);
        assert_eq!(cpu.reg(8), u64::MAX);
        assert_eq!(cpu.reg(9), u64::MAX);
        assert_eq!(cpu.reg(10), u64::MAX);
        assert_eq!(cpu.reg(11), 0xffff_ffff_8000_0000);
        assert_eq!(cpu.reg(12), 0);
        assert_eq!(cpu.reg(13), 0x7fff_ffff);
        assert_eq!(cpu.reg(14), 1);
    }

    // ------------------------------------------------------------------
    // Round 3: A extension
    // ------------------------------------------------------------------

    #[test]
    fn amo_ops_d() {
        // x10 = 0x2000, mem[0x2000] starts at 10.
        let code = [
            enc_u(0x2, 10, 0x37),          // lui x10, 0x2
            enc_i(5, 0, 0, 2, 0x13),       // addi x2, x0, 5
            enc_amo(0, 0, 2, 10, 3, 1),    // amoadd.d x1, x2, (x10)
            enc_i(7, 0, 0, 3, 0x13),       // addi x3, x0, 7
            enc_amo(1, 0, 3, 10, 3, 4),    // amoswap.d x4, x3, (x10)
            enc_i(0b1010, 0, 0, 5, 0x13),  // addi x5, x0, 0b1010
            enc_amo(4, 0, 5, 10, 3, 6),    // amoxor.d x6, x5, (x10)
            enc_i(0b1100, 0, 0, 7, 0x13),  // addi x7, x0, 0b1100
            enc_amo(8, 0, 7, 10, 3, 8),    // amoor.d x8, x7, (x10)
            enc_i(0b0110, 0, 0, 9, 0x13),  // addi x9, x0, 0b0110
            enc_amo(12, 0, 9, 10, 3, 11),  // amoand.d x11, x9, (x10)
            enc_i(-3, 0, 0, 12, 0x13),     // addi x12, x0, -3
            enc_amo(16, 0, 12, 10, 3, 13), // amomin.d x13, x12, (x10)
            enc_i(100, 0, 0, 14, 0x13),    // addi x14, x0, 100
            enc_amo(20, 0, 14, 10, 3, 15), // amomax.d x15, x14, (x10)
            enc_i(-1, 0, 0, 16, 0x13),     // addi x16, x0, -1
            enc_amo(24, 0, 16, 10, 3, 17), // amominu.d x17, x16, (x10)
            enc_i(200, 0, 0, 18, 0x13),    // addi x18, x0, 200
            enc_amo(28, 0, 18, 10, 3, 19), // amomaxu.d x19, x18, (x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &10u64.to_le_bytes());
        assert_eq!(cpu.run(19), RunOutcome::Completed);
        // amoadd: rd=10, mem 10+5=15
        assert_eq!(cpu.reg(1), 10);
        // amoswap: rd=15, mem=7
        assert_eq!(cpu.reg(4), 15);
        // amoxor: rd=7, mem=7^10=13
        assert_eq!(cpu.reg(6), 7);
        // amoor: rd=13, mem=13|12=13
        assert_eq!(cpu.reg(8), 13);
        // amoand: rd=13, mem=13&6=4
        assert_eq!(cpu.reg(11), 13);
        // amomin (signed): rd=4, mem=min(4,-3)=-3
        assert_eq!(cpu.reg(13), 4);
        // amomax (signed): rd=-3, mem=max(-3,100)=100
        assert_eq!(cpu.reg(15), (-3i64) as u64);
        // amominu (unsigned): rd=100, mem=min(100, 2^64-1)=100
        assert_eq!(cpu.reg(17), 100);
        // amomaxu (unsigned): rd=100, mem=max(100,200)=200
        assert_eq!(cpu.reg(19), 100);
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(200));
    }

    #[test]
    fn amo_ops_w_sign_extend() {
        // W forms operate on 32 bits and sign-extend the old value
        // into rd. mem[0x2000] = 0x8000_0000 (INT32_MIN).
        let code = [
            enc_u(0x2, 10, 0x37),        // lui x10, 0x2
            enc_i(-1, 0, 0, 2, 0x13),    // addi x2, x0, -1
            enc_amo(0, 0, 2, 10, 2, 1),  // amoadd.w x1, x2, (x10)
            enc_amo(1, 0, 2, 10, 2, 3),  // amoswap.w x3, x2, (x10)
            enc_amo(16, 0, 2, 10, 2, 4), // amomin.w x4, x2, (x10)
            enc_amo(20, 0, 2, 10, 2, 5), // amomax.w x5, x2, (x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &0x8000_0000u32.to_le_bytes());
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        // amoadd.w: rd=sext(0x80000000), mem=0x7fffffff
        assert_eq!(cpu.reg(1), 0xffff_ffff_8000_0000);
        // amoswap.w: rd=sext(0x7fffffff), mem=0xffffffff
        assert_eq!(cpu.reg(3), 0x7fff_ffff);
        // amomin.w (signed): min(-1, -1) = -1; rd=sext(0xffffffff)
        assert_eq!(cpu.reg(4), 0xffff_ffff_ffff_ffff);
        // amomax.w (signed): max(-1, -1) = -1; rd=sext(0xffffffff)
        assert_eq!(cpu.reg(5), 0xffff_ffff_ffff_ffff);
        assert_eq!(cpu.bus.read_u32(0x2000), Ok(0xffff_ffff));
    }

    #[test]
    fn amo_aq_rl_bits_accepted() {
        // amoadd.d with aq=1, rl=1 (aqrl=0b11) behaves like plain amoadd.
        let code = [
            enc_u(0x2, 10, 0x37),
            enc_i(5, 0, 0, 2, 0x13),
            enc_amo(0, 0b11, 2, 10, 3, 1),
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &10u64.to_le_bytes());
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 10);
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(15));
    }

    #[test]
    fn lr_sc_success_and_failure() {
        // lr.d / sc.d success, then sc.d to another address fails,
        // then lr.d + intervening store clears the reservation.
        let code = [
            enc_u(0x2, 10, 0x37),          // lui x10, 0x2 -> 0x2000
            enc_i(8, 0, 0, 11, 0x13),      // addi x11, x0, 8
            enc_r(0, 11, 10, 0, 10, 0x33), // add x10, x10, x11 -> 0x2008
            enc_amo(2, 0, 0, 10, 3, 1),    // lr.d x1, (x10)
            enc_i(42, 0, 0, 2, 0x13),      // addi x2, x0, 42
            enc_amo(3, 0, 2, 10, 3, 3),    // sc.d x3, x2, (x10) -> 0
            enc_amo(2, 0, 0, 10, 3, 4),    // lr.d x4, (x10) again
            enc_u(0x2, 12, 0x37),          // lui x12, 0x2 -> 0x2000
            enc_amo(3, 0, 2, 12, 3, 5),    // sc.d x5, x2, (x12) -> 1 (wrong addr)
            enc_amo(2, 0, 0, 10, 3, 6),    // lr.d x6, (x10)
            enc_s(0, 0, 10, 3),            // sd x0, 0(x10): intervening store
            enc_amo(3, 0, 2, 10, 3, 7),    // sc.d x7, x2, (x10) -> 1
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2008, &99u64.to_le_bytes());
        assert_eq!(cpu.run(12), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 99); // lr.d read 99
        assert_eq!(cpu.reg(3), 0); // sc.d succeeded
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(0)); // sd x0 overwrote the 42
        assert_eq!(cpu.reg(4), 42); // lr.d read the stored 42
        assert_eq!(cpu.reg(5), 1); // sc.d to 0x2000 failed
        assert_eq!(cpu.reg(6), 42);
        assert_eq!(cpu.reg(7), 1); // sc.d after intervening store failed
    }

    #[test]
    fn lr_sc_w_variants() {
        let code = [
            enc_u(0x2, 10, 0x37),       // lui x10, 0x2 -> 0x2000
            enc_amo(2, 0, 0, 10, 2, 1), // lr.w x1, (x10)
            enc_i(-5, 0, 0, 2, 0x13),   // addi x2, x0, -5
            enc_amo(3, 0, 2, 10, 2, 3), // sc.w x3, x2, (x10) -> 0
            enc_amo(3, 0, 2, 10, 2, 5), // sc.w x5, x2, (x10) -> 1 (no lr)
            enc_amo(2, 0, 0, 10, 2, 4), // lr.w x4, (x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &0x8000_0000u32.to_le_bytes());
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0xffff_ffff_8000_0000); // lr.w sign-extends
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(cpu.bus.read_u32(0x2000), Ok(0xffff_fffb)); // -5 stored
        assert_eq!(cpu.reg(5), 1); // second sc.w without lr fails
        assert_eq!(cpu.reg(4), 0xffff_ffff_ffff_fffb); // lr.w read -5
    }

    #[test]
    fn amo_misaligned_traps() {
        // amoadd.d at 0x2002 and amoadd.w at 0x2002 both fault as
        // Store/AMO address misaligned (cause 6).
        let code = [
            enc_u(0x2, 10, 0x37),       // lui x10, 0x2
            enc_i(2, 10, 0, 10, 0x13),  // addi x10, x10, 2 -> 0x2002
            enc_amo(0, 0, 0, 10, 3, 1), // amoadd.d x1, x0, (x10)
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
        let code = [
            enc_u(0x2, 10, 0x37),
            enc_i(2, 10, 0, 10, 0x13),
            enc_amo(2, 0, 0, 10, 3, 1), // lr.d x1, (x10) at 0x2002
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
    }

    #[test]
    fn amo_to_unmapped_traps_and_reservation_cleared() {
        // lr.d from unmapped memory traps; the failed lr leaves no
        // reservation, so the following sc.d fails (returns 1).
        let code = [
            enc_amo(2, 0, 0, 0, 3, 1), // lr.d x1, (x0) — unmapped
            enc_amo(3, 0, 0, 0, 3, 2), // sc.d x2, x0, (x0)
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::LoadAccessFault, 0))
        );
        assert_eq!(cpu.reservation, None);
    }

    // ------------------------------------------------------------------
    // Round 3: C extension
    // ------------------------------------------------------------------

    #[test]
    fn compressed_addi_nop_and_pc_plus_two() {
        // c.addi x1, 5; c.nop; c.addi x1, 3 — pc advances by 2 each.
        let bytes = halves_to_bytes(&[c_ci(0, 1, 5, 1), 0x0001, c_ci(0, 1, 3, 1)]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1002);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1006);
        assert_eq!(cpu.reg(1), 8);
        assert_eq!(cpu.instret, 3);
    }

    #[test]
    fn compressed_addi4spn_writes_the_right_register() {
        // lui x2, 0x2 (sp = 0x2000); c.addi4spn x8, 0x40.
        // The proven core's bug #16 wrote x9 instead of x8.
        let mut bytes = words_to_bytes(&[enc_u(0x2, 2, 0x37)]);
        bytes.extend_from_slice(&c_addi4spn(0, 0x40).to_le_bytes());
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(8), 0x2040);
        assert_eq!(cpu.reg(9), 0);
        assert_eq!(cpu.pc, 0x1006);
    }

    #[test]
    fn compressed_loads_and_stores() {
        // lui x8, 0x2 (base 0x2000); addi x9, x0, 42; then c.sd/c.ld,
        // c.sw/c.lw, c.sdsp/c.ldsp, c.swsp/c.lwsp round-trips.
        let mut bytes = words_to_bytes(&[
            enc_u(0x2, 8, 0x37),      // lui x8, 0x2
            enc_i(42, 0, 0, 9, 0x13), // addi x9, x0, 42
        ]);
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_cl(7, 1, 0, 16), // c.sd x9, 16(x8)
            c_cl(3, 2, 0, 16), // c.ld x10, 16(x8)
            c_clw(6, 1, 0, 4), // c.sw x9, 4(x8)
            c_clw(2, 3, 0, 4), // c.lw x11, 4(x8)
        ]));
        bytes.extend_from_slice(&words_to_bytes(&[
            enc_u(0x2, 2, 0x37), // lui x2, 0x2 (sp = 0x2000)
        ]));
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_sdsp(9, 8),   // c.sdsp x9, 8(sp)
            c_ldsp(13, 8),  // c.ldsp x13, 8(sp) — bug #8: offset is 8, not 64
            c_swsp(9, 24),  // c.swsp x9, 24(sp)
            c_lwsp(14, 24), // c.lwsp x14, 24(sp)
        ]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(11), RunOutcome::Completed);
        assert_eq!(cpu.reg(10), 42);
        assert_eq!(cpu.reg(11), 42);
        assert_eq!(cpu.reg(13), 42);
        assert_eq!(cpu.reg(14), 42);
        assert_eq!(cpu.bus.read_u64(0x2010), Ok(42));
        assert_eq!(cpu.bus.read_u32(0x2004), Ok(42));
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(42));
        assert_eq!(cpu.bus.read_u32(0x2018), Ok(42));
    }

    #[test]
    fn compressed_immediate_and_shift_ops() {
        // c.li x1, -5; c.addiw x1, 2; then x11 as the shift working
        // register (rd' fields only cover x8..x15, so rd_p=3 is x11):
        // c.lui x11, 1; c.slli x11, 3; c.srli x11, 2; c.srai x11, 1;
        // c.andi x11, 0xf.
        let bytes = halves_to_bytes(&[
            c_ci(2, 1, (-5i16 as u16) & 0x3f, 1), // c.li x1, -5
            c_ci(1, 1, 2, 1),                     // c.addiw x1, 2
            c_ci(3, 11, 1, 1),                    // c.lui x11, 1
            c_ci(0, 11, 3, 2),                    // c.slli x11, 3
            c_cb_shift(0, 3, 2),                  // c.srli x11, 2
            c_cb_shift(1, 3, 1),                  // c.srai x11, 1
            c_andi(3, 0xf),                       // c.andi x11, 0xf
        ]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), (-5i64) as u64);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), (-3i64) as u64); // -5 + 2, sign-extended
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x1000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x8000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x2000); // srli
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x1000); // srai
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0); // andi 0xf
    }

    #[test]
    fn compressed_ca_arithmetic() {
        // x8 = 6, x9 = 4 via 32-bit setup; then c.sub/c.xor/c.or/c.and
        // and c.subw/c.addw on x8/x9.
        let mut bytes = words_to_bytes(&[
            enc_i(6, 0, 0, 8, 0x13), // addi x8, x0, 6
            enc_i(4, 0, 0, 9, 0x13), // addi x9, x0, 4
        ]);
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_ca(0, 0, 0, 1), // c.sub x8, x9 -> 2
            c_ca(1, 0, 0, 1), // c.xor x8, x9 -> 6
            c_ca(2, 0, 0, 1), // c.or x8, x9 -> 6
            c_ca(3, 0, 0, 1), // c.and x8, x9 -> 4
            c_ca(0, 1, 0, 1), // c.subw x8, x9 -> 0
            c_ca(1, 1, 0, 1), // c.addw x8, x9 -> 4
        ]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(8), RunOutcome::Completed);
        assert_eq!(cpu.reg(8), 4);
        // Intermediate results, checked by re-running stepwise:
        let mut bytes = words_to_bytes(&[enc_i(6, 0, 0, 8, 0x13), enc_i(4, 0, 0, 9, 0x13)]);
        bytes.extend_from_slice(&halves_to_bytes(&[c_ca(0, 0, 0, 1)]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(8), 2); // 6 - 4
    }

    #[test]
    fn compressed_addi16sp_and_lui_sign_extension() {
        // lui x2, 0x2 (sp = 0x2000); c.addi16sp 32 -> 0x2020;
        // c.addi16sp -16 -> 0x2010; c.lui x1, -1 -> 0xffff...f000.
        let mut bytes = words_to_bytes(&[enc_u(0x2, 2, 0x37)]);
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_addi16sp(32),
            c_addi16sp(-16),
            c_ci(3, 1, 0x3f, 1), // c.lui x1, -1 (imm6 0x3f = -1)
        ]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(2), 0x2010);
        assert_eq!(cpu.reg(1), 0xffff_ffff_ffff_f000);
    }

    #[test]
    fn compressed_mv_and_add() {
        // c.mv x1, x2 (x2 = 7); c.add x1, x3 (x3 = 5) -> 12.
        let bytes = halves_to_bytes(&[
            c_ci(2, 2, 7, 1), // c.li x2, 7
            c_ci(2, 3, 5, 1), // c.li x3, 5
            c_cr(1, 2, 0),    // c.mv x1, x2
            c_cr(1, 3, 1),    // c.add x1, x3
        ]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 12);
    }

    #[test]
    fn compressed_control_flow() {
        // c.j +6 skips two c.addi; c.beqz/c.bnez taken and not taken;
        // c.jr and c.jalr land and set the link to pc+2.
        let bytes = halves_to_bytes(&[
            c_cj(5, 6),           // 0x1000: c.j +6 -> 0x1006
            c_ci(0, 1, 1, 1),     // 0x1002: c.addi x1, 1 (skipped)
            c_ci(0, 2, 1, 1),     // 0x1004: c.addi x2, 1 (skipped)
            c_ci(0, 3, 7, 1),     // 0x1006: c.addi x3, 7
            c_cb_branch(6, 0, 4), // 0x1008: c.beqz x8, +4 (x8==0, taken)
            c_ci(0, 4, 1, 1),     // 0x100a: c.addi x4, 1 (skipped)
            c_ci(0, 5, 9, 1),     // 0x100c: c.addi x5, 9
            c_cb_branch(7, 0, 4), // 0x100e: c.bnez x8, +4 (x8==0, not taken)
            c_ci(0, 6, 3, 1),     // 0x1010: c.addi x6, 3
        ]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0);
        assert_eq!(cpu.reg(2), 0);
        assert_eq!(cpu.reg(3), 7);
        assert_eq!(cpu.reg(4), 0);
        assert_eq!(cpu.reg(5), 9);
        assert_eq!(cpu.reg(6), 3);
        assert_eq!(cpu.pc, 0x1012);
    }

    #[test]
    fn compressed_jr_and_jalr() {
        // Layout: lui x1 / addi x1, 0x10 (@0x1000..0x1008),
        // c.jr x1 (@0x1008) -> 0x1010, three c.nop padding halves
        // (@0x100a..0x1010), c.addi x3, 9 (@0x1010), lui x4 / addi x4,
        // 0x1c (@0x1012..0x101a), c.jalr x1, x4 (@0x101a) -> 0x101c
        // with link pc+2, c.nop (@0x101c), c.addi x5, 1 (@0x101e).
        let mut bytes = words_to_bytes(&[
            enc_u(0x1, 1, 0x37),        // lui x1, 0x1 -> 0x1000
            enc_i(0x10, 1, 0, 1, 0x13), // addi x1, x1, 0x10 -> 0x1010
        ]);
        bytes.extend_from_slice(&halves_to_bytes(&[c_cr(1, 0, 0)])); // c.jr x1
        bytes.extend_from_slice(&halves_to_bytes(&[0x0001, 0x0001, 0x0001]));
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_ci(0, 3, 9, 1), // 0x1010: c.addi x3, 9
        ]));
        bytes.extend_from_slice(&words_to_bytes(&[
            enc_u(0x1, 4, 0x37),        // 0x1012: lui x4, 0x1 -> 0x1000
            enc_i(0x1c, 4, 0, 4, 0x13), // 0x1016: addi x4, x4, 0x1c -> 0x101c
        ]));
        bytes.extend_from_slice(&halves_to_bytes(&[c_cr(4, 0, 1)])); // 0x101a: c.jalr x1, x4 (rs1=x4 in bits[11:7], rs2=0)
        bytes.extend_from_slice(&halves_to_bytes(&[
            0x0001,           // 0x101c: c.nop (jalr landing spot)
            c_ci(0, 5, 1, 1), // 0x101e: c.addi x5, 1
        ]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.pc, 0x1010);
        assert_eq!(cpu.step(), StepOutcome::Ran); // c.addi x3, 9
        assert_eq!(cpu.reg(3), 9);
        assert_eq!(cpu.step(), StepOutcome::Ran); // lui x4
        assert_eq!(cpu.step(), StepOutcome::Ran); // addi x4
        assert_eq!(cpu.reg(4), 0x101c);
        assert_eq!(cpu.step(), StepOutcome::Ran); // c.jalr x1, x4
        assert_eq!(cpu.pc, 0x101c);
        assert_eq!(cpu.reg(1), 0x101c); // link = pc+2, not pc+4
        assert_eq!(cpu.step(), StepOutcome::Ran); // c.nop
        assert_eq!(cpu.pc, 0x101e);
        assert_eq!(cpu.step(), StepOutcome::Ran); // c.addi x5, 1
        assert_eq!(cpu.reg(5), 1);
    }

    #[test]
    fn compressed_ebreak_taken_as_trap() {
        // Round 6a: c.ebreak is a taken trap (not a pc+2 advance) —
        // mepc is the halfword's address, mcause 3, pc the handler.
        let bytes = halves_to_bytes(&[0x9002]); // c.ebreak
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.step(), StepOutcome::Ebreak);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 3);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0x1000);
        assert_eq!(cpu.pc, 0);
    }

    #[test]
    fn compressed_illegal_traps_with_halfword_tval() {
        // c.fldsp with rd==0 (0x2002) is reserved, so it traps as
        // illegal with the halfword (not an expanded word) as tval.
        // (c.fld 0x2000 used to be the example here; D landed in
        // Round 4b.)
        let bytes = halves_to_bytes(&[0x2002]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0x2002))
        );
        // Round 6a: the trap is taken — mepc is the faulting
        // halfword, pc is the handler (mtvec, 0 by default).
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.pc, 0);
        // All-zero halfword: permanently reserved.
        let bytes = halves_to_bytes(&[0x0000]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0))
        );
    }

    #[test]
    fn mixed_width_fetch_at_two_byte_boundary() {
        // c.addi x1, 1 (2 bytes @0x1000), then a 32-bit addi at
        // 0x1002 (2-byte-aligned, not 4-byte-aligned), then c.addi.
        let mut bytes = halves_to_bytes(&[c_ci(0, 1, 1, 1)]);
        bytes.extend_from_slice(&words_to_bytes(&[enc_i(5, 2, 0, 2, 0x13)]));
        bytes.extend_from_slice(&halves_to_bytes(&[c_ci(0, 3, 2, 1)]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 1);
        assert_eq!(cpu.reg(2), 5);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.pc, 0x1008);
        // And a 32-bit jal landing on a compressed instruction at a
        // 2-byte boundary: jal x0, +8 from 0x1000 lands at 0x1008.
        let mut bytes = words_to_bytes(&[enc_j(8, 0)]);
        bytes.extend_from_slice(&halves_to_bytes(&[c_ci(0, 1, 1, 1), c_ci(0, 2, 1, 1)]));
        bytes.extend_from_slice(&halves_to_bytes(&[c_ci(0, 3, 4, 1)]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0);
        assert_eq!(cpu.reg(2), 0);
        assert_eq!(cpu.reg(3), 4);
        assert_eq!(cpu.pc, 0x100a);
    }

    #[test]
    fn misa_reports_mac() {
        let cpu = cpu_with(&[]);
        let misa = cpu.csrs.raw(CSR_MISA);
        // MXL=2 (64-bit) and A/C/D/F/I/M/S/U bits set.
        assert_eq!(misa >> 62, 2);
        for bit in [0, 2, 3, 5, 8, 12, 18, 20] {
            assert_ne!(misa & (1 << bit), 0, "misa bit {bit} should be set");
        }
    }

    // ------------------------------------------------------------------
    // Round 4a: F extension
    // ------------------------------------------------------------------

    #[test]
    fn f_arith_basic() {
        let code = [
            enc_fp(0x00, 2, 1, 0, 3), // fadd.s f3, f1, f2
            enc_fp(0x04, 1, 2, 0, 4), // fsub.s f4, f2, f1
            enc_fp(0x08, 2, 1, 0, 5), // fmul.s f5, f1, f2
            enc_fp(0x0c, 1, 2, 0, 6), // fdiv.s f6, f2, f1
            enc_fp(0x2c, 0, 2, 0, 7), // fsqrt.s f7, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, 2.25);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 3.75);
        assert_eq!(cpu.f32_of(4), 0.75);
        assert_eq!(cpu.f32_of(5), 3.375);
        assert_eq!(cpu.f32_of(6), 1.5);
        assert_eq!(cpu.f32_of(7), 1.5);
        assert_eq!(fflags(&cpu), 0);
        // FS marks dirty after FP arithmetic.
        assert_eq!(cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK, MSTATUS_FS_MASK);
    }

    #[test]
    fn f_arith_specials_and_fflags() {
        // (-0) + (-0) = -0; (+0) + (-0) = +0 (RNE).
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]);
        cpu.set_f32(1, -0.0);
        cpu.set_f32(2, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(cpu.f32_of(3).is_sign_negative() && cpu.f32_of(3) == 0.0);
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]);
        cpu.set_f32(1, 0.0);
        cpu.set_f32(2, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(!cpu.f32_of(3).is_sign_negative() && cpu.f32_of(3) == 0.0);
        // inf - inf = canonical NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x04, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::INFINITY);
        cpu.set_f32(2, f32::INFINITY);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // 1 / 0 = +inf + DZ; 0 / 0 = NaN + NV; sqrt(-1) = NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x0c, 2, 1, 0, 3)]);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), f32::INFINITY);
        assert_eq!(fflags(&cpu), 0x08);
        let mut cpu = cpu_with(&[enc_fp(0x0c, 2, 1, 0, 3)]);
        cpu.set_f32(1, 0.0);
        cpu.set_f32(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(cpu.f32_of(3).is_nan());
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x2c, 0, 1, 0, 3)]);
        cpu.set_f32(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // inf * 0 = NaN + NV; signaling NaN -> canonical NaN + NV;
        // quiet NaN -> canonical NaN, no flag.
        let mut cpu = cpu_with(&[enc_fp(0x08, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::INFINITY);
        cpu.set_f32(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // signaling NaN
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7fc0_0001)); // quiet NaN, payload 1
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0);
        // 1e38 * 1e38 overflows to +inf: OF + NX.
        let mut cpu = cpu_with(&[enc_fp(0x08, 2, 1, 0, 3)]);
        cpu.set_f32(1, 1e38);
        cpu.set_f32(2, 1e38);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), f32::INFINITY);
        assert_eq!(fflags(&cpu), 0x04 | 0x01);
        // 2^-149 * 0.5 = 2^-150 underflows to +0 (ties to even): UF + NX.
        let mut cpu = cpu_with(&[enc_fp(0x08, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x0000_0001));
        cpu.set_f32(2, 0.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0);
        assert_eq!(fflags(&cpu), 0x02 | 0x01);
        // 1 / 3 is inexact: NX only.
        let mut cpu = cpu_with(&[enc_fp(0x0c, 2, 1, 0, 3)]);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 3.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), 1.0f32 / 3.0);
        assert_eq!(fflags(&cpu), 0x01);
    }

    #[test]
    fn fma_single_rounding() {
        // a=1.6875, b=0x3fdd1c50, c=-2^-100: a*b is exactly at an f32
        // midpoint (odd kept mantissa), so single rounding of (a*b+c)
        // goes DOWN to 0x403a8fe3 while double rounding (f64 then f32)
        // goes UP to 0x403a8fe4.
        let code = [
            enc_fma(0x43, 3, 2, 1, 0, 4), // fmadd.s f4, f1, f2, f3
            enc_fma(0x47, 3, 2, 1, 0, 5), // fmsub.s f5, f1, f2, f3
            enc_fma(0x4b, 3, 2, 1, 0, 6), // fnmsub.s f6, f1, f2, f3
            enc_fma(0x4f, 3, 2, 1, 0, 7), // fnmadd.s f7, f1, f2, f3
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.6875);
        cpu.set_f32(2, f32::from_bits(0x3fdd_1c50));
        cpu.set_f32(3, f32::from_bits(0x8d80_0000)); // -2^-100
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(4).to_bits(), 0x403a_8fe3); // single rounding
        assert_eq!(cpu.f32_of(5).to_bits(), 0x403a_8fe4); // just above midpoint
        assert_eq!(cpu.f32_of(6).to_bits(), 0xc03a_8fe4); // -(a*b)+c
        assert_eq!(cpu.f32_of(7).to_bits(), 0xc03a_8fe3); // -(a*b)-c
                                                          // The double-rounded value really does differ from fmadd's.
        let dbl = ((1.6875f64 * f32::from_bits(0x3fdd_1c50) as f64
            + f32::from_bits(0x8d80_0000) as f64) as f32)
            .to_bits();
        assert_eq!(dbl, 0x403a_8fe4);
        assert_ne!(cpu.f32_of(4).to_bits(), dbl);
        // Every result here is inexact (exact differs from the f32
        // result by 2^-100), so NX is set — single rounding is proven
        // by the bit patterns above, not by a zero fflags.
        assert_eq!(fflags(&cpu), 0x01);
    }

    #[test]
    fn f_conversions() {
        // FCVT.W.S, RNE ties-to-even: 2.5 -> 2, 3.5 -> 4, -2.5 -> -2.
        let code = [
            enc_fp(0x20, 0, 1, 0, 3), // fcvt.w.s x3, f1 (rm=RNE)
            enc_fp(0x20, 0, 1, 1, 4), // fcvt.w.s x4, f1 (rm=RTZ)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(4), 2);
        assert_eq!(fflags(&cpu), 0x01); // 2.5 -> 2 is inexact (NX)
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 3.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 4);
        assert_eq!(cpu.reg(4), 3);
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, -2.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), (-2i64) as u64);
        assert_eq!(cpu.reg(4), (-2i64) as u64);
        // 2.9: RNE -> 3, RTZ -> 2.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.9);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 3);
        assert_eq!(cpu.reg(4), 2);
        // Overflow / NaN saturate with NV: 1e30 -> i32::MAX, NaN -> i32::MAX.
        let mut cpu = cpu_with(&[enc_fp(0x20, 0, 1, 0, 3)]);
        cpu.set_f32(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), i32::MAX as i64 as u64);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x20, 0, 1, 0, 3)]);
        cpu.set_f32(1, f32::NAN);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), i32::MAX as i64 as u64);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.WU.S -1.0 -> u32::MAX (sign-extended) + NV.
        let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, 0, 3)]);
        cpu.set_f32(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), u64::MAX);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.L.S 2^62 exact; FCVT.LU.S 1e30 -> u64::MAX + NV.
        let mut cpu = cpu_with(&[enc_fp(0x20, 2, 1, 0, 3)]);
        cpu.set_f32(1, 4611686018427387904.0); // 2^62
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 1 << 62);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x20, 3, 1, 0, 3)]);
        cpu.set_f32(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), u64::MAX);
        assert_eq!(fflags(&cpu), 0x10);
        // Int -> float: 16777217 -> 16777216.0 + NX; -1 exact, no flag.
        let code = [
            enc_fp(0x60, 0, 1, 0, 3), // fcvt.s.w f3, x1
            enc_fp(0x60, 3, 2, 0, 4), // fcvt.s.lu f4, x2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 16_777_217);
        cpu.set_reg(2, u64::MAX);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 16_777_216.0);
        assert_eq!(cpu.f32_of(4), 18446744073709551616.0); // 2^64
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x60, 0, 1, 0, 3)]);
        cpu.set_reg(1, (-1i64) as u64);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), -1.0);
        assert_eq!(fflags(&cpu), 0);
    }

    #[test]
    fn f_comparisons_and_fclass() {
        let code = [
            enc_fp(0x50, 2, 1, 2, 3), // feq x3, f1, f2
            enc_fp(0x50, 2, 1, 1, 4), // flt x4, f1, f2
            enc_fp(0x50, 2, 1, 0, 5), // fle x5, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, 1.5);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 1); // eq
        assert_eq!(cpu.reg(4), 0); // lt
        assert_eq!(cpu.reg(5), 1); // le
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, 2.25);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(cpu.reg(4), 1);
        assert_eq!(cpu.reg(5), 1);
        // NaN compares false, no flag; signaling NaN compares false + NV.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 0, 0));
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // sNaN
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 0, 0));
        assert_eq!(fflags(&cpu), 0x10);
        // FCLASS.S across all ten classes.
        let cases: [(u32, u64); 10] = [
            (0xff80_0000, 1),      // -inf
            (0xbf80_0000, 1 << 1), // -normal
            (0x8000_0001, 1 << 2), // -subnormal
            (0x8000_0000, 1 << 3), // -0
            (0x0000_0000, 1 << 4), // +0
            (0x0000_0001, 1 << 5), // +subnormal
            (0x3f80_0000, 1 << 6), // +normal
            (0x7f80_0000, 1 << 7), // +inf
            (0x7f80_0001, 1 << 8), // signaling NaN
            (0x7fc0_0000, 1 << 9), // quiet NaN
        ];
        for (bits, want) in cases {
            // FCLASS.S is funct3 1, rs2 1 (Round 5: the funct3-0
            // form used here before is a reserved encoding).
            let mut cpu = cpu_with(&[enc_fp(0x70, 1, 1, 1, 3)]);
            cpu.set_f32(1, f32::from_bits(bits));
            assert_eq!(cpu.step(), StepOutcome::Ran);
            assert_eq!(cpu.reg(3), want, "fclass of {bits:#x}");
        }
    }

    #[test]
    fn f_sign_injection_min_max() {
        // FSGNJ takes f2's sign, FSGNJN its opposite, FSGNJX the xor.
        let code = [
            enc_fp(0x10, 2, 1, 0, 3), // fsgnj f3, f1, f2
            enc_fp(0x10, 2, 1, 1, 4), // fsgnjn f4, f1, f2
            enc_fp(0x10, 2, 1, 2, 5), // fsgnjx f5, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, -2.25);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3).to_bits(), 0xbfc0_0000); // -1.5
        assert_eq!(cpu.f32_of(4).to_bits(), 0x3fc0_0000); // +1.5
        assert_eq!(cpu.f32_of(5).to_bits(), 0xbfc0_0000); // signs differ
                                                          // FSGNJ preserves a NaN payload (bit op, no canonicalization).
        let mut cpu = cpu_with(&[enc_fp(0x10, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7fc0_0001));
        cpu.set_f32(2, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.fregs[3], 0xffff_ffff_ffc0_0001);
        assert_eq!(fflags(&cpu), 0);
        // FMIN/FMAX with NaN: the non-NaN operand wins; both NaN gives
        // the canonical NaN; sNaN gives NV + canonical NaN.
        let code = [
            enc_fp(0x14, 2, 1, 0, 3), // fmin f3, f1, f2
            enc_fp(0x14, 2, 1, 1, 4), // fmax f4, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 1.0);
        assert_eq!(cpu.f32_of(4), 1.0);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, f32::NAN);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(cpu.f32_of(4).to_bits(), 0x7fc0_0000);
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // sNaN
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(cpu.f32_of(4).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // Signed zeros: FMIN(-0, +0) = -0, FMAX(-0, +0) = +0.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, -0.0);
        cpu.set_f32(2, 0.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x8000_0000);
        assert_eq!(cpu.f32_of(4).to_bits(), 0x0000_0000);
        // Plain values.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, 2.25);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 1.5);
        assert_eq!(cpu.f32_of(4), 2.25);
    }

    #[test]
    fn f_fflags_accumulate_and_frm_dyn() {
        // DZ then OF+NX accumulate in fcsr (0x08 | 0x04 | 0x01).
        let code = [
            enc_fp(0x0c, 2, 1, 0, 3), // fdiv.s f3, f1, f2 (1/0 -> DZ)
            enc_fp(0x08, 5, 4, 0, 6), // fmul.s f6, f4, f5 (1e38^2 -> OF+NX)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 0.0);
        cpu.set_f32(4, 1e38);
        cpu.set_f32(5, 1e38);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(fflags(&cpu), 0x08 | 0x04 | 0x01);
        // rm=7 (DYN) takes frm: frm=1 (RTZ) truncates 2.9 -> 2, while
        // rm=0 (RNE) rounds 2.9 -> 3.
        let code = [
            enc_fp(0x20, 0, 1, 7, 3), // fcvt.w.s x3, f1 (rm=DYN)
            enc_fp(0x20, 0, 1, 0, 4), // fcvt.w.s x4, f1 (rm=RNE)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.9);
        cpu.csrs.write(CSR_FRM, 1);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(4), 3);
        // frm=0 + DYN behaves as RNE.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.9);
        cpu.csrs.write(CSR_FRM, 0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 3);
    }

    #[test]
    fn f_nan_boxing_roundtrip() {
        // FMV.W.X -> FADD.S -> FMV.X.W: 1.5 + 1.5 = 3.0, NaN-boxed
        // in the fregs throughout.
        let code = [
            enc_fp(0x78, 0, 1, 0, 1), // fmv.w.x f1, x1
            enc_fp(0x00, 1, 1, 0, 2), // fadd.s f2, f1, f1
            enc_fp(0x70, 0, 2, 0, 2), // fmv.x.w x2, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 0x3fc0_0000); // 1.5f bits
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.fregs[1], 0xffff_ffff_3fc0_0000);
        assert_eq!(cpu.fregs[2], 0xffff_ffff_4040_0000); // 3.0f, boxed
        assert_eq!(cpu.reg(2), 0x4040_0000);
        // A quiet NaN survives FMV.W.X and canonicalizes on FADD.
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 0xffff_ffff); // qNaN bits 0xffffffff
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.fregs[2], 0xffff_ffff_7fc0_0000);
        assert_eq!(fflags(&cpu), 0);
        // FMV.X.W sign-extends the low 32 bits (-0.0 -> 0xffff...80000000).
        let mut cpu = cpu_with(&[enc_fp(0x70, 0, 1, 0, 2)]);
        cpu.set_f32(1, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0xffff_ffff_8000_0000);
    }

    #[test]
    fn f_load_store_roundtrip_and_misaligned_trap() {
        let code = [
            enc_u(0x2, 10, 0x37), // lui x10, 0x2 -> 0x2000
            enc_fsw(0, 1, 10),    // fsw f1, 0(x10)
            enc_flw(0, 10, 2),    // flw f2, 0(x10)
            enc_fsw(4, 1, 10),    // fsw f1, 4(x10)
            enc_flw(4, 10, 3),    // flw f3, 4(x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(2), 1.5);
        assert_eq!(cpu.f32_of(3), 1.5);
        assert_eq!(cpu.bus.read_u32(0x2000), Ok(0x3fc0_0000));
        assert_eq!(cpu.bus.read_u32(0x2004), Ok(0x3fc0_0000));
        // Misaligned FLW / FSW trap with the faulting address.
        let mut cpu = cpu_with(&[enc_u(0x2, 10, 0x37), enc_flw(2, 10, 2)]);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2002))
        );
        let mut cpu = cpu_with(&[enc_u(0x2, 10, 0x37), enc_fsw(2, 1, 10)]);
        cpu.set_f32(1, 1.5);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
    }

    #[test]
    fn fmvdx_still_traps() {
        // FMV.D.X (funct7 0x79) does not exist — still illegal.
        let mut cpu = cpu_with(&[enc_fp(0x79, 0, 2, 0, 1)]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_fp(0x79, 0, 2, 0, 1) as u64
            ))
        );
    }

    // ------------------------------------------------------------------
    // Round 6a: trap machinery, interrupts, WFI, Sv39 integration
    // ------------------------------------------------------------------

    /// MRET / SRET / WFI / SFENCE.VMA encodings (SYSTEM, funct3 0).
    const MRET: u32 = 0x3020_0073;
    const SRET: u32 = 0x1020_0073;
    const WFI: u32 = 0x1050_0073;
    const SFENCE_VMA: u32 = 0x1200_0073;

    #[test]
    fn trap_entry_m_mode_direct() {
        // M-mode, MIE=1, mtvec direct 0x8000: an illegal instruction
        // writes mepc/mcause/mtval, saves MPP=M and MPIE=1, clears
        // MIE, and jumps to the handler. The faulting instruction
        // does not retire.
        let fmvdx = enc_fp(0x79, 0, 2, 0, 1);
        let mut cpu = cpu_with(&[fmvdx]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 2);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), fmvdx as u64);
        assert_eq!(cpu.pc, 0x8000);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        let ms = cpu.csrs.raw(CSR_MSTATUS);
        assert_eq!(ms & MSTATUS_MPP_MASK, 3u64 << MSTATUS_MPP_SHIFT);
        assert_ne!(ms & MSTATUS_MPIE, 0);
        assert_eq!(ms & MSTATUS_MIE, 0);
        assert_eq!(cpu.instret, 0);
    }

    #[test]
    fn trap_entry_from_s_saves_mpp() {
        // From S-mode with SIE=1: MPP=S, MPIE=old MIE (0 here), and
        // the S bits (SIE/SPIE/SPP) are untouched by an M trap.
        let fmvdx = enc_fp(0x79, 0, 2, 0, 1);
        let mut cpu = cpu_with(&[fmvdx]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_SIE);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
        let ms = cpu.csrs.raw(CSR_MSTATUS);
        assert_eq!(ms & MSTATUS_MPP_MASK, 1u64 << MSTATUS_MPP_SHIFT);
        assert_eq!(ms & MSTATUS_MPIE, 0);
        assert_ne!(ms & MSTATUS_SIE, 0);
    }

    #[test]
    fn trap_vectored_tvec_only_for_interrupts() {
        // Vectored mtvec (mode 1): exceptions still go to the base...
        let fmvdx = enc_fp(0x79, 0, 2, 0, 1);
        let mut cpu = cpu_with(&[fmvdx]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000 | 1);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
        assert_eq!(cpu.pc, 0x8000);
        // ...but interrupts go to base + 4*cause.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000 | 1);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(7));
        assert_eq!(cpu.pc, 0x8000 + 4 * 7);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), (1u64 << 63) | 7);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000); // not yet executed
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0);
    }

    #[test]
    fn mret_restores_privilege_pc_and_mie() {
        // MPP=U, MPIE=1, MIE=0, mepc=0x2000: MRET returns to U at
        // 0x2000 with MIE=1, MPIE=1, MPP=U.
        let mut cpu = cpu_with(&[MRET]);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MPIE);
        cpu.csrs.raw_write(CSR_MEPC, 0x2000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::User);
        assert_eq!(cpu.pc, 0x2000);
        let ms = cpu.csrs.raw(CSR_MSTATUS);
        assert_ne!(ms & MSTATUS_MIE, 0);
        assert_ne!(ms & MSTATUS_MPIE, 0);
        assert_eq!(ms & MSTATUS_MPP_MASK, 0);
        // MPP=S returns to S; MPIE=0 leaves MIE=0.
        let mut cpu = cpu_with(&[MRET]);
        cpu.csrs.raw_write(CSR_MSTATUS, 1u64 << MSTATUS_MPP_SHIFT);
        cpu.csrs.raw_write(CSR_MEPC, 0x3000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x3000);
        assert_eq!(cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_MIE, 0);
        // MRET from S-mode is an illegal instruction (taken to M).
        let mut cpu = cpu_with(&[MRET]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, MRET as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 2);
    }

    #[test]
    fn sret_restores_privilege_pc_and_sie() {
        // SPP=S, SPIE=1, SIE=0, sepc=0x3000: SRET returns to S at
        // 0x3000 with SIE=1, SPIE=1, SPP=U.
        let mut cpu = cpu_with(&[SRET]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs
            .raw_write(CSR_MSTATUS, MSTATUS_SPIE | (1u64 << MSTATUS_SPP_SHIFT));
        cpu.csrs.raw_write(CSR_SEPC, 0x3000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x3000);
        let ms = cpu.csrs.raw(CSR_MSTATUS);
        assert_ne!(ms & MSTATUS_SIE, 0);
        assert_ne!(ms & MSTATUS_SPIE, 0);
        assert_eq!(ms & (1 << MSTATUS_SPP_SHIFT), 0);
        // SPP=U returns to U.
        let mut cpu = cpu_with(&[SRET]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_SEPC, 0x4000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::User);
        assert_eq!(cpu.pc, 0x4000);
        // SRET from U-mode is an illegal instruction.
        let mut cpu = cpu_with(&[SRET]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, SRET as u64))
        );
    }

    #[test]
    fn delegation_to_s_mode() {
        // medeleg bit 2 (illegal instruction) set: an S-mode illegal
        // instruction traps to S (stvec), not M.
        let fmvdx = enc_fp(0x79, 0, 2, 0, 1);
        let mut cpu = cpu_with(&[fmvdx]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MEDELEG, 1 << 2);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 2);
        assert_eq!(cpu.csrs.raw(CSR_STVAL), fmvdx as u64);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0); // M untouched
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        assert_ne!(cpu.csrs.raw(CSR_MSTATUS) & (1 << MSTATUS_SPP_SHIFT), 0); // SPP=S
                                                                             // Same trap with the medeleg bit clear goes to M.
        let mut cpu = cpu_with(&[fmvdx]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MEDELEG, 0);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
        // ECALL-U with medeleg bit 8 set traps to S (scause 8).
        let mut cpu = cpu_with(&[0x0000_0073]);
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_MEDELEG, 1 << 8);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallU));
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 8);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        // A delegated timer interrupt (mideleg bit 7) goes to S.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MIDELEG, 1 << 7);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_SIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(7));
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), (1u64 << 63) | 7);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
    }

    #[test]
    fn store_misaligned_delegated_to_s_with_handoff() {
        // Round 6 (Linux 7.4.0-rc6 faulted at 1.299B instructions,
        // pc=0, after a non-delegated trap in an on_each_cpu func):
        // a misaligned STORE in S-mode must trap to S (stvec), where
        // the OS's misaligned-store handler lives — not to M. The
        // handoff delegates medeleg bit 6 for exactly this reason:
        // this emulator has no M-mode misaligned emulation (real
        // OpenSBI emulates it in M-mode), so with bit 6 clear the
        // store traps to M with mtvec=0 and the guest dies at pc=0.
        let code = [
            enc_u(0x2, 10, 0x37),      // lui x10, 0x2
            enc_i(2, 10, 0, 10, 0x13), // addi x10, x10, 2 -> 0x2002
            enc_s(0, 1, 10, 3),        // sd x1, 0(x10) at 0x2002
        ];
        let mut cpu = cpu_with(&code);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.apply_handoff_delegation();
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1008);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 6);
        assert_eq!(cpu.csrs.raw(CSR_STVAL), 0x2002);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0); // M untouched
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        // Contrast: the old OpenSBI value (0xb109, bit 6 clear)
        // sends the same store to M — the exact failure mode.
        let mut cpu = cpu_with(&code);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MEDELEG, 0xb109);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1008);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
    }

    #[test]
    fn load_misaligned_delegated_to_s_with_handoff() {
        // Round 7: the round-6 fix (delegate bit 6, stores) did NOT
        // cover misaligned LOADS. Linux 7.4.0-rc6 re-faulted at the
        // same 1,299,170,682 instructions with `trap
        // LoadAddressMisaligned (tval 0xfffffc60000bc11) taken to
        // address 0`: the unaligned-access probe's `ld tmp, 1(&tmp)`
        // trapped to M because medeleg 0xb149 still left bit 4
        // clear — and 0xb109 never delegated bit 4 at all (its bits
        // are 0, 3, 8, 12, 13, 15; the old comment's "4, 8, 9, 11"
        // was a mis-decode). Same gap as stores: real OpenSBI
        // emulates misaligned loads in M-mode, this emulator does
        // not, so bit 4 must be delegated to the OS's S-mode
        // handler like bit 6. Mirror of the store test above.
        let code = [
            enc_u(0x2, 10, 0x37),      // lui x10, 0x2
            enc_i(2, 10, 0, 10, 0x13), // addi x10, x10, 2 -> 0x2002
            enc_i(0, 10, 3, 1, 0x03),  // ld x1, 0(x10) at 0x2002
        ];
        let mut cpu = cpu_with(&code);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.apply_handoff_delegation();
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2002))
        );
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1008);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 4);
        assert_eq!(cpu.csrs.raw(CSR_STVAL), 0x2002);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0); // M untouched
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        // Contrast: the old OpenSBI value (0xb109, bit 4 clear)
        // sends the same load to M — the exact failure mode.
        let mut cpu = cpu_with(&code);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MEDELEG, 0xb109);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2002))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1008);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
    }

    #[test]
    fn interrupt_priority_mei_first() {
        // All six pending + enabled in M-mode with MIE=1: taken in
        // the spec order MEI(11) > MSI(3) > MTI(7) > SEI(9) > SSI(1)
        // > STI(5). An illegal instruction sits at pc so the run
        // ends in a trap once no interrupt is left.
        let fmvdx = enc_fp(0x79, 0, 2, 0, 1);
        let mut cpu = cpu_with(&[fmvdx]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(
            CSR_MIE,
            MIP_MEIP | MIP_MSIP | MIP_MTIP | MIP_SEIP | MIP_SSIP | MIP_STIP,
        );
        cpu.set_interrupt_pending(
            MIP_MEIP | MIP_MSIP | MIP_MTIP | MIP_SEIP | MIP_SSIP | MIP_STIP,
            true,
        );
        let mut order = Vec::new();
        for _ in 0..6 {
            cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
            cpu.pc = 0x1000;
            match cpu.step() {
                StepOutcome::Interrupt(cause) => {
                    // Clear the taken bit (bit == 1 << cause).
                    cpu.set_interrupt_pending(1u64 << cause, false);
                    order.push(cause);
                }
                other => panic!("expected an interrupt, got {other:?}"),
            }
        }
        assert_eq!(order, vec![11, 3, 7, 9, 1, 5]);
        // No interrupt left: the illegal instruction traps.
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.pc = 0x1000;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
    }

    #[test]
    fn interrupt_masking_and_take_rules() {
        // A pending interrupt whose mie bit is clear is not taken,
        // and a lower-priority enabled one is taken instead.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_STIP); // MTI masked out
        cpu.set_interrupt_pending(MIP_MTIP | MIP_STIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(5));
        // Nothing pending+enabled: the instruction executes.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, 0);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // M-mode with MIE=0: no interrupt is taken.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // S-mode, SIE=0, MIE=1: a non-delegated MTI is taken to M
        // regardless of MIE (current privilege is below the target).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(7));
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
        // S-mode, SIE=0: a delegated STI is NOT taken (its target is
        // S and SIE is clear).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MIDELEG, 1 << 5);
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_MIE, MIP_STIP);
        cpu.set_interrupt_pending(MIP_STIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // U-mode, SIE=0 and MIE=0: a delegated STI is still taken to
        // S (U is below both targets).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_MIDELEG, 1 << 5);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_MIE, MIP_STIP);
        cpu.set_interrupt_pending(MIP_STIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(5));
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        // SSIP set through the sip CSR (not raw MIP) still fires.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_SSIP);
        cpu.csrs.write(CSR_SIP, MIP_SSIP);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(1));
    }

    #[test]
    fn wfi_sleeps_until_interrupt() {
        // WFI at 0x1000, addi at 0x1004. M-mode, MIE=1, MTI enabled.
        let mut cpu = cpu_with(&[WFI, enc_i(1, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        assert_eq!(cpu.step(), StepOutcome::Ran); // WFI executes
        assert_eq!(cpu.pc, 0x1004);
        assert!(cpu.wfi);
        assert_eq!(cpu.step(), StepOutcome::Waiting); // asleep
        assert_eq!(cpu.pc, 0x1004);
        assert_eq!(cpu.instret, 1);
        assert_eq!(cpu.step(), StepOutcome::Waiting); // still asleep
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(7));
        assert!(!cpu.wfi);
        assert_eq!(cpu.pc, 0x8000);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1004); // next instruction
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), (1u64 << 63) | 7);
    }

    #[test]
    fn wfi_wakes_without_taking_when_masked() {
        // WFI wakes on any enabled pending interrupt, even one that
        // cannot be taken right now (M-mode, MIE=0): execution
        // resumes at the next instruction without taking it.
        let mut cpu = cpu_with(&[WFI, enc_i(1, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MSTATUS, 0); // MIE=0
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran); // WFI executes
        assert!(cpu.wfi);
        assert_eq!(cpu.step(), StepOutcome::Ran); // wakes, runs addi
        assert!(!cpu.wfi);
        assert_eq!(cpu.pc, 0x1008);
        assert_eq!(cpu.reg(1), 1);
    }

    #[test]
    fn sfence_vma_is_a_noop() {
        // sfence.vma with rs1/rs2 set executes and advances pc.
        let mut cpu = cpu_with(&[0x1220_8073]); // sfence.vma x1, x2
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
        // Legal in S-mode too...
        let mut cpu = cpu_with(&[SFENCE_VMA]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // ...but illegal in U-mode.
        let mut cpu = cpu_with(&[SFENCE_VMA]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, SFENCE_VMA as u64))
        );
    }

    #[test]
    fn ecall_taken_as_trap_and_bridge_return() {
        // The user-mode syscall bridge's path: ECALL-U is taken
        // (mepc = the ECALL, MPP = U), then return_from_ecall
        // advances past it and restores U-mode.
        let mut cpu = cpu_with(&[0x0000_0073, enc_i(1, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallU));
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
        cpu.return_from_ecall();
        assert_eq!(cpu.privilege, PrivilegeMode::User);
        assert_eq!(cpu.pc, 0x1004);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 1);
    }

    /// A CPU over an Sv39 bus: physical memory with page tables that
    /// identity-map the code page (VA 0x1000 -> PA 0x1000, V|R|W|X)
    /// and map VA 0x4000_0000 -> PA 0x2000 (V|R|W) through a second
    /// 3-level chain. S-mode, satp = Sv39 root PPN 3, mtvec 0x8000.
    /// Pages are S-only (no U bit), so no SUM is needed.
    fn cpu_sv39(code: &[u32]) -> Cpu<Sv39Memory<FlatMemory>> {
        let mut phys = FlatMemory::new(0, 0x10000);
        let mut bytes = Vec::new();
        for w in code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert!(phys.write_bytes(0x1000, &bytes));
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        w(&mut phys, 0x3000, (4u64 << 10) | 1); // root[0] -> L1
        w(&mut phys, 0x3008, (6u64 << 10) | 1); // root[1] -> L1b
        w(&mut phys, 0x4000, (5u64 << 10) | 1); // L1[0] -> L0
        w(&mut phys, 0x5008, (1u64 << 10) | 0xf); // L0[1] -> PA 0x1000, V|R|W|X
        w(&mut phys, 0x5010, (2u64 << 10) | 0x7); // L0[2] -> PA 0x2000, V|R|W
        w(&mut phys, 0x6000, (7u64 << 10) | 1); // L1b[0] -> L0b
        w(&mut phys, 0x7000, (2u64 << 10) | 0x7); // L0b[0] -> PA 0x2000
        w(&mut phys, 0x2000, 0x1234_5678_9abc_def0); // data at PA 0x2000
        let mut cpu = Cpu::new(Sv39Memory::new(phys));
        cpu.pc = 0x1000;
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_SATP, (8u64 << 60) | 3);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu
    }

    #[test]
    fn sv39_fetch_and_load_through_translation() {
        // lui x10, 0x40000 (x10 = 0x4000_0000); ld x1, 0(x10).
        let mut cpu = cpu_sv39(&[enc_u(0x40000, 10, 0x37), enc_i(0, 10, 3, 1, 0x03)]);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0x1234_5678_9abc_def0);
    }

    #[test]
    fn sv39_page_fault_trap_entry() {
        // lui x10, 0x50000 (x10 = 0x5000_0000, unmapped: L1b[0x80]
        // is 0); ld x1, 0(x10) faults as a load page fault, taken to
        // M with mtval = the faulting VA.
        let mut cpu = cpu_sv39(&[enc_u(0x50000, 10, 0x37), enc_i(0, 10, 3, 1, 0x03)]);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadPageFault, 0x5000_0000))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1004);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 13);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0x5000_0000);
        assert_eq!(cpu.pc, 0x8000);
    }

    #[test]
    fn sv39_fetch_from_non_x_page_faults() {
        // Code at VA 0x1000 is X; point pc at VA 0x2000 (mapped
        // V|R|W, no X) instead: the fetch faults as an instruction
        // page fault.
        let mut cpu = cpu_sv39(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.pc = 0x2000;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::InstructionPageFault, 0x2000))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 12);
    }

    #[test]
    fn sv39_satp_warl_rejects_sv57_through_cpu() {
        // Start Bare, try to enable Sv57 via csrrw: the WARL write
        // is ignored, satp stays 0, and a load from 0x4000_0000
        // faults as a physical access fault (not a translated load).
        let mut cpu = cpu_sv39(&[
            enc_i(CSR_SATP as i32, 2, 1, 1, 0x73), // csrrw x1, satp, x2
            enc_u(0x40000, 10, 0x37),              // lui x10, 0x40000
            enc_i(0, 10, 3, 1, 0x03),              // ld x1, 0(x10)
        ]);
        cpu.csrs.raw_write(CSR_SATP, 0); // Bare
        cpu.set_reg(2, 10u64 << 60); // Sv57
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.csrs.raw(CSR_SATP), 0); // write ignored
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::LoadAccessFault, 0x4000_0000))
        );
    }

    // ------------------------------------------------------------------
    // Round 4b: D extension
    // ------------------------------------------------------------------

    #[test]
    fn d_arith_basic() {
        let code = [
            enc_fp(0x01, 2, 1, 0, 3), // fadd.d f3, f1, f2
            enc_fp(0x05, 1, 2, 0, 4), // fsub.d f4, f2, f1
            enc_fp(0x09, 2, 1, 0, 5), // fmul.d f5, f1, f2
            enc_fp(0x0d, 1, 2, 0, 6), // fdiv.d f6, f2, f1
            enc_fp(0x2d, 0, 2, 0, 7), // fsqrt.d f7, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, 2.25);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 3.75);
        assert_eq!(cpu.f64_of(4), 0.75);
        assert_eq!(cpu.f64_of(5), 3.375);
        assert_eq!(cpu.f64_of(6), 1.5);
        assert_eq!(cpu.f64_of(7), 1.5);
        assert_eq!(fflags(&cpu), 0);
        // Doubles are stored raw, not NaN-boxed.
        assert_eq!(cpu.fregs[3], 3.75f64.to_bits());
    }

    #[test]
    fn d_arith_specials_and_fflags() {
        // (-0) + (-0) = -0; (+0) + (-0) = +0 (RNE).
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, -0.0);
        cpu.set_f64(2, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(cpu.f64_of(3).is_sign_negative() && cpu.f64_of(3) == 0.0);
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, 0.0);
        cpu.set_f64(2, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(!cpu.f64_of(3).is_sign_negative() && cpu.f64_of(3) == 0.0);
        // inf - inf = canonical NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x05, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::INFINITY);
        cpu.set_f64(2, f64::INFINITY);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // 1 / 0 = +inf + DZ; 0 / 0 = NaN + NV; sqrt(-1) = NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), f64::INFINITY);
        assert_eq!(fflags(&cpu), 0x08);
        let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, 0, 3)]);
        cpu.set_f64(1, 0.0);
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(cpu.f64_of(3).is_nan());
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x2d, 0, 1, 0, 3)]);
        cpu.set_f64(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // inf * 0 = NaN + NV; signaling NaN -> canonical NaN + NV;
        // quiet NaN -> canonical NaN, no flag.
        let mut cpu = cpu_with(&[enc_fp(0x09, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::INFINITY);
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // signaling NaN
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x7ff8_0000_0000_0001)); // quiet NaN, payload 1
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0);
        // inf + 1 is exact (no OF/NX); inf * 2 is exact too.
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::INFINITY);
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), f64::INFINITY);
        assert_eq!(fflags(&cpu), 0);
        // 1e308 * 1e308 overflows to +inf: OF + NX.
        let mut cpu = cpu_with(&[enc_fp(0x09, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1e308);
        cpu.set_f64(2, 1e308);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), f64::INFINITY);
        assert_eq!(fflags(&cpu), 0x04 | 0x01);
        // 2^-1074 * 0.5 = 2^-1075 underflows to +0: UF + NX.
        let mut cpu = cpu_with(&[enc_fp(0x09, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x0000_0000_0000_0001));
        cpu.set_f64(2, 0.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0);
        assert_eq!(fflags(&cpu), 0x02 | 0x01);
        // 1 / 3 is inexact: NX only. 1 / 2 is exact: no flag.
        let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 3.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), 1.0f64 / 3.0);
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 2.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(fflags(&cpu), 0);
        // sqrt(2) is inexact (NX); sqrt(4) is exact.
        let mut cpu = cpu_with(&[enc_fp(0x2d, 0, 1, 0, 3)]);
        cpu.set_f64(1, 2.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), 2.0f64.sqrt());
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x2d, 0, 1, 0, 3)]);
        cpu.set_f64(1, 4.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(fflags(&cpu), 0);
        // 1 + 2^-53 is inexact (NX); 1 + 2^-52 is exact.
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 2.0f64.powi(-53));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), 1.0);
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 2.0f64.powi(-52));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(fflags(&cpu), 0);
    }

    #[test]
    fn fmad_single_rounding() {
        // a=1.6875, b=1+2^-49 (bits 0x3ff0000000000008), c=-2^-52:
        // a*b is exactly at an f64 midpoint (13.5 ulps above 1.6875),
        // so single rounding of (a*b+c) goes DOWN to ...0c while
        // double rounding (round a*b first, then add c) goes UP to
        // ...0d. (Values checked against exact Fraction arithmetic.)
        let code = [
            enc_fma(0x43, 3, 2, 1, 0, 4) | (1 << 25), // fmadd.d f4, f1, f2, f3
            enc_fma(0x47, 3, 2, 1, 0, 5) | (1 << 25), // fmsub.d f5, f1, f2, f3
            enc_fma(0x4b, 3, 2, 1, 0, 6) | (1 << 25), // fnmsub.d f6, f1, f2, f3
            enc_fma(0x4f, 3, 2, 1, 0, 7) | (1 << 25), // fnmadd.d f7, f1, f2, f3
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.6875);
        cpu.set_f64(2, f64::from_bits(0x3ff0_0000_0000_0008));
        cpu.set_f64(3, -2.0f64.powi(-52));
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(4).to_bits(), 0x3ffb_0000_0000_000c); // single rounding
        assert_eq!(cpu.f64_of(5).to_bits(), 0x3ffb_0000_0000_000e); // midpoint+1ulp -> even 14
        assert_eq!(cpu.f64_of(6).to_bits(), 0xbffb_0000_0000_000e); // -(a*b)+c
        assert_eq!(cpu.f64_of(7).to_bits(), 0xbffb_0000_0000_000c); // -(a*b)-c
                                                                    // The double-rounded value really does differ from fmadd's:
                                                                    // round a*b first, then add c and round again.
        let ab = 1.6875f64 * f64::from_bits(0x3ff0_0000_0000_0008);
        let dbl = (ab + -2.0f64.powi(-52)).to_bits();
        assert_eq!(dbl, 0x3ffb_0000_0000_000d);
        assert_ne!(cpu.f64_of(4).to_bits(), dbl);
        // Every result here is inexact, so NX is set.
        assert_eq!(fflags(&cpu), 0x01);
    }

    #[test]
    fn d_conversions_int() {
        // FCVT.W.D, RNE ties-to-even: 2.5 -> 2, 3.5 -> 4, -2.5 -> -2.
        let code = [
            enc_fp(0x21, 0, 1, 0, 3), // fcvt.w.d x3, f1 (rm=RNE)
            enc_fp(0x21, 0, 1, 1, 4), // fcvt.w.d x4, f1 (rm=RTZ)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 2.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(4), 2);
        assert_eq!(fflags(&cpu), 0x01); // 2.5 -> 2 is inexact (NX)
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 3.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 4);
        assert_eq!(cpu.reg(4), 3);
        // 2.9: RNE -> 3, RTZ -> 2.
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 2.9);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 3);
        assert_eq!(cpu.reg(4), 2);
        // Overflow / NaN saturate with NV: 1e30 -> i32::MAX, NaN -> i32::MAX.
        let mut cpu = cpu_with(&[enc_fp(0x21, 0, 1, 0, 3)]);
        cpu.set_f64(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), i32::MAX as i64 as u64);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x21, 0, 1, 0, 3)]);
        cpu.set_f64(1, f64::NAN);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), i32::MAX as i64 as u64);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.WU.D -1.0 -> u32::MAX (sign-extended) + NV.
        let mut cpu = cpu_with(&[enc_fp(0x21, 1, 1, 0, 3)]);
        cpu.set_f64(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), u64::MAX);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.L.D 2^62 exact; FCVT.LU.D 1e30 -> u64::MAX + NV.
        let mut cpu = cpu_with(&[enc_fp(0x21, 2, 1, 0, 3)]);
        cpu.set_f64(1, 4611686018427387904.0); // 2^62
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 1 << 62);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x21, 3, 1, 0, 3)]);
        cpu.set_f64(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), u64::MAX);
        assert_eq!(fflags(&cpu), 0x10);
        // Int -> double: 2^53+3 -> 2^53+4 + NX (RNE, tie to even);
        // RTZ -> 2^53+2 + NX.
        let code = [
            enc_fp(0x61, 2, 1, 0, 3), // fcvt.d.l f3, x1 (RNE)
            enc_fp(0x61, 2, 1, 1, 4), // fcvt.d.l f4, x1 (RTZ)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, (1u64 << 53) + 3);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 9007199254740996.0); // 2^53+4
        assert_eq!(cpu.f64_of(4), 9007199254740994.0); // 2^53+2
        assert_eq!(fflags(&cpu), 0x01);
        // u64::MAX -> 2^64 + NX (RNE); RTZ -> 2^64-2^11 + NX.
        let code = [
            enc_fp(0x61, 3, 1, 0, 3), // fcvt.d.lu f3, x1 (RNE)
            enc_fp(0x61, 3, 1, 1, 4), // fcvt.d.lu f4, x1 (RTZ)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, u64::MAX);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 18446744073709551616.0); // 2^64
        assert_eq!(cpu.f64_of(4), 18446744073709549568.0); // 2^64-2^11
        assert_eq!(fflags(&cpu), 0x01);
        // i32/u32 sources are always exact: -1 -> -1.0, no flag.
        let mut cpu = cpu_with(&[enc_fp(0x61, 0, 1, 0, 3)]);
        cpu.set_reg(1, (-1i64) as u64);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), -1.0);
        assert_eq!(fflags(&cpu), 0);
    }

    #[test]
    fn d_conversions_float() {
        // FCVT.S.D: 1.5 exact; 1.0/3.0 rounds to f32 + NX; 1e300
        // overflows f32 -> +inf + OF + NX; sNaN -> canonical NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x22, 1, 1, 0, 3)]);
        cpu.set_f64(1, 1.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), 1.5);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x22, 1, 1, 0, 3)]);
        cpu.set_f64(1, 1.0 / 3.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), (1.0f64 / 3.0) as f32);
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x22, 1, 1, 0, 3)]);
        cpu.set_f64(1, 1e300);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), f32::INFINITY);
        assert_eq!(fflags(&cpu), 0x04 | 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x22, 1, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // sNaN
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.S.D with rm=RTZ truncates: 1.0 + 2^-24 + 2^-40 is just
        // above the f32 midpoint, so RNE gives 1+2^-23 but RTZ gives
        // 1.0.
        let mut cpu = cpu_with(&[enc_fp(0x22, 1, 1, 1, 3)]);
        cpu.set_f64(1, 1.0 + 2.0f64.powi(-24) + 2.0f64.powi(-40));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x3f80_0000); // 1.0, truncated
        assert_eq!(fflags(&cpu), 0x01);
        // FCVT.D.S: exact widening, incl. -0 and subnormals; a quiet
        // NaN canonicalizes to the f64 canonical NaN, sNaN adds NV.
        let mut cpu = cpu_with(&[enc_fp(0x23, 0, 1, 0, 3)]);
        cpu.set_f32(1, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x23, 0, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x0000_0001)); // smallest subnormal
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), f32::from_bits(0x0000_0001) as f64);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x23, 0, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7fc0_0001)); // qNaN, payload 1
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x23, 0, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // sNaN
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // D -> S -> D round-trip preserves the value when it fits.
        let code = [
            enc_fp(0x22, 1, 1, 0, 3), // fcvt.s.d f3, f1
            enc_fp(0x23, 0, 3, 0, 4), // fcvt.d.s f4, f3
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 3.25);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(4), 3.25);
    }

    #[test]
    fn d_comparisons_and_fclass() {
        let code = [
            enc_fp(0x51, 2, 1, 2, 3), // feq.d x3, f1, f2
            enc_fp(0x51, 2, 1, 1, 4), // flt.d x4, f1, f2
            enc_fp(0x51, 2, 1, 0, 5), // fle.d x5, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, 1.5);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (1, 0, 1));
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, 2.25);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 1, 1));
        // NaN compares false, no flag; signaling NaN compares false + NV.
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::NAN);
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 0, 0));
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // sNaN
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 0, 0));
        assert_eq!(fflags(&cpu), 0x10);
        // FCLASS.D across all ten classes.
        let cases: [(u64, u64); 10] = [
            (0xfff0_0000_0000_0000, 1),      // -inf
            (0xbff0_0000_0000_0000, 1 << 1), // -normal
            (0x8000_0000_0000_0001, 1 << 2), // -subnormal
            (0x8000_0000_0000_0000, 1 << 3), // -0
            (0x0000_0000_0000_0000, 1 << 4), // +0
            (0x0000_0000_0000_0001, 1 << 5), // +subnormal
            (0x3ff0_0000_0000_0000, 1 << 6), // +normal
            (0x7ff0_0000_0000_0000, 1 << 7), // +inf
            (0x7ff0_0000_0000_0001, 1 << 8), // signaling NaN
            (0x7ff8_0000_0000_0000, 1 << 9), // quiet NaN
        ];
        for (bits, want) in cases {
            // FCLASS.D is funct3 1, rs2 1 (Round 5: funct3 0 here
            // before was a reserved encoding).
            let mut cpu = cpu_with(&[enc_fp(0x71, 1, 1, 1, 3)]);
            cpu.set_f64(1, f64::from_bits(bits));
            assert_eq!(cpu.step(), StepOutcome::Ran);
            assert_eq!(cpu.reg(3), want, "fclass.d of {bits:#x}");
        }
    }

    #[test]
    fn d_sign_injection_min_max() {
        // FSGNJ.D takes f2's sign, FSGNJN.D its opposite, FSGNJX.D
        // the xor.
        let code = [
            enc_fp(0x11, 2, 1, 0, 3), // fsgnj.d f3, f1, f2
            enc_fp(0x11, 2, 1, 1, 4), // fsgnjn.d f4, f1, f2
            enc_fp(0x11, 2, 1, 2, 5), // fsgnjx.d f5, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, -2.25);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3).to_bits(), 0xbff8_0000_0000_0000); // -1.5
        assert_eq!(cpu.f64_of(4).to_bits(), 0x3ff8_0000_0000_0000); // +1.5
        assert_eq!(cpu.f64_of(5).to_bits(), 0xbff8_0000_0000_0000); // signs differ
                                                                    // FSGNJ.D preserves a NaN payload (bit op, no canonicalization).
        let mut cpu = cpu_with(&[enc_fp(0x11, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x7ff8_0000_0000_0001));
        cpu.set_f64(2, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.fregs[3], 0xfff8_0000_0000_0001);
        assert_eq!(fflags(&cpu), 0);
        // FMIN.D/FMAX.D with NaN: the non-NaN operand wins; both NaN
        // gives the canonical NaN; sNaN gives NV + canonical NaN.
        let code = [
            enc_fp(0x15, 2, 1, 0, 3), // fmin.d f3, f1, f2
            enc_fp(0x15, 2, 1, 1, 4), // fmax.d f4, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::NAN);
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 1.0);
        assert_eq!(cpu.f64_of(4), 1.0);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::NAN);
        cpu.set_f64(2, f64::NAN);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(cpu.f64_of(4).to_bits(), 0x7ff8_0000_0000_0000);
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // sNaN
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(cpu.f64_of(4).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // Signed zeros: FMIN(-0, +0) = -0, FMAX(-0, +0) = +0.
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, -0.0);
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(cpu.f64_of(4).to_bits(), 0x0000_0000_0000_0000);
        // Plain values.
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, 2.25);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 1.5);
        assert_eq!(cpu.f64_of(4), 2.25);
    }

    #[test]
    fn d_load_store_and_fmvxd() {
        let code = [
            enc_u(0x2, 10, 0x37), // lui x10, 0x2 -> 0x2000
            enc_fsd(0, 1, 10),    // fsd f1, 0(x10)
            enc_fld(0, 10, 2),    // fld f2, 0(x10)
            enc_fsd(8, 1, 10),    // fsd f1, 8(x10)
            enc_fld(8, 10, 3),    // fld f3, 8(x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(2), 1.5);
        assert_eq!(cpu.f64_of(3), 1.5);
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(0x3ff8_0000_0000_0000));
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(0x3ff8_0000_0000_0000));
        // Misaligned FLD / FSD trap with the faulting address.
        let mut cpu = cpu_with(&[enc_u(0x2, 10, 0x37), enc_fld(4, 10, 2)]);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2004))
        );
        let mut cpu = cpu_with(&[enc_u(0x2, 10, 0x37), enc_fsd(4, 1, 10)]);
        cpu.set_f64(1, 1.5);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2004))
        );
        // FMV.X.D is bit-exact (full 64 bits, no sign extension):
        // -0.0 -> 0x8000_0000_0000_0000, a NaN payload survives.
        let mut cpu = cpu_with(&[enc_fp(0x71, 0, 1, 0, 2)]);
        cpu.set_f64(1, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0x8000_0000_0000_0000);
        let mut cpu = cpu_with(&[enc_fp(0x71, 0, 1, 0, 2)]);
        cpu.set_f64(1, f64::from_bits(0x7ff8_0000_0000_1234));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0x7ff8_0000_0000_1234);
        // FMV.X.D of a value whose low 32 bits have bit 31 set does
        // NOT sign-extend (unlike FMV.X.W).
        let mut cpu = cpu_with(&[enc_fp(0x71, 0, 1, 0, 2)]);
        cpu.set_f64(1, f64::from_bits(0x0000_0000_8000_0000));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0x0000_0000_8000_0000);
    }

    #[test]
    fn d_compressed_load_store() {
        // c.fld f8, 8(x9) is halfword 0x2480 (quadrant 0, funct3 1:
        // rd'=0 -> f8, rs1'=1 -> f9, uimm 8); c.fsd f8, 8(x9) is
        // 0xa480. c.fldsp f1, 16(x2) is 0x20c2 (quadrant 2, funct3 1);
        // c.fsdsp f1, 16(x2) is 0xa806.
        let mut cpu = cpu_with_bytes(&halves_to_bytes(&[0x2480])); // c.fld f8, 8(x9)
        cpu.set_reg(9, 0x2000);
        // Put a double at 0x2008 via the bus directly.
        cpu.bus.write_u64(0x2008, 2.5f64.to_bits()).unwrap();
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(8), 2.5);
        assert_eq!(cpu.pc, 0x1002); // 2-byte fall-through
        let mut cpu = cpu_with_bytes(&halves_to_bytes(&[0xa480])); // c.fsd f8, 8(x9)
        cpu.set_reg(9, 0x2000);
        cpu.set_f64(8, 2.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(2.5f64.to_bits()));
        assert_eq!(cpu.pc, 0x1002);
        // c.fldsp f1, 16(x2): sp = 0x2000, double at 0x2010.
        let mut cpu = cpu_with_bytes(&halves_to_bytes(&[0x20c2])); // c.fldsp f1, 16(sp)
        cpu.set_reg(2, 0x2000);
        cpu.bus.write_u64(0x2010, 3.5f64.to_bits()).unwrap();
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(1), 3.5);
        // c.fsdsp f1, 16(x2): store f1 at sp+16.
        let mut cpu = cpu_with_bytes(&halves_to_bytes(&[0xa806])); // c.fsdsp f1, 16(sp)
        cpu.set_reg(2, 0x2000);
        cpu.set_f64(1, 3.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.bus.read_u64(0x2010), Ok(3.5f64.to_bits()));
    }

    #[test]
    fn d_fflags_accumulate_and_frm_dyn() {
        // DZ then OF+NX accumulate in fcsr (0x08 | 0x04 | 0x01).
        let code = [
            enc_fp(0x0d, 2, 1, 0, 3), // fdiv.d f3, f1, f2 (1/0 -> DZ)
            enc_fp(0x09, 5, 4, 0, 6), // fmul.d f6, f4, f5 (1e308^2 -> OF+NX)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 0.0);
        cpu.set_f64(4, 1e308);
        cpu.set_f64(5, 1e308);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(fflags(&cpu), 0x08 | 0x04 | 0x01);
        // rm=7 (DYN) takes frm: frm=1 (RTZ) truncates 2.9 -> 2, while
        // rm=0 (RNE) rounds 2.9 -> 3.
        let code = [
            enc_fp(0x21, 0, 1, 7, 3), // fcvt.w.d x3, f1 (rm=DYN)
            enc_fp(0x21, 0, 1, 0, 4), // fcvt.w.d x4, f1 (rm=RNE)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 2.9);
        cpu.csrs.write(CSR_FRM, 1);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(4), 3);
    }
}
