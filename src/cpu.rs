//! RV64I CPU: architectural state and execution.
//!
//! Ported from the proven `rv64emu` core
//! (`riscv-emulator-android/crates/rv64emu/src/cpu.rs`), RV64I + Zicsr
//! only. M/A/C/F/D are deliberately NOT executed here — they decode to
//! `Instruction::Illegal` and trap as `IllegalInstruction`; they slot
//! into `decode.rs` / `execute` in later rounds.
//!
//! Pure semantics: [`Cpu::step`] returns a [`StepOutcome`]; no I/O
//! happens inside instruction handlers. Traps are *reported* to the
//! caller, not taken — trap redirection to `mtvec` / `stvec` (and Sv39
//! translation) lands in Round 6, so on a trap `pc` still points at
//! the faulting instruction.

use crate::csr::{CsrFile, CSR_COUNTERS_END, CSR_COUNTERS_START, CSR_FCSR, CSR_MISA};
use crate::decode::{decode, CsrOp, CsrSrc, Instruction};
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
    /// A trap was raised; `pc` still points at the faulting instruction.
    Trapped(Trap),
    /// ECALL executed; `pc` already advanced past it.
    Ecall(TrapKind),
    /// EBREAK executed; `pc` already advanced past it.
    Ebreak,
    /// The CPU is halted; `step()` is a no-op.
    Halted,
}

/// Outcome of [`Cpu::run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunOutcome {
    /// Ran the requested number of steps.
    Completed,
    /// Stopped on a trap.
    Trapped(Trap),
    /// Stopped on an ECALL.
    Ecall(TrapKind),
    /// Stopped on an EBREAK.
    Ebreak,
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
    /// (see [`Cpu::set_f32`]); F/D execution lands in a later round,
    /// but the state and the boxing convention are here now.
    pub fregs: [u64; 32],
    pub pc: u64,
    pub privilege: PrivilegeMode,
    /// LR/SC reservation address (used in Round 3; present now).
    pub reservation: Option<u64>,
    pub csrs: CsrFile,
    pub bus: B,
    pub cycles: u64,
    pub instret: u64,
    pub halted: bool,
}

impl<B: MemoryBus> Cpu<B> {
    pub fn new(bus: B) -> Self {
        let mut csrs = CsrFile::new();
        // misa: MXL=2 (64-bit) | I | S | U. M/A/F/D/C bits are set by
        // the rounds that implement them.
        let misa: u64 = (2u64 << 62) | (1 << 8) | (1 << 18) | (1 << 20);
        csrs.raw_write(CSR_MISA, misa);
        Self {
            regs: [0; 32],
            fregs: [0; 32],
            pc: 0,
            privilege: PrivilegeMode::Machine,
            reservation: None,
            csrs,
            bus,
            cycles: 0,
            instret: 0,
            halted: false,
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

    /// Execute one instruction (fetch, decode, execute). Returns
    /// [`StepOutcome::Halted`] if the CPU is already halted.
    pub fn step(&mut self) -> StepOutcome {
        if self.halted {
            return StepOutcome::Halted;
        }
        self.cycles = self.cycles.wrapping_add(1);
        let pc = self.pc;
        // No RVC yet: instructions are 4-byte aligned.
        if !pc.is_multiple_of(4) {
            return StepOutcome::Trapped(Trap::new(TrapKind::InstructionAddressMisaligned, pc));
        }
        let raw = match self.bus.fetch_u32(pc) {
            Ok(word) => word,
            Err(_) => {
                return StepOutcome::Trapped(Trap::new(TrapKind::InstructionAccessFault, pc));
            }
        };
        let instr = decode(raw);
        match self.execute(instr, pc, raw) {
            Ok(ExecResult::Next(next_pc)) => {
                self.pc = next_pc;
                self.instret = self.instret.wrapping_add(1);
                StepOutcome::Ran
            }
            Ok(ExecResult::Ecall(kind)) => {
                self.pc = pc.wrapping_add(4);
                self.instret = self.instret.wrapping_add(1);
                StepOutcome::Ecall(kind)
            }
            Ok(ExecResult::Ebreak) => {
                self.pc = pc.wrapping_add(4);
                self.instret = self.instret.wrapping_add(1);
                StepOutcome::Ebreak
            }
            Err(trap) => StepOutcome::Trapped(trap),
        }
    }

    /// Run up to `max_steps` instructions, stopping early on any
    /// trap, ECALL, EBREAK, or halt. Returns how the run ended.
    pub fn run(&mut self, max_steps: u64) -> RunOutcome {
        for _ in 0..max_steps {
            match self.step() {
                StepOutcome::Ran => {}
                StepOutcome::Trapped(trap) => return RunOutcome::Trapped(trap),
                StepOutcome::Ecall(kind) => return RunOutcome::Ecall(kind),
                StepOutcome::Ebreak => return RunOutcome::Ebreak,
                StepOutcome::Halted => return RunOutcome::Halted,
            }
        }
        RunOutcome::Completed
    }

    fn illegal(&self, raw: u32) -> Trap {
        Trap::new(TrapKind::IllegalInstruction, raw as u64)
    }

    fn execute(&mut self, instr: Instruction, pc: u64, raw: u32) -> Result<ExecResult, Trap> {
        let next = pc.wrapping_add(4);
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
            Instruction::Csr { op, csr, rd, src } => {
                self.execute_csr(op, csr, rd, src)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::Illegal(raw) => Err(self.illegal(raw)),
        }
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
        // Writes to the read-only counter CSRs fault — but only for the
        // write forms (CSRRW/CSRRWI); CSRRS/CSRRC with a zero source is
        // a read-only access and does not fault.
        if (CSR_COUNTERS_START..CSR_COUNTERS_END).contains(&csr) && matches!(op, CsrOp::Write) {
            return Err(Trap::new(TrapKind::IllegalInstruction, csr as u64));
        }
        let new_value = match op {
            CsrOp::Write => src_value,
            CsrOp::Set => old | src_value,
            CsrOp::Clear => old & !src_value,
        };
        // CSRRS/CSRRC with a zero source never writes (read-only access).
        let writes = !(matches!(op, CsrOp::Set | CsrOp::Clear) && src_value == 0);
        if writes {
            self.csrs.write(csr, new_value);
        }
        self.set_reg(rd, old);
        Ok(())
    }
}

// Keep the FP helpers live: F/D execution lands in a later round, but
// the state accessors must not rot. They are exercised by tests below.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{CSR_FCSR, CSR_MSTATUS, CSR_MTVEC, CSR_SATP, CSR_SSTATUS, MSTATUS_FS_MASK};
    use crate::mmu::{FlatMemory, Perms};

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
        let mut cpu = cpu_with(&[0x0000_0073]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallU));
        assert_eq!(cpu.pc, 0x1004);
        let mut cpu = cpu_with(&[0x0000_0073]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallS));
        let mut cpu = cpu_with(&[0x0000_0073]);
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallM));
    }

    #[test]
    fn ebreak_reports_event() {
        let mut cpu = cpu_with(&[0x0010_0073]);
        assert_eq!(cpu.step(), StepOutcome::Ebreak);
        assert_eq!(cpu.pc, 0x1004);
    }

    #[test]
    fn illegal_instruction_traps() {
        // mul x1, x2, x3 (M extension, Round 3)
        let mul = enc_r(0x01, 3, 2, 0, 1, 0x33);
        let mut cpu = cpu_with(&[mul]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, mul as u64))
        );
        // pc stays at the faulting instruction
        assert_eq!(cpu.pc, 0x1000);
        // run() stops on the trap
        let mut cpu = cpu_with(&[mul]);
        assert_eq!(
            cpu.run(10),
            RunOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, mul as u64))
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
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.pc = 0x1002;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::InstructionAddressMisaligned, 0x1002))
        );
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
}
