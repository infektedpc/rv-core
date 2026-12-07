//! Table-driven decoder for RV64IMAFD + Zicsr.
//!
//! Decoding and execution are separate steps: [`decode`] turns a raw
//! 32-bit word into an [`Instruction`]; the CPU executes that. Unknown
//! or reserved encodings decode to [`Instruction::Illegal`] and trap as
//! `IllegalInstruction` instead of panicking.
//!
//! Compressed (RVC) instructions are handled by [`expand_compressed`],
//! which expands a 16-bit halfword into its 32-bit equivalent (ported
//! from the proven core, including its fixed bugs: the c.addi4spn
//! register field, c.ldsp/c.lwsp immediate fields, the CA-format
//! selector bit, c.srli's funct3, c.lui's sign extension). The CPU
//! decodes the expansion with the same [`decode`] table, so a
//! compressed instruction executes exactly like its 32-bit form, only
//! with a 2-byte fall-through. There are no RV64 compressed
//! single-precision forms — C.FLW/C.FSW are RV32-only; the quadrant-0
//! funct3 1/5 slots are C.FLD/C.FSD (D) and the quadrant-2 funct3 1/5
//! slots are C.FLDSP/C.FSDSP.
//!
//! Immediate extraction follows the proven core exactly, including the
//! fixes the kernel boot forced: LUI/AUIPC sign-extend the 20-bit
//! U-immediate (a `lui` with bit 19 set produces a negative value),
//! and the shift-immediate encodings are validated against their
//! `funct7` (RV64 shamt is 6 bits).

/// Sign-extend the low `bits` of `v` to 64 bits.
pub fn sext(v: u64, bits: u32) -> u64 {
    let shift = 64 - bits;
    ((v << shift) as i64 >> shift) as u64
}

/// Sign-extend a 32-bit value to 64 bits.
pub fn sext32(v: u32) -> u64 {
    (v as i32) as i64 as u64
}

/// Raw fields extracted from a 32-bit instruction word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fields {
    pub raw: u32,
    pub opcode: u32,
    pub rd: usize,
    pub rs1: usize,
    pub rs2: usize,
    pub rs3: usize,
    pub funct3: u32,
    pub funct7: u32,
    /// Sign-extended immediates. `imm_u` is the U-immediate already
    /// shifted left 12 (and sign-extended, so it may be negative as u64).
    pub imm_i: i64,
    pub imm_s: i64,
    pub imm_b: i64,
    pub imm_u: u64,
    pub imm_j: i64,
}

/// Extract the raw fields and all five sign-extended immediates.
pub fn extract_fields(raw: u32) -> Fields {
    let imm_i = sext(((raw >> 20) & 0xfff) as u64, 12) as i64;
    let imm_s = sext(
        ((((raw >> 25) & 0x7f) << 5) | ((raw >> 7) & 0x1f)) as u64,
        12,
    ) as i64;
    let imm_b = sext(
        ((((raw >> 31) & 1) << 12)
            | (((raw >> 7) & 1) << 11)
            | (((raw >> 25) & 0x3f) << 5)
            | (((raw >> 8) & 0xf) << 1)) as u64,
        13,
    ) as i64;
    let imm_u = sext(((raw >> 12) & 0xfffff) as u64, 20) << 12;
    let imm_j = sext(
        ((((raw >> 31) & 1) << 20)
            | (((raw >> 12) & 0xff) << 12)
            | (((raw >> 20) & 1) << 11)
            | (((raw >> 21) & 0x3ff) << 1)) as u64,
        21,
    ) as i64;
    Fields {
        raw,
        opcode: raw & 0x7f,
        rd: ((raw >> 7) & 0x1f) as usize,
        rs1: ((raw >> 15) & 0x1f) as usize,
        rs2: ((raw >> 20) & 0x1f) as usize,
        rs3: ((raw >> 27) & 0x1f) as usize,
        funct3: (raw >> 12) & 0x7,
        funct7: (raw >> 25) & 0x7f,
        imm_i,
        imm_s,
        imm_b,
        imm_u,
        imm_j,
    }
}

/// A Zicsr operation (funct3 1/2/3 = register source, 5/6/7 = immediate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsrOp {
    /// CSRRW / CSRRWI: write.
    Write,
    /// CSRRS / CSRRSI: set bits.
    Set,
    /// CSRRC / CSRRCI: clear bits.
    Clear,
}

/// The source operand of a CSR instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsrSrc {
    /// Register source (`rs1` holds the register number).
    Reg(usize),
    /// Immediate source (`zimm`, the 5-bit `rs1` field, zero-extended).
    Imm(u64),
}

/// One decoded RV64IMAC (+ Zicsr) instruction.
///
/// `funct7` is carried on the shift-immediate variants so execution can
/// tell SRLI from SRAI (and the W forms apart) without re-reading the raw
/// word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instruction {
    Lui {
        rd: usize,
        imm: u64,
    },
    Auipc {
        rd: usize,
        imm: u64,
    },
    Jal {
        rd: usize,
        imm: i64,
    },
    Jalr {
        rd: usize,
        rs1: usize,
        imm: i64,
    },
    Branch {
        funct3: u32,
        rs1: usize,
        rs2: usize,
        imm: i64,
    },
    Load {
        funct3: u32,
        rd: usize,
        rs1: usize,
        imm: i64,
    },
    Store {
        funct3: u32,
        rs1: usize,
        rs2: usize,
        imm: i64,
    },
    OpImm {
        funct3: u32,
        funct7: u32,
        rd: usize,
        rs1: usize,
        imm: i64,
    },
    OpImmW {
        funct3: u32,
        funct7: u32,
        rd: usize,
        rs1: usize,
        imm: i64,
    },
    Op {
        funct3: u32,
        funct7: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
    },
    OpW {
        funct3: u32,
        funct7: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
    },
    Fence,
    FenceI,
    Ecall,
    Ebreak,
    /// MRET (0x302): return from a machine-mode trap. Requires M-mode.
    Mret,
    /// SRET (0x102): return from a supervisor-mode trap. Requires
    /// S-mode or M-mode.
    Sret,
    /// WFI (0x105): wait for an interrupt. Legal in any mode here
    /// (mstatus.TW is 0).
    Wfi,
    /// SFENCE.VMA (funct7 0x09): flush the TLB. No TLB is cached, so
    /// this is a no-op; rs1/rs2 (the address/ASID operands) are
    /// accepted and ignored. Requires S-mode or M-mode.
    SfenceVma {
        rs1: usize,
        rs2: usize,
    },
    Csr {
        op: CsrOp,
        csr: u16,
        rd: usize,
        src: CsrSrc,
    },
    /// A-extension atomic memory operation (opcode 0x2f): AMO, LR, or
    /// SC. `funct5` is bits [6:2] of `funct7` (the operation selector);
    /// `aq`/`rl` are the acquire/release bits (funct7 bits 1/0).
    /// Ordering is a no-op on this single-hart in-order emulator.
    Amo {
        funct3: u32,
        funct5: u32,
        aq: bool,
        rl: bool,
        rd: usize,
        rs1: usize,
        rs2: usize,
    },
    /// FP load (opcode 0x07): FLW (funct3 2, S) or FLD (funct3 3, D).
    /// `is_double` selects the width.
    FloatLoad {
        rd: usize,
        rs1: usize,
        imm: i64,
        is_double: bool,
    },
    /// FP store (opcode 0x27): FSW (funct3 2, S) or FSD (funct3 3, D).
    /// `is_double` selects the width.
    FloatStore {
        rs1: usize,
        rs2: usize,
        imm: i64,
        is_double: bool,
    },
    /// Fused multiply-add (opcodes 0x43/0x47/0x4b/0x4f):
    /// FMADD / FMSUB / FNMSUB / FNMADD. `rm` is funct3; `rs3` is bits
    /// [31:27]. `is_double` is fmt (funct7 bits [1:0]): 0 = S, 1 = D.
    Fma {
        opcode: u32,
        rm: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        rs3: usize,
        is_double: bool,
    },
    /// FP-OP (opcode 0x53): even `funct7` is single-precision, odd
    /// `funct7` is double-precision. `funct3` is the rounding mode for
    /// the arithmetic / convert ops and the operation selector for
    /// FSGNJ / FMIN / FMAX / FCMP / FCLASS / FMV. funct7 0x22 is
    /// FCVT.S.D (rs2 must be 1), 0x23 is FCVT.D.S (rs2 must be 0).
    /// There is no FMV.D.X, so funct7 0x79 stays `Illegal`.
    FloatOp {
        funct7: u32,
        funct3: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
    },
    /// Unknown or reserved encoding. Carries the raw word for `mtval`.
    Illegal(u32),
}

/// A rounding mode is legal on an FP instruction: RNE(0), RTZ(1),
/// RDN(2), RUP(3), RMM(4), or DYN(7, take `frm` from `fcsr`).
/// rm 5/6 are reserved and decode to `Illegal`.
fn rm_valid(rm: u32) -> bool {
    matches!(rm, 0..=4 | 7)
}

/// Decode one 32-bit instruction word.
pub fn decode(raw: u32) -> Instruction {
    let f = extract_fields(raw);
    match f.opcode {
        0x37 => Instruction::Lui {
            rd: f.rd,
            imm: f.imm_u,
        },
        0x17 => Instruction::Auipc {
            rd: f.rd,
            imm: f.imm_u,
        },
        0x6f => Instruction::Jal {
            rd: f.rd,
            imm: f.imm_j,
        },
        0x67 => {
            if f.funct3 != 0 {
                Instruction::Illegal(raw)
            } else {
                Instruction::Jalr {
                    rd: f.rd,
                    rs1: f.rs1,
                    imm: f.imm_i,
                }
            }
        }
        0x63 => match f.funct3 {
            0 | 1 | 4 | 5 | 6 | 7 => Instruction::Branch {
                funct3: f.funct3,
                rs1: f.rs1,
                rs2: f.rs2,
                imm: f.imm_b,
            },
            _ => Instruction::Illegal(raw),
        },
        0x03 => match f.funct3 {
            0..=6 => Instruction::Load {
                funct3: f.funct3,
                rd: f.rd,
                rs1: f.rs1,
                imm: f.imm_i,
            },
            _ => Instruction::Illegal(raw),
        },
        0x23 => match f.funct3 {
            0..=3 => Instruction::Store {
                funct3: f.funct3,
                rs1: f.rs1,
                rs2: f.rs2,
                imm: f.imm_s,
            },
            _ => Instruction::Illegal(raw),
        },
        0x13 => {
            // OP-IMM: validate the shift encodings (RV64 shamt is 6 bits,
            // so imm[11:6] must be 0x00/0x01 for SLLI and 0x00/0x01 or
            // 0x20/0x21 for SRLI/SRAI).
            let shift_ok = match f.funct3 {
                1 => f.funct7 == 0x00 || f.funct7 == 0x01,
                5 => matches!(f.funct7, 0x00 | 0x01 | 0x20 | 0x21),
                _ => true,
            };
            if !shift_ok {
                Instruction::Illegal(raw)
            } else {
                Instruction::OpImm {
                    funct3: f.funct3,
                    funct7: f.funct7,
                    rd: f.rd,
                    rs1: f.rs1,
                    imm: f.imm_i,
                }
            }
        }
        0x1b => {
            // OP-IMM-32: ADDIW (any imm), SLLIW (funct7 0), SRLIW/SRAIW.
            let ok = match f.funct3 {
                0 => true,
                1 => f.funct7 == 0x00,
                5 => f.funct7 == 0x00 || f.funct7 == 0x20,
                _ => false,
            };
            if !ok {
                Instruction::Illegal(raw)
            } else {
                Instruction::OpImmW {
                    funct3: f.funct3,
                    funct7: f.funct7,
                    rd: f.rd,
                    rs1: f.rs1,
                    imm: f.imm_i,
                }
            }
        }
        0x33 => match (f.funct7, f.funct3) {
            (0x00, 0)
            | (0x00, 1)
            | (0x00, 2)
            | (0x00, 3)
            | (0x00, 4)
            | (0x00, 5)
            | (0x00, 6)
            | (0x00, 7)
            | (0x20, 0)
            | (0x20, 5)
            // funct7 0x01 is M (mul/div/rem), all eight funct3 values.
            | (0x01, 0)
            | (0x01, 1)
            | (0x01, 2)
            | (0x01, 3)
            | (0x01, 4)
            | (0x01, 5)
            | (0x01, 6)
            | (0x01, 7) => Instruction::Op {
                funct3: f.funct3,
                funct7: f.funct7,
                rd: f.rd,
                rs1: f.rs1,
                rs2: f.rs2,
            },
            _ => Instruction::Illegal(raw),
        },
        0x3b => match (f.funct7, f.funct3) {
            (0x00, 0) | (0x00, 1) | (0x00, 5) | (0x20, 0) | (0x20, 5)
            // funct7 0x01 is M (mulw/divw/remw); funct3 1/2/3 have no
            // W-form multiply/divide.
            | (0x01, 0) | (0x01, 4) | (0x01, 5) | (0x01, 6) | (0x01, 7) => {
                Instruction::OpW {
                    funct3: f.funct3,
                    funct7: f.funct7,
                    rd: f.rd,
                    rs1: f.rs1,
                    rs2: f.rs2,
                }
            }
            _ => Instruction::Illegal(raw),
        },
        0x07 => {
            // FLW (funct3 2) / FLD (funct3 3).
            match f.funct3 {
                2 | 3 => Instruction::FloatLoad {
                    rd: f.rd,
                    rs1: f.rs1,
                    imm: f.imm_i,
                    is_double: f.funct3 == 3,
                },
                _ => Instruction::Illegal(raw),
            }
        }
        0x27 => {
            // FSW (funct3 2) / FSD (funct3 3).
            match f.funct3 {
                2 | 3 => Instruction::FloatStore {
                    rs1: f.rs1,
                    rs2: f.rs2,
                    imm: f.imm_s,
                    is_double: f.funct3 == 3,
                },
                _ => Instruction::Illegal(raw),
            }
        }
        0x43 | 0x47 | 0x4b | 0x4f => {
            // FMA: fmt is funct7 bits [1:0] (0 = S, 1 = D; 2/3
            // reserved). rm (funct3) 5/6 are reserved.
            let fmt = f.funct7 & 0x3;
            if fmt > 1 || !rm_valid(f.funct3) {
                Instruction::Illegal(raw)
            } else {
                Instruction::Fma {
                    opcode: f.opcode,
                    rm: f.funct3,
                    rd: f.rd,
                    rs1: f.rs1,
                    rs2: f.rs2,
                    rs3: f.rs3,
                    is_double: fmt == 1,
                }
            }
        }
        0x53 => {
            // FP-OP: even funct7 is S, odd funct7 is D (the low bit
            // of funct7 is the fmt bit). funct3 is rm for the
            // arithmetic/convert ops and the op selector for FSGNJ /
            // FMIN / FMAX / FCMP / FCLASS / FMV. 0x22 is FCVT.S.D
            // (rs2 must be 1), 0x23 is FCVT.D.S (rs2 must be 0).
            // 0x79 (FMV.D.X) does not exist and stays Illegal.
            let ok = match f.funct7 {
                0x00 | 0x01 | 0x04 | 0x05 | 0x08 | 0x09 | 0x0c | 0x0d => {
                    rm_valid(f.funct3) // FADD/SUB/MUL/DIV (.S/.D)
                }
                0x2c | 0x2d => f.rs2 == 0 && rm_valid(f.funct3), // FSQRT (rs2 must be 0)
                0x10 | 0x11 => f.funct3 <= 2,                    // FSGNJ/SGNJN/SGNJX
                0x14 | 0x15 => f.funct3 <= 1,                    // FMIN/FMAX
                0x20 | 0x21 => f.rs2 <= 3 && rm_valid(f.funct3), // FCVT.W/WU/L/LU (.S/.D)
                0x22 => f.rs2 == 1 && rm_valid(f.funct3),        // FCVT.S.D
                0x23 => f.rs2 == 0 && rm_valid(f.funct3),        // FCVT.D.S
                0x50 | 0x51 => f.funct3 <= 2,                    // FLE/FLT/FEQ
                0x60 | 0x61 => f.rs2 <= 3 && rm_valid(f.funct3), // FCVT.S/D.W/WU/L/LU
                0x70 | 0x71 => {
                    // FMV.X (funct3 0, rs2 0) / FCLASS (funct3 1,
                    // rs2 1). Round 5: this used to require
                    // funct3 == 0, which rejected the real FCLASS
                    // encoding (funct3 1) and accepted the reserved
                    // funct3 0 / rs2 1 form; the Round 4 tests had
                    // encoded FCLASS with funct3 0, so they tested
                    // the reserved form instead of the real one.
                    (f.funct3 == 0 && f.rs2 == 0) || (f.funct3 == 1 && f.rs2 == 1)
                }
                0x78 => f.funct3 == 0 && f.rs2 == 0, // FMV.W.X (S only)
                _ => false,                          // 0x79 (FMV.D.X) does not exist; rest reserved
            };
            if !ok {
                Instruction::Illegal(raw)
            } else {
                Instruction::FloatOp {
                    funct7: f.funct7,
                    funct3: f.funct3,
                    rd: f.rd,
                    rs1: f.rs1,
                    rs2: f.rs2,
                }
            }
        }
        0x2f => {
            // AMO / LR / SC. funct3 2 = W, 3 = D; funct5 (funct7 bits
            // [6:2]) selects the operation; aq/rl (funct7 bits 1/0)
            // are accepted and ignored (single hart, in-order).
            let funct5 = f.funct7 >> 2;
            let ok = matches!(f.funct3, 2 | 3)
                && matches!(funct5, 0 | 1 | 2 | 3 | 4 | 8 | 12 | 16 | 20 | 24 | 28);
            if !ok {
                Instruction::Illegal(raw)
            } else {
                Instruction::Amo {
                    funct3: f.funct3,
                    funct5,
                    aq: f.funct7 & 0x2 != 0,
                    rl: f.funct7 & 0x1 != 0,
                    rd: f.rd,
                    rs1: f.rs1,
                    rs2: f.rs2,
                }
            }
        }
        0x0f => match f.funct3 {
            0 => Instruction::Fence,
            1 => Instruction::FenceI,
            _ => Instruction::Illegal(raw),
        },
        0x73 => match f.funct3 {
            0 => match f.imm_i & 0xfff {
                0x000 => Instruction::Ecall,
                0x001 => Instruction::Ebreak,
                0x102 => Instruction::Sret,
                0x105 => Instruction::Wfi,
                0x302 => Instruction::Mret,
                // SFENCE.VMA: funct7 0x09 in bits [31:25], rs2 in
                // [24:20], rs1 in [19:15]. Match on funct7, not the
                // whole immediate — the low 5 bits are rs2. (The
                // proven core's fix #11: 0x7b2 is DRET, not
                // SFENCE.VMA, so a real sfence.vma 0x12000073 used
                // to fault as illegal just as the kernel enables
                // paging. DRET stays Illegal here: no debugger.)
                _ if f.funct7 == 0x09 => Instruction::SfenceVma {
                    rs1: f.rs1,
                    rs2: f.rs2,
                },
                _ => Instruction::Illegal(raw),
            },
            1 => Instruction::Csr {
                op: CsrOp::Write,
                csr: (f.imm_i & 0xfff) as u16,
                rd: f.rd,
                src: CsrSrc::Reg(f.rs1),
            },
            2 => Instruction::Csr {
                op: CsrOp::Set,
                csr: (f.imm_i & 0xfff) as u16,
                rd: f.rd,
                src: CsrSrc::Reg(f.rs1),
            },
            3 => Instruction::Csr {
                op: CsrOp::Clear,
                csr: (f.imm_i & 0xfff) as u16,
                rd: f.rd,
                src: CsrSrc::Reg(f.rs1),
            },
            5 => Instruction::Csr {
                op: CsrOp::Write,
                csr: (f.imm_i & 0xfff) as u16,
                rd: f.rd,
                src: CsrSrc::Imm(f.rs1 as u64),
            },
            6 => Instruction::Csr {
                op: CsrOp::Set,
                csr: (f.imm_i & 0xfff) as u16,
                rd: f.rd,
                src: CsrSrc::Imm(f.rs1 as u64),
            },
            7 => Instruction::Csr {
                op: CsrOp::Clear,
                csr: (f.imm_i & 0xfff) as u16,
                rd: f.rd,
                src: CsrSrc::Imm(f.rs1 as u64),
            },
            _ => Instruction::Illegal(raw),
        },
        // Anything else (including the D-only opcodes) is not implemented.
        _ => Instruction::Illegal(raw),
    }
}

/// Expand a 16-bit RVC instruction into its 32-bit equivalent.
/// Returns `None` for reserved encodings.
///
/// Ported from the proven core (`rv64emu::cpu::expand_compressed`),
/// including the fixes the kernel boot forced there; the comments
/// below mark each one. The expansion is purely syntactic — the CPU
/// decodes the returned word with [`decode`] and executes it with a
/// 2-byte fall-through, so compressed control flow (C.J, C.JALR,
/// C.BEQZ/C.BNEZ) sets the next PC exactly like its 32-bit form.
pub fn expand_compressed(insn: u16) -> Option<u32> {
    let op = insn & 0x3;
    let funct3 = (insn >> 13) & 0x7;
    let rd_rs1 = ((insn >> 7) & 0x1f) as u32;
    let rs2 = ((insn >> 2) & 0x1f) as u32;
    // Compressed register fields (x8..x15).
    // In quadrant 0, bits[9:7] are rs1' and bits[4:2] are rd' (loads) /
    // rs2' (stores). In quadrant 1, bits[9:7] are rs1' (branches).
    let rdp = 8 + ((insn >> 7) & 0x7) as u32;
    let rs2p = 8 + ((insn >> 2) & 0x7) as u32;
    let rs1p = rdp;

    let enc_r = |funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32| {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    };
    let enc_i = |imm: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32| {
        ((imm & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    };
    let enc_s = |imm: u32, rs2: u32, rs1: u32, funct3: u32, opcode: u32| {
        (((imm >> 5) & 0x7f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | ((imm & 0x1f) << 7)
            | opcode
    };
    let enc_b = |imm: u32, rs2: u32, rs1: u32, funct3: u32, opcode: u32| {
        (((imm >> 12) & 1) << 31)
            | (((imm >> 5) & 0x3f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (((imm >> 1) & 0xf) << 8)
            | (((imm >> 11) & 1) << 7)
            | opcode
    };
    let enc_j = |imm: u32, rd: u32, opcode: u32| {
        (((imm >> 20) & 1) << 31)
            | (((imm >> 1) & 0x3ff) << 21)
            | (((imm >> 11) & 1) << 20)
            | (((imm >> 12) & 0xff) << 12)
            | (rd << 7)
            | opcode
    };
    let enc_u = |imm: u32, rd: u32, opcode: u32| (imm & 0xfffff000) | (rd << 7) | opcode;

    match op {
        0 => match funct3 {
            0 => {
                // c.addi4spn: rd' = x2 + nzuimm (0 is reserved).
                // rd' is bits[4:2] (rs2p), NOT bits[9:7] (rdp, which
                // here holds immediate bits): using rdp made
                // `addi s0, sp, 0x40` (0x0080) expand to
                // `addi s1, sp, 0x40`, so s0 stayed stale and a later
                // `sd a1, -0x38(s0)` wrote to the wrong stack slot,
                // clobbering the saved ra with 0x60.
                // nzuimm[2] = inst[6], nzuimm[3] = inst[5] (spec
                // Table 16.2) — the two bits must not be swapped:
                // 0x1028 (`addi a0, sp, 40`) expands to 36 if they
                // are, which put a spin-mutex guard 4 bytes low and
                // faulted the first RustOS println's GPU mirror
                // with a misaligned `ld`.
                let nzuimm = (((insn >> 5) & 0x1) << 3)
                    | (((insn >> 6) & 0x1) << 2)
                    | (((insn >> 7) & 0xf) << 6)
                    | (((insn >> 11) & 0x3) << 4);
                if nzuimm == 0 {
                    return None;
                }
                Some(enc_i(nzuimm as u32, 2, 0, rs2p, 0x13))
            }
            // c.fld (D): uimm[5:3]=insn[12:10], uimm[7:6]=insn[6:5].
            // (In RV64 this slot is NOT c.flw; C.FLW is RV32-only.)
            1 => {
                let imm = (((insn >> 10) & 0x7) << 3) | (((insn >> 5) & 0x3) << 6);
                Some(enc_i(imm as u32, rdp, 3, rs2p, 0x07))
            }
            2 => {
                // c.lw
                let imm = (((insn >> 10) & 0x7) << 3)
                    | (((insn >> 6) & 0x1) << 2)
                    | (((insn >> 5) & 0x1) << 6);
                Some(enc_i(imm as u32, rdp, 2, rs2p, 0x03))
            }
            3 => {
                // c.ld (RV64; this encoding is c.flw in RV32)
                let imm = (((insn >> 10) & 0x7) << 3) | (((insn >> 5) & 0x3) << 6);
                Some(enc_i(imm as u32, rdp, 3, rs2p, 0x03))
            }
            // c.fsd (D): same immediate layout as c.fld.
            5 => {
                let imm = (((insn >> 10) & 0x7) << 3) | (((insn >> 5) & 0x3) << 6);
                Some(enc_s(imm as u32, rs2p, rdp, 3, 0x27))
            }
            6 => {
                // c.sw
                let imm = (((insn >> 10) & 0x7) << 3)
                    | (((insn >> 6) & 0x1) << 2)
                    | (((insn >> 5) & 0x1) << 6);
                Some(enc_s(imm as u32, rs2p, rdp, 2, 0x23))
            }
            7 => {
                // c.sd
                let imm = (((insn >> 10) & 0x7) << 3) | (((insn >> 5) & 0x3) << 6);
                Some(enc_s(imm as u32, rs2p, rdp, 3, 0x23))
            }
            _ => None, // funct3 4 is reserved in RV64 (c.flw is RV32-only)
        },
        1 => match funct3 {
            0 => {
                // c.addi (rd==0 is c.nop)
                let imm = sext(
                    ((((insn >> 12) & 0x1) << 5) | ((insn >> 2) & 0x1f)) as u64,
                    6,
                ) as u32;
                Some(enc_i(imm, rd_rs1, 0, rd_rs1, 0x13))
            }
            1 => {
                // c.addiw (RV64; this encoding is c.jal in RV32)
                let imm = sext(
                    ((((insn >> 12) & 0x1) << 5) | ((insn >> 2) & 0x1f)) as u64,
                    6,
                ) as u32;
                Some(enc_i(imm, rd_rs1, 0, rd_rs1, 0x1b))
            }
            2 => {
                // c.li (rd==0 is a HINT, still expands)
                let imm = sext(
                    ((((insn >> 12) & 0x1) << 5) | ((insn >> 2) & 0x1f)) as u64,
                    6,
                ) as u32;
                Some(enc_i(imm, 0, 0, rd_rs1, 0x13))
            }
            3 => {
                if rd_rs1 == 2 {
                    // c.addi16sp
                    let imm = sext(
                        ((((insn >> 12) & 0x1) << 9)
                            | (((insn >> 2) & 0x1) << 5)
                            | (((insn >> 3) & 0x3) << 7)
                            | (((insn >> 5) & 0x1) << 6)
                            | (((insn >> 6) & 0x1) << 4)) as u64,
                        10,
                    ) as u32;
                    if imm == 0 {
                        return None;
                    }
                    Some(enc_i(imm, 2, 0, 2, 0x13))
                } else {
                    // c.lui: the immediate is 6 bits (insn[12] and
                    // insn[6:2]), sign-extended, then shifted left 12:
                    // rd = sext(imm6, 6) << 12. The kernel's
                    // `lui a4, 0xfffff` (halfword 0x777d) has imm6 = 63
                    // = -1, so a4 = 0xfffffffffffff000; without the sign
                    // extension it gave 0x3f000 and the kernel's bltu
                    // bound check tripped its BUG.
                    let imm6 = (((insn >> 12) & 0x1) << 5) | ((insn >> 2) & 0x1f);
                    let imm = (sext(imm6 as u64, 6) << 12) as u32;
                    if rd_rs1 == 0 || imm == 0 {
                        return None;
                    }
                    Some(enc_u(imm, rd_rs1, 0x37))
                }
            }
            4 => {
                let funct2 = (insn >> 10) & 0x3;
                let shamt = (((insn >> 12) & 0x1) << 5) | ((insn >> 2) & 0x1f);
                match funct2 {
                    // c.srli: funct3 5, not 1 (slli) — the proven
                    // core's bug #10. shamt==0 is a HINT, still legal.
                    0 => Some(enc_i(shamt as u32, rdp, 5, rdp, 0x13)),
                    1 => Some(enc_i(shamt as u32 | 0x400, rdp, 5, rdp, 0x13)), // c.srai
                    2 => {
                        // c.andi
                        let imm = sext(
                            ((((insn >> 12) & 0x1) << 5) | ((insn >> 2) & 0x1f)) as u64,
                            6,
                        ) as u32;
                        Some(enc_i(imm, rdp, 7, rdp, 0x13))
                    }
                    3 => {
                        // CA-format arithmetic: bits[6:5] select the op,
                        // bit[12] selects the W (32-bit) variants — the
                        // proven core's bug #7 was reading bit 10
                        // instead of bit 12, so c.sub/c.subw encoded as
                        // add/addw.
                        let sub = (insn >> 5) & 0x3;
                        let funct = (insn >> 12) & 0x1;
                        match (sub, funct) {
                            (0, 0) => Some(enc_r(0x20, rs2p, rdp, 0, rdp, 0x33)), // c.sub
                            (1, 0) => Some(enc_r(0x00, rs2p, rdp, 4, rdp, 0x33)), // c.xor
                            (2, 0) => Some(enc_r(0x00, rs2p, rdp, 6, rdp, 0x33)), // c.or
                            (3, 0) => Some(enc_r(0x00, rs2p, rdp, 7, rdp, 0x33)), // c.and
                            (0, 1) => Some(enc_r(0x20, rs2p, rdp, 0, rdp, 0x3b)), // c.subw
                            (1, 1) => Some(enc_r(0x00, rs2p, rdp, 0, rdp, 0x3b)), // c.addw
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            5 => {
                // c.j
                let imm = sext(
                    ((((insn >> 12) & 0x1) << 11)
                        | (((insn >> 11) & 0x1) << 4)
                        | (((insn >> 9) & 0x3) << 8)
                        | (((insn >> 8) & 0x1) << 10)
                        | (((insn >> 7) & 0x1) << 6)
                        | (((insn >> 6) & 0x1) << 7)
                        | (((insn >> 3) & 0x7) << 1)
                        | (((insn >> 2) & 0x1) << 5)) as u64,
                    12,
                ) as u32;
                Some(enc_j(imm, 0, 0x6f))
            }
            6 => {
                // c.beqz
                let imm = sext(
                    ((((insn >> 12) & 0x1) << 8)
                        | (((insn >> 10) & 0x3) << 3)
                        | (((insn >> 5) & 0x3) << 6)
                        | (((insn >> 3) & 0x3) << 1)
                        | (((insn >> 2) & 0x1) << 5)) as u64,
                    9,
                ) as u32;
                Some(enc_b(imm, 0, rs1p, 0, 0x63))
            }
            7 => {
                // c.bnez
                let imm = sext(
                    ((((insn >> 12) & 0x1) << 8)
                        | (((insn >> 10) & 0x3) << 3)
                        | (((insn >> 5) & 0x3) << 6)
                        | (((insn >> 3) & 0x3) << 1)
                        | (((insn >> 2) & 0x1) << 5)) as u64,
                    9,
                ) as u32;
                Some(enc_b(imm, 0, rs1p, 1, 0x63))
            }
            _ => None,
        },
        2 => match funct3 {
            0 => {
                // c.slli (shamt==0 is a HINT, still expands)
                let shamt = (((insn >> 12) & 0x1) << 5) | ((insn >> 2) & 0x1f);
                Some(enc_i(shamt as u32, rd_rs1, 1, rd_rs1, 0x13))
            }
            // c.fldsp (D): uimm[5]=insn[12], uimm[4:3]=insn[6:5],
            // uimm[8:6]=insn[4:2] (same layout as c.ldsp). rd==0 is
            // reserved, as for c.lwsp/c.ldsp.
            1 => {
                if rd_rs1 == 0 {
                    return None;
                }
                let imm = (((insn >> 12) & 0x1) << 5)
                    | (((insn >> 5) & 0x3) << 3)
                    | (((insn >> 2) & 0x7) << 6);
                Some(enc_i(imm as u32, 2, 3, rd_rs1, 0x07))
            }
            2 => {
                // c.lwsp: uimm[5]=insn[12], uimm[4:2]=insn[6:4],
                // uimm[7:6]=insn[3:2]. rd==0 is reserved.
                if rd_rs1 == 0 {
                    return None;
                }
                let imm = (((insn >> 12) & 0x1) << 5)
                    | (((insn >> 4) & 0x7) << 2)
                    | (((insn >> 2) & 0x3) << 6);
                Some(enc_i(imm as u32, 2, 2, rd_rs1, 0x03))
            }
            3 => {
                // c.ldsp (RV64; this encoding is c.flwsp in RV32):
                // uimm[5]=insn[12], uimm[4:3]=insn[6:5],
                // uimm[8:6]=insn[4:2]. (The <<6/<<3 fields were swapped
                // in the proven core's bug #8: ldsp ra, 8(sp) decoded
                // as offset 64, so the kernel's saved ra came back 0.)
                // rd==0 is reserved.
                if rd_rs1 == 0 {
                    return None;
                }
                let imm = (((insn >> 12) & 0x1) << 5)
                    | (((insn >> 5) & 0x3) << 3)
                    | (((insn >> 2) & 0x7) << 6);
                Some(enc_i(imm as u32, 2, 3, rd_rs1, 0x03))
            }
            4 => {
                let funct = (insn >> 12) & 0x1;
                if funct == 0 {
                    if rs2 == 0 {
                        // c.jr (rs1==0 is reserved)
                        if rd_rs1 == 0 {
                            return None;
                        }
                        Some(enc_i(0, rd_rs1, 0, 0, 0x67))
                    } else {
                        // c.mv (rd==0 is a HINT, still expands)
                        Some(enc_r(0, rs2, 0, 0, rd_rs1, 0x33))
                    }
                } else if rs2 == 0 {
                    if rd_rs1 == 0 {
                        // c.ebreak
                        Some(0x0010_0073)
                    } else {
                        // c.jalr
                        Some(enc_i(0, rd_rs1, 0, 1, 0x67))
                    }
                } else {
                    // c.add
                    Some(enc_r(0, rs2, rd_rs1, 0, rd_rs1, 0x33))
                }
            }
            // c.fsdsp (D): uimm[5:3]=insn[12:10], uimm[8:6]=insn[9:7]
            // (same layout as c.sdsp).
            5 => {
                let imm = (((insn >> 10) & 0x7) << 3) | (((insn >> 7) & 0x7) << 6);
                Some(enc_s(imm as u32, rs2, 2, 3, 0x27))
            }
            6 => {
                // c.swsp
                let imm = (((insn >> 9) & 0xf) << 2) | (((insn >> 7) & 0x3) << 6);
                Some(enc_s(imm as u32, rs2, 2, 2, 0x23))
            }
            7 => {
                // c.sdsp
                let imm = (((insn >> 10) & 0x7) << 3) | (((insn >> 7) & 0x7) << 6);
                Some(enc_s(imm as u32, rs2, 2, 3, 0x23))
            }
            _ => None, // c.flwsp is RV32-only
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc_i(imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
        (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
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

    fn enc_s(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
        let imm = (imm as u32) & 0xfff;
        ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((imm & 0x1f) << 7) | 0x23
    }

    #[test]
    fn imm_i_sign_extension() {
        // addi x1, x0, -1
        let f = extract_fields(enc_i(-1, 0, 0, 1, 0x13));
        assert_eq!(f.imm_i, -1);
        assert_eq!(f.rd, 1);
        assert_eq!(f.rs1, 0);
        // addi x1, x0, -2048 (most negative I-immediate)
        assert_eq!(extract_fields(enc_i(-2048, 0, 0, 1, 0x13)).imm_i, -2048);
        assert_eq!(extract_fields(enc_i(2047, 0, 0, 1, 0x13)).imm_i, 2047);
    }

    #[test]
    fn imm_s_sign_extension() {
        // sw x1, -8(x2)
        let f = extract_fields(enc_s(-8, 1, 2, 2));
        assert_eq!(f.imm_s, -8);
        assert_eq!(extract_fields(enc_s(2047, 1, 2, 2)).imm_s, 2047);
        assert_eq!(extract_fields(enc_s(-2048, 1, 2, 2)).imm_s, -2048);
    }

    #[test]
    fn imm_b_sign_extension() {
        // beq x1, x2, -16
        let f = extract_fields(enc_b(-16, 2, 1, 0));
        assert_eq!(f.imm_b, -16);
        assert_eq!(extract_fields(enc_b(4094, 2, 1, 0)).imm_b, 4094);
        assert_eq!(extract_fields(enc_b(-4096, 2, 1, 0)).imm_b, -4096);
    }

    #[test]
    fn imm_u_sign_extension() {
        // lui x1, 0xfffff -> sext(0xfffff) << 12 = 0xffff_ffff_ffff_f000
        let f = extract_fields(0xffff_f000 | (1 << 7) | 0x37);
        assert_eq!(f.imm_u, 0xffff_ffff_ffff_f000);
        // lui x1, 0x12345
        let f = extract_fields(0x1234_5000 | (1 << 7) | 0x37);
        assert_eq!(f.imm_u, 0x1234_5000);
        // lui x1, 0x80000 (bit 19 set -> negative)
        let f = extract_fields(0x8000_0000 | (1 << 7) | 0x37);
        assert_eq!(f.imm_u, 0xffff_ffff_8000_0000);
    }

    #[test]
    fn imm_j_sign_extension() {
        // jal x1, -4
        let f = extract_fields(enc_j(-4, 1));
        assert_eq!(f.imm_j, -4);
        assert_eq!(extract_fields(enc_j(0x100000 - 2, 1)).imm_j, 0x100000 - 2);
        assert_eq!(extract_fields(enc_j(-0x100000, 1)).imm_j, -0x100000);
    }

    #[test]
    fn decode_lui_and_jalr_fields() {
        assert_eq!(
            decode(0x1234_5000 | (5 << 7) | 0x37),
            Instruction::Lui {
                rd: 5,
                imm: 0x1234_5000
            }
        );
        // jalr x1, 12(x2)
        assert_eq!(
            decode(enc_i(12, 2, 0, 1, 0x67)),
            Instruction::Jalr {
                rd: 1,
                rs1: 2,
                imm: 12
            }
        );
        // jalr with funct3 != 0 is illegal
        assert!(matches!(
            decode(enc_i(0, 2, 1, 1, 0x67)),
            Instruction::Illegal(_)
        ));
    }

    #[test]
    fn decode_shift_validation() {
        // slli x1, x2, 5 (funct7 0x00) ok
        assert!(matches!(
            decode(enc_i(5, 2, 1, 1, 0x13)),
            Instruction::OpImm { funct3: 1, .. }
        ));
        // slli with shamt bit 5 set (funct7 0x01) ok in RV64
        assert!(matches!(
            decode(enc_i(0x20 | 5, 2, 1, 1, 0x13)),
            Instruction::OpImm { funct3: 1, .. }
        ));
        // slli with funct7 0x02 is illegal
        assert!(matches!(
            decode(enc_i((0x02 << 5) | 5, 2, 1, 1, 0x13)),
            Instruction::Illegal(_)
        ));
        // srli (funct7 0x00) vs srai (funct7 0x20) both ok
        assert!(matches!(
            decode(enc_i(3, 2, 5, 1, 0x13)),
            Instruction::OpImm { funct3: 5, .. }
        ));
        assert!(matches!(
            decode(enc_i((0x20 << 5) | 3, 2, 5, 1, 0x13)),
            Instruction::OpImm { funct3: 5, .. }
        ));
    }

    #[test]
    fn decode_m_and_a_are_legal_f_still_illegal() {
        // mul x1, x2, x3 (M, funct7 0x01) decodes to Op, not Illegal.
        let mul = (0x01 << 25) | (3 << 20) | (2 << 15) | (1 << 7) | 0x33;
        assert_eq!(
            decode(mul),
            Instruction::Op {
                funct3: 0,
                funct7: 0x01,
                rd: 1,
                rs1: 2,
                rs2: 3
            }
        );
        // remuw x1, x2, x3 (M, W form)
        let remuw = (0x01 << 25) | (3 << 20) | (2 << 15) | (7 << 12) | (1 << 7) | 0x3b;
        assert_eq!(
            decode(remuw),
            Instruction::OpW {
                funct3: 7,
                funct7: 0x01,
                rd: 1,
                rs1: 2,
                rs2: 3
            }
        );
        // mulh.w does not exist: funct7 0x01 + funct3 1 in OP-32 is illegal.
        let mulhw = (0x01 << 25) | (3 << 20) | (2 << 15) | (1 << 12) | (1 << 7) | 0x3b;
        assert!(matches!(decode(mulhw), Instruction::Illegal(_)));
        // lr.w (A, funct5 2 -> funct7 0x08, funct3 2) decodes to Amo.
        let lr = (0x08 << 25) | (2 << 15) | (2 << 12) | (1 << 7) | 0x2f;
        assert_eq!(
            decode(lr),
            Instruction::Amo {
                funct3: 2,
                funct5: 2,
                aq: false,
                rl: false,
                rd: 1,
                rs1: 2,
                rs2: 0,
            }
        );
        // amoadd.d with aq=1, rl=0 (funct7 = 0b00000_10 = 0x02).
        let amoadd_aq = (0x02 << 25) | (3 << 20) | (2 << 15) | (3 << 12) | (1 << 7) | 0x2f;
        assert_eq!(
            decode(amoadd_aq),
            Instruction::Amo {
                funct3: 3,
                funct5: 0,
                aq: true,
                rl: false,
                rd: 1,
                rs1: 2,
                rs2: 3,
            }
        );
        // Bad AMO funct3 (1) and bad funct5 (5) are illegal.
        let bad_f3 = (0x02 << 25) | (2 << 15) | (1 << 12) | (1 << 7) | 0x2f;
        assert!(matches!(decode(bad_f3), Instruction::Illegal(_)));
        let bad_f5 = ((5 << 2) << 25) | (2 << 15) | (3 << 12) | (1 << 7) | 0x2f;
        assert!(matches!(decode(bad_f5), Instruction::Illegal(_)));
        // flw (F) decodes to FloatLoad (S); fld (D) decodes to
        // FloatLoad with is_double set.
        let flw = enc_i(0, 2, 2, 1, 0x07);
        assert_eq!(
            decode(flw),
            Instruction::FloatLoad {
                rd: 1,
                rs1: 2,
                imm: 0,
                is_double: false,
            }
        );
        let fld = enc_i(0, 2, 3, 1, 0x07);
        assert_eq!(
            decode(fld),
            Instruction::FloatLoad {
                rd: 1,
                rs1: 2,
                imm: 0,
                is_double: true,
            }
        );
        // unknown opcode 0x00
        assert!(matches!(decode(0x0000_0000), Instruction::Illegal(_)));
        // 16-bit (compressed) word: low bits != 0b11
        assert!(matches!(decode(0x0000_8081), Instruction::Illegal(_)));
    }

    #[test]
    fn expand_compressed_spot_checks() {
        // c.addi4spn: `addi s0, sp, 0x40` is halfword 0x0080 (the
        // proven core's bug #16: rd' is bits[4:2], i.e. x8, not x9).
        // Note funct7 is 2 here: decode() copies the raw word's
        // bits[31:25], which for an ADDI are the immediate's top bits.
        assert_eq!(
            decode(expand_compressed(0x0080).unwrap()),
            Instruction::OpImm {
                funct3: 0,
                funct7: 2,
                rd: 8,
                rs1: 2,
                imm: 0x40,
            }
        );
        // c.addi4spn bits 2/3: nzuimm[2] = inst[6], nzuimm[3] =
        // inst[5]. Halfword 0x1028 is `addi a0, sp, 40` (inst[5]
        // set, inst[6] clear); swapping the two bits expands it
        // to `addi a0, sp, 36` instead. That exact halfword is
        // what RustOS's gpu::mirror emits for a spin-mutex guard
        // address, and the 4-byte error faulted its first println
        // on this emulator (QEMU emulates the misaligned load).
        assert_eq!(
            decode(expand_compressed(0x1028).unwrap()),
            Instruction::OpImm {
                funct3: 0,
                funct7: 1,
                rd: 10,
                rs1: 2,
                imm: 40,
            }
        );
        // c.nop (0x0001) -> addi x0, x0, 0.
        assert_eq!(
            decode(expand_compressed(0x0001).unwrap()),
            Instruction::OpImm {
                funct3: 0,
                funct7: 0,
                rd: 0,
                rs1: 0,
                imm: 0,
            }
        );
        // c.ldsp x13, 8(x2) is 0x66a2 (bug #8: offset is 8, not 64).
        assert_eq!(
            decode(expand_compressed(0x66a2).unwrap()),
            Instruction::Load {
                funct3: 3,
                rd: 13,
                rs1: 2,
                imm: 8,
            }
        );
        // c.lwsp x13, 8(x2) is 0x46a2.
        assert_eq!(
            decode(expand_compressed(0x46a2).unwrap()),
            Instruction::Load {
                funct3: 2,
                rd: 13,
                rs1: 2,
                imm: 8,
            }
        );
        // c.srli x8, 3 is 0x800d (bug #10: funct3 5, not 1).
        assert_eq!(
            decode(expand_compressed(0x800d).unwrap()),
            Instruction::OpImm {
                funct3: 5,
                funct7: 0,
                rd: 8,
                rs1: 8,
                imm: 3,
            }
        );
        // c.sub x8, x9 is 0x8c05 (bug #7: funct7 0x20, not 0x00;
        // the CA op selector is bits[6:5] with funct2=3 at [11:10]).
        assert_eq!(
            decode(expand_compressed(0x8c05).unwrap()),
            Instruction::Op {
                funct3: 0,
                funct7: 0x20,
                rd: 8,
                rs1: 8,
                rs2: 9,
            }
        );
        // c.fld f8, 0(x8) is 0x2000; c.fsd f8, 0(x8) is 0xa000.
        assert_eq!(
            decode(expand_compressed(0x2000).unwrap()),
            Instruction::FloatLoad {
                rd: 8,
                rs1: 8,
                imm: 0,
                is_double: true,
            }
        );
        assert_eq!(
            decode(expand_compressed(0xa000).unwrap()),
            Instruction::FloatStore {
                rs1: 8,
                rs2: 8,
                imm: 0,
                is_double: true,
            }
        );
        // c.fldsp f1, 0(x2) is 0x2082; c.fsdsp f0, 0(x2) is 0xa002.
        assert_eq!(
            decode(expand_compressed(0x2082).unwrap()),
            Instruction::FloatLoad {
                rd: 1,
                rs1: 2,
                imm: 0,
                is_double: true,
            }
        );
        assert_eq!(
            decode(expand_compressed(0xa002).unwrap()),
            Instruction::FloatStore {
                rs1: 2,
                rs2: 0,
                imm: 0,
                is_double: true,
            }
        );
        // c.j +16 is 0xa801.
        assert_eq!(
            decode(expand_compressed(0xa801).unwrap()),
            Instruction::Jal { rd: 0, imm: 16 }
        );
        // c.ebreak is 0x9002.
        assert_eq!(
            decode(expand_compressed(0x9002).unwrap()),
            Instruction::Ebreak
        );
        // c.lui x1, -1 (imm6 0x3f, sign-extended) is 0x70fd:
        // lui x1, 0xfffff -> 0xffff_ffff_ffff_f000.
        assert_eq!(
            decode(expand_compressed(0x70fd).unwrap()),
            Instruction::Lui {
                rd: 1,
                imm: 0xffff_ffff_ffff_f000,
            }
        );
    }

    #[test]
    fn expand_compressed_reserved_is_none() {
        // All-zero halfword: permanently reserved as illegal.
        assert_eq!(expand_compressed(0x0000), None);
        // c.addi4spn with nzuimm==0 (0x0000 is the same word; use
        // rd'=1 to show the immediate is what matters: 0x0004).
        assert_eq!(expand_compressed(0x0004), None);
        // c.fldsp with rd==0 (0x2002) is reserved.
        assert_eq!(expand_compressed(0x2002), None);
        // c.lui with imm==0 (0x6081) and c.addi16sp with imm==0 (0x6101).
        assert_eq!(expand_compressed(0x6081), None);
        assert_eq!(expand_compressed(0x6101), None);
        // c.lwsp / c.ldsp with rd==0 (0x4002 / 0x6002).
        assert_eq!(expand_compressed(0x4002), None);
        assert_eq!(expand_compressed(0x6002), None);
        // c.jr with rs1==0 (0x8002).
        assert_eq!(expand_compressed(0x8002), None);
        // CA-format reserved W variants: (sub=2, funct=1) and
        // (sub=3, funct=1) have no instruction.
        assert_eq!(expand_compressed(0x9c41), None); // bit12=1, sub=2
        assert_eq!(expand_compressed(0x9c61), None); // bit12=1, sub=3
                                                     // Quadrant 0 funct3 4 is reserved in RV64.
        assert_eq!(expand_compressed(0x8000), None);
    }

    #[test]
    fn decode_f_and_d_forms() {
        let enc_r = |funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32| {
            (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
        };
        // fsw x1, 8(x2) (S-format with opcode 0x27, not 0x23).
        let fsw = (enc_s(8, 1, 2, 2) & !0x7f) | 0x27;
        assert_eq!(
            decode(fsw),
            Instruction::FloatStore {
                rs1: 2,
                rs2: 1,
                imm: 8,
                is_double: false,
            }
        );
        // fsd (funct3 3) decodes to FloatStore with is_double set.
        let fsd = (enc_s(8, 1, 2, 3) & !0x7f) | 0x27;
        assert_eq!(
            decode(fsd),
            Instruction::FloatStore {
                rs1: 2,
                rs2: 1,
                imm: 8,
                is_double: true,
            }
        );
        // fmadd.s f1, f2, f3, f4 (rs3=4 in bits[31:27], rm=0).
        let fmadd = (4 << 27) | (3 << 20) | (2 << 15) | (1 << 7) | 0x43;
        assert_eq!(
            decode(fmadd),
            Instruction::Fma {
                opcode: 0x43,
                rm: 0,
                rd: 1,
                rs1: 2,
                rs2: 3,
                rs3: 4,
                is_double: false,
            }
        );
        // fnmsub.s (0x4b, fmt S) decodes; fmadd.d (0x43, fmt=1)
        // decodes with is_double set; fmt=2 is reserved.
        let fnmsub = (4 << 27) | (3 << 20) | (2 << 15) | (1 << 7) | 0x4b;
        assert!(matches!(
            decode(fnmsub),
            Instruction::Fma {
                opcode: 0x4b,
                is_double: false,
                ..
            }
        ));
        let fmadd_d = (1 << 25) | fmadd;
        assert!(matches!(
            decode(fmadd_d),
            Instruction::Fma {
                is_double: true,
                ..
            }
        ));
        let fmadd_fmt2 = (2 << 25) | fmadd;
        assert!(matches!(decode(fmadd_fmt2), Instruction::Illegal(_)));
        // fmadd.s with rm=5 (reserved) is illegal; rm=7 (DYN) is legal.
        assert!(matches!(decode(fmadd | (5 << 12)), Instruction::Illegal(_)));
        assert!(matches!(
            decode(fmadd | (7 << 12)),
            Instruction::Fma { rm: 7, .. }
        ));
        // fadd.s / fsub.s / fmul.s / fdiv.s / fsqrt.s, and the .D forms.
        assert_eq!(
            decode(enc_r(0x00, 3, 2, 0, 1, 0x53)),
            Instruction::FloatOp {
                funct7: 0x00,
                funct3: 0,
                rd: 1,
                rs1: 2,
                rs2: 3,
            }
        );
        assert!(matches!(
            decode(enc_r(0x2c, 0, 2, 0, 1, 0x53)),
            Instruction::FloatOp { funct7: 0x2c, .. }
        ));
        // fsqrt with rs2 != 0 is illegal.
        assert!(matches!(
            decode(enc_r(0x2c, 3, 2, 0, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        // fadd.d (funct7 0x01), fsqrt.d (0x2d), fcvt.s.d (0x22,
        // rs2=1), fcvt.d.s (0x23, rs2=0) all decode now.
        assert!(matches!(
            decode(enc_r(0x01, 3, 2, 0, 1, 0x53)),
            Instruction::FloatOp { funct7: 0x01, .. }
        ));
        assert!(matches!(
            decode(enc_r(0x2d, 0, 2, 0, 1, 0x53)),
            Instruction::FloatOp { funct7: 0x2d, .. }
        ));
        assert!(matches!(
            decode(enc_r(0x22, 1, 2, 0, 1, 0x53)),
            Instruction::FloatOp { funct7: 0x22, .. }
        ));
        assert!(matches!(
            decode(enc_r(0x23, 0, 2, 0, 1, 0x53)),
            Instruction::FloatOp { funct7: 0x23, .. }
        ));
        // FCVT.S.D with rs2 != 1 and FCVT.D.S with rs2 != 0 are illegal.
        assert!(matches!(
            decode(enc_r(0x22, 0, 2, 0, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        assert!(matches!(
            decode(enc_r(0x23, 1, 2, 0, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        // FMV.D.X (funct7 0x79) does not exist — illegal, as are
        // fmv.x.d with a nonzero funct3 and fclass.d with rs2=2.
        assert!(matches!(
            decode(enc_r(0x79, 0, 2, 0, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        assert!(matches!(
            decode(enc_r(0x71, 0, 2, 1, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        assert!(matches!(
            decode(enc_r(0x71, 2, 2, 0, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        // The real fclass.d encoding (funct3 1, rs2 1) decodes.
        // (Round 5: the funct3-0 form used to be accepted here; it
        // is reserved, not FCLASS.)
        assert!(matches!(
            decode(enc_r(0x71, 1, 2, 1, 1, 0x53)),
            Instruction::FloatOp {
                funct7: 0x71,
                funct3: 1,
                ..
            }
        ));
        // fsgnj (funct3 0..2 ok, 3 illegal), fmin/fmax (0/1 ok, 2 illegal).
        assert!(matches!(
            decode(enc_r(0x10, 3, 2, 2, 1, 0x53)),
            Instruction::FloatOp {
                funct7: 0x10,
                funct3: 2,
                ..
            }
        ));
        assert!(matches!(
            decode(enc_r(0x10, 3, 2, 3, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        assert!(matches!(
            decode(enc_r(0x14, 3, 2, 2, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        // fcvt.w.s (rs2 0..3 ok, 4 illegal), feq (funct3 2), fclass
        // (funct3 1, rs2 1), fmv.w.x (rs2 0), fmv.x.w (rs2 0).
        assert!(matches!(
            decode(enc_r(0x20, 4, 2, 0, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        assert!(matches!(
            decode(enc_r(0x50, 3, 2, 2, 1, 0x53)),
            Instruction::FloatOp {
                funct7: 0x50,
                funct3: 2,
                ..
            }
        ));
        assert!(matches!(
            decode(enc_r(0x70, 1, 2, 1, 1, 0x53)),
            Instruction::FloatOp { funct7: 0x70, .. }
        ));
        // funct3 0 with rs2 1 is reserved (neither FMV.X.W nor
        // FCLASS.S) — Round 5: this form used to decode.
        assert!(matches!(
            decode(enc_r(0x70, 1, 2, 0, 1, 0x53)),
            Instruction::Illegal(_)
        ));
        assert!(matches!(
            decode(enc_r(0x78, 0, 2, 0, 1, 0x53)),
            Instruction::FloatOp { funct7: 0x78, .. }
        ));
        assert!(matches!(
            decode(enc_r(0x70, 2, 2, 0, 1, 0x53)),
            Instruction::Illegal(_)
        ));
    }

    #[test]
    fn decode_csr_forms() {
        // csrrw x1, mstatus, x2
        let csrrw = enc_i(0x300, 2, 1, 1, 0x73);
        assert_eq!(
            decode(csrrw),
            Instruction::Csr {
                op: CsrOp::Write,
                csr: 0x300,
                rd: 1,
                src: CsrSrc::Reg(2),
            }
        );
        // csrrsi x1, mie, 5 (zimm = 5)
        let csrrsi = enc_i(0x304, 5, 6, 1, 0x73);
        assert_eq!(
            decode(csrrsi),
            Instruction::Csr {
                op: CsrOp::Set,
                csr: 0x304,
                rd: 1,
                src: CsrSrc::Imm(5),
            }
        );
        // ecall / ebreak
        assert_eq!(decode(0x0000_0073), Instruction::Ecall);
        assert_eq!(decode(0x0010_0073), Instruction::Ebreak);
    }

    #[test]
    fn decode_privileged_system_ops() {
        // MRET (0x302), SRET (0x102), WFI (0x105).
        assert_eq!(decode(0x3020_0073), Instruction::Mret);
        assert_eq!(decode(0x1020_0073), Instruction::Sret);
        assert_eq!(decode(0x1050_0073), Instruction::Wfi);
        // SFENCE.VMA (funct7 0x09): 0x12000073, and with rs1/rs2 set
        // (sfence.vma x1, x2 = 0x12208073: funct7 0x09, rs2=2, rs1=1).
        assert_eq!(
            decode(0x1200_0073),
            Instruction::SfenceVma { rs1: 0, rs2: 0 }
        );
        assert_eq!(
            decode(0x1220_8073),
            Instruction::SfenceVma { rs1: 1, rs2: 2 }
        );
        // DRET (0x7b2) is not SFENCE.VMA and not implemented here:
        // it stays Illegal (proven-core fix #11).
        assert!(matches!(decode(0x7b20_0073), Instruction::Illegal(_)));
        // Other funct7 values in the SYSTEM funct3-0 slot are illegal.
        assert!(matches!(decode(0x1000_0073), Instruction::Illegal(_)));
    }
}
