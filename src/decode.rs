//! Table-driven decoder for RV64I + Zicsr.
//!
//! Decoding and execution are separate steps: [`decode`] turns a raw
//! 32-bit word into an [`Instruction`]; the CPU executes that. Unknown
//! or reserved encodings — including the M/A/C/F/D opcodes, which land
//! in later rounds — decode to [`Instruction::Illegal`] and trap as
//! `IllegalInstruction` instead of panicking.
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

/// One decoded RV64I (+ Zicsr) instruction.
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
    Csr {
        op: CsrOp,
        csr: u16,
        rd: usize,
        src: CsrSrc,
    },
    /// Unknown, reserved, or not-yet-implemented (M/A/C/F/D) encoding.
    /// Carries the raw word for `mtval`.
    Illegal(u32),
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
            | (0x20, 5) => Instruction::Op {
                funct3: f.funct3,
                funct7: f.funct7,
                rd: f.rd,
                rs1: f.rs1,
                rs2: f.rs2,
            },
            // funct7 0x01 is M (mul/div) — Round 3.
            _ => Instruction::Illegal(raw),
        },
        0x3b => match (f.funct7, f.funct3) {
            (0x00, 0) | (0x00, 1) | (0x00, 5) | (0x20, 0) | (0x20, 5) => Instruction::OpW {
                funct3: f.funct3,
                funct7: f.funct7,
                rd: f.rd,
                rs1: f.rs1,
                rs2: f.rs2,
            },
            // funct7 0x01 is M (mulw/divw) — Round 3.
            _ => Instruction::Illegal(raw),
        },
        0x0f => match f.funct3 {
            0 => Instruction::Fence,
            1 => Instruction::FenceI,
            _ => Instruction::Illegal(raw),
        },
        0x73 => match f.funct3 {
            0 => match f.imm_i & 0xfff {
                0x000 => Instruction::Ecall,
                0x001 => Instruction::Ebreak,
                // MRET (0x302), SRET (0x102), WFI (0x105), SFENCE.VMA,
                // DRET: privileged system ops — Round 6.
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
        // 0x2f (AMO), 0x07/0x27/0x43/0x47/0x4b/0x4f/0x53 (F/D),
        // and the RVC quadrants (low bits != 0b11) are not RV64I.
        _ => Instruction::Illegal(raw),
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
    fn decode_future_extensions_are_illegal() {
        // mul x1, x2, x3 (M, funct7 0x01)
        let mul = (0x01 << 25) | (3 << 20) | (2 << 15) | (1 << 7) | 0x33;
        assert!(matches!(decode(mul), Instruction::Illegal(_)));
        // lr.w (A)
        let lr = (0x02 << 25) | (2 << 15) | (2 << 12) | (1 << 7) | 0x2f;
        assert!(matches!(decode(lr), Instruction::Illegal(_)));
        // flw (F)
        let flw = enc_i(0, 2, 2, 1, 0x07);
        assert!(matches!(decode(flw), Instruction::Illegal(_)));
        // unknown opcode 0x00
        assert!(matches!(decode(0x0000_0000), Instruction::Illegal(_)));
        // 16-bit (compressed) word: low bits != 0b11
        assert!(matches!(decode(0x0000_8081), Instruction::Illegal(_)));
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
}
