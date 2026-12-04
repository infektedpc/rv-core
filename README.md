# rv-core

The RV64 CPU core for `rv64-emu`: a table-driven RV64I + Zicsr decoder,
the CSR file, a flat identity-mapped memory bus, and the CPU itself.
Pure Rust, zero dependencies.

Seeded from the proven `rv64emu` core
(`riscv-emulator-android/crates/rv64emu/`), which booted a real Debian
kernel — the RV64I-relevant fixes from that boot (LUI/AUIPC
sign-extension, `satp` WARL accepting only Bare/Sv39, `medeleg` /
`mideleg` values, `sstatus` / `sie` / `sip` masking, `fcsr` packing)
are carried over here. M/A/C/F/D are all implemented in the same
decoder and executor; see `../ROUNDLOG.md` for the round-by-round
history. Anything still unimplemented decodes to `Illegal` and traps
as `IllegalInstruction`.

## Layout

- `src/decode.rs` — field extraction, sign-extended immediates,
  `Instruction` enum, `decode()`
- `src/csr.rs` — `CsrFile` + CSR addresses and masks
- `src/mmu.rs` — `MemoryBus` trait, `Trap` / `TrapKind`, `FlatMemory`
- `src/cpu.rs` — `Cpu<B: MemoryBus>`, `step()` / `run()`, RV64I execution

## Status

Round 1: RV64I + Zicsr complete. Round 2: user-mode hello world.
Round 3: M/A/C. Round 4: F (4a) + D (4b) — the FP extensions are
complete. See `../ROUNDLOG.md` in the workspace root for the round
log.

## Tests

```sh
cargo test -p rv-core
```
