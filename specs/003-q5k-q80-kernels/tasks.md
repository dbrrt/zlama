# Tasks: Fast Q5_K and Q8_0

- [X] T001 Add Q5_K and Q8_0 blocks, products and the Q8_0 quantiser in `src/kernels/`, scalar only, with tests
- [X] T002 Choose the form of the activations by format in `src/forward.zig`, and reserve memory for it in `src/session.zig`
- [ ] T003 Generate reference data and the equivalent runs for Ministral 3 3B in Q5_K_M and Q8_0
- [ ] T004 Pass `zlama verify --scalar` for both files
- [ ] T005 Measure the reference build on an idle machine for both files, and write the targets in `spec.md`
- [ ] T006 Pack Q5_K, with a scalar and an AVX2 kernel and differential tests
- [ ] T007 Pack Q8_0, with a scalar and an AVX2 kernel, a path without AVX-VNNI, and differential tests
- [ ] T008 Pass `zlama verify` for both files
- [ ] T009 Record before and after results in `benchmarks.md`, and check Q4_K_M again
