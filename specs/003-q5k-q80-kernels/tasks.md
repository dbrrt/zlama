# Tasks: Fast Q5_K and Q8_0

- [X] T001 Add Q5_K and Q8_0 blocks, products and the Q8_0 quantiser in `src/kernels/`, scalar only, with tests
- [X] T002 Choose the form of the activations by format in `src/forward.zig`, and reserve memory for it in `src/session.zig`
- [X] T003 Generate reference data and the equivalent runs for Ministral 3 3B in Q5_K_M and Q8_0
- [ ] T004 Pass `zlama verify --scalar` for both files (Q5_K_M passes; Q8_0 does not, see T010)
- [ ] T005 Measure the reference build on an idle machine for both files, and write the targets in `spec.md`
- [X] T006 Pack Q5_K, with a scalar and an AVX2 kernel and differential tests
- [X] T007 Pack Q8_0, with a scalar and an AVX2 kernel, a path without AVX-VNNI, and differential tests
- [ ] T008 Pass `zlama verify` for both files (Q5_K_M passes; Q8_0 does not, see T010)
- [X] T009 Record before and after results in `benchmarks.md`, and check Q4_K_M again
- [ ] T010 Explain the mismatches in Q8_0, with 128 output tokens per prompt and a tolerance of 0.071:
  - fast kernels: `en-chat-01`, position 22 (0.089 below the best score in the reference)
  - scalar kernels: `en-chat-list-01`, position 51 (0.225), and `whitespace-01`, position 81 (0.220)

  The score differences are within the limit (0.058 and 0.060, limit 0.069), and close to those between the
  reference's own runs (up to 0.055). That suggests rounding, but the largest margin at which those runs choose
  differently is 0.087, so it does not prove it. Next: compare the values after each layer with the reference
