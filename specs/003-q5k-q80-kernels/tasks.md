# Tasks: Fast Q5_K and Q8_0

- [X] T001 Add Q5_K and Q8_0 blocks, products and the Q8_0 quantiser in `src/kernels/`, scalar only, with tests
- [X] T002 Choose the form of the activations by format in `src/forward.zig`, and reserve memory for it in `src/session.zig`
- [X] T003 Generate reference data and the equivalent runs for Ministral 3 3B in Q5_K_M and Q8_0
- [ ] T004 Pass `zlama verify --scalar` for both files (Q5_K_M passes; Q8_0 has one mismatch, see T010)
- [ ] T005 Measure the reference build on an idle machine for both files, and write the targets in `spec.md`
- [X] T006 Pack Q5_K, with a scalar and an AVX2 kernel and differential tests
- [X] T007 Pack Q8_0, with a scalar and an AVX2 kernel, a path without AVX-VNNI, and differential tests
- [ ] T008 Pass `zlama verify` for both files (Q5_K_M passes; Q8_0 has one mismatch, see T010)
- [X] T009 Record before and after results in `benchmarks.md`, and check Q4_K_M again
- [ ] T010 Decide about `en-chat-01`, position 22, in Q8_0: zlama's choice is 0.089 below the best score in the
  reference, and the tolerance is 0.081. The scalar and the fast kernels both fail there. The reference's own runs
  choose differently with margins up to 0.102. The data has 64 output tokens per prompt, half as many as for
  Q4_K_M, so the tolerance rests on few cases; 128 tokens would make it firmer
