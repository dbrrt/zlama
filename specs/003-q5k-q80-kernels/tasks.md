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

  The score differences are within the limit (0.058 and 0.060, limit 0.069).

  The values after each step were compared with llama.cpp on 2026-12-22 (Ministral 3 3B, Q4_K_M and Q8_0, a prompt of
  31 tokens). The fast and scalar kernels agree in the first layers, and the first queries, keys and values match
  llama.cpp to about 1e-7. The first difference is in attention. For a single token, llama.cpp rounds the query and
  the attention weights to F16; for several at once (`llamafile_sgemm`), it rounds neither. zlama always rounds the
  query and never the weights, so that its scores do not depend on batches. Without rounding, the difference after the
  first attention falls from 2.6e-4 to 3.4e-5 (Q8_0) and from 4.7e-4 to 5.1e-6 (Q4_K_M). So the products are right,
  and the rest is rounding that llama.cpp itself does in two ways.

  Never rounding the query was tried and not kept. For the whole reference data with the fast kernels, the score
  difference went from 0.142 to 0.134 for Q4_K_M, but from 0.058 to 0.060 for Q8_0, which still had one mismatch
  (`code-zig-01`, position 102, 0.088 below the best score).

  Open: the rule in `reference-data.md`. The tolerance is the 95th percentile of the margins at which llama.cpp's own
  runs choose differently, so about one in twenty such margins is above it, yet `verify` accepts no mismatch at all.
