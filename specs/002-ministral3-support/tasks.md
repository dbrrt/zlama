# Tasks: Ministral 3 Support

- [X] T001 Add the table of combining marks in `tools/gen_unicode_tables.py` and `src/unicode_tables.zig`
- [X] T002 Add the `tekken` rules, whole words and the default start token in `src/tokenizer.zig`, with tests
- [X] T003 Read `mistral3` settings and make query and key norms optional in `src/model.zig`
- [X] T004 Add YaRN angles and the rotation of neighbours in `src/kernels/scalar.zig`, with tests
- [X] T005 Add the rotation by family and temperature scaling in `src/forward.zig`
- [X] T006 Add the chat format in `src/chat.zig`, with tests
- [X] T007 Write the prompts in `tests/reference/prompts-mistral3.jsonl` and `prompts-mistral3-long.jsonl`
- [X] T008 Generate the reference data, including the equivalent runs, for the short prompts
- [ ] T009 Pass `zlama verify --scalar` and `zlama verify` on the short prompts (SC-001)
  (Q4_K_M: passes with the fast kernels. The scalar ones have one mismatch, `zh-short-01`, position 76, 0.53 below the
  best score with a tolerance of 0.285; score difference 0.138, limit 0.147. See T010 of feature 003)
- [X] T010 Generate the reference data for the long prompt, and pass `zlama verify` on it (SC-002)
  (Q4_K_M, fast kernels, 17,555 prompt tokens: 0 mismatches and 1 near-tie in 128 positions, score difference 0.122,
  limit 0.161. The near-tie is 0.2735 below the best score with a tolerance of 0.274, which comes from only 8 margins,
  but two of llama.cpp's three other runs choose the same token as zlama there. With attention temperature scaling
  switched off, the check fails: the score difference is 0.225, although there is still no mismatch. The scalar
  kernels were not run on this prompt)
- [X] T011 Test malformed and unsupported `mistral3` files in `tests/model_loading.zig`
