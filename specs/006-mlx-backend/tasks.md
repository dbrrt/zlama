# Tasks: MLX Backend

## On Linux

- [X] T001 Convert Q4_K, Q5_K, Q6_K and Q8_0 in `src/mlx/convert.zig`, with tests
- [X] T002 Run Qwen3 and Mistral 3 in `src/mlx/backend.zig`
- [X] T003 Compare with the exact weights in `tests/mlx.zig`, for both families, all formats and both precisions
- [X] T004 Add `-Dmlx`, `--backend` and `--mlx-precision` to all commands
- [X] T005 Make the CPU core compile for macOS
- [X] T013 Refuse weights or a context that do not fit in the GPU's memory before reserving them (tested with
  artificial limits, because MLX reports no limit without Metal; T006 also exercises the query)
- [X] T016 Port `tools/reference/` to macOS and Metal, and add `tools/compare_mlx.sh` (run on Linux only)

## On the Mac

The commands are in [quickstart.md](./quickstart.md).

- [X] T006 Install Zig 0.16.0 and mlx-c, build with `-Dmlx=/opt/homebrew`, and pass `zig build test`
- [X] T007 Record the versions of MLX and mlx-c that were tested, and check that they match the findings
  (MLX 0.33.0 and mlx-c 0.8.0; there are still no kernels for groups of 16)
- [X] T008 Build the pinned llama.cpp with Metal, and generate reference data and limits for it
- [X] T009 Pass `zlama verify --backend mlx` in F16 and F32
- [ ] T010 Measure llama.cpp Metal and zlama, and write the target in `spec.md` (measured; the target is open)
- [X] T011 Measure the alternatives for Q6_K, and keep the best one (kernels of our own; results in `plan.md`)
- [X] T017 Verify Ministral 3 3B Q4_K_M on Metal in F16 and F32
- [X] T012 Test that the cache is updated in place and that memory does not grow (in `tests/mlx.zig`; passes on
  the CPU, and T006 repeats it on Metal)
- [X] T014 If the CPU's share of the time matters, choose the next token on the GPU, so that the next graph can be
  built while the GPU works (measured: it does not matter, so nothing was changed; see `plan.md`)

## Afterwards

- [X] T015 Support `--draft-model` with MLX once feature 004 is merged (it makes prose slower; see `plan.md`)
- [X] T018 Support `--lookup-tokens` with MLX, and measure whether it should be on by default (it is, with 7)
