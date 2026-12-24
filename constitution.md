# zlama Constitution

zlama is an LLM inference engine written in Zig and focused on performance. Its reference
implementation, for both speed and correctness, is llama.cpp.

## Core Principles

### I. Measured Performance

- Every performance claim, in documentation, commits or reviews, MUST be backed by a benchmark
  that another person can rerun from the repository.
- Comparisons with llama.cpp MUST use the pinned reference build, on the same machine, with the
  same model file, prompt and generation lengths, and thread count.
- A benchmark result MUST record the zlama commit, the llama.cpp commit, the build flags, the
  CPU, the model file and the spread over repeated runs.
- A change made for performance MUST show before and after results. If it shows no improvement
  beyond run-to-run variation, it MUST NOT be merged as an optimisation.

Rationale: performance is the purpose of the project, and unmeasured intuition about it is
often wrong.

### II. Correct Before Fast

- A model architecture or tensor format MUST be verified against the pinned llama.cpp build
  before work to optimise it starts.
- An optimisation MUST keep the verification tests passing.
- Numerical tolerances MUST be written down in the tests that use them. Loosening one MUST be
  justified in the change that does so.

Rationale: a fast engine that produces wrong tokens has no value, and numerical errors are much
harder to find once the code has been optimised.

### III. Scalar Reference for Every Kernel

- Every SIMD kernel MUST have a scalar implementation of the same operation, written for
  clarity.
- Every SIMD kernel MUST have a differential test that compares it with the scalar version on
  randomised inputs, including lengths that are not a multiple of the vector width.
- The scalar version MUST remain selectable, so that a whole model can run without SIMD.

Rationale: the scalar version defines what is correct, and it separates kernel faults from
model faults.

### IV. No Allocation During Generation

- All memory needed for generation MUST be reserved before the first prompt token is processed.
- Prompt processing and token generation MUST NOT allocate heap memory. A test MUST enforce
  this.
- When a request cannot fit in the reserved memory, zlama MUST report it before generation
  starts.

Rationale: this keeps latency predictable and makes memory use known in advance.

### V. Standard Library Only

- The CPU core MUST depend only on the Zig standard library, and MUST NOT link third-party
  libraries.
- llama.cpp MAY be used by development tooling for tests and benchmarks. It MUST NOT be needed
  to build or run zlama.
- An optional backend, such as a GPU backend, MAY need external libraries. It MUST be off by
  default and isolated from the CPU core.

Rationale: a self-contained core is easy to build, and leaves the whole hot path open to
inspection and tuning.

## Technical Constraints

- The Zig version is pinned to 0.16.0. Changing it MUST be a separate change that contains no
  feature work.
- The llama.cpp reference MUST be pinned to an exact commit recorded in the repository.
  Changing it MUST include rerunning the verification tests and the baseline benchmarks.
- Model files are untrusted input. Malformed files MUST produce an error, and MUST NOT cause
  out-of-bounds access.
- Model files MUST NOT be committed to the repository.

## Development Workflow and Quality Gates

- Each feature follows the Spec Kit flow: specify, plan, tasks, implement, converge.
- Each plan MUST include a check against the principles above. Any exception MUST be recorded
  in the plan with its reason and the simpler alternative that was rejected.
- Before a change is merged, the build and all tests MUST pass. Tests that need a model file
  MUST report that they were skipped when the file is missing, and MUST NOT report a pass.
- Changes to kernels, threading or memory layout MUST include benchmark results.

## Governance

- This constitution takes precedence over other project practices.
- An amendment MUST be made as a change to this file that states its reason and its effect on
  existing specs and code.
- Versions follow semantic versioning: MAJOR for removing or redefining a principle, MINOR for
  adding a principle or materially expanding guidance, PATCH for clarifications.
- Each review MUST check compliance with these principles. A violation MUST be fixed, or
  recorded as an exception in the plan, before merging.

**Version**: 1.0.0 | **Ratified**: 2026-12-22 | **Last Amended**: 2026-12-22
