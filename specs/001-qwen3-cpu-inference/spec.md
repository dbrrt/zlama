# Feature Specification: Qwen3 Text Generation on CPU

**Feature Branch**: `001-qwen3-cpu-inference`

**Created**: 2026-12-22

**Status**: Draft

**Input**: User description: "CPU-only text generation for Qwen3 text models from GGUF files, first target Qwen3-4B-Instruct-2507 in Q4_K_M (tensor formats Q4_K and Q6_K first, then Q8_0 and F16). Provide a command-line tool that generates text from a prompt, and a benchmark command that reports prompt processing and generation speed comparable with llama-bench. Greedy output must match a pinned llama.cpp build on fixed prompts. Performance is measured against llama.cpp on the same machine (Intel Core Ultra 7 165H, hybrid cores, AVX2 and AVX-VNNI). Out of scope: Llama and Gemma families, Q4_0, GPU, server, vision."

## Terms

- **Reference build**: the llama.cpp build at the exact commit pinned in the repository, running
  on CPU only.
- **Reference machine**: the Intel Core Ultra 7 165H laptop used for development.
- **Target model**: Qwen3-4B-Instruct-2507 in Q4_K_M.
- **Prompt processing**: reading the prompt, before the first new token appears.
- **Generation**: producing new tokens one at a time after the prompt.
- **Greedy**: always choosing the most likely next token.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Generate text from a prompt (Priority: P1)

A developer has a Qwen3 GGUF file on disk. They run one command with the file and a prompt, and
see the model's answer appear as it is generated.

**Why this priority**: nothing else has value until a real model produces text.

**Independent Test**: run the command with the target model and a short question, and check that
a coherent answer is printed as it is generated and that the command ends by itself.

**Acceptance Scenarios**:

1. **Given** the target model, **When** the user runs the command with a prompt, **Then** text is
   printed token by token and stops at the model's end marker or the requested token limit.
2. **Given** the target model, **When** the user selects chat formatting, **Then** the prompt is
   sent as a single user message in the Qwen3 chat format, and the format markers are not
   printed.
3. **Given** a file that zlama does not support, **When** the user runs the command, **Then** it
   stops before generating and names what is unsupported.
4. **Given** the same prompt and settings, **When** the command is run twice, **Then** the output
   is identical.

---

### User Story 2 - Verify output against llama.cpp (Priority: P2)

A zlama developer runs one verification command that compares zlama with the reference build on a
fixed set of prompts, and learns whether the results agree and where they first differ.

**Why this priority**: the constitution requires correctness to be verified before optimisation
starts.

**Independent Test**: run the verification on the target model and check that it passes. Then
introduce a deliberate calculation error and check that it fails and shows the position.

**Acceptance Scenarios**:

1. **Given** the reference data for the target model, **When** verification runs, **Then** it
   reports a pass or fail for tokenisation and for next-token predictions on each prompt.
2. **Given** a disagreement, **When** verification ends, **Then** it reports the prompt, the token
   position, both chosen tokens and their scores.
3. **Given** the model file is missing, **When** verification runs, **Then** it reports a skip and
   not a pass.

---

### User Story 3 - Measure speed against llama.cpp (Priority: P3)

A zlama developer runs a benchmark command and gets prompt processing and generation speeds that
can be compared directly with `llama-bench` on the same machine.

**Why this priority**: performance is the project's purpose, but the numbers mean little until the
output is known to be correct.

**Independent Test**: run the benchmark and `llama-bench` with the same model, lengths and thread
count, and check that both report the same measurements in tokens per second.

**Acceptance Scenarios**:

1. **Given** the target model, **When** the benchmark runs with default settings, **Then** it
   reports the mean and standard deviation in tokens per second for a 512-token prompt and for
   128 generated tokens.
2. **Given** chosen prompt length, generation length, thread count and repetitions, **When** the
   benchmark runs, **Then** it uses those values and includes them in the report.
3. **Given** a finished run, **When** the user asks for machine-readable output, **Then** the
   report holds everything needed to repeat the run.

---

### User Story 4 - Use other Qwen3 precisions (Priority: P4)

**Moved** to wave 4 of the [roadmap](../roadmap.md) on 2026-12-22, together with the Q8_0 and F16 parts
of FR-002. It is kept here as the starting point for that feature.

A developer runs a Qwen3 model stored in Q8_0 or F16, for example a small model for quick tests or
a more precise file to compare quality.

**Why this priority**: it widens the choice of models, but the target model does not need it.

**Independent Test**: run User Stories 1 and 2 with a small Qwen3 model in Q8_0 and in F16.

**Acceptance Scenarios**:

1. **Given** a Qwen3 text model in Q8_0 or F16, **When** the user generates text, **Then** it
   behaves as described in User Story 1.
2. **Given** reference data for that model, **When** verification runs, **Then** it passes.

### Edge Cases

- The file is truncated, is not GGUF, or has sizes or offsets that point outside the file.
- The file is valid, but its architecture or a tensor format is unsupported.
- The model declares a longer context than memory allows. The target model declares 262,144
  tokens.
- The prompt is empty, or does not fit in the context.
- The context fills up during generation.
- The prompt holds text in several languages, emoji, or invalid UTF-8.
- One visible character is split across several tokens.
- The prompt contains text that looks like a special token.
- More threads are requested than the machine has.
- The user interrupts generation.

## Requirements *(mandatory)*

### Functional Requirements

**Loading models**

- **FR-001**: The system MUST load Qwen3 text models from GGUF version 3 files.
- **FR-002**: The system MUST support tensors in Q4_K, Q6_K and F32, which the target model uses,
  and then in Q8_0 and F16.
- **FR-003**: The system MUST support models with a separate output matrix and models that reuse
  the token embedding for output, as the target model does.
- **FR-004**: The system MUST reject malformed files with an error that states the problem, and
  MUST NOT crash or read outside the file.
- **FR-005**: The system MUST reject unsupported architectures, tokenisers and tensor formats
  before generation, and name the unsupported item.

**Generating text**

- **FR-006**: Users MUST be able to give a prompt as an argument, from a file or on standard input.
- **FR-007**: The system MUST convert text to tokens and back using the vocabulary in the model
  file, with the same results as the reference build.
- **FR-008**: The system MUST generate greedily.
- **FR-009**: Users MUST be able to choose between sending the prompt unchanged and sending it as a
  single user message in the Qwen3 chat format, with an optional system message.
- **FR-010**: In chat format, special tokens written inside the user's text MUST be treated as
  ordinary text.
- **FR-011**: The system MUST print text as it is generated and MUST NOT print incomplete
  characters.
- **FR-012**: Generation MUST stop at the model's end marker, the token limit, a full context or a
  user interrupt, and the system MUST report which one applied.
- **FR-013**: Users MUST be able to set the context size, token limit and thread count.
- **FR-014**: The default context size MUST be 4,096 tokens, or the model's own limit if smaller.
- **FR-015**: The system MUST report before generation starts if the prompt does not fit in the
  context or the required memory cannot be reserved.
- **FR-016**: Generated text MUST go to standard output, and messages and statistics to standard
  error. Failures MUST return a non-zero exit status.

**Verifying**

- **FR-017**: Developers MUST be able to verify a model against the reference build with one
  command.
- **FR-018**: The fixed prompt set MUST hold at least 20 prompts covering English, other languages,
  source code, emoji and at least one prompt longer than 1,000 tokens.
- **FR-019**: Verification MUST compare next-token predictions at every position along the
  reference build's greedy output, so that one difference does not hide later ones.
- **FR-020**: A different token choice MUST count as a failure, unless the reference build's scores
  for the two tokens differ by less than a tolerance recorded with the tests. Each such near-tie
  MUST be reported.
- **FR-021**: Developers MUST be able to run a whole model using only the scalar reference
  calculations.

**Benchmarking**

- **FR-022**: The benchmark MUST measure prompt processing and generation separately, and use the
  same definitions as `llama-bench`.
- **FR-023**: Users MUST be able to set the prompt length, generation length, thread count and
  number of repetitions.
- **FR-024**: The benchmark MUST report the mean and standard deviation, and exclude model loading
  and a warm-up run.
- **FR-025**: The benchmark MUST offer human-readable and JSON output, including the zlama commit,
  build mode, CPU, model file and all settings.
- **FR-026**: The repository MUST contain a repeatable procedure that runs zlama and the reference
  build under the same conditions and reports the ratio between them.

### Key Entities

- **Model file**: a GGUF file with the model's settings, vocabulary and weights. It is read-only
  and untrusted.
- **Generation session**: one prompt and its output, with a fixed context size and memory reserved
  at the start.
- **Reference data**: the prompts, tokens and scores produced by the reference build, tied to one
  model file and one llama.cpp commit.
- **Benchmark report**: speeds together with everything needed to repeat the measurement.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: For the target model, every prompt in the fixed set tokenises identically to the
  reference build.
- **SC-002**: For the target model, every next-token choice across the fixed set, with at least 128
  generated tokens per prompt, matches the reference build except for reported near-ties.
- **SC-003**: On the reference machine, prompt processing of 512 tokens with the target model is at
  least as fast as the reference build, with each program at its own fastest thread count.
- **SC-004**: On the reference machine, generation of 128 tokens with the target model is at least
  as fast as the reference build, with each program at its own fastest thread count.
- **SC-005**: Five consecutive benchmark runs on an otherwise idle reference machine give mean
  speeds within 5% of each other.
- **SC-006**: With the same context size, peak memory use for the target model is no more than 10%
  above the reference build.
- **SC-007**: Memory reserved by the program does not grow between the first prompt token and the
  last generated token.
- **SC-008**: Every file in a set of at least 50 deliberately damaged model files is rejected with
  an error, with no crash.
- **SC-009**: A developer with a model file can go from a fresh checkout to generated text with at
  most two commands.

## Assumptions

- Users are developers who are comfortable with a command line and supply their own model files.
- The target model file is already on the reference machine. A small Qwen3 model for quick tests
  will be downloaded separately. Neither is committed to the repository.
- Linux on x86-64 with AVX2 is the only supported platform for this feature. AVX-VNNI is used when
  the CPU has it.
- "At least as fast as llama.cpp" is the target for this first version. A higher target can be set
  once there are baseline measurements.
- Greedy output can differ from the reference build in rare near-ties, because the order of
  floating-point operations differs. FR-020 defines how these are handled.
- Chat formatting covers a single exchange in the Qwen3 format. The template stored in the model
  file is not interpreted.
- One prompt is processed at a time.

### Out of Scope

- Llama, Gemma and other model families, and Qwen3 mixture-of-experts, vision and embedding models
- Q4_0 and any tensor format not listed in FR-002
- GPU and NPU support
- A server or a library interface with stability guarantees
- Random sampling (temperature, top-k, top-p), multi-turn chat and tool calling
- Creating or converting model files
