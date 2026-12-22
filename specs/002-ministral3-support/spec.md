# Feature Specification: Ministral 3 Support

**Feature Branch**: `001-qwen3-cpu-inference` (developed together with wave 1)

**Created**: 2026-12-22 | **Status**: In progress | **Input**: wave 2 of the [roadmap](../roadmap.md)

## User Scenarios & Testing

### User Story 1 - Generate text with Ministral 3 (Priority: P1)

A developer gives zlama a Ministral 3 GGUF file and gets the same kind of result as with Qwen3.

**Acceptance Scenarios**:

1. **Given** Ministral 3 3B in Q4_K_M, **When** the user runs `generate --chat`, **Then** a coherent
   answer is printed without chat markers and ends at the model's end marker.
2. **Given** a `mistral3` file with parts that zlama does not support, such as experts, **When** it is
   loaded, **Then** the unsupported part is named and nothing is generated.

### User Story 2 - Verify Ministral 3 (Priority: P1)

**Acceptance Scenarios**:

1. **Given** the reference data, **When** `zlama verify` runs, **Then** it passes by the rules of
   feature 001.
2. **Given** a prompt longer than 16,384 tokens, **When** `zlama verify` runs, **Then** it passes, so
   that attention temperature scaling is covered.

## Requirements

- **FR-001**: The system MUST load models with architecture `mistral3` that have no experts, with and
  without a separate output matrix.
- **FR-002**: It MUST apply YaRN position scaling as the reference does, and reject other scaling types
  and unknown scaling settings.
- **FR-003**: It MUST apply attention temperature scaling by position.
- **FR-004**: It MUST split text by the `tekken` rules as the reference does, use whole-word tokens
  before merges, and add the start token.
- **FR-005**: It MUST offer the Mistral chat format with an optional system message. Special tokens in
  the user's text stay ordinary text. The long default system message of Mistral's template is not
  added, because it holds the current date and would make results depend on the day.

## Success Criteria

- **SC-001**: `zlama verify` passes for Ministral 3 3B Q4_K_M on at least 25 prompts, one of which
  covers case changes, slashes and combining marks.
- **SC-002**: It passes on a prompt of more than 16,384 tokens.
- **SC-003**: Qwen3 4B still passes.

## Out of Scope

Images, tool calls, experts, and the 8B and 14B sizes as verified targets. 14B is used in feature 004.
