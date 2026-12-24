# Feature Specification: Conversations

**Created**: 2026-12-24 | **Status**: Built | **Input**: waves 17 to 19, 21, 23 and 24 of the [roadmap](../roadmap.md)

## Requirements

- **FR-001**: `zlama chat` MUST hold a conversation of several turns, and process only the new tokens of each.
- **FR-002**: Special tokens in the text of a message MUST be ordinary text, in every turn.
- **FR-003**: When the context is almost full, the oldest turns MUST be forgotten, and the user told. The system
  message stays.
- **FR-004**: `--session <file>` MUST save the tokens and the cache, so that a later run does not process them again. The
  output MUST be the same as without it.
- **FR-005**: A saved session is untrusted input. A damaged file, or one for another model, context or cache format, MUST
  be refused with a message, and MUST NOT be overwritten.
- **FR-006**: `zlama score` MUST print how well a model predicts a text, to compare formats.

## Design

- The last quarter of the context is kept free for an answer. When a question does not fit in the rest, turns are
  forgotten until half of the context is free, because what remains must be processed again.
- A session file has a header, the tokens, and the used part of the cache in its own format. Its size must match the
  header exactly. The model is recognised by its size, its first 64 KiB and 256 samples, not by a hash of the whole file.
- A session file contains the conversation, so only its owner can read it (mode 0600). It is replaced in one step.
- Sessions are for the CPU engine only.
