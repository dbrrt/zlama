# Feature Specification: Server

**Created**: 2026-12-24 | **Status**: Built | **Input**: wave 8 of the [roadmap](../roadmap.md), with waves 17 and 22

A developer points a chat app at `zlama serve` in place of `llama-server`. The interface is in the
[contract](./contract.md).

## Requirements

- **FR-001**: The server MUST listen on 127.0.0.1 only, unless the user chooses another address.
- **FR-002**: An answer MUST be the same as that of `generate` for the same messages and options, on the CPU.
- **FR-003**: A new turn MUST process only the tokens that are not in the cache.
- **FR-004**: `/health` MUST answer while a chat request is being calculated.
- **FR-005**: Every field MUST be checked before generation starts, and anything unsupported that would change the
  answer MUST be refused with a message.
- **FR-006**: The server MUST use only the standard library, and the generation loop MUST NOT allocate.

## Design

The main thread calculates, because the thread pool belongs to it. An accepting thread starts one thread per
connection, which reads the request, turns it into tokens, waits, and sends the text. Text goes through a queue of
64 KiB, so a slow client does not hold up the calculation. Connection threads give up the CPU pinning that they
would inherit from the main thread.

## Checked on 2026-12-24

With Ministral 3 3B Q4_K_M on the CPU, and on Metal: whole and streamed answers equal `generate`; the second turn
processes only its new tokens; `stop`, seeds, refusals and a prompt that is too long; broken requests; a client that
leaves; `/health` during an answer (4 ms); 4 requests at once. The client was Python's `urllib`. The official OpenAI
client has not been tried.
