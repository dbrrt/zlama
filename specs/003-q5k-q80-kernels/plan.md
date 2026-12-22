# Implementation Plan: Fast Q5_K and Q8_0

**Spec**: [spec.md](./spec.md)

## Findings from the pinned llama.cpp

- On x86, Q5_K weights are not repacked, and each row goes through a one-row product.
- Q8_0 is not repacked on x86 either, but it uses the multi-row kernels in `llamafile/sgemm.cpp`.
- The x86 quantiser for Q8_0 activations rounds halves to the even neighbour, where the generic version
  rounds them away from zero. zlama follows x86.

## Design

- **Q5_K, 8 rows**: the layout of `Q4Kx8` for the lower 4 bits, scales and minimums, plus 32 bytes for
  every 32 columns with the top bits. Bit s of a byte belongs to step s, so a mask and a compare turn
  it into the value 16. Size per value stays the same as in the file.
- **Q8_0, 8 rows**: 32 columns, 8 scales, and the values stored with 128 added, because `vpdpbusd` takes
  one unsigned side. The kernel subtracts 128 times the sum of the activations.
- **Without AVX-VNNI**: `vpmaddubsw` saturates for unsigned values of 128 and above, so Q8_0 needs its own
  path there: the top bit and the lower 7 bits are multiplied separately.

## Constitution Check

| Principle | How it is met |
|-----------|---------------|
| II | The scalar versions are verified before packing and SIMD are written |
| III | Scalar packed versions, and differential tests with extreme values |
| IV | The second activation buffer is reserved with the session |
