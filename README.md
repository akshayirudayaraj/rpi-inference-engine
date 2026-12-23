# Inference engine for the Raspberry Pi 3B+

A transformer inference engine in freestanding C.
It runs `stories15M` (Llama 2 architecture, 15 million parameters) on a Raspberry Pi 3B+, on a custom operating system that has no C library.

    $ ./build/run "Once upon a time"
    Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. ...

## What the engine has

- a loader that reads the llama2.c weight file in place, with no copy
- the forward pass: RMSNorm, attention with RoPE, SwiGLU MLP (6 layers, 6 heads, dimension 288)
- a KV cache, thus the engine calculates only one position for each new token
- a NEON matrix-vector product
- a threaded matrix-vector product for large matrices
- a BPE tokenizer (encode and decode)
- greedy selection of the next token
- its own `exp`, and `sqrt` as one CPU instruction

The engine uses no libc, no libm, and no `malloc`. It gets all platform services from the eight functions in `platform/platform.h`.

## Results

Raspberry Pi 3B+ (Cortex-A53), one thread, 100 new tokens:

| Stage | Time | Tokens for each second |
|---|---|---|
| baseline | 441 s | 0.23 |
| NEON matrix-vector product | 290 s | 0.34 |
| KV cache | 14.1 s | 7.1 |

The first two times are estimates from timed forward passes of 8 to 64 tokens. The third time is a measurement.

On an Apple M1 Pro, the engine makes 100 tokens in 0.5 s.

## Build

The engine needs an AArch64 CPU, because the matrix-vector product uses NEON.

    mkdir models
    curl -L -o models/stories15M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
    curl -L -o models/tokenizer.bin https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
    make
    ./build/run "Once upon a time"

## Tests

The tests compare the engine with the PyTorch model of llama2.c.

    curl -L -o models/tokenizer.model https://github.com/karpathy/llama2.c/raw/master/tokenizer.model
    python3 -m venv .venv && .venv/bin/pip install torch numpy sentencepiece
    make ref                  # writes the reference files to ref/
    make test
    make check-freestanding   # the engine needs only plat_* and mem* symbols

## Code structure

    src/              the engine (freestanding)
    platform/         platform.h, and its implementations for macOS and for the custom OS
    host/main.c       the macOS program
    test/             one test program for each engine file
    tools/            the script that writes the reference files
    third_party/      the PyTorch model of llama2.c (MIT license)

To move the engine to a new platform, write the eight functions of `platform/platform.h`.
`platform/sundial.c` is an example. It needs the headers of the custom OS, which are not in this repository.

## Limits

- 256 positions in total: a prompt of 154 characters maximum, and 100 new tokens maximum
- one model format (llama2.c), `float32` only
- no random selection of the next token

## Credits

- [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy: the weight format, the tokenizer file, and the reference model
- [TinyStories](https://arxiv.org/abs/2305.07759): the data that the model learned from
