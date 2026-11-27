# Project 1: The Forward Pass

A language model, such as the model in a chatbot, is a file of numbers.
The numbers do nothing until a program does arithmetic with them.
That program is an **inference engine**. Inference is the use of a trained model to get output.

In this project, you write an inference engine in C.
Your engine runs `stories15M`, a small model that writes short stories for children.
You load the numbers of the model, do its math one stage at a time, and change its output into text.
Then you measure your engine and add a **KV cache**: memory that keeps earlier results, so that the engine does not calculate them again.

Your engine uses no C library, because Sundial OS has none.
In this project, the engine runs on your Mac. Project 2 moves the same source code to Sundial OS.

At the end of this project, this command prints a story:

    ./build/run "Once upon a time"

## Learning objectives

After this project, you can:

1. **Explain how a language model makes text.** You can follow one piece of text from its number to the scores for the next piece. You can give the shape of the data at each stage.
2. **Explain attention.** Attention is the stage that lets each word read the words before it. You can tell how it selects what to read, and how the model knows the sequence of the words.
3. **Find an error in a numerical program.** You compare each stage with a reference and find the first stage that is incorrect.
4. **Write C code that uses no library and no operating system.** You put all contact with the platform behind one small interface.
5. **Predict the cost of a program before you measure it.** You count the arithmetic, write a prediction, and explain the difference from the measurement.
6. **Explain what a KV cache keeps and what it costs.** You calculate its size in bytes from the configuration of the model.

## Roadmap

| Task | What you build | What you learn |
|---|---|---|
| **[1. Load the model](#quest-1-load-the-model)** | The interface between the engine and the platform, and a loader that finds each array of numbers in the model file | How a file keeps a model, why the engine does not copy 60 MB, and what C without a library is |
| **[2. Math and tensor operations](#quest-2-math-and-tensor-operations)** | The four operations on lists of numbers that the model uses, and `sqrt` and `exp` without a math library | What each operation does to its input, and why the model uses it |
| **[3. The forward pass](#quest-3-the-forward-pass)** | The function that changes text pieces into scores for the next piece, in five steps | How attention moves information between words, and how to find the first incorrect stage |
| **[4. Generate a story](#quest-4-generate-a-story)** | The loop that writes one piece at a time, the code that changes text to numbers and back, and a random selection of the next piece | How scores become text, and why a random selection gives better stories |
| **[5. Measure, then add the KV cache](#quest-5-measure-then-add-the-kv-cache)** | Timers around each stage, then the KV cache | Why an engine without a cache does the same work again and again, and how memory buys time |

Read the Background section first. Then do the quests in sequence, because each quest uses the code of the quest before it.

## Rules for AI use

Each part has one of the three labels of CS 1670. A line that starts with _Why?_ gives the cause.

- **🤖 AI use/coding: NOT allowed.** You write all the code. I answer concept questions, and I examine your code after you write it.
- **🤖 AI use/coding: auxiliary use allowed.** You write the code. I can give hints and small examples.
- **🤖 AI use/coding: allowed, including agentic coding.** I can write the code.

A part with the label **mixed** gives one of these labels for each piece of the part.

I can always explain a concept or help you find a bug.
For each test, you select the cases and the expected values. I can write the code around them.

## Code structure

I supplied the files with the label `(provided)`. You write the others.

    Makefile                        builds the engine and the tests (provided)
    tools/dump_reference.py         writes the reference files in ref/ (provided)
    third_party/llama2.c/model.py   the model in PyTorch: your specification (provided)
    test/ref.h, test/ref.c          helpers that compare your arrays with ref/ (provided)
    test/test_*.c                   one test program for each engine file (all quests)
    platform/platform.h             the interface to the platform (Quest 1)
    platform/host.c                 the platform for your Mac, with the C library (Quest 1)
    src/model.h, src/model.c        the types and the weight loader (Quest 1, Quest 3)
    src/math.c, src/ops.c           math functions and tensor operations (Quest 2)
    src/forward.c                   the forward pass (Quest 3, Quest 5)
    src/generate.c                  the generation loop (Quest 4)
    src/tokenizer.c, src/sample.c   the tokenizer and the sampler (Quest 4)
    host/main.c                     the main() of the Mac program (Quest 4)
    docs/                           this handout, your answers, your predictions
    models/                         stories15M.bin, tokenizer.bin (not in Git)
    ref/                            the reference files (not in Git)

### Building and running

- `make` builds `build/run`. This target works after you write `host/main.c` in Quest 4.
- `make test` builds and runs each `test/test_*.c`.
- `make ref` writes the files in `ref/` again.
- `make check-freestanding` makes sure that the engine uses no library. Run it after each quest.

Make a Git commit at the end of each quest.

## Background

### What a language model does

A language model reads text and predicts the text that comes next.
The model does not read characters. A tokenizer divides the text into tokens.
A token is a word or a part of a word, and each token has an integer id. This model knows 32000 tokens.

For example, the tokenizer changes `Once upon a time` into five ids:

    1  9038  2501  263  931

Id 1 is a special token that starts each text. The other four ids are the four words.
A word that is not frequent becomes two or more tokens.

For each position in the text, the model gives 32000 numbers, one for each token. These numbers are the logits.
A large logit shows that the model thinks that this token is a probable next token.

To write a story, the engine does these steps again and again:

1. Give all the tokens to the model.
2. Select the next token from the logits of the last position.
3. Add that token to the end of the list.

One run of the model from tokens to logits is a forward pass.

### What is in the model

`stories15M` is a transformer with 15 million parameters. A parameter is one `float` that the model learned.
Before this project, a training program read many stories and adjusted the parameters until the predictions were good.
Your engine does not train. It only uses the parameters. A second name for the parameters is the weights.

The [TinyStories paper](https://arxiv.org/abs/2305.07759) describes the stories that the model learned from.

The path of data through the model is:

    token ids -> embedding -> 6 x [ RMSNorm -> attention    -> add
                                    RMSNorm -> feed-forward -> add ]
              -> RMSNorm -> classifier -> logits

Between the embedding and the classifier, each position is a vector of 288 values of type `float`.
Each stage changes these vectors:

| Stage | What it does | Quest |
|---|---|---|
| embedding | Changes each token id into a vector | 1 |
| RMSNorm | Sets the size of a vector to a standard value, and keeps its direction | 2 |
| attention | Lets each position read information from the positions before it | 3 |
| feed-forward | Processes the vector of each position independently | 3 |
| add | Adds the result of a stage to the input of that stage | 3 |
| classifier | Changes the last vector into one logit for each token | 3 |

The quest in the table gives the full explanation of the stage.
[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) shows the same path with pictures.

`model.py` gives the full math. If this handout and `model.py` are different, `model.py` is correct.

**Do not read `run.c` from llama2.c.** That file is the solution to this project.

### Freestanding C

Sundial OS has no C library. Thus the engine cannot use `stdio.h`, `stdlib.h`, `string.h`, or `math.h`.
We call C code that uses no library and no operating system freestanding C.
The engine can use `stdint.h`, `stddef.h`, `stdbool.h`, and `stdarg.h`, because the compiler supplies them.

The compiler can add calls to `memcpy` and `memset` to your code, for example when you copy a struct.
On your Mac, the C library supplies these functions. On Sundial OS, the engine or the platform must supply them.

The engine gets memory, the weights, output, and the time through one header: `platform.h`.
On your Mac, `platform/host.c` implements that header with the C library.
In Project 2, a second file implements the same header for Sundial OS.

### How to find a numerical error

A forward pass with an error also prints numbers. You cannot see the error in the story.
Thus `ref/` contains the output of each stage of the PyTorch model for one prompt of 10 tokens.
`ref/manifest.txt` gives the name and the shape of each reference tensor. A tensor is an array of numbers with a shape.

Compare one stage at a time, in the sequence of the data path. The first stage that fails contains the error.
Use a tolerance of 1e-4 for all stages before the logits and 1e-3 for the logits.
Read `test/ref.h` before you write your first test.

---

## Quest 1: Load the model

**Files:** `platform/platform.h`, `platform/host.c`, `src/model.h`, `src/model.c`, `test/test_load.c`

### Overview

At the end of this quest, your program opens the weight file and finds each tensor in it. You will:

1. Look at the weight file and the target story before you write code.
2. Design the interface between the engine and the platform.
3. Implement that interface for your Mac, and write the loader.

### Why are we doing this?

All subsequent quests read the weights. An error in the loader gives incorrect numbers in each stage.
This quest also sets the interface between the engine and the platform.
If that interface is small, the port to Sundial OS is a small task.

### Background: the weight file

`stories15M.bin` starts with 7 values of type `int32`. They are the configuration of the model.

| Field | Value | Meaning |
|---|---|---|
| `dim` | 288 | The length of the vector at each position |
| `hidden_dim` | 768 | The length of the vectors in the feed-forward block |
| `n_layers` | 6 | The number of blocks |
| `n_heads` | 6 | The number of attention heads (Quest 3) |
| `n_kv_heads` | 6 | Equal to `n_heads` in this model |
| `vocab_size` | 32000 | The number of tokens |
| `seq_len` | 256 | The maximum number of positions |

After the configuration, the file contains only `float32` values, in this sequence:

| Tensor | Shape |
|---|---|
| token embedding table | `vocab_size x dim` |
| attention RMSNorm gain | `n_layers x dim` |
| `wq` | `n_layers x dim x dim` |
| `wk` | `n_layers x dim x dim` |
| `wv` | `n_layers x dim x dim` |
| `wo` | `n_layers x dim x dim` |
| feed-forward RMSNorm gain | `n_layers x dim` |
| `w1` | `n_layers x hidden_dim x dim` |
| `w2` | `n_layers x dim x hidden_dim` |
| `w3` | `n_layers x hidden_dim x dim` |
| last RMSNorm gain | `dim` |
| RoPE cos table | `seq_len x 24` |
| RoPE sin table | `seq_len x 24` |

A gain is a vector of 288 learned values. RMSNorm multiplies its output by the gain.
Subsequent quests explain each tensor. For this quest, only three facts are necessary:

- The file groups each tensor across all layers. All 6 `wq` matrices come before the first `wk` matrix.
- The file keeps each matrix one row after the other. A matrix of shape `out x in` has `out` rows of `in` values.
- Row `r` of the token embedding table is the vector for token id `r`. This lookup is the embedding stage.

For example, a matrix of shape `2 x 3` with the rows `1 2 3` and `4 5 6` is in the file as `1 2 3 4 5 6`.
Thus element `[i][j]` of a matrix of shape `out x in` is at index `i * in + j`.

The embedding stage is necessary because a token id is only a name. The number 9038 tells the model nothing about the word `Once`.
The token embedding table gives each token a vector of 288 values that the model learned.
Tokens with related meanings have vectors that point in almost the same direction.
All the stages after the embedding work on these vectors, not on the ids.

### What you need to do

#### Part A: Look at the target

Before you write code, look at what the engine must read and what it must write.

**Task:**

1. Read `ref/greedy.txt`. Your engine must print this story in Quest 4.
2. Run `xxd -e -l 28 models/stories15M.bin`. This command prints the first 28 bytes of the weight file as 7 integers in hexadecimal.
3. Change each integer to decimal by hand. Compare your values with the configuration table.
4. Calculate the number of `float32` values in the file from the tensor table. Compare your result with the file size from `ls -l`.

**Hints**

- A `float32` is 4 bytes. The configuration is 28 bytes.
- The file keeps the low byte of each integer first. Your Mac and the Pi do the same. Thus the engine can read the values with no conversion.

**🤖 AI use/coding: NOT allowed.**
_Why?_ There is no code to write. You must see the file format yourself before you trust a loader.

#### Part B: Design the interfaces

##### Background: one engine, two platforms

The engine uses four services that C alone does not give: memory, the weights, text output, and the time.
On your Mac, the C library and macOS supply them. For example, `malloc` gives memory, and a file contains the weights.
On Sundial OS, there is no `malloc` and no file system. The kernel puts the weights at a fixed address before the engine starts.

Thus the engine must not call the C library. It calls a small set of functions that each platform implements in its own way.
`platform.h` declares these functions. If the set is small and simple, the second implementation in Project 2 is easy.

Memory is the hard part of this design. The platform can give memory, but it cannot take memory back, because Sundial OS has no `free`.
An engine that allocates memory in each forward pass uses all the memory after some tokens.

**Task:** Write `platform/platform.h` and the first part of `src/model.h`. Write only declarations.

`platform.h` declares what the engine gets from the platform. `model.h` is the opposite side.
It declares what the engine gives to its caller: the types of the engine and the functions that the caller can call.
`host/main.c` and each test include `model.h`.

`model.h` must have two types and one function in this quest:

- The configuration type holds the 7 values from the start of the weight file.
- The weights type tells the engine where each tensor of the weight file is.
- The loader function gets the bytes of the weight file and fills the two types.
A suggested `platform.h` is below. You can use it, change it, or design your own.

<details>
<summary><b>Expand for the suggested interface</b></summary>

```c
void *plat_alloc(size_t bytes);
const void *plat_load_weights(const char *name, size_t *len);
void plat_write(const char *s, size_t n);
uint64_t plat_time_us(void);
```

</details>

Before you write the declarations, answer these questions in a comment at the top of `model.h`:

1. The platform has no `free`. When can the engine allocate memory?
2. The weights are 60 MB. Does the engine copy them? What does the weights type contain?
3. What does the engine do if `plat_alloc` or `plat_load_weights` fails?

**Hints**

- On Sundial OS, the weights will be at a fixed address in memory. Design for that case.
- For each function, write a comment that gives the arguments, the return value, and the failure cases.

**🤖 AI use/coding: auxiliary use allowed, but I recommend that you do not use it.**
_Why?_ The design of an interface is the skill that this part teaches.

#### Part C: The host platform and the loader

##### Background: how to get a file into memory

The usual function to read a file is `fread`. It copies the bytes of the file into memory that you allocated.
For this model, that is a copy of 60 MB. macOS also keeps the file in its own memory. Thus the weights use memory two times.

[`mmap`](https://man7.org/linux/man-pages/man2/mmap.2.html) is a second method. It tells the operating system to show the file at an address in memory.
There is no copy. macOS reads a part of the file only when your code first touches that part.
The result is a pointer and a length. Sundial OS gives the same result, because the weights are in memory before the engine starts.

Thus the loader does no input. It reads the 7 configuration values through the pointer.
Then it calculates where each tensor starts, and it keeps one pointer for each tensor.

**Task:**

1. Implement `platform/host.c` with the C library.
2. In `src/model.c`, read the configuration and set one pointer for each tensor.

**Hints**

- Open the file as read-only. The engine must not change the weights.
- One pointer that moves through the file is sufficient. Each tensor starts where the tensor before it ends.

**🤖 AI use/coding: mixed.** Allowed, including agentic coding, for `platform/host.c`. Auxiliary use allowed for the loader.
_Why?_ `host.c` is C library code that Sundial OS replaces. The loader is engine code that you keep.

### Check your work

Write `test/test_load.c`. The test must show that:

1. The configuration is `288 768 6 6 6 32000 256`.
2. After the last tensor, your pointer is at the end of the file. The file size is 60,816,028 bytes.
3. The embedding rows of the 10 tokens in `ref/tokens.bin` are equal to `ref/emb.bin` with a tolerance of 0.
4. `make check-freestanding` prints a line that starts with `engine is freestanding`.

---

## Quest 2: Math and tensor operations

**Files:** `src/math.h`, `src/math.c`, `src/ops.h`, `src/ops.c`, `test/test_math.c`, `test/test_ops.c`

### Overview

The model uses only four operations on vectors. You write them in this quest:

1. The matrix-vector product
2. RMSNorm
3. Softmax
4. SiLU

### Why are we doing this?

The forward pass of Quest 3 is a sequence of calls to these four operations.
Almost all the time of the engine goes into them. You will optimize them in Project 2 and Project 3.
There is no math library on Sundial OS. Thus you also write `sqrt` and `exp`.

**🤖 AI use/coding: NOT allowed** for all parts of this quest. I can answer questions on methods. You write the code.
_Why?_ These functions are small, and you must know them fully before you can optimize them.

### What you need to do

Write the simplest correct loops. Do not optimize.

#### Part A: The matrix-vector product

##### Background: what a matrix does to a vector

The matrix-vector product is the operation that the model uses most. All that the model learned is in its matrices.
Each tensor with a name that starts with `w` is a matrix. The model multiplies a matrix `W` by a vector `x`:

    out[i] = W[i][0] * x[0] + W[i][1] * x[1] + ... + W[i][in-1] * x[in-1]

Thus output element `i` is the dot product of row `i` with the input.
A dot product multiplies two lists element by element and adds the results.
The result is large when the two lists point in the same direction. Thus each row of `W` looks for one pattern in the input.

For example, with the rows `1 2 3` and `4 5 6`, and the input `1 0 2`:

    out[0] = 1*1 + 2*0 + 3*2 = 7
    out[1] = 4*1 + 5*0 + 6*2 = 16

A matrix of shape `out x in` changes a vector of length `in` into a vector of length `out`.
It does `out * in` multiplications. You will use this number in Quest 5.

**Task:** Implement the matrix-vector product in `src/ops.c`.

#### Part B: RMSNorm and `sqrt`

##### Background: why the model normalizes

Each block adds its result to the vector of a position. After 6 blocks, the values can be much larger than at the start.
Large values cause problems in the stages that follow. For example, softmax then gives all the weight to one input.

RMSNorm removes the size of a vector and keeps its direction.
It divides the vector by its root mean square (RMS), which is a measure of the size of the values.
Then it multiplies each element by a learned gain `g`. With the gain, the model can make some elements more important.

    rms    = sqrt((x[0]^2 + x[1]^2 + ... + x[n-1]^2) / n + eps)
    out[i] = g[i] * x[i] / rms

For example, the vector `3 4` has a mean of squares of 12.5 and an RMS of 3.54.
With a gain of 1, the output is `0.85 1.13`. The RMS of the output is always 1, for small inputs and for large inputs.

`eps` is 1e-5. **What does `eps` prevent?**

There are two methods to calculate `sqrt` without a library.
The first method is a loop that starts with an estimate and makes it better in each step.
The second method is one instruction of the CPU.

**Task:** Implement `sqrt` for `float` in `src/math.c`. Implement RMSNorm in `src/ops.c`.

**Hints**

- ARM64 has a square root instruction. Find how C code can use it without a library.

#### Part C: Softmax and `exp`

##### Background: from scores to probabilities

Softmax changes a list of scores into probabilities. Each output is positive, and the sum of the outputs is 1.
A larger score gets a larger probability:

    out[i] = exp(x[i]) / (exp(x[0]) + exp(x[1]) + ... + exp(x[n-1]))

For example, the scores `1 2 3` become the probabilities `0.09 0.24 0.67`.
`exp` makes each score positive. It also changes a difference between two scores into a ratio.
A score that is larger by 1 gets a probability that is 2.72 times larger.

Attention uses softmax in Quest 3, and the sampler uses softmax in Quest 4.

`exp(x)` is too large for a `float` when `x` is larger than 88.
Thus a stable softmax subtracts the largest score from each score before it calls `exp`.
**Why does this not change the result?** The subtraction divides each `exp` by the same number. The division by the sum removes that number.

##### Background: `exp` without a library

`exp(x)` is equal to this sum, which has no end:

    exp(x) = 1 + x + x^2/2 + x^3/6 + x^4/24 + ...

For a small `x`, the first terms give an accurate result. For `x = 10`, more than 30 terms are necessary.
Thus the usual method first moves the input into a small range. This step is range reduction.

A `float` keeps a number as a fraction multiplied by a power of 2. Thus a multiplication by `2^k` is accurate and fast.
The hints show how to use this fact.

**Task:** Implement `exp` for `float` in `src/math.c`. Implement the stable softmax in `src/ops.c`.

**Hints**

- A polynomial gives an accurate `exp` only for inputs near zero.
- Write `x = k * ln(2) + r`, where `k` is an integer. Then `exp(x) = 2^k * exp(r)`, and `r` is small.
- After the subtraction, each input of `exp` is zero or negative. What must `exp` return for a very negative input?
- The accuracy of the C library is not necessary. The stage comparisons must stay in tolerance.

#### Part D: SiLU

SiLU is the function `silu(x) = x / (1 + exp(-x))`. The feed-forward block applies it to each element of a vector.
For a large positive `x`, the result is almost `x`. For a large negative `x`, the result is almost 0.

The model must have a function of this type. Two matrix products in sequence are equal to one product with a different matrix.
Thus a model of only matrices cannot calculate more than one matrix can.
A function with a bend between the matrices removes this limit.

**Task:** Implement SiLU in `src/ops.c`.

### Check your work

1. `test/test_math.c` compares `sqrt` and `exp` with the C library and prints the largest relative error. Test code can use the C library. Engine code cannot.
2. `test/test_ops.c` contains cases that you calculated by hand: a 2 x 3 matrix, a softmax of three values, and a softmax with a score of 1000.
3. RMSNorm of `ref/emb.bin` with the attention gain of layer 0 is equal to `ref/l0.attn_norm.bin` with a tolerance of 1e-4.

---

## Quest 3: The forward pass

**Files:** `src/model.h`, `src/forward.c`, `test/test_forward.c`

### Overview

At the end of this quest, your engine changes `T` token ids into `T` rows of logits. You build it in five steps:

1. The projections `q`, `k`, and `v`
2. RoPE
3. Attention
4. The feed-forward block
5. All 6 layers and the classifier

Each step has reference tensors. Do not start a step before the step before it agrees with the reference.

### Why are we doing this?

This quest is the most important part of the project.
All subsequent work makes this function faster. It does not change what the function calculates.

**🤖 AI use/coding: NOT allowed** for all parts of this quest. Do not give `model.py` to a chatbot and ask for C.
_Why?_ You cannot optimize or debug a forward pass that you did not write.

### Background: one block

The input of a block is `T` vectors of 288 values, one for each position. The output has the same shape.
A block does two steps:

    x = x + attention(rmsnorm(x))
    x = x + feed_forward(rmsnorm(x))

Attention moves information between positions. The feed-forward block works on each position independently.
Each step calculates a change and adds the change to its input. This add is a residual connection.

Think of `x` as the notes of the model on each position. At the start, the notes at a position contain only the token at that position.
Each step reads the notes and adds to them. It does not replace them.
Thus information from an early block stays available to all the blocks after it.

The 6 blocks have the same structure and different weights.
After the last block, the notes at position `t` contain what the model knows about the text up to position `t`.
The classifier uses only these notes to predict token `t + 1`.

Almost all the stages work on one position at a time. Only attention reads other positions. This fact is important again in Quest 5.

### What you need to do

First, add a third type to `model.h`: the run state. The run state holds each buffer that the forward pass writes.
The engine allocates the run state one time, before the first forward pass.
As you add buffers, keep a formula for the size of the run state in a comment.

#### Part A: Projections

##### Background: queries, keys, and values

A word frequently gets its meaning from other words. In `Lily found a ball. She threw it.`, the position of `it` must get information from `ball`.
Attention lets a position read information from the positions before it.

Attention operates as a search. Each position makes three vectors from its RMSNorm output `x`:

- The query `q = wq * x` describes the information that this position looks for.
- The key `k = wk * x` describes the information that this position has.
- The value `v = wv * x` is the information that this position gives to other positions.

The score between a query and a key is their dot product. A large score shows that the key agrees with the query.
The position then reads the values of the positions with large scores. Part C implements this search.

The query of a position is different from its key, because what a word looks for is different from what it has.
For example, `it` looks for a noun, but `it` is not a noun.

**Task:** For layer 0, calculate `q`, `k`, and `v` for each position.

**Check:** `l0.q`, `l0.k`, `l0.v`.

#### Part B: RoPE

##### Background: where is the position?

The score of two positions is `dot(q, k)`. `q` and `k` come from the tokens, and they contain no position information.
Thus the token `ball` gets the same score if it is 2 positions away or 200 positions away.
The model cannot know the sequence of the words. RoPE (rotary position embedding) puts the position into `q` and `k`.

##### Background: heads

Attention divides each vector of 288 values into 6 equal parts of 48 values. Each part is a head.
Each head does its own search with its own part of `q`, `k`, and `v`.
Thus one position can read 6 different things at the same time.
For example, one head can find the subject of the sentence, and a second head can find the word before.

##### Background: the rotation

RoPE works on each head. A head is 24 pairs of adjacent values: `(0, 1)`, `(2, 3)`, and so on.
Think of each pair as a point `(a, b)` on paper. RoPE turns the point around the origin by an angle:

    a' = a * cos(angle) - b * sin(angle)
    b' = a * sin(angle) + b * cos(angle)

The angle for pair `i` at position `pos` is:

    angle = pos * theta_i        theta_i = 10000 ^ (-i / 24)

Pair 0 turns by 1 radian for each position. Pair 23 turns by only 0.00015 radian for each position.
The pairs operate as the hands of a clock. The fast pairs show small distances accurately, and the slow pairs show large distances.

**Why a rotation?** A rotation does not change the length of a point. It changes only the direction.
The angle between two points controls their dot product.

`q` turns by the angle of its position `m`, and `k` turns by the angle of its position `n`.
Thus the angle between them changes by `(m - n) * theta_i`.
The score changes with the distance `m - n` between the positions, and not with the positions.
[Rotary Embeddings](https://blog.eleuther.ai/rotary-embeddings/) shows the full proof.

RoPE does not rotate `v`. The score uses only `q` and `k`, and `v` is the content that the position reads.

**Task:** Rotate `q` and `k` for each position. Do not rotate `v`.

**Hints**

- The weight file has the `cos` and `sin` of each angle in its last two tables. Row `pos`, column `i`.
- You can use the tables, or you can write `sin` and `cos` in `src/math.c`. Record your decision and its cause.
- All 6 heads use the same 24 angles.
- Position 0 has an angle of 0. If position 0 is correct and position 1 is incorrect, the error is in the rotation.

**Check:** `l0.q_rot`, `l0.k_rot`. Each reference row contains the 6 heads one after the other.

#### Part C: Attention

##### Background: the search

Each head works independently on its 48 values. For head `h` at position `t`, do these steps:

1. Calculate one score for each position `s` from 0 to `t`. The score is `dot(q[t], k[s]) / sqrt(48)`.
2. Apply softmax to the scores. The results are the weights.
3. Calculate the sum of `weight[s] * v[s]` across the same positions. This is the output of the head.

For example, at position 2 the scores are `2 0 1`. Softmax gives the weights `0.67 0.09 0.24`.
The output of the head is `0.67 * v[0] + 0.09 * v[1] + 0.24 * v[2]`.
Thus the head reads most from position 0, and a small quantity from positions 1 and 2.

**Why divide by `sqrt(48)`?** A dot product of 48 terms gives large scores.
With large scores, softmax gives almost all the weight to one position. Then the head can read only one position.

##### Background: the causal mask

Position `t` reads only positions 0 to `t`. This rule is the causal mask.
For 4 positions, an `x` shows each position `s` that position `t` reads:

           s=0  s=1  s=2  s=3
    t=0     x
    t=1     x    x
    t=2     x    x    x
    t=3     x    x    x    x

There are two causes for this rule. First, when the engine writes a story, the tokens after position `t` do not exist.
Second, the training program made the model predict token `t + 1` at each position `t` in one pass.
If position `t` could read position `t + 1`, it could copy the answer and learn nothing.

`model.py` implements the mask with a matrix of very negative numbers that it adds to the scores. Softmax changes those scores to 0.
Your loop can stop at position `t`. This gives the same result with less work.

##### Background: after the heads

The 6 head outputs together are one vector of 288 values. `wo` is one more matrix. It mixes the results of the heads.
Multiply the vector by `wo`. Then add the result to the input of the block.

**Task:** Implement attention for layer 0.

**Hints**

- At position 0, softmax has only one input. What is the output of a head at position 0 before `wo`? Use this as your first check.
- `model.py` builds a `T x T` matrix of scores. How many scores does one head at one position use?

**Check:** `l0.attn_out` (after `wo`, before the add), then `l0.h_attn` (after the add).

#### Part D: The feed-forward block

##### Background: what the feed-forward block does

Attention collects information from other positions. The feed-forward block then processes that information at each position.
It reads no other position. For the RMSNorm output `x` of a position:

    out = w2 * (silu(w1 * x) * (w3 * x))

The block has three steps:

1. `w1` and `w3` each change `x` from 288 values into 768 values. The larger vector gives the block more space for patterns.
2. The block multiplies the two vectors element by element. `silu(w1 * x)` operates as a gate. It controls how much of each element of `w3 * x` continues.
3. `w2` changes the result back into 288 values.

**Task:** Apply the second RMSNorm, the feed-forward block, and the second add.

**Check:** `l0.ffn_norm`, `l0.ffn_out`, `l0.out`.

#### Part E: All the layers and the logits

##### Background: from a vector to logits

After the last block, the model applies one more RMSNorm. Then the classifier calculates the logits.
The logit of token `i` is the dot product of the vector with row `i` of the token embedding table.
A dot product is large when two vectors point in the same direction.
Thus the blocks turn the vector at a position toward the embedding of the token that the model predicts.

The classifier is a matrix-vector product with the embedding table. The same matrix does the first stage and the last stage.
Thus the file keeps 9.2 million values only one time. This saves 37 MB.

The forward pass gives one row of logits for each position. Row `t` predicts the token at position `t + 1`.

**Task:** Run all 6 layers. Apply the last RMSNorm and the classifier.

**Hints**

- If layer 0 is correct and layer 1 is incorrect, examine how you select the weights of layer `l`.
- The generation loop uses only the logits of the last position. Let the caller skip the classifier for the other positions.

**Check:** each tensor of layers 1 to 5, then `final_norm`, then `logits` with a tolerance of 1e-3.

### Check your work

1. `make test` prints `ok` for each `float32` tensor in `ref/manifest.txt`.
2. The largest logit at each position is for the same token as in the reference.
3. `make check-freestanding` reports no error.

**Whiteboard:** I select one line of your attention code. You explain what it calculates and how the output changes without it.

---

## Quest 4: Generate a story

**Files:** `src/generate.c`, `src/tokenizer.c`, `src/sample.c`, `host/main.c`, and one test for each engine file

### Overview

At the end of this quest, `./build/run "Once upon a time"` prints a story. You build it in four steps:

1. The generation loop, with token ids as input and output
2. The decoder: token ids to text
3. The encoder: text to token ids
4. The sampler: stories that are different each time

### Why are we doing this?

The forward pass gives 32000 logits. The engine must select one token and give it back to the model.
The model reads and writes token ids, but persons read and write text.

### What you need to do

#### Part A: Greedy generation

##### Background: the generation loop

One forward pass predicts only one new token. To write a story, the engine uses the model in a loop:

1. Run the forward pass on all the tokens.
2. Select one token from the logits of the last position.
3. Add the token to the end of the list.

The loop stops at 256 positions, because the model learned from texts of that length or less.
The simplest selection is the token with the largest logit. This is greedy generation.

**Task:** Write the generation loop. Start from the 10 tokens in `ref/tokens.bin` and make 48 new tokens.
Run the full forward pass for each new token.

**Check:** Your 58 token ids are equal to `ref/greedy.bin`.

**🤖 AI use/coding: NOT allowed.**
_Why?_ This loop is the function that Quest 5 measures and changes.

#### Part B: Decode

##### Background: why tokens are not words

A model with one token for each word cannot read a word that is not in its list.
A model with one token for each character can read all text, but each text becomes very long.
Thus this tokenizer uses pieces. A frequent word is one token. Other words are a sequence of smaller pieces, down to one byte.
With 32000 pieces, the tokenizer can write all text.

##### Background: the tokenizer file

`tokenizer.bin` starts with one `int32`: the maximum token length in bytes.
Then, for each of the 32000 tokens, the file contains:

1. one `float32`: the score of the token (Part C uses it)
2. one `int32`: the length of the token in bytes
3. the bytes of the token, with no terminator

Token 1 is BOS, which starts each list of tokens. A space at the start of a token shows the start of a word.
Some tokens are one raw byte with the text form `<0xHH>`. For example, the newline token is `<0x0A>`.

**Task:** Load `tokenizer.bin`. Change a list of token ids into text.

**Hints**

- The token after BOS starts with a space. The reference text does not.
- Change each `<0xHH>` token into its one byte.

**Check:** The text of `ref/greedy.bin` is equal to `ref/greedy.txt`.

**🤖 AI use/coding: auxiliary use allowed.**
_Why?_ The tokenizer is necessary, but it is not the topic of this project.

#### Part C: Encode

##### Background: byte-pair encoding

The vocabulary comes from a method with the name byte-pair encoding. That method starts with one token for each character.
Then it finds the adjacent pair of tokens that occurs most frequently in a large text. It joins that pair into a new token.
It does this again and again until the vocabulary has 32000 tokens.
A pair that the method joined first has a higher score in `tokenizer.bin`.

To encode text, you do the same merges again:

1. Start with BOS. If the text is not empty, add the token for one space.
2. Add one token for each UTF-8 character of the text.
3. Find all adjacent pairs that are a token in the vocabulary when you join them. Merge the pair with the highest score.
4. Do step 3 again until no pair can merge.

For example, the text `time` starts as BOS and the tokens for a space, `t`, `i`, `m`, and `e`.
The merges join these five pieces step by step until one token remains: ` time`, with the id 931.

**Task:** Change text into token ids.

**Hints**

- A linear search of 32000 strings for each lookup is slow. What structure makes the lookup fast?
- The first byte of a UTF-8 character gives the length of the character.
- If a character is not in the vocabulary, use its raw bytes. The token id of byte `b` is `b + 3`.

**Check:** All 10 cases in `ref/tok_cases.txt` agree. Each line has the text, a tab, then the ids.

**🤖 AI use/coding: auxiliary use allowed.**
_Why?_ The cause is the same as for Part B.

#### Part D: Temperature and top-p

##### Background: why a random selection

Greedy generation always writes the same story for the same prompt.
It can also write the same sentence again and again.
A sampler selects the token at random. First, softmax changes the logits into probabilities.
Then the sampler selects each token with its probability. A token with a probability of 0.3 comes in 30 percent of the selections.

To select a token, get a random number `r` between 0 and 1. Go through the tokens and add their probabilities.
Stop at the first token where the sum is larger than `r`.

##### Background: temperature

The temperature controls how frequently the sampler selects the probable tokens.
Divide each logit by the temperature before softmax.

| Temperature | The logits `2 1 0` become | Probabilities |
|---|---|---|
| 0.5 | `4 2 0` | `0.87 0.12 0.02` |
| 1 | `2 1 0` | `0.67 0.24 0.09` |
| 2 | `1 0.5 0` | `0.51 0.31 0.19` |

A low temperature gives stories that are almost the same each time. A high temperature gives more variety and more errors.

##### Background: top-p

A vocabulary of 32000 tokens has thousands of tokens with a very small probability. Together, their probability is not small.
When the sampler selects one of them, the story gets an incorrect word.

Top-p removes them. Put the tokens in sequence of probability, largest first.
Keep the smallest group at the top with a total probability of `p` or more. Select only from that group.

For example, the probabilities are `0.5 0.3 0.15 0.05`, and `p` is 0.9.
The first three tokens have a total of 0.95. Thus the sampler keeps them.
It divides each of the three by 0.95 to make the sum 1 again.

##### Background: random numbers

A CPU cannot make a random number with arithmetic.
A pseudo-random generator calculates a sequence of numbers from one start value, the seed.
The numbers look random, but the same seed always gives the same sequence. Thus you can do a run again to find a bug.

**Task:** Implement a pseudo-random generator, temperature, and top-p.

**Hints**

- What occurs when the temperature goes to 0? Make this case safe.
- There is no `qsort`. Is it necessary to sort all 32000 values?

**Check:**

1. With temperature 0, the result is equal to the result of greedy generation.
2. With the same seed, two runs give the same tokens.
3. For a known distribution of 4 values, 100,000 samples give frequencies in 1 percent of the probabilities.
4. With top-p 0.5 on that distribution, the sampler does not return a token that is not in the group.

**🤖 AI use/coding: NOT allowed.**
_Why?_ The sampler is small, and each error in it is hard to see in the output.

### Check your work

`./build/run "Once upon a time"` prints a story. Record a short video. This is the first demo for the blog.

---

## Quest 5: Measure, then add the KV cache

**Files:** `docs/predictions.md`, `docs/results.md`, `docs/answers/quest5.md`, `src/forward.c`, `test/test_cache.c`

### Overview

At the end of this quest, your engine calculates each position only one time. You will:

1. Predict where the time goes.
2. Measure where the time goes.
3. Design a cache that removes the unnecessary work.
4. Implement the cache, and measure again.

### Why are we doing this?

A prediction that you write before the measurement tells you if your model of the machine is correct.
A measurement without a prediction tells you only a number.

The KV cache is the most important optimization of inference. All production systems use it.
Its memory cost limits how many requests one server can hold.

### What you need to do

#### Part A: Predict

##### Background: how to estimate the time

Almost all the work is in the matrix-vector products.
A product with a matrix of shape `out x in` does `out * in` multiplications.
Thus you can count the multiplications of each stage for one position from the configuration.

A modern CPU does some billions of simple operations each second. Simple loops use only a part of that speed.

**Task:** Write these items in `docs/predictions.md`. Commit the file before you measure.

1. The number of multiplications for one position in each matrix: `wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3`, and the classifier.
2. A curve of the time for one new token against the position of the token.
3. The stage that uses the most time at position 10. Does the answer change at position 250?
4. The number of tokens for each second on your Mac for the first 50 tokens. Show the arithmetic.

**🤖 AI use/coding: NOT allowed.**
_Why?_ The prediction has value only if you make it.

#### Part B: Measure

**Task:** Add timers with `plat_time_us` around each stage. Generate 256 tokens. Record the time of each stage for each token.

**Hints**

- The timer must not change the result. Make it possible to compile the engine without the timers.
- Run the measurement three times. Report the median.

**Check:** `docs/results.md` contains:

1. A table of the time for each stage at positions 10, 100, and 250.
2. A plot of the time for each token against the position.
3. One paragraph for each prediction: correct or incorrect, and the cause of the difference.

**🤖 AI use/coding: auxiliary use allowed** for the timer. **Allowed, including agentic coding** for the plot script.
_Why?_ The timer changes engine code that you must know. The plot script is not engine code.

#### Part C: Design the cache

##### Background: the work that the engine does again

For each new token, the engine of Quest 3 calculates all the positions again.
But the causal mask makes sure that position `s` reads only positions 0 to `s`.
Thus a new token at the end does not change the results of the positions before it.
The engine calculates the same numbers as in the run before, and then it discards them again.

##### Background: what the new position reads

Go through the stages of a block for the new position.
RMSNorm, the projections, RoPE, and the feed-forward block read only the new position.
Only the attention search reads other positions. It compares the new `q` with the `k` of each position, and it adds their `v`.
Thus the new position reads only two tensors from the other positions in each layer: `k` and `v`.

A KV cache keeps `k` and `v` for each position in each layer. Then the forward pass calculates only the new position.
For the token at position 4:

    without a cache:   calculate positions 0 1 2 3 4
    with a cache:      read k and v of positions 0 1 2 3, calculate position 4

The cache trades memory for time. Its size increases with each position, and it must stay in memory until the story ends.

**Task:** Answer in `docs/answers/quest5.md` before you write code:

1. Why does the engine not keep `q`?
2. Do you keep `k` before RoPE or after RoPE? Is each option correct?
3. How many bytes does the cache use at `seq_len` positions? Write the formula with the configuration fields.
4. What is the input of the new forward pass? What are the shapes of its buffers?

Add to `docs/predictions.md`: the new curve of time against position, and the speedup for 256 tokens.

**🤖 AI use/coding: NOT allowed.**
_Why?_ The design of the cache is the most important idea of this quest.

#### Part D: Implement the cache

**Task:** Write a forward pass that gets one token and its position, and uses the cache.
Keep the forward pass of Quest 3. It becomes the reference for your tests.

**Hints**

- The prompt goes through the same function, one token at a time.
- Attention is the only stage that reads other positions.

**🤖 AI use/coding: NOT allowed.**
_Why?_ Project 2 and Project 3 optimize this function. You must know each line.

#### Part E: Measure again

**Task:** Do the measurement of Part B again with the cache.

**🤖 AI use/coding: allowed, including agentic coding** for the plot script.
_Why?_ The measurement code is the same as in Part B.

### Check your work

1. For each position of the reference prompt, the logits with the cache are equal to the logits without the cache with a tolerance of 1e-5.
2. The 58 greedy token ids are equal to `ref/greedy.bin`.
3. All the tests of Quest 3 continue to give satisfactory results.
4. `docs/results.md` has the two curves on one plot, the predicted speedup, and the measured speedup.

**Whiteboard:** Explain why the cost of one token continues to increase with the position, and which stage causes it.

---

## What you have at the end

- An engine in freestanding C that writes stories and agrees with PyTorch at each stage.
- A test for each stage. These tests protect each optimization in the next projects.
- A file of predictions with commit dates, and a file of results.

Project 2 moves the engine to Sundial OS.
