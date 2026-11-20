# Project 1: The Forward Pass

In this project, you write a transformer inference engine in freestanding C.
The engine runs the TinyStories 15M model on your Mac and prints a story.
The same source code will run on Sundial OS in Project 2.

At the end of this project, this command prints a story:

    ./build/run "Once upon a time"

## Learning objectives

After this project, you can:

1. Explain each stage of a decoder-only transformer and give the shape of each tensor.
2. Implement RMSNorm, attention with RoPE, the SwiGLU feed-forward block, and the classifier.
3. Find an error in a numerical program with a comparison to a reference, stage by stage.
4. Write `exp`, `sin`, `cos`, and `sqrt` without libm, and measure their error.
5. Explain why generation without a KV cache does the same work again and again.
6. Implement a KV cache and calculate its memory cost.
7. Predict where the time goes, measure it, and explain the difference.

## Roadmap

| Quest | What you build | What you learn |
|---|---|---|
| 1 | A worksheet (no code) | The model, the shapes, the cost of each stage |
| 2 | Headers, the host platform, the weight loader | The file format, memory ownership, freestanding C |
| 3 | Math functions and tensor operations | Float accuracy, the matrix-vector product, RMSNorm, softmax |
| 4 | The forward pass (no cache) | Attention, RoPE, the feed-forward block, comparison to a reference |
| 5 | The generation loop and the sampler | Argmax, temperature, top-p, a random number generator |
| 6 | The tokenizer | Byte-pair merges, UTF-8, the vocabulary file |
| 7 | Timers and a results table | Prediction before measurement |
| 8 | The KV cache | What attention uses again, the trade of memory for time |

## Rules for AI use

Each part has one of the three labels of CS 1670.

- **🤖 AI coding: NOT allowed.** You write all the code. I answer concept questions and review your code after you write it.
- **🤖 AI coding: auxiliary use allowed.** You write the code. I can give hints and small examples.
- **🤖 AI coding: allowed.** I can write the code.

You can always ask me to help you debug, to explain a concept, or to find a hardware detail.

## Setup

The files below are in the repository. I wrote them. They are test infrastructure and build infrastructure.

| File | Function |
|---|---|
| `Makefile` | Builds the engine, the host program, and the tests |
| `tools/dump_reference.py` | Runs the PyTorch model and writes the output of each stage to `ref/` |
| `test/ref.h`, `test/ref.c` | Host-only helpers that compare your arrays with the files in `ref/` |
| `third_party/llama2.c/model.py` | The reference model from llama2.c (MIT license) |
| `models/` | `stories15M.bin`, `tokenizer.bin`, `tokenizer.model` (not in Git) |
| `ref/` | The reference files (not in Git). `make ref` writes them again. |

Read `test/ref.h` before you write your first test.
Read `ref/manifest.txt` for the name and shape of each reference tensor.

## Code structure

This structure is a proposal. The `Makefile` expects these directories.

    src/           the engine: freestanding C, no libc           (you write)
    platform/      platform.h, and host.c with libc              (you write)
    host/main.c    the main() of the Mac program                 (you write)
    test/test_*.c  one test program for each file                (you write)
    docs/          this handout, your answers, your predictions

`make` builds `build/run`. `make test` builds and runs each `test/test_*.c`.
`make check-freestanding` makes sure that the engine needs only `platform.h`.

## Background

### The model

`stories15M` is a decoder-only transformer with the Llama 2 architecture.
It has 15 million parameters and it writes short stories for children.
The values in its header are:

| Field | Value |
|---|---|
| `dim` | 288 |
| `hidden_dim` | 768 |
| `n_layers` | 6 |
| `n_heads` | 6 |
| `n_kv_heads` | 6 |
| `vocab_size` | 32000 |
| `seq_len` | 256 |

The path of data through the model is:

    token ids -> embedding -> 6 x [ RMSNorm -> attention -> add
                                    RMSNorm -> feed-forward -> add ]
              -> RMSNorm -> classifier -> logits

No matrix has a bias. The classifier uses the same matrix as the embedding table.
The exact math is in `third_party/llama2.c/model.py`. That file is your specification.

**Do not read `run.c` from llama2.c.** `run.c` is the solution to this project.

### The weight file

`stories15M.bin` has a header of 7 `int32` values in the order of the table above.
A negative `vocab_size` shows that the classifier has its own matrix. This model has a positive value.
After the header, the file contains only `float32` values, little-endian, in this order:

| Tensor | Shape | Note |
|---|---|---|
| token embedding table | `vocab_size x dim` | Also the classifier matrix |
| attention RMSNorm gain | `n_layers x dim` | |
| `wq` | `n_layers x dim x dim` | |
| `wk` | `n_layers x dim x dim` | |
| `wv` | `n_layers x dim x dim` | |
| `wo` | `n_layers x dim x dim` | |
| feed-forward RMSNorm gain | `n_layers x dim` | |
| `w1` | `n_layers x hidden_dim x dim` | |
| `w2` | `n_layers x dim x hidden_dim` | |
| `w3` | `n_layers x hidden_dim x dim` | |
| last RMSNorm gain | `dim` | |
| RoPE cos table | `seq_len x head_dim/2` | Optional. Refer to Quest 3. |
| RoPE sin table | `seq_len x head_dim/2` | Optional. Refer to Quest 3. |

The file groups each tensor type across all layers. All the `wq` matrices come before the first `wk` matrix.
Each matrix is in row-major order with shape `out x in`. Row `i` gives output element `i`.
The file size is 60,816,028 bytes.

### The tokenizer file

`tokenizer.bin` starts with one `int32`: the maximum token length in bytes.
Then, for each of the 32000 tokens, the file contains:

1. one `float32`: the score of the token
2. one `int32`: the length of the token in bytes
3. the bytes of the token (no terminator)

Token 1 is BOS (start of sequence). Token 2 is EOS (end of sequence).
A space at the start of a token shows the start of a word.
Some tokens are raw bytes with the text form `<0xHH>`. For example, the newline token is `<0x0A>`.

### Freestanding C

Sundial OS has no libc. Thus the engine cannot use `stdio.h`, `stdlib.h`, `string.h`, or `math.h`.
The engine can use `stdint.h`, `stddef.h`, `stdbool.h`, and `stdarg.h`. The compiler supplies these headers.
All contact with the outside world goes through `platform.h`.

The compiler can add calls to `memcpy` and `memset` to your code, for example for a struct copy.
The engine must supply these functions, or the platform must supply them.

**Why is the Mac build useful if the target is the Pi?**

### How to find a numerical error

The reference files give the output of each stage for one fixed prompt of 10 tokens.
Compare one stage at a time, in order. The first stage that fails contains the error.
Do not look at the logits before the stages before them agree.

My independent check of the reference got a largest difference of 1.4e-5 in the activations and 3.1e-5 in the logits.
Use a tolerance of 1e-4 for activations and 1e-3 for logits. A difference of 1e-2 is an error, not rounding.

---

## Quest 1: Read the model

**Files:** `docs/answers/quest1.md`

### Why are we doing this?

You cannot debug a forward pass that you do not understand.
One hour with `model.py` and a pencil prevents many hours with a debugger.

### Part A: The worksheet

**🤖 AI use: NOT allowed.** Do the reading and the worksheet yourself. Then I check your answers.

**Task:** Read `Transformer.forward`, `TransformerBlock`, `Attention`, `FeedForward`, `RMSNorm`, `precompute_freqs_cis`, and `apply_rotary_emb` in `model.py`. Write the answers to these questions.

1. For a prompt of `T` tokens, give the shape of each tensor from the token ids to the logits. Include `q`, `k`, `v`, the attention scores, and the two hidden tensors of the feed-forward block.
2. Calculate the number of parameters in each row of the weight file table. Show that your total agrees with the file size.
3. Write the RMSNorm formula. How is RMSNorm different from LayerNorm? What is the function of `eps`?
4. Why does attention divide the scores by the square root of the head dimension?
5. Draw the `T x T` score matrix for `T = 4`. Mark the entries that the causal mask removes. Why must they go?
6. RoPE rotates `q` and `k`, but it does not rotate `v`. Why?
7. Take one pair of dimensions. Show by hand that the dot product of a rotated `q` at position `m` and a rotated `k` at position `n` depends only on `m - n`.
8. `F.silu(self.w1(x)) * self.w3(x)`: which part is the gate? What does the gate do to a value?
9. Which two matrices in the model are the same matrix? What does this save?
10. The model made token `T`. Now it must make token `T + 1`. Which values from positions 0 to `T - 1` does the new position read? Which values does it not read?
11. Count the multiply-add operations for one token at one position in each stage: `wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3`, and the classifier. Ignore the attention scores.

**Predict:** From answer 11, which stage uses the most time? Write your prediction in `docs/predictions.md` and commit the file. You will measure in Quest 7.

### Check your work

- Your parameter total in answer 2 gives exactly 60,816,028 bytes.
- **Whiteboard:** Without notes, explain to me the path of one token from its id to the logits. I will ask about RoPE and the mask.

---

## Quest 2: The skeleton and the weights

**Files:** `platform/platform.h`, `platform/host.c`, `src/model.h`, `src/model.c`, `test/test_load.c`

### Why are we doing this?

The engine has one door to the outside world: `platform.h`.
If the door is small, the port to Sundial OS is a small task.

### Part A: Design the interfaces

**🤖 AI coding: auxiliary use allowed, but I suggest that you do not use it.**

**Task:** Write `platform/platform.h` and `src/model.h`. Add only declarations. Do not implement the functions.

Your proposal for `platform.h` was:

    void *plat_alloc(size_t bytes);
    const void *plat_load_weights(const char *name, size_t *len);
    void plat_write(const char *s, size_t n);
    uint64_t plat_time_us(void);

`model.h` needs three types: the configuration, the weights, and the run state.
The run state holds each buffer that the forward pass writes.

Before you write the declarations, answer these questions in a comment at the top of `model.h`:

- The engine has no `free`. When does the engine allocate memory, and how many times?
- The weights are 60 MB. Does the engine copy them? What does the weights type contain?
- How many bytes does the run state need for a prompt of `seq_len` tokens with no cache? Write the formula.
- What does the engine do if `plat_alloc` or `plat_load_weights` fails?

**Hints:**

- On Sundial OS, the weights will be at a fixed address in memory. Design for that case.
- Write a comment for each function: the meaning of each argument, the return value, and the failure cases.

### Part B: The host platform and the loader

**🤖 AI coding: auxiliary use allowed.**

**Task:** Implement `platform/host.c` with libc. Implement the function that reads the header and sets the pointers to each tensor.

**Hints:**

- `mmap` gives you the file without a copy.
- One pointer that moves through the file is sufficient. Each tensor starts where the tensor before it ends.
- The header is 28 bytes. Are the floats after it aligned to 4 bytes?

### Part C: Stay freestanding

**Task:** Run `make check-freestanding` after each quest. Correct each failure immediately.

### Check your work

Write `test/test_load.c`. The test must show that:

- The configuration is `288 768 6 6 6 32000 256`.
- After the last tensor, your pointer is exactly at the end of the file.
- The embedding rows of the 10 tokens in `ref/tokens.bin` are equal to `ref/emb.bin` with a tolerance of 0.
- `make check-freestanding` prints `engine is freestanding`.

**Blog note:** Write three sentences about the design of `platform.h` and why the weights type has only pointers.

---

## Quest 3: Math and tensor operations

**Files:** `src/math.h`, `src/math.c`, `src/ops.h`, `src/ops.c`, `test/test_math.c`, `test/test_ops.c`

### Why are we doing this?

There is no libm on Sundial OS. Softmax needs `exp`. RoPE needs `sin` and `cos`. RMSNorm needs `sqrt`.
All the time of the engine goes into the tensor operations of this quest. You will optimize them in Project 2 and Project 3.

### Part A: Math functions

**🤖 AI coding: NOT allowed.** You can ask me about methods (range reduction, polynomial approximation). You write the code.

**Task:** Implement `exp`, `sin`, `cos`, and `sqrt` for `float` in `src/math.c`.

Before you write code, answer these questions:

- Which range of inputs does softmax give to `exp`? What must `exp` return for a very negative input?
- A polynomial is accurate only near zero. How do you move a large input into a small range for `exp`? For `sin`?
- ARM64 has a square root instruction. How can C code use it without libm? Is that permitted under your rules?
- The weight file contains RoPE tables. You can use the tables and not write `sin` and `cos`. Which option do you prefer, and why?

**Hints:**

- For `exp`, write `x = k * ln(2) + r`. Then `exp(x) = 2^k * exp(r)`, and `r` is small.
- The accuracy that you need is the accuracy that keeps the stage comparisons in tolerance. It is not the accuracy of libm.

### Part B: Tensor operations

**🤖 AI coding: NOT allowed.**

**Task:** Implement the matrix-vector product, RMSNorm, softmax, and SiLU in `src/ops.c`. Write the simplest correct loops. Do not optimize.

**Hints:**

- The weights are `out x in` in row-major order. One output element is the dot product of one row with the input.
- A stable softmax subtracts the maximum before `exp`. Why?
- Find where `eps` is in the RMSNorm formula of `model.py`: inside the square root or outside?

### Check your work

- `test/test_math.c` compares each function with libm on the host across the input range that the model uses. It prints the largest relative error. (Test code can use libm. Engine code cannot.)
- `test/test_ops.c` contains small cases that you calculated by hand: a 2 x 3 matrix, a softmax of three values, and a softmax with an input of 1000.
- RMSNorm of `ref/emb.bin` with the layer 0 attention gain is equal to `ref/l0.attn_norm.bin` with a tolerance of 1e-4.

**Blog note:** Record the largest error of your `exp` and the method that you used.

---

## Quest 4: The forward pass

**Files:** `src/forward.c`, `test/test_forward.c`

### Why are we doing this?

This quest is the center of the project. All later work makes this function faster. It does not change what the function calculates.

In this quest, there is no cache. The function takes all `T` tokens and calculates all `T` positions each time.
The function is slow, but it is simple, and it becomes the test oracle for the KV cache in Quest 8.

**🤖 AI coding: NOT allowed** for all parts of this quest. Do not paste `model.py` into a chatbot and ask for C.

### Part A: Projections

**Task:** For layer 0, calculate `q`, `k`, and `v` for each position from the RMSNorm output.

**Check:** `l0.q`, `l0.k`, `l0.v`.

### Part B: RoPE

**Task:** Rotate `q` and `k`.

**Hints:**

- The rotation applies to pairs of adjacent elements in each head.
- The angle depends on the position and on the index of the pair in the head. It does not depend on the head.
- Position 0 has an angle of 0. If position 0 is correct and position 1 is incorrect, the error is in the rotation.

**Check:** `l0.q_rot`, `l0.k_rot`. Each reference row contains the 6 heads one after the other.

### Part C: Attention

**Task:** For each head and each position, calculate the scores, apply the mask, apply softmax, and calculate the weighted sum of `v`. Then apply `wo` and add the result to the input of the block.

**Hints:**

- At position 0, softmax has only one input. What is the output of a head at position 0 before `wo`? Use this as your first check.
- Position `t` reads positions 0 to `t`. Position `t` does not read position `t + 1`.
- You do not need a `T x T` matrix of scores in memory. How many scores does one head at one position need?

**Check:** `l0.attn_out` (after `wo`, before the add), then `l0.h_attn` (after the add).

### Part D: Feed-forward

**Task:** Apply the second RMSNorm, the feed-forward block, and the second add.

**Check:** `l0.ffn_norm`, `l0.ffn_out`, `l0.out`.

### Part E: All the layers and the logits

**Task:** Run all 6 layers. Apply the last RMSNorm and the classifier.

**Hints:**

- If layer 0 is correct and layer 1 is incorrect, examine how you select the weights of layer `l`.
- The generation loop needs only the logits of the last position. Give your function a method to skip the classifier for the other positions.

**Check:** each `l1` to `l5` tensor, `final_norm`, and `logits` (tolerance 1e-3). The argmax of your logits at each position is equal to the argmax of the reference.

### Check your work

`make test` prints `ok` for all 71 reference tensors, and `make check-freestanding` is satisfactory.

**Whiteboard:** I select one line of your attention code. You explain what it calculates and what the output looks like if you remove it.

**Blog note:** Record the first error that the stage comparison found, and how many minutes the search for it took.

---

## Quest 5: Generation and the sampler

**Files:** `src/sample.c`, `src/generate.c`, `test/test_generate.c`, `test/test_sample.c`

### Why are we doing this?

The forward pass gives 32000 logits. The sampler selects one token. The loop gives the token back to the model.

### Part A: Greedy generation

**🤖 AI coding: NOT allowed.**

**Task:** Write the generation loop with argmax. Start from the 10 tokens in `ref/tokens.bin` and make 48 new tokens. Run the full forward pass for each new token.

**Check:** Your 58 token ids are equal to `ref/greedy.bin`.

### Part B: Temperature and top-p

**🤖 AI coding: NOT allowed.**

**Task:** Implement a random number generator, temperature, and top-p (nucleus) sampling.

Answer before you write code:

- What does a temperature of 0.5 do to the difference between two logits? What occurs when the temperature goes to 0?
- Top-p needs the tokens in order of probability. There is no `qsort`. Do you need to sort all 32000 values?
- Why must the random number generator be yours, with a seed, and not a hardware source?

**Check:**

- With temperature 0, the result is equal to the result of argmax.
- With the same seed, two runs give the same tokens.
- For a known distribution of 4 values, 100,000 samples give frequencies in 1 percent of the probabilities.
- With top-p 0.5 on that distribution, the sampler never returns a token outside the nucleus.

---

## Quest 6: The tokenizer

**Files:** `src/tokenizer.c`, `test/test_tokenizer.c`

### Why are we doing this?

The model reads and writes token ids. People read and write text.

### Part A: Decode

**🤖 AI coding: auxiliary use allowed.**

**Task:** Load `tokenizer.bin`. Convert a list of token ids to text.

**Hints:**

- The token after BOS starts with a space. The reference text does not.
- Convert the `<0xHH>` tokens to their one byte.

**Check:** The text of `ref/greedy.bin` is equal to `ref/greedy.txt`.

### Part B: Encode

**🤖 AI coding: auxiliary use allowed.**

**Task:** Convert text to token ids. The method is:

1. Start with BOS. If the text is not empty, add the token for one space.
2. Add one token for each UTF-8 character of the text.
3. Find all adjacent pairs that are a token in the vocabulary when you join them. Merge the pair with the highest score.
4. Do step 3 again until no pair can merge.

**Hints:**

- You must find a token id from its bytes many times. A linear search of 32000 strings for each lookup is slow. What structure makes the lookup fast?
- How do you find the end of one UTF-8 character from its first byte?
- If a character is not in the vocabulary, use its raw bytes. The token id of byte `b` is `b + 3`.

**Check:** All 10 cases in `ref/tok_cases.txt` agree. Each line has the text, a tab, then the ids.

### Check your work

`./build/run "Once upon a time"` prints a story. Record a short video. This is the first demo for the blog.

---

## Quest 7: Measure

**Files:** `docs/predictions.md`, `docs/results.md`, a timer in the engine

### Why are we doing this?

A prediction that you write before the measurement tells you if your model of the machine is correct.
A measurement without a prediction tells you only a number.

### Part A: Predict

**🤖 AI use: NOT allowed.**

**Task:** Write these predictions in `docs/predictions.md`. Commit the file before you measure.

1. With no cache, how does the time for one new token change with the position of the token? Draw the curve.
2. At position 10, which stage uses the largest part of the time? Use answer 11 of Quest 1.
3. At position 250, does the answer change? Why?
4. How many tokens for each second do you expect on your Mac for the first 50 tokens? Show the arithmetic.

### Part B: Measure

**🤖 AI coding: auxiliary use allowed** for the timer. **Allowed** for the script that plots the results.

**Task:** Add timers with `plat_time_us` around each stage. Generate 256 tokens. Record the time of each stage for each token.

**Hints:**

- The timer must not change the result. Make it possible to compile the engine without the timers.
- Run the measurement three times. Report the median.

### Check your work

`docs/results.md` contains:

- A table of the time for each stage at positions 10, 100, and 250.
- A plot of the time for each token against the position.
- One paragraph for each prediction: correct or incorrect, and the cause of the difference.

---

## Quest 8: The KV cache

**Files:** `src/forward.c`, `test/test_cache.c`

### Why are we doing this?

Quest 7 showed that the engine does the same work again for each token.
The KV cache removes that work. All production inference systems use it, and its memory cost limits how many requests a server can hold.

### Part A: Design

**🤖 AI use: NOT allowed.**

**Task:** Answer in `docs/answers/quest8.md` before you write code:

1. Use answer 10 of Quest 1. Which tensors must the engine keep from each position? Why not `q`?
2. Do you keep `k` before RoPE or after RoPE? Why is each option correct or incorrect?
3. How many bytes does the cache need for this model at `seq_len`? Write the formula with the header fields.
4. With the cache, what is the input of the forward pass? What are the shapes of the tensors in one call?

**Predict:** Add to `docs/predictions.md`: the new curve of time against position, and the speedup for the total time of 256 tokens.

### Part B: Implement

**🤖 AI coding: NOT allowed.**

**Task:** Write a forward pass that takes one token and its position, and uses the cache. Keep the forward pass of Quest 4. It is now your oracle.

**Hints:**

- The prompt goes through the same function, one token at a time.
- The attention loop is the only stage that reads other positions.

### Part C: Measure

**Task:** Do the measurement of Quest 7 again with the cache.

### Check your work

- For each position of the reference prompt, the logits with the cache are equal to the logits without the cache with a tolerance of 1e-5.
- The 58 greedy token ids are equal to `ref/greedy.bin`.
- All the tests of Quest 4 are still satisfactory.
- `docs/results.md` has the two curves on one plot, and the predicted speedup and the measured speedup.

**Whiteboard:** Explain why the cost of one token still increases with the position, and which term causes it.

---

## What you have at the end

- An engine in freestanding C that generates text and agrees with PyTorch at each stage.
- A test for each stage. These tests protect each optimization in the next projects.
- A file of predictions with commit dates, and a file of results.
- Notes and a video for the first blog post.

Project 2 moves the engine to Sundial OS: FP and NEON for user programs, memory for the weights, and `platform/sundial.c`.
