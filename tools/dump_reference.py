#!/usr/bin/env python3
"""Write reference activations for the engine tests.

The script loads models/stories15M.bin into the llama2.c PyTorch model
(third_party/llama2.c/model.py). It runs a fixed prompt and writes the
output of each stage to ref/<name>.bin.

File formats:
  ref/<name>.bin    raw little-endian data, float32 or int32
  ref/manifest.txt  one line for each file: <name> <dtype> <dim0> <dim1> ...
  ref/tok_cases.txt one line for each tokenizer case: <text><TAB><ids>
  ref/greedy.txt    the text of the greedy continuation

Run:  .venv/bin/python tools/dump_reference.py
"""

import argparse
import os
import struct
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "llama2.c"))
from model import ModelArgs, Transformer, apply_rotary_emb  # noqa: E402

PROMPT = "Once upon a time, there was a little"
GREEDY_NEW_TOKENS = 48
TOK_CASES = [
    "",
    "a",
    "hello",
    "Hello world",
    "Once upon a time, there was a little",
    "The cat sat on the mat.",
    "  two spaces",
    "Lily's mom said, \"No!\"",
    "café",
    "x = 3 + 4",
]


def load_bin(path):
    """Read the llama2.c legacy export into a state dict."""
    with open(path, "rb") as f:
        dim, hidden, n_layers, n_heads, n_kv, vocab, seq_len = struct.unpack(
            "7i", f.read(28)
        )
        shared = vocab > 0
        vocab = abs(vocab)
        head = dim // n_heads

        def take(*shape):
            n = int(np.prod(shape))
            a = np.frombuffer(f.read(4 * n), dtype="<f4")
            assert a.size == n, "weight file is too short"
            return torch.from_numpy(a.copy()).reshape(*shape)

        sd = {}
        sd["tok_embeddings.weight"] = take(vocab, dim)
        per_layer = [
            ("attention_norm.weight", (dim,)),
            ("attention.wq.weight", (dim, dim)),
            ("attention.wk.weight", (n_kv * head, dim)),
            ("attention.wv.weight", (n_kv * head, dim)),
            ("attention.wo.weight", (dim, dim)),
            ("ffn_norm.weight", (dim,)),
            ("feed_forward.w1.weight", (hidden, dim)),
            ("feed_forward.w2.weight", (dim, hidden)),
            ("feed_forward.w3.weight", (hidden, dim)),
        ]
        # The file groups each tensor type across all layers.
        for name, shape in per_layer:
            for i in range(n_layers):
                sd[f"layers.{i}.{name}"] = take(*shape)
        sd["norm.weight"] = take(dim)
        take(seq_len, head // 2)  # RoPE cos table (not used here)
        take(seq_len, head // 2)  # RoPE sin table (not used here)
        sd["output.weight"] = sd["tok_embeddings.weight"] if shared else take(vocab, dim)
        assert f.read(1) == b"", "weight file has extra bytes"

    args = ModelArgs(
        dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv,
        vocab_size=vocab, hidden_dim=hidden, max_seq_len=seq_len, dropout=0.0,
    )
    model = Transformer(args)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all("mask" in k for k in missing), missing
    model.eval()
    return model, args


class Dump:
    def __init__(self, out_dir):
        self.dir = out_dir
        self.lines = []
        os.makedirs(out_dir, exist_ok=True)

    def put(self, name, t, dtype="float32"):
        a = np.ascontiguousarray(np.asarray(t), dtype="<f4" if dtype == "float32" else "<i4")
        a.tofile(os.path.join(self.dir, name + ".bin"))
        self.lines.append(" ".join([name, dtype] + [str(d) for d in a.shape]))

    def close(self):
        with open(os.path.join(self.dir, "manifest.txt"), "w") as f:
            f.write("\n".join(self.lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "stories15M.bin"))
    ap.add_argument("--spm", default=os.path.join(ROOT, "models", "tokenizer.model"))
    ap.add_argument("--out", default=os.path.join(ROOT, "ref"))
    opt = ap.parse_args()

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=opt.spm)
    model, args = load_bin(opt.weights)
    head = args.dim // args.n_heads
    d = Dump(opt.out)

    ids = [sp.bos_id()] + sp.encode(PROMPT)
    T = len(ids)
    tokens = torch.tensor([ids], dtype=torch.long)
    d.put("tokens", ids, "int32")

    # Capture the output of each stage with forward hooks.
    got = {}

    def save(name, what="out"):
        def hook(_mod, inp, out):
            got[name] = (inp[0] if what == "in" else out).detach()[0].clone()
        return hook

    def wrap(mod, name):
        inner = mod.forward

        def forward(*a, **kw):
            out = inner(*a, **kw)
            got[name] = out.detach()[0].clone()
            return out
        mod.forward = forward

    model.tok_embeddings.register_forward_hook(save("emb"))
    for i, layer in enumerate(model.layers):
        p = f"l{i}."
        layer.attention_norm.register_forward_hook(save(p + "attn_norm"))
        layer.attention.wq.register_forward_hook(save(p + "q"))
        layer.attention.wk.register_forward_hook(save(p + "k"))
        layer.attention.wv.register_forward_hook(save(p + "v"))
        # The block calls attention.forward and feed_forward.forward directly.
        # Hooks do not run on a direct call, thus wrap the two methods.
        wrap(layer.attention, p + "attn_out")
        wrap(layer.feed_forward, p + "ffn_out")
        layer.ffn_norm.register_forward_hook(save(p + "h_attn", "in"))
        layer.ffn_norm.register_forward_hook(save(p + "ffn_norm"))
        layer.register_forward_hook(save(p + "out"))
    model.norm.register_forward_hook(save("final_norm"))

    with torch.no_grad():
        model(tokens)
        logits = model.output(got["final_norm"])  # all positions
        for i in range(args.n_layers):
            # q and k after RoPE, from the reference function itself.
            q = got[f"l{i}.q"].view(1, T, args.n_heads, head)
            k = got[f"l{i}.k"].view(1, T, args.n_kv_heads, head)
            qr, kr = apply_rotary_emb(q, k, model.freqs_cos[:T], model.freqs_sin[:T])
            got[f"l{i}.q_rot"] = qr.reshape(T, -1)
            got[f"l{i}.k_rot"] = kr.reshape(T, -1)

    order = ["emb"]
    for i in range(args.n_layers):
        order += [f"l{i}.{s}" for s in (
            "attn_norm", "q", "k", "v", "q_rot", "k_rot", "attn_out",
            "h_attn", "ffn_norm", "ffn_out", "out")]
    order += ["final_norm"]
    for name in order:
        d.put(name, got[name].numpy())
    d.put("logits", logits.numpy())

    # The first and the last element of each weight tensor, in file order.
    # A tensor of the file holds all the layers, thus the first element is
    # from layer 0 and the last element is from the last layer.
    sd = model.state_dict()

    def per_layer(key):
        return [sd[f"layers.{i}.{key}.weight"] for i in range(args.n_layers)]

    weights = [
        ("emb", [sd["tok_embeddings.weight"]]),
        ("attn_gain", per_layer("attention_norm")),
        ("wq", per_layer("attention.wq")),
        ("wk", per_layer("attention.wk")),
        ("wv", per_layer("attention.wv")),
        ("wo", per_layer("attention.wo")),
        ("mlp_gain", per_layer("ffn_norm")),
        ("w1", per_layer("feed_forward.w1")),
        ("w2", per_layer("feed_forward.w2")),
        ("w3", per_layer("feed_forward.w3")),
        ("final_gain", [sd["norm.weight"]]),
        ("rope_cos", [model.freqs_cos]),
        ("rope_sin", [model.freqs_sin]),
    ]
    for name, parts in weights:
        ends = [parts[0].reshape(-1)[0].item(), parts[-1].reshape(-1)[-1].item()]
        d.put("w." + name, ends)

    # Greedy continuation of the prompt.
    seq = list(ids)
    with torch.no_grad():
        for _ in range(GREEDY_NEW_TOKENS):
            out = model(torch.tensor([seq], dtype=torch.long))
            seq.append(int(out[0, -1].argmax()))
    d.put("greedy", seq, "int32")
    with open(os.path.join(opt.out, "greedy.txt"), "w") as f:
        f.write(sp.decode(seq) + "\n")

    # Tokenizer cases: BOS, then the ids of the text. No EOS.
    with open(os.path.join(opt.out, "tok_cases.txt"), "w") as f:
        for text in TOK_CASES:
            case = [sp.bos_id()] + sp.encode(text)
            f.write(text + "\t" + " ".join(str(x) for x in case) + "\n")

    d.close()
    print(f"prompt: {PROMPT!r} -> {T} tokens: {ids}")
    print(f"greedy: {sp.decode(seq)!r}")
    print(f"wrote {len(d.lines)} tensors to {opt.out}")


if __name__ == "__main__":
    main()
