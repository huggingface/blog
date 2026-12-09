---
title: "Running transformers serve for local code completion on Apple Silicon"
thumbnail: /blog/assets/transformers-serve-apple-silicon/thumbnail.png
authors:
- user: tarekziade
---

# Running transformers serve for local code completion on Apple Silicon

XXX I've discovered MetalConfig after this, so currently re-doing that part

*An int8 weight-only Metal path brings `transformers serve` within ~1.2x of llama.cpp for single-user code completion on Apple Silicon, at matched precision.*

I use a small code model for fill-in-the-middle completion in neovim. It ran behind Ollama
for a while, then I moved it to a `llama-server` launchd service, which is fast and light
and uses the Metal backend without much fuss. The model is JetBrains' Mellum-4b-base,
quantized to Q8_0 as a GGUF file.

Transformers ships its own inference server, `transformers serve`, and I spend enough time
in that codebase that I wanted to know what it would cost me to run it instead. Same
machine, same model, same editor workload. This is what I found over a few days of poking
at it. It's one model on one machine at batch size one, an Apple Silicon Mac, 32 GB
unified memory, MPS backend, so treat the numbers as a case study, not a benchmark.

## What is a FIM model

Fill-in-the-middle is completion with context on both sides of the cursor. A plain language
model continues from a prefix, but in an editor the cursor usually sits in the middle of a
file, with code before and after it, and the useful completion is the span that goes between
them. FIM models are trained for that: a document is split into prefix, middle, and suffix,
the middle is moved to the end behind sentinel tokens, and the model learns to reconstruct it
from the surrounding code. At inference you pass the prefix and suffix wrapped in those tokens
— `<fim_prefix>`, `<fim_suffix>`, `<fim_middle>` for Mellum — and it generates the middle.
Mellum-4b-base is FIM-native, which is why I use it.

A few years ago I used Codeium for this, as hosted autocomplete in the editor. Running it
locally is a more recent change.

## Benchmark setup

Both servers speak the OpenAI HTTP API, so I wrote a small client that drives
`POST /v1/completions` with streaming and records latency and tokens per second. It runs
against both unchanged. The workload is a few FIM prompts, 128 max new tokens, greedy. My use
case is one local user in an editor, a single request at a time, so I only looked at
single-request latency and throughput; multi-request features like continuous batching don't
matter for this, and I left them aside.

Same Q8_0 GGUF through both:

| server | precision | decode tok/s | TTFT | weights in RAM | load peak |
|---|---|---|---|---|---|
| llama-server | Q8_0 | 31.0 | 58 ms | ~4.9 GB | — |
| transformers serve | fp16 | 15.1 | 158 ms | ~7.5 GB | ~18 GB |

(Weights in RAM is resident weight memory; load peak is `phys_footprint` during load.
llama-server mmaps rather than materializing weights, so it has no load spike; the metrics and
tools are explained in the next section.)

The precision column matters. `transformers serve` reads the GGUF but dequantizes it to
fp16 on load; it has no 8-bit runtime on Metal (`bitsandbytes` has no Metal/MPS backend). The
gap is then partly precision, partly engine, and the precision part I could change.

Configuration for everything below: Apple M5, 32 GB, macOS 26.5.1; PyTorch 2.15.0,
Transformers 5.27.0.dev0, kernels 0.19.1, gguf 0.19.0; llama.cpp 0.9.0 (b12110) with
`-c 2048 -ngl 99 -fa on`; model `JetBrains/Mellum-4b-base` as a Q8_0 GGUF. The benchmark
client and the memory/profile scripts are in the repo accompanying this post; served numbers
are single-request `/v1/completions`, p50 over 16 requests after 2 warmup, and the `stop`
field is omitted (see below). Numbers are from one session; expect a few percent of
run-to-run and session-to-session variation on this machine.

## Measuring memory on macOS

I looked at memory first, and spent longer than expected just getting a comparable number.

`ps` RSS said llama-server used about 4.9 GB, which looked right, and `transformers serve`
about 0.3 GB, which is nonsense for a loaded model. llama.cpp mmaps its weights, so they
show up as resident file-backed pages; Transformers puts them in anonymous and MPS
allocations that RSS doesn't count the same way. macOS `phys_footprint` flips the bias:
Transformers showed ~12.3 GB, but llama-server's mmapped weights are mostly absent from it
because it excludes clean file-backed pages. Forcing llama-server resident with
`--load-mode mlock` brought its `phys_footprint` up to match its RSS at ~4.9 GB.

So three numbers disagree by gigabytes on this platform: `ps` RSS, `phys_footprint`, and the
torch allocator's own `current_allocated_memory` / `driver_allocated_memory`.

## Profiling the fp16 decode path

Running `model.generate()` directly matched the HTTP throughput, so the serving loop wasn't
the cost. Prefill of the 34-token prompt was ~112 ms; steady-state decode was ~73 ms/token.
The fp16 matmul weights are ~7 GB, and at batch one each is read once per token (the
token-embedding table is gathered, not fully read), so ~7 GB over 73 ms is ~100 GB/s,
counting matmul weights only and ignoring activations and KV-cache reads. That's inferred
rather than measured, but it points at decode being limited by moving weights. If that's
right, the thing to reduce is bytes per weight.

Before chasing that I tried the knobs already there, mostly to rule them out.

`--continuous-batching` tries to pull a Metal flash-attention kernel from the Hub, and it
died with `ImportError: cannot import name 'BaseHTTPResponse' from 'urllib3'`. Nothing to do
with Metal: `kernels` verifies signatures through `sigstore` → `python-tuf`, which imports
`BaseHTTPResponse`, a urllib3 2.x symbol. The installed urllib3 was 1.26, held there by
Transformers' own `dev`/`quality`/`testing` extras. Bumping it let the kernel load, at which
point it reported no block-table support and fell back to a varlen path — some gain on
four-stream aggregate throughput, nothing for single-stream, which is what I cared about.

`--compile` recompiled per shape (several seconds each) and moved single-stream fp16 only
within noise. `--dtype float32` ran the machine out of memory during load — the
fp32 weights are ~16 GB and it got OOM-killed mid-materialization after a few GB of swap.
That's when I wrote a small memory watchdog that kills the server if its footprint crosses a
threshold, and left it running for the rest of the work.

None of these closed the precision gap, so I went looking for an 8-bit matmul that runs on
Metal.

## An int8 Metal kernel on the Hub

PyTorch 2.15 has `torch.mps.compile_shader`, so writing a Metal kernel was an option. But I
checked the Hub first, and [`kernels-community/mlx-quantization-metal-kernels`](https://huggingface.co/kernels-community/mlx-quantization-metal-kernels)
already has affine int4/int8 (and mxfp4) quantized-matmul kernels with a torch 2.15 build:

```python
from kernels import get_kernel
km = get_kernel("kernels-community/mlx-quantization-metal-kernels", version=2)
wq, scales, biases = km.quantize(weight, group_size, bits)   # bits=8
```

Q8_0 and this kernel's format differ: Q8_0 stores 8-bit weights in blocks of 32 with one fp16
scale per block and no zero-point, the MLX kernel does affine quantization with a scale and
zero-point per group. `km.quantize` repacks the dequantized weights into the MLX layout, so
using it means a requantization step. I microbenchmarked its int8 matmul against fp16 for this
model's shapes, batch one, group size 64:

| matmul | fp16 | int8 | speedup | max abs err |
|---|---|---|---|---|
| qkv/o 3072×3072 | 0.215 ms | 0.075 ms | 2.9× | 0.025 |
| gate/up 8256×3072 | 0.411 ms | 0.252 ms | 1.6× | 0.024 |
| down 3072×8256 | 0.404 ms | 0.249 ms | 1.6× | 0.031 |
| lm_head 98304×3072 | 4.81 ms | 2.63 ms | 1.8× | 0.028 |

(Error is the affine format's quantization error against fp16, a different quantity from the
native kernel's numerical error later; absolute ms vary ~10% run-to-run, so don't compare the
two tables cell by cell.)

Faster everywhere, and good enough to wire in rather than write my own.

## Swapping in quantized linears

I wrote an `nn.Linear` replacement that quantizes its weight once and calls the kernel in
`forward` (simplified; bias handling omitted):

```python
def forward(self, x):
    orig = x.shape
    x2 = x.reshape(-1, self.in_features).to(torch.float16)
    y = km.quantized_matmul(
        x2, self.wq, self.scales, self.biases,
        transpose=True, group_size=self.group_size, bits=self.bits,
    )
    y = y.reshape(*orig[:-1], self.out_features)
    return y.to(x.dtype)
```

Then I walked the model and swapped every eligible linear — 211 of them, since the group size
divides every input dimension. Whole-model `generate()` (offline, median of
five runs) went from 14.4 tok/s at fp16 to 24.8 with the int8 linears, and greedy output was
token-identical to fp16 across four FIM prompts — a consistency check on short outputs, not a
quality claim. Through the serve flag, single-stream came out around 26 tok/s.

Back to memory. The int8 server's `phys_footprint` was ~8–9 GB, better than fp16's ~12 GB but
higher than 8-bit weights should need, and I nearly started building a loader to chase it. The
torch allocator says 4.27 GB (4.24 GB in parameters and buffers) against 7.54 GB at fp16, both
reproducible. The extra `phys_footprint` is MPS driver allocations (`driver_allocated_memory`
~5.4–6.8 GB) and process overhead, not the GGUF mmap, which is released after load and
excluded from `phys_footprint` anyway — llama-server reports 1.46 GB while a 4.3 GB GGUF is
mapped. By the allocator the int8 weights land near llama-server's ~4.9 GB of resident
weights, measured differently.

## The fp16 load spike

Steady state was fine; loading wasn't. `load_gguf_checkpoint` dequantizes every tensor into
a full fp16 state dict, then copies it into the model, so both exist at once. Load peaked
around 18 GB by `phys_footprint` — the same spike the float32 attempt had turned into an OOM.
Converting after load can't help, because the spike is inside `from_pretrained` before my
code runs.

So I replaced the load path. Build the model on `meta`, where the parameters exist as meta
tensors with no allocated storage, then read the GGUF one tensor at a time and place each one
before moving on (lightly simplified; MoE handling and some guards elided):

```python
with init_empty_weights():
    model = AutoModelForCausalLM.from_config(config)      # params are meta tensors: no storage

for tensor in reader.tensors:
    weights = dequantize(tensor.data, tensor.tensor_type)        # numpy fp32
    result = processor.process(weights=weights, name=tensor.name,
                               tensor_key_mapping=name_map, parsed_parameters=None)  # un-permutes q/k
    weights, gname = result.weights, result.name
    if gname is None or gname not in name_map:
        continue
    hf_name = name_map[gname]                                    # e.g. ...self_attn.q_proj.weight
    mod_name, _, attr = hf_name.rpartition(".")                  # "...q_proj", "weight"
    module = model.get_submodule(mod_name)
    w = torch.from_numpy(np.copy(weights)).to(dtype)
    if isinstance(module, nn.Linear) and module.in_features % group_size == 0:
        parent_name, _, child = mod_name.rpartition(".")
        shim = type("W", (), {"weight": w.to(device), "bias": None})()
        setattr(model.get_submodule(parent_name), child, MlxQuantLinear(shim, group_size, bits))
    else:
        module._parameters[attr] = nn.Parameter(w.to(device))

model.to(device)   # from_config put buffers (rotary inv_freq) on CPU; move them to the GPU
```

The `processor.process` call matters: for llama models it un-permutes the Q and K
projections, and skipping it corrupts attention. `from_config` pre-materializes a couple of
buffers — the rotary `inv_freq` and `original_inv_freq` — and the output embeddings aren't
tied, so I assumed the weights were the only thing to place. That was wrong (the
`model.to(device)` above is the fix), and it took the profiler to notice.

Load peak, as `phys_footprint` during load, dropped to ~10 GB for the streaming path against
~18 GB for a plain fp16 load. Convert-after-load is worse than either, ~20 GB, because it
holds the full fp16 model while building the int8 copy. But the streaming path decoded about
12% slower than convert-after-load in `generate()` (21.9 versus 24.8 tok/s), reproducibly,
which shouldn't happen when the weights are identical.

![Three GGUF loading paths and their peak macOS phys_footprint during loading (measured peak, single run): standard loading peaks ~18 GB and produces an FP16 model; convert-after-load peaks ~20 GB and streaming ~10 GB, both producing the INT8 model.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/transformers-serve-apple-silicon/loading-paths.svg)

## Profiling the int8 decode gap

To find the 12% I profiled the streaming decode with `torch.profiler`. The step showed the
CPU busy for essentially the whole ~40 ms — summed self-CPU time close to wall time — with
one operator dominating: `aten::copy_` and `aten::_to_copy` at about 94% of self-CPU, while
the quantized-matmul kernel op was ~2.3 µs per call. (These are PyTorch operator invocations,
not Metal kernel launches, which the profiler doesn't surface on this backend.)

The obvious read was fp16↔fp32 casts around each matmul, since the MLX kernel computes in
float32. A microbenchmark supported it: for the 3072×3072 shape the matmul took 73.8 µs with
float32 activations versus 117.6 µs with float16. But float32 didn't help end to end —
float16 25.3 tok/s, float32 23.0, and ~0.9 GB more memory — because it also makes the
non-matmul work (norms, attention, residuals) heavier.

The culprit turned out to be the loader. It had left the rotary `inv_freq` buffers on the CPU,
so the rotary embedding ran there each decode step and the CPU blocked on it synchronously,
which the profiler charged to the copies around it. Adding `model.to(device)` at the end of the
loader moves those buffers onto the GPU. After that, streaming decode matches
convert-after-load (24.8 raw, ~26 served), and the same profile looks different: summed
self-CPU drops from ~38 ms to ~2.5 ms per token, `aten::copy_` falls to ~6%, and the top
self-CPU op is the kernel dispatch. The CPU is idle for the rest of the step, so it isn't the
bottleneck; the remaining time is off-CPU, which this profiler can't break down. The earlier
copy-cast reading was wrong — the copies were the symptom of a buffer on the wrong device.

That leaves the gap to llama-server, about 26 against 31 tok/s here, and I didn't establish
where it goes. I'm assuming GPU matmul time with the un-fused norms, attention and rotary that
llama.cpp fuses in Metal adding to it, but the CPU profiler can't confirm either part.
Dividing ~4 GB of int8 matmul-weight reads per token by the per-token times puts llama around
130 GB/s effective and this around 110 GB/s, derived rather than measured.

## Writing a Q8_0 Metal kernel

Separately, I wanted to see how hard a kernel that reads Q8_0 directly would be, since the
affine path means that requantization step, and `compile_shader` made it approachable.

A naive one-thread-per-row GEMV was correct but slower than the MLX kernel. A version with one
simdgroup per row — 32 lanes striding over the blocks, `char4`/`half4` loads, a `simd_sum`
reduction — reached parity (inner loop; kernel signature and setup omitted):

```c
for (uint b = lane; b < nb; b += 32) {                 // 32 lanes stride over K/32 blocks
    float d = (float)srow[b];
    device const char4* q4 = (device const char4*)(qrow + (b << 5));
    device const half4* x4 = (device const half4*)(x + (b << 5));
    float psum = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        char4 qc = q4[j]; half4 xc = x4[j];
        psum += (float)qc.x*(float)xc.x + (float)qc.y*(float)xc.y
              + (float)qc.z*(float)xc.z + (float)qc.w*(float)xc.w;
    }
    acc += d * psum;
}
acc = simd_sum(acc);
if (lane == 0) y[row] = acc;
```

| matmul | fp16 | naive | simd | MLX affine |
|---|---|---|---|---|
| qkv/o 3072×3072 | 0.247 | 0.120 | 0.069 | 0.069 |
| gate/up 8256×3072 | 0.473 | 0.311 | 0.216 | 0.217 |
| down 3072×8256 | 0.419 | 0.426 | 0.221 | 0.213 |
| lm_head 98304×3072 | 4.74 | 3.36 | 2.54 | 2.68 |

(ms/call, M=1, single run; all four columns from the same run, unlike the earlier table.)
Within ~10% of MLX on most shapes, a little faster on `lm_head`, error ~0.002 against a
Q8_0-dequantized reference — it computes Q8_0 directly rather than requantizing into the affine
format. I put it up as [`tarekziade/metal-q8_0-gemv`](https://huggingface.co/tarekziade/metal-q8_0-gemv),
MIT. It's GEMV-only; prefill falls back to a dequantized matmul, and I haven't wired it into
serving, so it has no end-to-end numbers.

## Summary of measurements

Same model and machine, this session; decode and TTFT are served (see the configuration
above). The memory columns measure different things and aren't interchangeable.

| path | decode tok/s | TTFT | current_allocated | load peak (phys_footprint) |
|---|---|---|---|---|
| llama-server, Q8_0 | 31.0 | 58 ms | — | — |
| transformers, fp16 | 15.1 | 158 ms | 7.54 GB | ~18 GB |
| transformers, int8 (streaming) | 26.3 | 155 ms | 4.27 GB | ~10 GB |

`current_allocated` is the torch MPS allocator (live weight tensors); it isn't meaningful for
llama-server, which mmaps rather than materializing weights, so its cells are blank. Its
resident weights are ~4.9 GB (`phys_footprint` with `--load-mode mlock`); without mlock
`phys_footprint` reports only 1.46 GB, since the mmapped weights are excluded. Load peak is
`phys_footprint` during load; convert-after-load reaches the same 4.27 GB steady but peaks
~20 GB.

## What I'd upstream, and what's left

A few pieces aren't specific to this model, int8, or Metal, and are worth proposing on their
own:

- **The streaming GGUF loader.** Loading currently holds the full fp16 dict and the model's
  copy at once; building on meta and placing tensors one at a time avoids that and would cut
  the GGUF load peak on any backend. A general version has to get buffer placement right (the
  rotary buffers above).
- **Empty `stop`.** `transformers serve` rejects `stop: []` instead of treating it as no stop
  the way the OpenAI API and llama.cpp do. Small fix; my client just omits the field.
- **The urllib3 pin** that breaks continuous batching's kernel loading on a fresh install is a
  packaging issue: relax the dev-extra `urllib3<2` pin. I'll take that one separately.

The int8-on-MPS runtime is the bigger, less settled question. A serve-only env flag is fine
for an experiment, but the right home is probably a quantizer backend so `--quantization`
gains an MPS int8 option that works outside serve. That's the draft PR
[huggingface/transformers#51932](https://github.com/huggingface/transformers/pull/51932),
opened as a discussion.

Still open: there's a noticeable gap to llama-server, and here it's more in time to first
token (155 ms against 58 ms) than in decode (26 against 31 tok/s). I want to look at that with
a proper Metal trace, which the CPU profiler can't give me, and to try the native Q8_0 kernel
in the serving path. Correctness is also still greedy-only, on a handful of FIM prompts.

For code completion in neovim, the int8 implementation is now fast enough and uses little
enough memory that I could consider switching from `llama-server` to `transformers serve`.
