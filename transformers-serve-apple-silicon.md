---
title: "Running transformers serve for local code completion on Apple Silicon"
thumbnail: /blog/assets/transformers-serve-apple-silicon/thumbnail.png
authors:
- user: tarekziade
---

# Running transformers serve for local code completion on Apple Silicon

*Transformers already ships an int8 quantizer for Apple Silicon (`MetalConfig`). I found
that out after reimplementing most of it. Here's the benchmark, the parts that are still
rough, and what I learned about measuring any of it.*

I use a small code model for fill-in-the-middle completion in neovim. It ran behind Ollama
for a while, then I moved it to a `llama-server` launchd service, which is fast and light
and uses the Metal backend without much fuss. The model is JetBrains' Mellum-4b-base,
quantized to Q8_0 as a GGUF file.

Transformers ships its own inference server, `transformers serve`, and I spend enough time
in that codebase that I wanted to know what it would cost me to run it instead. Same machine,
same model, same editor workload. This is what I found over a few days of poking at it. It's
one model on one machine at batch size one, an Apple Silicon Mac, 32 GB unified memory, MPS
backend, so treat the numbers as a case study, not a benchmark.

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

The precision column matters. `transformers serve` reads the GGUF but dequantizes it to fp16
on load. Its `--quantization` flag only offers bitsandbytes (`bnb-4bit` / `bnb-8bit`), which
has no Metal backend, so out of the box the server runs the GGUF in fp16. That is 8-bit
llama.cpp against fp16 Transformers, and the gap is partly precision, partly engine. The
precision part is the one I could change — and, as it turned out, the one Transformers already
changes for you, through a quantizer the serve CLI just doesn't expose. More on that below;
first, where the time and memory go.

Configuration for everything below: Apple M5, 32 GB, macOS 26.5.1; PyTorch 2.15.0,
Transformers 5.27.0.dev0, kernels 0.19.1, gguf 0.19.0; llama.cpp 0.9.0 (b12110) with
`-c 2048 -ngl 99 -fa on`; model `JetBrains/Mellum-4b-base` (bf16, and its Q8_0 GGUF). Served
numbers are single-request `/v1/completions`, p50 over 16 requests after 2 warmup, `stop`
omitted. Numbers are from one session; expect a few percent of variation on this machine.

## Measuring memory on macOS

I looked at memory first, and spent longer than expected just getting a comparable number.

`ps` RSS said llama-server used about 4.9 GB, which looked right, and `transformers serve`
about 0.3 GB, which is nonsense for a loaded model. llama.cpp mmaps its weights, so they show
up as resident file-backed pages; Transformers puts them in anonymous and MPS allocations that
RSS doesn't count the same way. macOS `phys_footprint` flips the bias: Transformers showed
~12.3 GB, but llama-server's mmapped weights are mostly absent from it because it excludes
clean file-backed pages. Forcing llama-server resident with `--load-mode mlock` brought its
`phys_footprint` up to match its RSS at ~4.9 GB.

So three numbers disagree by gigabytes on this platform: `ps` RSS, `phys_footprint`, and the
torch allocator's own `current_allocated_memory` / `driver_allocated_memory`. I use the torch
allocator for Transformers weights and `phys_footprint` (with mlock) for llama-server, and
keep them labeled.

## Profiling the fp16 decode path

Running `model.generate()` directly matched the HTTP throughput, so the serving loop wasn't
the cost. Prefill of the 34-token prompt was ~112 ms; steady-state decode was ~73 ms/token.
The fp16 matmul weights are ~7 GB, and at batch one each is read once per token (the
token-embedding table is gathered, not fully read), so ~7 GB over 73 ms is ~100 GB/s, counting
matmul weights only and ignoring activations and KV-cache reads. That's inferred rather than
measured, but it points at decode being limited by moving weights. If that's right, the thing
to reduce is bytes per weight.

Before chasing that I tried the knobs already there, mostly to rule them out.

`--continuous-batching` tries to pull a Metal flash-attention kernel from the Hub, and it died
with `ImportError: cannot import name 'BaseHTTPResponse' from 'urllib3'`. Nothing to do with
Metal: `kernels` verifies signatures through `sigstore` → `python-tuf`, which imports
`BaseHTTPResponse`, a urllib3 2.x symbol, while Transformers' own `dev`/`quality`/`testing`
extras pin urllib3 below 2. Bumping it let the kernel load, at which point it reported no
block-table support and did nothing for single-stream decode.

`--compile` moved single-stream fp16 only within noise. `--dtype float32` ran the machine out
of memory during load — the fp32 weights are ~16 GB and it got OOM-killed after a few GB of
swap. That's when I wrote a small memory watchdog that kills the server if its footprint
crosses a threshold, and left it running for the rest of the work.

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
zero-point per group. `km.quantize` repacks the dequantized weights into the MLX layout. I
microbenchmarked its int8 matmul against fp16 for this model's shapes, batch one, group size
64:

| matmul | fp16 | int8 | speedup |
|---|---|---|---|
| qkv/o 3072×3072 | 0.215 ms | 0.075 ms | 2.9× |
| gate/up 8256×3072 | 0.411 ms | 0.252 ms | 1.6× |
| down 3072×8256 | 0.404 ms | 0.249 ms | 1.6× |
| lm_head 98304×3072 | 4.81 ms | 2.63 ms | 1.8× |

Faster everywhere, enough to wire in.

## I reinvented MetalConfig

I wrote an `nn.Linear` replacement that quantizes its weight once and calls
`km.quantized_matmul` in `forward`, walked the model, and swapped every eligible linear — 211
of them. Whole-model `generate()` went from 14.4 tok/s at fp16 to 24.8 with the int8 linears,
and greedy output was token-identical to fp16 across four FIM prompts. Current-allocated weight
memory dropped from 7.5 GB to 4.3 GB.

Then I found that Transformers already does this. [`MetalConfig`](https://huggingface.co/docs/transformers/main/en/quantization/metal),
added in [PR #43934](https://github.com/huggingface/transformers/pull/43934) by Mohamed
Mekkouri, is a first-class quantizer (`quant_method="metal"`) that packs weights into `uint32`
with affine scales and biases and runs the forward through the **same** MLX kernel. Its
`MetalLinear.forward` calls `affine_qmm_t` from `kernels-community/mlx-quantization-metal-kernels`
— the op my hand-rolled layer called. It has been on `main` since February 2026, in the exact
checkout I was benchmarking. I just never looked past the serve CLI's `--help`.

The supported way to get what I built by hand is a few lines:

```python
from transformers import AutoModelForCausalLM, MetalConfig

model = AutoModelForCausalLM.from_pretrained(
    "JetBrains/Mellum-4b-base",
    quantization_config=MetalConfig(bits=8, group_size=64),
    device_map="mps",
)
```

Running this on Mellum, `MetalConfig` quantizes the bf16 checkpoint on load and the model comes
up at ~3.4 GB current-allocated (about half of fp16). Decode lands at ~22.5 tok/s with raw
`generate()`, close to the 24.8 I got by hand, and its greedy output matched fp16 exactly across
the four prompts — even though it quantizes from the bf16 weights rather than the Q8_0 GGUF. The
one catch: I had to point the kernel at a build that exists on torch 2.15 to get there (see the
rough edges below).

## Where it's still rough

The quantizer exists, but getting int8 served for this workload hit a few real edges:

- **`transformers serve` doesn't expose it.** The CLI's `--quantization` only accepts
  `bnb-4bit` / `bnb-8bit`. There's no `--quantization metal`, so the on-the-fly path I wanted
  isn't reachable from the server. A saved metal checkpoint (`save_pretrained`) carries its
  quant config and *should* load quantized through `from_pretrained`, which is what serve uses
  — so pre-quantizing and serving the checkpoint looks like the way in today. Exposing `metal`
  on the CLI is the obvious small fix.
- **It can't quantize a GGUF.** Passing `quantization_config` with `gguf_file` raises *"You
  cannot combine Quantization and loading a model from a GGUF file"*, and a GGUF-loaded model
  isn't serializable, so you can't dequantize-then-save either. You quantize from the original
  bf16 checkpoint, not from the GGUF most people have locally.
- **The kernel version is currently broken on torch 2.15.** `MetalConfig` pins the kernel at
  `version=1`, and that revision has no build variant for torch 2.15 on the Hub right now, so
  the forward raises *"Cannot find a build variant for this system."* My hand-rolled path used
  `version=2`, which has the build — that's why mine ran and the official one didn't.
- **The fp16 load spike.** Whichever path you take, quantizing on load first materializes the
  full-precision weights. `load_gguf_checkpoint` builds an fp16 state dict and copies it into
  the model, peaking around 18 GB by `phys_footprint`; quantizing after that peaks higher still.
  Building the model on `meta` and streaming the GGUF one tensor at a time — dequantize, place,
  move on — keeps the peak to ~10 GB without ever holding the full fp16 copy, which is
  independent of quantization and would help any backend.

![Three GGUF loading paths and their peak macOS phys_footprint during loading (measured peak, single run): standard loading peaks ~18 GB and produces an FP16 model; convert-after-load peaks ~20 GB and streaming ~10 GB, both producing the INT8 model.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/transformers-serve-apple-silicon/loading-paths.svg)

One aside from writing my own loader: it decoded ~12% slower than loading-then-converting, for
identical weights, because it left the rotary `inv_freq` buffers on the CPU — `from_config`
materializes them there and my tensor loop only touched weights. `model.to(device)` fixes it.
`MetalConfig` loads through `from_pretrained` and doesn't have this problem, but it's a good
reminder that "correct output" doesn't mean "correct device placement."

## Where the time-to-first-token goes

The bigger gap to llama-server is prefill, not decode: ~155 ms served against 58 ms. The first
suspect was the int8 kernel's prefill path. Decode is a matrix-vector product (M=1); prefill
multiplies the whole prompt at once (M = sequence length), and a kernel that's fine at M=1 can
fall over at M>1. So I microbenchmarked the MLX `quantized_matmul` on Mellum's real Linear
shapes across M, as GFLOP/s:

| shape | M=1 | M=64 | M=512 |
|---|---|---|---|
| attn q/o 3072×3072 | 125 | 3092 | 12988 |
| mlp gate/up 3072×8256 | 248 | 9678 | 13489 |
| lm_head 3072×32768 | 230 | 10266 | 13672 |

It's the opposite of a problem. Throughput scales almost linearly with M and plateaus near
13–14 TFLOP/s — the kernel reads each weight once and reuses it across rows, so prefill is where
it's *most* efficient. At M=1 it's bandwidth-bound at ~66–132 GB/s, which is the decode regime.
The quant matmul isn't the prefill cost.

So I timed the raw prefill forward itself, warm, at a few lengths:

| seq | warm TTFT | tok/s |
|---|---|---|
| 8 | 49.9 ms | 160 |
| 32 | 74.1 ms | 432 |
| 128 | 111.9 ms | 1144 |
| 512 | 389.7 ms | 1314 |

A least-squares fit over the short lengths FIM actually uses is `TTFT ≈ 52 ms + 0.48 ms/token`
(the fixed part is per-forward dispatch — hundreds of small Metal launches per pass). At a real
FIM prompt the warm forward is roughly 50–90 ms depending on the run; a 34-token prompt measured
92 ms here. That's the same order as llama's 58 ms, and the difference is the forward itself, not
anything around it.

Two things confirmed that. First, a cold start: the first prefill is 459 ms against ~92 ms warm,
so **~390 ms of one-time Metal kernel compilation** was landing on the first completion. So I
added a startup warm-up — one throwaway prefill+decode when the model loads — and it moves that
cost off the user path: the server logs a 448 ms warm-up at load, the first request then comes
back in 165 ms instead of ~550, and steady-state settles at ~96 ms. Second, I profiled the
served path to find the tokenize/schedule/detokenize/HTTP/sampling overhead I'd assumed sat
between the forward and the wire — and it barely exists: steady-state served TTFT (~96 ms) is
within a few ms of the raw forward (~92 ms), measured back to back. The earlier ~155 ms served
number was the cold compile, not a server tax. The whole TTFT budget is the model forward.

So the honest gap to llama-server is in the forward: ~92 ms against 58 ms at this prompt length,
which the microbench pins on eager per-op dispatch rather than the quant matmul. Closing it means
fewer, fused Metal launches per pass — torch.compile or a graph — not a better int8 kernel.

I wanted a Metal GPU trace to confirm the dispatch picture per kernel. `torch.mps.profiler.
metal_capture` exists, but on a Command-Line-Tools box the capture layer isn't even inserted
("Capture layer is not inserted") — a plain CLI python lacks the debug entitlement. Codesigning
a copy of the interpreter with `get-task-allow` plus the dyld-environment entitlements and
force-inserting the system `GPUToolsCapture` dylib does flip `is_metal_capture_enabled()` to
True, but then `MTLCaptureManager.supportsDestination(.gpuTraceDocument)` is False: writing the
`.gputrace` file needs full Xcode, not just the Command Line Tools. The numbers above settle the
question without it.

## A Q8_0 Metal kernel, as a side experiment

The MLX kernel requantizes GGUF weights into its affine layout. I wanted to see how hard a
kernel that reads Q8_0 directly would be, since `compile_shader` made it approachable. A naive
one-thread-per-row GEMV was correct but slower than MLX. A version with one simdgroup per row,
`char4`/`half4` loads and a `simd_sum` reduction reached parity:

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

Within ~10% of MLX on most shapes, a little faster on `lm_head`, and exact for Q8_0 rather than
requantized. It's at [`tarekziade/metal-q8_0-gemv`](https://huggingface.co/tarekziade/metal-q8_0-gemv),
MIT, GEMV-only, not wired into anything. It would only matter if a loader wanted to feed GGUF
Q8_0 blocks straight to the GPU without the fp16 round-trip.

## Summary of measurements

Same model and machine, this session.

| path | decode tok/s | weight memory |
|---|---|---|
| llama-server, Q8_0 | 31.0 (served) | ~4.9 GB |
| transformers, fp16 | 15.1 (served) | 7.5 GB |
| transformers, int8 — `MetalConfig(bits=8)` | 22.5 (raw gen) | 3.4 GB |
| transformers, int8 — hand-rolled MLX | 24.8 raw / 26.3 served | 4.3 GB |

llama-server and fp16 are served p50; the int8 rows are raw `generate()`, because the serve CLI
can't load `MetalConfig` yet (above). Served p50 runs a few percent above raw generate since it
excludes prefill, so the hand-rolled served/raw pair (26.3 / 24.8) brackets what a served
`MetalConfig` would do. Weight memory is torch `current_allocated` for Transformers and
`phys_footprint` with mlock for llama-server; they come from different tools.

## What I'd upstream, and what's left

- **Expose `metal` in `transformers serve`.** The quantizer exists; the CLI just needs a
  `--quantization metal` path (and probably a group-size option).
- **Fix the kernel version pin.** `MetalConfig` at `version=1` has no torch-2.15 build on the
  Hub; bumping it (or publishing the build) unbreaks the official path.
- **A streaming GGUF loader.** Independent of quantization — building on `meta` and placing
  tensors one at a time halves the load peak on any backend. A general version has to get buffer
  placement right (the rotary buffers above).
- **An empty `stop`** is rejected by `transformers serve` instead of treated as no stop; small
  fix.

Still open: the decode gap, and — having now looked at prefill — a TTFT gap that is the model
forward itself (~92 ms against llama's 58 ms at this prompt length), not the server around it:
profiling the served path showed steady-state TTFT within a few ms of the raw forward, and a
startup warm-up moved the ~390 ms one-time kernel compile off the first request. Closing the
forward gap is a fusion / graph-capture problem, not a quantization one. Correctness is still
greedy-only, on a handful of FIM prompts.

For code completion in neovim, int8 on Metal — whether through `MetalConfig` once the kernel
build lands, or the hand-rolled path today — is fast enough and light enough that I'd consider
running `transformers serve` for it.
