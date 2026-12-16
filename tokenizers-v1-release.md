---
title: "tokenizers v1.0.0: Faster. Correct. Everywhere."
thumbnail: /blog/assets/tokenizers-v1-release/thumbnail.gif
authors:
- user: sbrandeis
- user: ArthurZ
- user: mcpotato
- user: lysandre
---

# tokenizers v1.0.0: Faster. Correct. Everywhere.

<img class="w-full border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/header.gif" alt="The title tokenizers v1.0.0 cut into its Llama 3 tokens, glitching between the text, the token ids and the token strings">

> [!TIP]
> This post looks best in dark mode: switch the theme at the bottom of the page.

Three months after the first release candidate, we're excited to announce we have released version `1.0.0` of the tokenizers library: **up to 50× faster than 0.23**, with the same token ids in 99.99% of encodes.

Our pledge: making huggingface tokenizers the open reference for tokenization, fast enough for production and most flexible for research. We are committed to pushing the boundaries of performance for both inference and training of tokenizers. 

This release is the materialization of a year of innovation and improvement in the tokenization ecosystem, done in the open alongside the projects that empowered the field. 

## Quick start

Get started in [Python](https://huggingface.co/docs/tokenizers/main/en/getting-started/python), [Rust](https://huggingface.co/docs/tokenizers/main/en/getting-started/rust) or [JavaScript](https://huggingface.co/docs/tokenizers/main/en/getting-started/javascript). Upgrading from 0.x? See the [migration guide](https://huggingface.co/docs/tokenizers/main/en/migration).

## Faster: a year of improving tokenizers performance

2026 has seen an epic push towards making open-source tokenizers fast and efficient.
Inspired by each other, the whole ecosystem got better and faster.

<div class="block dark:hidden"><iframe src="https://tokenizers-community-tokenizers-throughput-race.static.hf.space/?theme=light" title="Encode throughput of open-source tokenizer libraries by release date" width="100%" height="560" frameborder="0" loading="lazy"></iframe></div>
<div class="hidden dark:block"><iframe src="https://tokenizers-community-tokenizers-throughput-race.static.hf.space/?theme=dark" title="Encode throughput of open-source tokenizer libraries by release date" width="100%" height="560" frameborder="0" loading="lazy"></iframe></div>

*Figure 1: Single-thread encode throughput of each library's releases, by release date. [Code and command](https://huggingface.co/spaces/tokenizers-community/tokenizers-v1-benchmarks/blob/main/README.md#figure-1-throughput-of-each-librarys-releases), [results](https://huggingface.co/datasets/tokenizers-community/tokenizers-v1-benchmarks/tree/main/race).*

With the v1.0.0 release, huggingface tokenizers got up to 50x faster than the previous stable release (0.23). [Dive into the details](#technical-deep-dive) at the end of this post.

We drew inspiration from others' work:
- our SIMD pre-tokenizer follows [Parabix](https://doi.org/10.1109/HPCA.2012.6169041) (Cameron et al.) and [Interleaved Bitstream Execution for Multi-Pattern Regex Matching on GPUs](https://doi.org/10.1145/3725843.3756052) (MICRO'25) ([source](https://github.com/huggingface/tokenizers/blob/b592ad5138fef59e3353fd4ead7be5cf16768bf9/tokenizers/bitcannon/mask_splitter_spec.md?plain=1#L8-L11));
- our word cache borrows from [Swiss Tables](https://abseil.io/about/design/swisstables) and [gigatoken](https://github.com/marcelroed/gigatoken)'s pre-token cache ([source](https://github.com/huggingface/tokenizers/blob/b592ad5138fef59e3353fd4ead7be5cf16768bf9/tokenizers/tk-encode/src/utils/word_cache.rs#L40-L52));
- our vocabulary lookups use [PtrHash](https://github.com/RagnarGrootKoerkamp/PtrHash) perfect hashing ([source](https://github.com/huggingface/tokenizers/blob/b592ad5138fef59e3353fd4ead7be5cf16768bf9/tokenizers/tk-encode/src/utils/perfect_hash.rs#L10)).

[fastokens](https://github.com/crusoecloud/fastokens) and [tokie](https://github.com/feyninc/tokie) in turn build on code and ideas from tokenizers ([1](https://github.com/crusoecloud/fastokens/blob/2d64ec1a0e34c9f181f4cb4fb77116d593cfc85f/README.md?plain=1#L82), [2](https://github.com/feyninc/tokie/blob/f2de9b80dba5e43aa449d51ad5bd006cac85ac61/README.md?plain=1#L296)).

This is how open source moves the whole field forward.

## Correct

`tokenizers` was first released in [December 2019](https://github.com/huggingface/tokenizers/releases/tag/v0.0.3), already 7 years ago! Since then, maintainers took extra care to preserve behavior from version to version, effectively making `tokenizers` **the reference for how a given text is tokenized**.

We took the opportunity of the v1 release to ship some pragmatic modernization, which changes ids in a few deliberate places: **newer Unicode tables**, and **matching 0.22 where 0.23 had regressed**. To make sure upgrading to v1 does not silently degrade your model's quality, we ran a thorough parity survey against 0.23.

We took every distinct tokenizer among the 50,000 most downloaded models on the Hub (3,611 tokenizers, 1.4 billion monthly downloads) and compared v1 against 0.23.3:

- the 143 most used, covering 90% of tokenizer downloads, on 4 million FineWeb and FineWeb 2 documents in 1,914 languages;
- every tokenizer with a chat template (about 1,500) on 120,677 chat and agent conversations;
- all 3,611 on a 64,000-document sample plus Unicode edge cases.

<div class="block dark:hidden"><iframe src="https://tokenizers-community-tokenizers-v1-parity.static.hf.space/?theme=light" title="Token ids of tokenizers v1 compared with 0.23, by language and by chat and agent trace source" width="100%" height="560" frameborder="0" loading="lazy"></iframe></div>
<div class="hidden dark:block"><iframe src="https://tokenizers-community-tokenizers-v1-parity.static.hf.space/?theme=dark" title="Token ids of tokenizers v1 compared with 0.23, by language and by chat and agent trace source" width="100%" height="560" frameborder="0" loading="lazy"></iframe></div>

*Figure 2: Share of encodes where tokenizers v1 gives the same ids as 0.23.3. [Code](https://huggingface.co/spaces/tokenizers-community/tokenizers-parity), [results](https://huggingface.co/datasets/tokenizers-community/tokenizers-parity-results).*

**v1 gives exactly the same ids as 0.23 in 99.99% of encodes** (one encode is one document through one tokenizer), on FineWeb and on the conversations alike.

The differences are concentrated in rare scripts only on BERT-style tokenizers: Newa, Cree and Canadian Syllabics, Telugu, Tamil, Balinese, Thai, Kannada, Linear A, Braille, Myanmar and Hebrew. They come from punctuation and Unicode tables which were updated in v1, and are tracked in [#2728](https://github.com/huggingface/tokenizers/issues/2728), [#2729](https://github.com/huggingface/tokenizers/issues/2729) and [#2730](https://github.com/huggingface/tokenizers/issues/2730).  

The data and code to reproduce this are in [the appendix](#parity-check).

## Everywhere

### On every device

`tokenizers` should run everywhere your model does. 
v1 includes WebAssembly bindings and reduces the library size and memory use, to make it easier to run `tokenizers` in the browser and on edge devices.

The demo below runs entirely in your browser, with tokenizers compiled to WebAssembly. Give it a spin with any tokenizer from the Hub and your own text!

<div class="hidden dark:block"><iframe src="https://tokenizers-community-tokenizers-wasm-embed.static.hf.space?theme=dark" title="tokenizers running in your browser with WebAssembly: pick a Hub tokenizer and encode any text" width="100%" height="560" frameborder="0" loading="lazy"></iframe></div>
<div class="block dark:hidden"><iframe src="https://tokenizers-community-tokenizers-wasm-embed.static.hf.space?theme=light" title="tokenizers running in your browser with WebAssembly: pick a Hub tokenizer and encode any text" width="100%" height="560" frameborder="0" loading="lazy"></iframe></div>

Beyond this demo, `tokenizers` ships precompiled for every major target:
- **Python** wheels, precompiled for Linux, macOS and Windows and all major hardware architectures, 16 platforms overall.
- **Node.js** bindings ([`tokenizers`](https://www.npmjs.com/package/tokenizers) on npm) for servers, on Linux, macOS, Windows and Android;
- **new: WebAssembly** bindings ([`tokenizers-wasm`](https://www.npmjs.com/package/tokenizers-wasm) on npm) for browsers and edge runtimes, under 2 MB unpacked.

### Smaller footprint

On phones and edge devices, every megabyte counts. v1 lets each use case build only the features it needs, and stores its vocabulary in a compact [perfect-hash table](#technical-deep-dive):

- **2.1× smaller** native library in the Python wheel on Linux and macOS (1.7× on Windows, 5× on musl);
- **2.7× less memory** in the Rust API: Llama 3's tokenizer keeps 9.8 MiB, down from 27.1 MiB in 0.23.

### In every language

We take extra care about making tokenizers faster on all Unicode scripts, covering most of humanity's written languages. 

<img class="block dark:hidden w-full border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/speedup-by-language-light.webp" alt="Encode speedup of tokenizers 1.0 over 0.23.1, by language: 14 languages × 5 multilingual tokenizers (Llama 3, Qwen 2, DeepSeek V4, GLM-5.2/5.3, gpt-oss), from 4× to 51×">
<img class="hidden dark:block w-full border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/speedup-by-language-dark.webp" alt="Encode speedup of tokenizers 1.0 over 0.23.1, by language: 14 languages × 5 multilingual tokenizers (Llama 3, Qwen 2, DeepSeek V4, GLM-5.2/5.3, gpt-oss), from 4× to 51×">

*Figure 3: Single-thread encode speedup of tokenizers 1.0 over 0.23. [Code and command](https://huggingface.co/spaces/tokenizers-community/tokenizers-v1-benchmarks/blob/main/README.md#figure-3-speedup-by-language), [results](https://huggingface.co/datasets/tokenizers-community/tokenizers-v1-benchmarks/tree/main/languages).*

## What's next

This release is only a beginning. Here's what you should expect next:
- Improved training API: `1.0.0` does not expose a training API yet. We're reworking the training API to make it faster and more correct. Follow the backlog [on GitHub](https://github.com/huggingface/tokenizers/issues/2854).
- Missing features: Some features of 0.23 were not ported (windowing and token byte offsets for example). We have a roadmap [here](https://huggingface.co/docs/tokenizers/main/en/roadmap).
- Integration with transformers: 🤗 transformers still uses 0.23, because it relies on some of those missing features. We're adding what it needs so it can switch to v1: follow along in [#2528](https://github.com/huggingface/tokenizers/issues/2528).
- C bindings: load, encode and decode from any language that can call C.
- Speed: other libraries are still ahead on some benchmarks (see [Figure 1](#faster-a-year-of-improving-tokenizers-performance)). We intend to close that gap.

Come and contribute to pushing the open frontier further on [GitHub](https://github.com/huggingface/tokenizers)!

## Acknowledgements

This project would not be what it is without the community. Many thanks to all the contributors.

Special mention to the other open-source tokenization projects we learned from: [gigatoken](https://github.com/marcelroed/gigatoken), [fastokens](https://github.com/crusoecloud/fastokens), [tokie](https://github.com/feyninc/tokie), [tiktoken](https://github.com/openai/tiktoken) and [tiktoken-rs](https://github.com/zurawiki/tiktoken-rs), [kitoken](https://github.com/Systemcluster/kitoken), [wordchipper](https://github.com/zspacelabs/wordchipper), [ai-tokenizer](https://www.npmjs.com/package/ai-tokenizer) and [GitHub's rust-gems](https://github.com/github/rust-gems). 

Open-source is not a zero-sum game!

Building on the shoulders of giants: [PtrHash](https://github.com/RagnarGrootKoerkamp/PtrHash) for perfect hashing, [Parabix](https://doi.org/10.1109/HPCA.2012.6169041) and the [MICRO'25 interleaved bitstream paper](https://doi.org/10.1145/3725843.3756052) for SIMD parsing.

## Technical deep dive

In this section, we give more details about the optimizations behind the [up to 50× speedup](#faster-a-year-of-improving-tokenizers-performance) of `tokenizers` v1:

1. **SIMD pre-tokenization** (`bitcannon`) splits text into words without a regex engine.
2. **Compact vocabulary lookups**: perfect-hash tables for the vocabulary and the merges.
3. **Fast added-token matching**: a SIMD scan that skips text where no added token can start.
4. **Caching in front of the BPE merge**: words known to be a single token, or already seen, skip the BPE merges entirely.
5. **Faster BPE merges**: cheaper pair lookups, and the right merge algorithm for each word length.
6. **No allocations** on the hot path, thanks to reusable scratch buffers.
7. **Multi-threading**: how batches and long inputs are split across threads.

Here is how they stack up, from the input text to the token ids:

<img class="block dark:hidden border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/overview-light.webp" alt="Diagram: how the optimizations of tokenizers v1 stack up, from the input text to the token ids" />
<img class="hidden dark:block border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/overview-dark.webp" alt="Diagram: how the optimizations of tokenizers v1 stack up, from the input text to the token ids" />

*Figure 4: How the optimizations stack up. Each box is explained in one of the sections below.*

### 1. SIMD bitstreams (`bitcannon`) & dropping the Unicode dependency

Most tokenizers have a step called "pre-tokenization", where the input text is split into smaller words, easier and faster to process with tokenization algorithms. Pre-tokenization is traditionally expressed as a regular expression, or "regex": a small language for describing text patterns. Regexes are easy to write and very flexible, which gives model authors a lot of freedom in how they pre-tokenize text.

However, the programs that run these patterns, called "regex engines", are slow. They have to support everything the regex language can express, even when a pattern only uses a small part of it.

Most LLM tokenizers build on each other and reuse each other's pre-tokenization regex, meaning that generality is not needed in practice in tokenizers.

We replaced the regex engine with custom-made, SIMD splitters for the main families of tokenizers regex: the splitters cover the patterns of GPT-2, the Llama 3 family (`cl100k`), gpt-oss (`o200k`), Mistral's Tekken and Kimi K2.

While a regex engine reads the text one character at a time updating its state at each step, our pre-tokenizer, `bitcannon`, works on 64 bytes at a time instead:

1. **Classify.** A SIMD pass sorts every byte into a class: letter, space, punctuation, ...
2. **Build bitstreams.** Each class becomes a stream of bits, one bit per byte, so a single machine word covers 64 bytes.
3. **Apply the regex rules.** The splitting rules are written as boolean algebra on those streams (AND, NOT, shifts). Each instruction operates on 64 bytes at once, without branching on each character.
4. **Read the result.** The output is a single bitmap with a 1 wherever a new word starts.

The approach builds on [Parabix](https://doi.org/10.1109/HPCA.2012.6169041), which parses text with bitstreams, and on the [MICRO'25 paper on interleaved bitstream execution](https://doi.org/10.1145/3725843.3756052), which fuses all of a pattern's operations into one loop over the input instead of one pass per operation.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/simd-pipeline-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/simd-pipeline-light.mp4" aria-label="Animation: bitcannon tags each byte of a line, builds one bit row per class, and finds where tokens start"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/simd-pipeline-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/simd-pipeline-dark.mp4" aria-label="Animation: bitcannon tags each byte of a line, builds one bit row per class, and finds where tokens start"></video>

*Figure 5 (animated): `bitcannon` splitting a line of text into pre-tokens.*

#### Impact on runtime dependencies

To match `\p{L}` pattern (any letter) or `\p{N}` pattern (any number), a regex engine needs to know the Unicode class of every possible character. In v0.23, that knowledge came from the Oniguruma C library, plus `unicode-categories`, `regex-syntax` and `regex-automata`. Oniguruma also meant compiling C on every platform we ship to.

**`bitcannon` has zero runtime dependencies**:
- Offline, a small generator (`bitmap_gen`) queries Oniguruma once across all **1,114,112** Unicode 16 codepoints so classification is **byte-for-byte identical** to v0.23.
- It compresses those 1.1M codepoints into flat, cache-friendly lookup tables (`atom_tables.rs`) totaling just **35.5 KiB** (`36,388 B`) in `.rodata`.

Overall, the size of the pre-tokenization code in the compiled binary was reduced by a factor 13.

<img class="block dark:hidden border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/bloat-light.webp" alt="Size of the pre-tokenization code in 0.23.1 and v1 binaries" />
<img class="hidden dark:block border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/bloat-dark.webp" alt="Size of the pre-tokenization code in 0.23.1 and v1 binaries" />

*Figure 6: Binary size of the pre-tokenization component in the compiled library, v0.23.1 vs v1*

**PRs:** [#2150](https://github.com/huggingface/tokenizers/pull/2150) (SIMD UTF-8 classifier + `bitmap_gen`, drops `onig`) · [#2257](https://github.com/huggingface/tokenizers/pull/2257), [#2263](https://github.com/huggingface/tokenizers/pull/2263), [#2567](https://github.com/huggingface/tokenizers/pull/2567) (Tekken, literals, Kimi K2) · [#2434](https://github.com/huggingface/tokenizers/pull/2434), [#2650](https://github.com/huggingface/tokenizers/pull/2650) (`bitcannon` + RVV SIMD) · [#2472](https://github.com/huggingface/tokenizers/pull/2472) (drop `unicode-normalization-alignments`) · [#2558](https://github.com/huggingface/tokenizers/pull/2558) (Unicode 16 parity tables).

### 2. Compact vocabulary lookups: perfect hashing (`PtrHash`)

Tokenizers v1 stores the tokenizers' vocabulary in perfect hash tables.

A regular hash table has to deal with collisions: two keys land on the same slot, so the table keeps chains or probes the neighbours, and a lookup may touch several places in memory. A perfect hash function avoids this by being built for one fixed set of keys. Every key of the set gets its own slot, by construction. A lookup is: hash the key, compute the slot, read it. A minimal perfect hash goes further and uses no more slots than keys.

It fits the nature of vocabulary (finite, known in advance set of keys) and has nice properties for performance (local, compact).

Local: the lookup reads one 16-byte entry, a 64-bit key and the token id, instead of following pointers. Compact: for GPT-2 the index that finds the slot of a token takes 16 KB for 50,257 tokens, about 2.6 bits per token. We use [PtrHash](https://github.com/RagnarGrootKoerkamp/PtrHash) ([paper](https://arxiv.org/abs/2502.15539)) to build it. Our tables keep about 1% of empty slots, which makes lookups cheaper.

One catch: a perfect hash only promises anything for the keys it was built on. A word that is not in the vocabulary still lands on some slot. So the entry stores the full key, and a lookup ends with one comparison. Equal means hit, different means the word is not a token.

Short words skip the hashing work: a word of up to 7 bytes is packed into the 64-bit key itself, with its length in the top byte. The same structure holds the merge table of BPE and the added tokens.

<img class="block dark:hidden border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/perfect-hash-light.webp" alt="A lookup in the perfect hash table" />
<img class="hidden dark:block border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/perfect-hash-dark.webp" alt="A lookup in the perfect hash table" />

*Figure 7: Looking up four words in the GPT-2 vocabulary. The index is rebuilt at every load, so the slot numbers change from one run to the next. The token ids don't.*

In numbers, for Llama 3:
- **Tiny index:** the 128,000 base tokens need a **41.7 KiB** index (**2.67 bits per token**). Llama 3's 4 perfect hash tables (`393,846` keys in all) take **128.2 KiB** of index together.
- **One flat 16-byte entry:** `[ 8-byte key | 4-byte (31-bit id + 1 fold bit) | 4-byte padding ]`.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/vocab-store-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/vocab-store-light.mp4" aria-label="Looking up a word in the vocabulary: a short word is packed into a 64-bit key, PtrHash gives its slot, one comparison decides hit or miss"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/vocab-store-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/vocab-store-dark.mp4" aria-label="Looking up a word in the vocabulary: a short word is packed into a 64-bit key, PtrHash gives its slot, one comparison decides hit or miss"></video>

*Figure 8 (animated): Two lookups in GPT-2's vocabulary. PtrHash turns the word into a slot, and one comparison with the word kept there decides: ` the` is a hit, ` tokenizers` lands on the slot of ` rigid` and misses.*

<img class="block dark:hidden w-full border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/memory-light.webp" alt="Memory of a loaded Llama 3 tokenizer, Rust API: 27.11 MiB in 0.23.2, 9.81 MiB in v1.0.0-rc.6" />
<img class="hidden dark:block w-full border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/memory-dark.webp" alt="Memory of a loaded Llama 3 tokenizer, Rust API: 27.11 MiB in 0.23.2, 9.81 MiB in v1.0.0-rc.6" />

*Figure 9: Memory a loaded Llama 3 tokenizer keeps in the Rust API, 0.23.2 against v1.0.0-rc.6, with v1 split by component.*

**PRs:** [#2188](https://github.com/huggingface/tokenizers/pull/2188), [#2321](https://github.com/huggingface/tokenizers/pull/2321) (`BucketVocabStore` / `PtrHash`) · [#2613](https://github.com/huggingface/tokenizers/pull/2613) (single-pass vocab build) · [#2826](https://github.com/huggingface/tokenizers/pull/2826), [#2845](https://github.com/huggingface/tokenizers/pull/2845) (edge-case & alignment fixes).

### 3. Fast added-token matching: a SIMD first-byte scan

Added tokens are known at load time too. v0.23 compiled them into an Aho-Corasick automaton, which grew to tens of megabytes on models with thousands of added tokens.

Added tokens (like Llama 3's 256 special tokens `<|begin_of_text|>`, `<|eot_id|>`, `<|start_header_id|>`, ...) rarely appear in plain text, yet Aho-Corasick forced a state-machine transition on **every single byte** of input.

`BucketAddedVocab` groups added tokens **by their first byte**, one bucket per first byte that actually occurs:
- When the added tokens start with **several different bytes** (ModernBERT: `<` and `[`), a **SIMD nibble scan** (NEON on ARM64, SSSE3 on x86_64) goes across **16 bytes at a time**, rejecting chunks with no possible first byte in one instruction.
- When they all start with **the same byte**, there is a single bucket and no scan: for Llama 3, every special token starts with `'<'` (`0x3C`), so v1 searches the text for their shared start `<|` directly.
- Only when `'<'` appears does it jump to bucket `'<'` and verify candidate lengths (longest-first) in a tiny `PtrHash` store. Total memory for Llama 3's 256 added tokens: **18.7 KiB**.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/added-token-scan-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/added-token-scan-light.mp4" aria-label="Finding added tokens in a text: a first-byte table points to buckets of tokens, a 16-byte scan skips windows with no candidate, and a candidate is checked through the buckets and a hash store"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/added-token-scan-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/added-token-scan-dark.mp4" aria-label="Finding added tokens in a text: a first-byte table points to buckets of tokens, a 16-byte scan skips windows with no candidate, and a candidate is checked through the buckets and a hash store"></video>

*Figure 10 (animated): Finding ModernBERT's added tokens in Pride and Prejudice (`[SEP]` put in by hand). At load, a first-byte table points `<` and `[` to two buckets; each keeps the prefix its tokens share and, for the byte after it, the possible token lengths. The text is read 16 bytes at a time and windows with neither byte are skipped. A `[` is then walked through the structure: prefix, next byte `S`, length 5, and `[SEP]` is confirmed in the hash store, id 50282.*

**PRs:** [#2612](https://github.com/huggingface/tokenizers/pull/2612) (`BucketAddedVocab`) · [#2727](https://github.com/huggingface/tokenizers/pull/2727), [#2726](https://github.com/huggingface/tokenizers/pull/2726) (SSSE3 nibble scan) · [#2772](https://github.com/huggingface/tokenizers/pull/2772) (overlapping false start fix).

### 4. Caching in front of the BPE merge

BPE merges are expensive. Good news: you can skip them most of the time. In v1, three things stand between a pre-token and the merge loop, tried in this order: fold tables for whole tokens, fold tables for UTF-8 characters, and a word cache.

**Fold tables for whole tokens.** When a tokenizer loads, we run the merge loop once on the text of every token of the vocabulary. If the token's text tokenizes to the token itself, the token is marked as "foldable". At encode time, a pre-token that matches a foldable token's text will deterministically encode to that token's id: the BPE merges can be skipped and the token id emitted immediately.

For GPT-2, 49,912 of its 50,257 tokens are foldable. For Llama 3 and gpt-oss, all of them are (for Llama 3 thanks to its `ignore_merges` setting; the proof alone passes 98.48% of them).

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/fold-word-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/fold-word-light.mp4" aria-label="Animation: vocabulary entries are proved at load; a proved pre-token is emitted directly, skipping the cache and the merge loop"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/fold-word-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/fold-word-dark.mp4" aria-label="Animation: vocabulary entries are proved at load; a proved pre-token is emitted directly, skipping the cache and the merge loop"></video>

*Figure 11 (animated): At load, each vocabulary entry that merges back into itself gets marked as foldable. At encode, foldable pre-tokens skip the rest of the pipeline.*

**Fold tables for characters.** A pre-token that is not a whole token goes through the merge loop, which starts from one symbol per byte. In UTF-8, every non-ASCII character takes 2 to 4 bytes, and the first merges usually just glue those bytes back together. So at load, v1 also checks every character: if its bytes always merge into one token before any of them can merge with a neighbouring character ([#2775](https://github.com/huggingface/tokenizers/pull/2775)), the character enters the merge loop as a single symbol. A pre-token then starts up to 2 to 3 times shorter. In Figure 12, 一个人 starts as 3 symbols instead of 9 bytes, but 附 stays as bytes, because one of them can merge with 件 first.

For GPT-2, this table is a bitmap of the first 65,536 code points plus a short list of other symbols: 13 KB, instead of 256 KB for a flat table.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/fold-char-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/fold-char-light.mp4" aria-label="Animation: Chinese characters collapse from bytes to one symbol each before the merge loop, unless a neighbour could take one of their bytes"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/fold-char-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/fold-char-dark.mp4" aria-label="Animation: Chinese characters collapse from bytes to one symbol each before the merge loop, unless a neighbour could take one of their bytes"></video>

*Figure 12 (animated): Character folding with Llama 3: 一个人 starts the merge loop as 3 symbols instead of 9 bytes. 附 stays as bytes, because 件 takes one of them.*

**A word cache.** Each thread keeps a cache of the last 65,536 pre-tokens it merged, with their tokens. It is organized like a Swiss table: a lookup scans 16 tag bytes with one SIMD compare, and short results sit in the slot itself. Folds are checked before the cache.

**The merge loop**, for everything else.

An encode takes the fastest path first: fold, then cache, then merge. Here is one real line through GPT-2, twice.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/word-flow-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/word-flow-light.mp4" aria-label="Animation: pre-tokens of a Carroll line go through fold, word cache and merge loop with GPT-2, twice; the second time, merged pre-tokens stop at the cache"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/word-flow-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/word-flow-dark.mp4" aria-label="Animation: pre-tokens of a Carroll line go through fold, word cache and merge loop with GPT-2, twice; the second time, merged pre-tokens stop at the cache"></video>

*Figure 13 (animated): Five pre-tokens of Carroll's Jabberwocky line through GPT-2, twice in the same process.*

On English text, 9 pre-tokens in 10 fold, and only 3% reach the merge loop. Chinese and Russian have far fewer whole-token pre-tokens: 16% to 54% of them need the merge loop.

<img class="block dark:hidden border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/word-paths-light.webp" alt="Share of the pre-tokens that take each path" />
<img class="hidden dark:block border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/word-paths-dark.webp" alt="Share of the pre-tokens that take each path" />

*Figure 14: Share of the pre-tokens that get answered per cache level.*

**PRs:** [#2241](https://github.com/huggingface/tokenizers/pull/2241) (`prove_fold`, `SparseFold`, `ByteLevelFold`) · [#2310](https://github.com/huggingface/tokenizers/pull/2310) (load-time fold decision) · [#2765](https://github.com/huggingface/tokenizers/pull/2765) (fold before word cache) · [#2775](https://github.com/huggingface/tokenizers/pull/2775), [#2822](https://github.com/huggingface/tokenizers/pull/2822) (neighbor-rank & byte-level `prove_fold` fixes).

### 5. Faster BPE merges: internal renumbering, a 512×512 hot grid, and hybrid engines

Once text is split into words, BPE repeatedly merges the lowest-rank adjacent pair of symbols until no mergeable pair remains. On modern CPUs, arithmetic is cheap and waiting for memory is expensive. Tokenizers v1 attacks both the lookup table layout and the merge loop itself.

#### A. Internal renumbering + compacted 512×512 hot grid

In a `tokenizer.json`, token IDs are scattered across `0..128,000`. At load time, v1 **renumbers** the vocabulary internally by merge rank so the **512 hottest symbols** (the 256 base bytes + first 256 merges) sit at IDs `0..511`.

Whenever both symbols in a pair are `< 512`, BPE skips hashing completely and indexes a direct **512×512 lookup grid** (`O(1)`, zero collisions). The table gets a compact memory layout:
- `top_index`: `512 × 512` `u16` indices (**512 KiB**)
- `top_values`: only the live merges (`14,813` entries for Llama 3 = **115.7 KiB**)

Total hot-grid size: **627.7 KiB** (**1.37 MiB saved** vs a flat grid), fitting comfortably in most L2 caches. Only the cold tail (`265,334` remaining merges on Llama 3) hits a compact perfect-hash table (**4.17 MiB**), bringing all of Llama 3's `BpeTables` to **5.29 MiB**.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/grid-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/grid-light.mp4" aria-label="Animation: looking up a merge pair in the 512x512 grid of hot pairs, and falling back to the perfect hash"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/grid-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/grid-dark.mp4" aria-label="Animation: looking up a merge pair in the 512x512 grid of hot pairs, and falling back to the perfect hash"></video>

*Figure 15 (animated): BPE pair lookups.*

#### B. Two merge engines

BPE can be implemented in two ways:
- A simple loop that rescans the word for the lowest-ranked pair after each merge. The work grows quadratically with the word's length.
- A priority queue that never rescans, but each of its steps costs more.

v1 uses both: words of up to 24 bytes go to the loop, longer ones to the queue.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/gate-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/gate-light.mp4" aria-label="Animation: the length gate sends short words to the quadratic loop and long words to the priority queue"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/gate-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/gate-dark.mp4" aria-label="Animation: the length gate sends short words to the quadratic loop and long words to the priority queue"></video>

*Figure 16 (animated): The length gate on five real words with Llama 3. The bars are the time each engine takes on that word, in a microbenchmark of v1's own merge code (not tokbench): [rerun it from this Space](https://huggingface.co/spaces/tokenizers-community/tokenizers-v1-merge-microbench).*

**The loop.** Start with one symbol per byte, find the lowest-ranked pair of neighbours, merge it, and repeat until no pair can merge. Each pass is a linear scan of a tiny array that stays in the CPU cache.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/multipass-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/multipass-light.mp4" aria-label="Animation: the loop merging the word tokenizer"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/multipass-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/multipass-dark.mp4" aria-label="Animation: the loop merging the word tokenizer"></video>

*Figure 17 (animated): The loop merges the lowest-ranked pair of ` tokenizer` at each step, until ` token` and `izer` are left.*

**The queue.** It keeps the pairs ordered by rank, takes the lowest, merges it, and queues the new pairs the merge creates. In v1, the pairs a word starts with sit in a list sorted once; only the pairs created by merges go into a small heap.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/queue-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/queue-light.mp4" aria-label="Animation: the priority queue merging the word tokenizer"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/queue-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/queue-dark.mp4" aria-label="Animation: the priority queue merging the word tokenizer"></video>

*Figure 18 (animated): The priority queue gets to the same two tokens, taking the lowest pair off a heap at each step (simplified: v1 keeps the starting pairs in a sorted list).*

**Why the loop wins on short words.** The queue is the asymptotically better algorithm: as words get longer, it does far less work than the loop.

<img class="block dark:hidden border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/merge-work-light.webp" alt="Work of the loop and of the priority queue by word length" />
<img class="hidden dark:block border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/merge-work-dark.webp" alt="Work of the loop and of the priority queue by word length" />

*Figure 19: Work per word of the loop and the queue, by word length.*

On short words, though, the difference is small. On ` tokenizer`, the loop reads 45 pair ranks, and the queue does 20 pair lookups and 12 heap operations. There, the loop's simplicity pays off on a modern CPU: all its reads hit one small array that stays in the cache, while each queue step jumps between a heap, a list and the word's records.

That is where the 24-byte gate comes from. In the microbenchmark of Figure 16, the loop is 4% to 19% faster up to 12 bytes, and the queue is 1.6× faster at 28 bytes and 3× faster at 51. Both give the same tokens.

**PRs:** [#2241](https://github.com/huggingface/tokenizers/pull/2241) (internal renumbering, 512×512 compacted grid, `SAFE_MASK`, greedy multipass + hot/cold queue) · [#2358](https://github.com/huggingface/tokenizers/pull/2358) (bit-packed emit path).

### 6. Zero memory allocations on the hot path (reusable scratch buffers)

When a tokenizer encodes a line of text, it needs several temporary workspaces: a list of pre-token spans, the current symbol array for BPE, a priority queue for long words, normalized text slices, and a word cache.

In v0.23, those buffers were created, grown, and freed on every single `encode()` call.

Tokenizers v1 turns that inside out. Every temporary buffer lives inside one struct (`EncodeScratch`) parked in a **64-shard `ScratchPool`** attached to the tokenizer:

1. **First call (cold):** the pool is empty, so the call builds an `EncodeScratch` (for Llama 3, mostly its 2 MiB word cache) and puts it back in the pool when done.
2. **Every call after that (warm):** the thread takes a warm scratch from its own shard of the pool, skipping any busy shard instead of waiting on a lock, runs the pipeline, resets vector lengths back to `0` (`clear()` keeps the allocated capacity), and returns the tray. With `encode_into`, steady-state encoding does **0 heap allocations and 0 bytes allocated**.

<video class="block dark:hidden w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/zero-alloc-light-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/zero-alloc-light.mp4" aria-label="Animation: v0.23 allocates its workspaces on every call; v1 builds one scratch tray per thread once and reuses it"></video>
<video class="hidden dark:block w-full border-none" style="border:none;background:none" autoplay loop muted playsinline controls preload="metadata" poster="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/zero-alloc-dark-poster.png" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/zero-alloc-dark.mp4" aria-label="Animation: v0.23 allocates its workspaces on every call; v1 builds one scratch tray per thread once and reuses it"></video>

*Figure 20 (animated): Reusing one warm `EncodeScratch` per thread removes the heap allocations that 0.23 made on every call.*

**PRs:** [#2173](https://github.com/huggingface/tokenizers/pull/2173), [#2175](https://github.com/huggingface/tokenizers/pull/2175) (no-alloc model interface) · [#2261](https://github.com/huggingface/tokenizers/pull/2261), [#2284](https://github.com/huggingface/tokenizers/pull/2284) (scratch reuse) · [#2365](https://github.com/huggingface/tokenizers/pull/2365) (64-shard pool) · [#2268](https://github.com/huggingface/tokenizers/pull/2268), [#2656](https://github.com/huggingface/tokenizers/pull/2656), [#2776](https://github.com/huggingface/tokenizers/pull/2776) (fork-safe pooling).

### 7. Multi-threading model
Tokenizers v1 has one process-wide thread pool. By default it uses all cores of the machine, and `set_max_threads` changes that. The thread that calls `encode` also does work, so the pool holds one thread fewer than the maximum. A process forked after the pool was created encodes on a single thread, because threads don't survive a fork.

A batch is the case that scales. The batch is cut into tasks of about 8 KiB, big inputs first so that no big one is left alone at the end. Each worker picks the next task from a shared counter. Every worker has its own scratch space, with its own word cache, so threads never share mutable state or wait on each other. Results are given back as they complete, and the calling thread encodes too while it waits.

Small inputs stay on one thread, because spawning work costs more than it saves: a batch under 8 KiB, or a single string under 16 KiB.

What about a single long document? It is cut only at special tokens such as `<|end_of_text|>`, because that is the one place where cutting can't change the tokens. A long string without special tokens is one task, so one thread.

<img class="block dark:hidden border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/thread-split-light.webp" alt="How a batch and a single string are split into tasks for threads" />
<img class="hidden dark:block border-none" style="border:none;background:none" src="https://huggingface.co/buckets/tokenizers-community/blog-assets/resolve/v1-announcement/annex/thread-split-dark.webp" alt="How a batch and a single string are split into tasks for threads" />

*Figure 21: What the encoder plans for four inputs, with the Llama 3 tokenizer and 8 threads allowed. The plan is printed by the encoder itself. Yellow ticks are special tokens.*

The speed follows the plan. In a microbench with Llama 3 on a 28 MB mix of texts (AMD EPYC 7R13, 32 threads, not tokbench), a batch of documents went 11× faster than on one thread, a long string with special tokens in it 7×, and a long string without any 1×.

### Other under-the-hood optimizations

A few smaller pieces quietly pull a lot of weight alongside the sections above:

- **32-byte inline `WordCache` with 16-byte SIMD tag windows** ([#2262](https://github.com/huggingface/tokenizers/pull/2262), [#2307](https://github.com/huggingface/tokenizers/pull/2307), [#2765](https://github.com/huggingface/tokenizers/pull/2765)): stores up to 3 token IDs inline per slot inside `EncodeScratch`, scanned in 16-slot SIMD windows so repeated multi-token words skip BPE altogether.
- **Raw-byte `ByteLevel` decode fast path + `added_id_min` guard** ([#2305](https://github.com/huggingface/tokenizers/pull/2305)): one integer comparison (`id < added_id_min`) skips added-token checks on normal tokens and decodes bytes directly without intermediate `String` allocations.
- **Safe chunk-splitting & byte-budgeted work partitioning** ([#2259](https://github.com/huggingface/tokenizers/pull/2259), [#2295](https://github.com/huggingface/tokenizers/pull/2295), [#2331](https://github.com/huggingface/tokenizers/pull/2331), [#2378](https://github.com/huggingface/tokenizers/pull/2378), [#2816](https://github.com/huggingface/tokenizers/pull/2816)): parallelizes single long documents at safe boundaries, partitions batches in linear time without sorting, keeps small inputs off the thread pool, and degrades cleanly to serial after `fork()`.
- **Zero-copy `Normalize` (`Cow<'a, str>`) & `PieceNormalizer`** ([#2133](https://github.com/huggingface/tokenizers/pull/2133), [#2472](https://github.com/huggingface/tokenizers/pull/2472), [#2755](https://github.com/huggingface/tokenizers/pull/2755), [#2769](https://github.com/huggingface/tokenizers/pull/2769)): drops per-character offset tracking so unchanged text allocates nothing, while normalizing text slices *between* added tokens in-place into scratch memory.
- **Oniguruma compatibility translator & lookaround rewriting** ([#2836](https://github.com/huggingface/tokenizers/pull/2836), [#2837](https://github.com/huggingface/tokenizers/pull/2837), [#2838](https://github.com/huggingface/tokenizers/pull/2838)): keeps C Oniguruma out of runtime even for custom regexes and replaces four lookaround regexes shipped by Hub tokenizers with equivalents that don't need the backtracking engine.
- **Bound `DecodeStream`** ([#2807](https://github.com/huggingface/tokenizers/pull/2807), [#2808](https://github.com/huggingface/tokenizers/pull/2808)): binds streaming decode directly to the tokenizer for low-latency token-by-token generation.

## Wrapping up

tokenizers v1 is our biggest release yet: up to 50× faster, the same token ids as 0.23 in 99.99% of encodes, and a smaller library that runs in Python, Rust, Node.js and the browser. Upgrade with `pip install -U tokenizers` and tell us how it goes: open an [issue](https://github.com/huggingface/tokenizers/issues) for regressions or missing features, and come help close the remaining gaps on the [roadmap](https://huggingface.co/docs/tokenizers/main/en/roadmap).

## Appendix: reproducing the numbers

### Throughput (figures 1 and 3)

Every throughput number comes from [tokbench](https://github.com/huggingface/tokbench) `measure encode`, run unchanged on HF Jobs (`cpu-performance`, AMD EPYC 7R13) on one thread, with tokenizers 0.23.1 as the reference: tokbench also checks that every library returns the same token ids. The job scripts are in the Space [tokenizers-community/tokenizers-v1-benchmarks](https://huggingface.co/spaces/tokenizers-community/tokenizers-v1-benchmarks/blob/main/README.md), and each figure reruns on your own account with one command that mounts it:

```sh
hf jobs run --flavor cpu-performance --timeout 2h \
  -v hf://spaces/tokenizers-community/tokenizers-v1-benchmarks:/code \
  -v hf://buckets/<you>/tokenizers-v1-benchmarks:/outputs \
  rust:1.93.0-bookworm bash /code/languages/measure.sh
```

- **Figure 1:** one tokbench binary per library release, 5 runs each in shuffled order on one core, median shown. [Command](https://huggingface.co/spaces/tokenizers-community/tokenizers-v1-benchmarks/blob/main/README.md#figure-1-throughput-of-each-librarys-releases), [results](https://huggingface.co/datasets/tokenizers-community/tokenizers-v1-benchmarks/tree/main/race). The Apple M3 Ultra view ran the same binaries on our own Mac Studio.
- **Figure 3:** tokenizers 1.0.0-rc.6 against 0.23.1 on 14 languages and 5 multilingual tokenizers, median of 7 runs. The command is the one above; [results](https://huggingface.co/datasets/tokenizers-community/tokenizers-v1-benchmarks/tree/main/languages).
- The pinned tokbench trees: [`76d9f254`](https://github.com/huggingface/tokbench/tree/76d9f254678d52fb7bd8765b7a3af9eb4b91699e) for figure 1, and [`096f06bf`](https://github.com/SBrandeis/tokbench/tree/096f06bfe1f367131e241017c10af45d13470c36), which pins tokenizers 1.0.0-rc.6, for figure 3.

### Parity check

Run on 10 December 2026: tokenizers 0.23.3 against 1.0.0-rc.6.dev.0 (main at `1fcc90c8`), with the 50,000 most downloaded Hub models as of 26 November 2026.

- **Inputs:** 4,047,185 FineWeb documents, each encoded by the 143 most used tokenizers (578,747,455 encodes), and 120,677 conversations encoded by every tokenizer with a chat template (9,150,779 encodes). An encode differs when a single id differs anywhere in the document.
- [The tokenizer pool](https://huggingface.co/datasets/tokenizers-community/tokenizers-parity-pool): the 50,000 models, their download counts and the 3,611 distinct tokenizer files.
- [The corpora](https://huggingface.co/datasets/tokenizers-community/tokenizers-parity-corpora): the FineWeb sample, the Unicode probes and the chat and agent traces, each row pointing back to its source.
- [The results](https://huggingface.co/datasets/tokenizers-community/tokenizers-parity-results): per-tokenizer and per-language summaries, every differing input, and the exact wheels compared.
- [The harness](https://huggingface.co/spaces/tokenizers-community/tokenizers-parity): the scripts that ran it on HF Jobs.
