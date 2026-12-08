---
title: "Can Your Agent's Memory Find the Answer? Introducing recall-eval"
thumbnail: /blog/assets/recall-eval/thumbnail.jpg
authors:
- user: dacorvo
---

# Can Your Agent's Memory Find the Answer? Introducing recall-eval

Coding agents are goldfish, and memory tools keep them consistent between sessions. The trigger to reach for a memory is, however, ultimately human intent, and it is rarely expressed in the exact terms used when the memory was stored. The human mind works on concepts and not on literal expressions.

This is where [LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) was not a good fit while we were improving [funes](https://huggingface.co/blog/funes), our memory tool for coding agents. The questions mostly reused the wording of the messages containing the answers.

So we built [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval), a dataset for measuring how well memory tools find answers in real coding-agent transcripts. The dataset includes standard [session traces](https://huggingface.co/docs/hub/en/session-traces-format) in Parquet, message-level ground truth, a zero-dependency scorer and a [baseline memory tool](#validating-recall-eval-with-a-one-command-baseline), so anyone can evaluate their own solution.

## Six sets of coding-agent and chat transcripts in three languages

The `recall-eval` dataset holds 676 questions across six sets in English, Chinese and Portuguese:

| Set | Questions | Sessions | Messages | What the sessions are |
|---|---|---:|---:|---|
| `funes-memory` | 240 (English) | 139 | 38,703 | Building [funes](https://github.com/huggingface/funes): 94 Claude Code, 38 Codex and 7 pi sessions |
| `thomasmustier-pi-sessions` | 100 (English) | 715 | 161,068 | One developer using [pi](https://github.com/badlogic/pi-mono) across 16 projects |
| `swe-chat` (Chinese) | 100 (Chinese) | 635 | 104,646 | 527 SWE-chat sessions (Claude Code, OpenCode, Cursor, Codex) and 108 pi-web sessions |
| `swe-chat` (Portuguese) | 36 (Portuguese) | 153 | 39,414 | SWE-chat sessions (Claude Code, Gemini CLI) |
| `sharegpt` (English) | 100 (English) | 2,000 | 6,738 | Programming chats with a model, no tool calls |
| `sharegpt` (Chinese) | 100 (Chinese) | 2,000 | 6,738 | The same 2,000 programming chats and 100 questions in Chinese |

Four of the sets come from real coding-agent transcripts published on the Hub:

- [`huggingface/funes-memory`](https://huggingface.co/datasets/huggingface/funes-memory)
- The 16 [`thomasmustier/*-sessions`](https://huggingface.co/thomasmustier) datasets
- [`SALT-NLP/SWE-chat`](https://huggingface.co/datasets/SALT-NLP/SWE-chat) ([Baumann et al., 2026](https://arxiv.org/abs/2604.20779))
- [`woxQAQ/pi-web`](https://huggingface.co/datasets/woxQAQ/pi-web)

The two `sharegpt` sets come from [`shareAI/ShareGPT-Chinese-English-90k`](https://huggingface.co/datasets/shareAI/ShareGPT-Chinese-English-90k). Because they contain no tool calls and pair the same chats across two languages, they act as a clean chat control.

The traces for `funes-memory`, `sharegpt` and `swe-chat` ship directly in the repository as Parquet files in the Hub's session-trace schema (`messages`, `tools`, `trace`, `harness`, `sent_at` and metadata). The `pi-web` and `thomasmustier` sessions are read straight from the Parquet conversions the Hub generates on their source repositories, pinned by revision in each set's `sessions*.jsonl` file.

## Questions that don't give away the answer

Each question in a `questions*.jsonl` file asks about one concrete thing from past work and points to the exact messages containing the answer. On the coding-agent sets, its `kind` is a `decision` the user stated, an `investigation` the user asked for, or the `verdict` of a test, build or benchmark. Here is the first entry in `thomasmustier-pi-sessions/questions.jsonl`:

```json
{
  "id": "t001",
  "kind": "investigation",
  "question": "Once reasoning traces became clickable, what did the defensiveness and verbosity review of pine-of-glass PR #108 call its biggest remaining problem?",
  "gold": [
    {"session_id": "01a07c52-130c-769d-bafe-dae209dd616d", "message": 341}
  ],
  "quote": "Reviewed revision `801c841`. There are still useful cuts; the biggest remaining issue is test realism, not comments. No changes made. ### Findings 1. **The streaming test updates an already-completed call.** `tests/contract/pi-traceline-click.test.ts:118–122` creates `b` with a final result, then su"
}
```

Message 341 (`quote` shows its first 300 characters) never mentions `pine-of-glass`, `PR #108`, `clickable`, `defensiveness` or `verbosity`: those sit earlier in the session, separated from the finding by 16 tool-call and tool-result messages.

Every question follows wording rules that limit literal overlap with the messages containing the answer. It is written the way someone would ask weeks later, names its subject explicitly, and avoids first-person references. It carries none of the answer and shares no run of four words (or six Han characters) with the first message listed in `gold`.

In real projects, an answer is often repeated later in a summary, a commit message, or a follow-up session. `gold` lists the primary message containing the answer first and includes those restatements after it, each identified by its `session_id` and zero-based `message` index, so a tool gets credit whichever valid statement of the answer it returns.

## How to score your memory tool on recall-eval

Evaluating a memory tool on a set takes four steps:

1. **Ingest** the exact transcripts listed in the set's `sessions*.jsonl` file.
2. **Ask** each question once, verbatim, in the set's language.
3. **Map** each returned hit to the messages it actually shows, and write one JSON line per question with the full reply length in characters:

```json
{"id": "t001", "hits": [[{"session_id": "…", "message": 41}], [{"session_id": "…", "message": 7}, {"session_id": "…", "message": 8}]], "chars": 9120}
```

4. **Score** the file with `score.py`, which uses only Python's standard library:

```bash
python3 score.py thomasmustier-pi-sessions/questions.jsonl hits.jsonl
```

For example, scoring the [published funes 1.14.0 hits for this set](https://huggingface.co/datasets/dacorvo/funes-recall-eval/blob/d99cfdd6afd87bc28d1eaa56e3c777de70739188/results/thomasmustier-pi-sessions/steps/1.14.0/recall.jsonl) gives:

```text
thomasmustier-pi-sessions/questions.jsonl: 100 questions, scored on their first 8 hits. 0 got no hits.

                   hit@1 hit@5 found@8     MRR  questions
all                   38    79      87   0.543        100
  decision            12    17      19   0.646         21
  investigation       22    57      63   0.496         73
  verdict              4     5       5   0.750          6

reply size: median 15,656 chars
```

An answer counts as found when one of the first 8 hits shows a message listed in `gold` (`found@8`). The scorer also reports `hit@1`, `hit@5` and `MRR`, alongside the **median reply size**. Without reply size next to recall, a tool could inflate `found@8` simply by dumping whole transcripts into the agent's context.

## Validating recall-eval with a one-command baseline

To validate the dataset and `score.py`, `recall-eval` ships a simple memory tool in `baseline.py`. It runs keyword search (BM25) over the transcripts, reranks the matches, and scores both versions. Those scores serve as a baseline for comparing your own results.

The tool indexes each set's messages in SQLite's FTS5 full-text search (splitting runs of Chinese and Japanese characters into character pairs) and scores BM25's top 8 messages. It then reranks BM25's top 30 messages with a cross-encoder, [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (reading up to 512 tokens of the question and message together).

You can run the memory tool and score its results across all six sets in one command:

```bash
uv run baseline.py
```

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/recall-eval/baseline-ceiling.svg" alt="Horizontal chart of the recall-eval baseline across all six sets: on sharegpt chat, BM25 and cross-encoder reranking reach 96 percent found@8 against a 97 percent top-30 ceiling, while on coding-agent transcripts BM25's top 30 contains no message with the answer for 19 to 33 percent of questions." width="95%">
  <figcaption>Single-message BM25 and cross-encoder reranking across the six sets.</figcaption>
</figure>

The split between chat and coding-agent transcripts shows up right away. BM25's top 30 messages contain an answer for 97% of `sharegpt` questions, and reranking puts an answer in the top 8 for 96%. On coding-agent transcripts, 19% to 33% of questions have no message containing the answer in BM25's top 30, so the reranker never sees it.

Swapping in other cross-encoders with `uv run baseline.py --rerankers` improves ranking order without breaking that ceiling. Across the five open rerankers compared in the [dataset card](https://huggingface.co/datasets/huggingface/recall-eval), [`Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) (0.527 mean MRR) and `bge-reranker-v2-m3` (0.524) lead overall thanks to the Chinese and Portuguese sets, while the 150M [`gte-reranker-modernbert-base`](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base) leads on English `funes-memory`. Yet none of the five ever passes 58% `found@8` on `funes-memory`: better reranking over whole messages cannot recover what BM25 missed.

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/recall-eval/baseline-rerankers.svg" alt="Horizontal chart of five open cross-encoder rerankers on funes-memory, from 23M to 600M parameters: BM25 reaches 47 percent found@8 and the rerankers 54 to 58 percent against a 67 percent top-30 ceiling, with the best MRR (0.398) for gte-reranker-modernbert-base, the reranker funes uses." width="95%">
  <figcaption>Five open cross-encoders reranking BM25's top 30 messages on <code>funes-memory</code>.</figcaption>
</figure>

## Scoring funes on recall-eval

[funes](https://github.com/huggingface/funes) is the open-source memory tool we built for coding agents: it indexes transcripts locally into a Lance dataset and gives your agents a `recall` tool that returns verbatim passages with exact provenance. Even though funes runs that same compact 150M `gte-reranker-modernbert-base` reranker locally (rather than a 600M multilingual reranker), changing what gets indexed, retrieved and shown pushes `found@8` well past the single-message ceiling.

Fair warning: funes was tuned on this dataset, so it is playing at home here. All the runs and scripts are open in [`dacorvo/funes-recall-eval`](https://huggingface.co/datasets/dacorvo/funes-recall-eval). Here is how [`funes 1.14.0`](https://github.com/huggingface/funes/releases/tag/v1.14.0) does across the six sets:

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/recall-eval/funes-vs-baseline.svg" alt="Comparison of BM25, reranked BM25, and funes 1.14.0 across all six sets on found@8, MRR, and median reply size: funes reaches 82 to 92 percent found@8 on the four coding-agent sets and 98 to 99 percent on sharegpt." width="95%">
  <figcaption><code>funes 1.14.0</code> at its default settings (8 hits reranked from 30 candidates) compared with the single-message baseline.</figcaption>
</figure>

To see what each piece contributes, we also scored `funes 1.14.0` with the reranker or the pool shares turned off, against the same hybrid index on each set, and counted the answers that only the exchange framing shows:

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/recall-eval/funes-ablations.svg" alt="Three-panel chart of funes 1.14.0 across all six sets: surrounding exchange turns add 15 to 30 percentage points of found@8 on coding-agent transcripts versus at most 1 point on sharegpt, the cross-encoder reranker raises hit@1 on five of six sets (from 26 to 48 percent on funes-memory and from 18 to 49 percent on English sharegpt), and equal block-type pool shares add 4 to 6 points of found@8 on funes-memory and thomasmustier-pi-sessions." width="95%">
  <figcaption>What exchange framing, cross-encoder reranking and block-type pool shares each add on <code>funes 1.14.0</code>.</figcaption>
</figure>

- **Hybrid semantic and keyword search.** Instead of running BM25 on whole messages, funes chunks each block and fuses semantic search ([`bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), or [`multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) when `--multilingual` is set) with BM25 to fill its 30-candidate pool. That brings in passages that use different words for the same concepts: even with the reranker turned off, funes (with exchange framing) already reaches 71% to 86% `found@8` on the four coding-agent sets.
- **Exchange framing.** Search may match the discussion or checks leading up to a decision, while the message containing the answer is a short user reply ("go with the second option") or a closing summary. Attaching the prompt that opened the exchange, the assistant's closing message, and the next prompt adds 15 to 30 points of `found@8` on the coding-agent sets (versus at most 1 point on `sharegpt`), while keeping the median reply size between 7.8k and 19.4k characters.
- **Local cross-encoder reranking.** Once hybrid search has filled the 30-candidate pool, reranking it locally with `gte-reranker-modernbert-base` lifts `found@8` on every set by 1 to 11 points and raises `hit@1` on five of the six sets (from 26% to 48% on `funes-memory` and from 18% to 49% on English `sharegpt`).
- **Equal pool shares per block type.** When every block competes in a single pool, `tool_result` chunks crowd out dialogue before the reranker runs. Running the hybrid search once per block type (`text`, `thinking`, `tool_use` and `tool_result`) and giving each an equal share of the pool adds 4 to 6 points of `found@8` on `funes-memory` and `thomasmustier-pi-sessions`, with negligible change on `swe-chat` and zero change on text-only `sharegpt`.

## Try recall-eval on your memory tool, or try funes

If you are building a memory tool for coding agents, clone [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval), point your tool at its session lists and run `score.py` on your hits.

If you want your own coding agents to recall past work across sessions and machines, `funes` is a single local binary with no account or API key required, and optional sync to a private Hugging Face dataset you own. As of `v1.14.0`, it runs natively on Windows alongside macOS and Linux, and **Google Antigravity** (`funes add agy`) joins **Claude Code**, **Codex**, **pi** and **Hermes**.

On macOS and Linux:

```bash
curl -fsSL https://huggingface.co/buckets/huggingface/funes/resolve/install.sh | sh
```

On Windows (PowerShell):

```powershell
irm "https://huggingface.co/buckets/huggingface/funes/resolve/install.ps1" | iex
```

Then wire it into your agent:

```bash
funes add claude
```
