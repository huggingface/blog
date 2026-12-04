---
title: "Can Your Agent's Memory Find the Answer? Introducing recall-eval"
thumbnail: /blog/assets/recall-eval/thumbnail.jpg
authors:
- user: dacorvo
---

# Can Your Agent's Memory Find the Answer? Introducing recall-eval

Memory tools for coding agents have multiplied over the past year, each promising that your next agent will pick up where the last one left off. Yet most memory evaluations still test clean chat histories, where questions are asked in the first person and share words with their answers.

Real coding conversations look nothing like chat. Most of a transcript is tool calls, file reads, command output, diffs and dead ends. When you ask weeks later why a design changed or what a test run showed, your question rarely shares phrasing with the message that settled it.

While building [funes](https://github.com/huggingface/funes), I put together a set of questions over real coding transcripts to measure whether changes to its retrieval actually helped. Until now, that benchmark depended on funes's own index format and turn numbering, so nobody else could use it. [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval) turns it into a standalone dataset on the Hub: standard [session traces](https://huggingface.co/docs/hub/en/session-traces-format) in Parquet, message-level ground truth, a zero-dependency scorer and a one-command baseline, so any memory tool can be run and scored on the same footing.

## Six sets, three languages

`recall-eval` holds 676 questions across six sets in English, Chinese and Portuguese:

| Set | Questions | Sessions | Messages | What the sessions are |
|---|---|---:|---:|---|
| `funes-memory` | 240 (English) | 139 | 38,703 | Building [funes](https://github.com/huggingface/funes): 94 Claude Code, 38 Codex and 7 pi conversations |
| `thomasmustier-pi-sessions` | 100 (English) | 715 | 161,068 | One developer using [pi](https://github.com/badlogic/pi-mono) across 16 projects |
| `swe-chat` (Chinese) | 100 (Chinese) | 635 | 104,646 | 527 SWE-chat conversations (Claude Code, OpenCode, Cursor, Codex) and 108 pi-web conversations |
| `swe-chat` (Portuguese) | 36 (Portuguese) | 153 | 39,414 | SWE-chat conversations (Claude Code, Gemini CLI) |
| `sharegpt` (English) | 100 (English) | 2,000 | 6,738 | Programming chats with a model, no tool calls |
| `sharegpt` (Chinese) | 100 (Chinese) | 2,000 | 6,738 | The same 2,000 programming chats and 100 questions in Chinese |

Four of the sets come from real coding-agent transcripts published on the Hub: [`huggingface/funes-memory`](https://huggingface.co/datasets/huggingface/funes-memory), the 16 [`thomasmustier/*-sessions`](https://huggingface.co/thomasmustier) datasets, [`SALT-NLP/SWE-chat`](https://huggingface.co/datasets/SALT-NLP/SWE-chat) ([Baumann et al., 2026](https://arxiv.org/abs/2604.20779)) and [`woxQAQ/pi-web`](https://huggingface.co/datasets/woxQAQ/pi-web). The two `sharegpt` sets come from [`shareAI/ShareGPT-Chinese-English-90k`](https://huggingface.co/datasets/shareAI/ShareGPT-Chinese-English-90k). Because they contain no tool traffic and pair the same conversations across two languages, they act as a clean chat control.

The traces for `funes-memory`, `sharegpt` and `swe-chat` ship directly in the repository as Parquet files in the Hub's session-trace schema (`messages`, `tools`, `trace`, `harness`, `sent_at` and metadata). The `pi-web` and `thomasmustier` conversations are read straight from the Parquet conversions the Hub generates on their source repositories, pinned by revision in each set's `sessions*.jsonl` manifest.

## Questions that don't give away the answer

Each question in a `questions*.jsonl` file asks about one concrete thing and points to the exact messages that answer it. Here is the first entry in `thomasmustier-pi-sessions/questions.jsonl`:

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

Message 341 (`quote` shows its first 300 characters) never mentions `pine-of-glass`, `PR #108`, `clickable`, `defensiveness` or `verbosity`: those sit earlier in the conversation, separated from the finding by 16 tool-call and tool-result messages.

To keep retrieval from reducing to a `grep` check, every question follows strict wording rules. It is written the way someone would ask weeks later, not in the first person. It names its subject, carries none of the answer, and shares no run of four words (or six Han characters) with its first gold message.

In real projects, an answer is often repeated later in a summary, a commit message, or a follow-up conversation. `gold` lists the primary answering message first and includes those restatements after it, each identified by its `session_id` and zero-based `message` index, so a tool gets credit whichever valid statement of the answer it returns.

## Scoring a memory tool

Evaluating a tool on a set takes four steps:

1. **Ingest** the exact conversations listed in the set's `sessions*.jsonl` file.
2. **Ask** each question once, verbatim, in the set's language.
3. **Map** each returned hit to the messages it actually shows, and write one JSON line per question with the full reply length in characters:

```json
{"id": "t001", "hits": [[{"session_id": "…", "message": 41}], [{"session_id": "…", "message": 7}, {"session_id": "…", "message": 8}]], "chars": 9120}
```

4. **Score** the file with `score.py`, which uses only Python's standard library:

```bash
python3 score.py thomasmustier-pi-sessions/questions.jsonl hits.jsonl
```

A question counts as found when one of the first 8 hits shows a gold message (`found@8`). The scorer also reports `hit@1`, `hit@5` and `MRR`, alongside the **median reply size (`reply chars p50`)**. Without reply size next to recall, a tool could inflate `found@8` simply by dumping whole transcripts into the agent's context.

## A one-command baseline

`recall-eval` includes a self-contained baseline in `baseline.py`. It indexes each set's messages in SQLite's FTS5 full-text search (splitting runs of Chinese and Japanese characters into character pairs), scores BM25's top 8 messages, and then reranks BM25's top 30 messages with a cross-encoder, [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (reading up to 512 tokens of the question and message together).

You can run the full baseline across all six sets in one command:

```bash
uv run baseline.py
```

Here is what single-message BM25 and cross-encoder reranking get across the six sets:

| Set | Questions | BM25 `found@8` | Gold in BM25 top 30 | Reranked `found@8` | BM25 MRR | Reranked MRR | Reranked reply chars (p50) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `funes-memory` | 240 | 112 | 161 | 140 | 0.261 | 0.391 | 20.4k |
| `thomasmustier-pi-sessions` | 100 | 58 | 77 | 74 | 0.369 | 0.491 | 18.7k |
| `swe-chat` (Chinese) | 100 | 67 | 79 | 75 | 0.299 | 0.440 | 6.8k |
| `swe-chat` (Portuguese) | 36 | 28 | 29 | 29 | 0.444 | 0.575 | 21.2k |
| `sharegpt` (English) | 100 | 94 | 97 | 96 | 0.512 | 0.624 | 9.5k |
| `sharegpt` (Chinese) | 100 | 85 | 97 | 96 | 0.403 | 0.626 | 4.9k |

The split between chat and coding transcripts shows up immediately. On `sharegpt`, BM25 plus a cross-encoder already finds 96 of 100 answers in both English and Chinese: nearly every question is already in BM25's top 30, and the reranker puts it in the top 8.

On coding transcripts, lexical search hits a ceiling much earlier. On `funes-memory`, BM25 finds 112 of 240 answers in its top 8 and only 161 in its top 30, leaving a third of the questions out of reach before the reranker even runs. `--rerankers` accepts any cross-encoder on the Hub, and the [dataset card](https://huggingface.co/datasets/huggingface/recall-eval) compares four others, including [`Alibaba-NLP/gte-reranker-modernbert-base`](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base) and [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).

## Validating recall-eval with funes

[funes](https://github.com/huggingface/funes) is the open-source memory tool I build for coding agents: it indexes transcripts locally into a Lance dataset and gives your agents a `recall` tool that returns verbatim passages with exact provenance. Because `recall-eval`'s questions were written to test funes and funes was iterated against them, its scores on these sets are an in-sample validation, not a blind test. To keep the benchmark repository neutral, funes's driver, receipts and hits live in a separate dataset, [`dacorvo/funes-recall-eval`](https://huggingface.co/datasets/dacorvo/funes-recall-eval), scored by `recall-eval`'s own `score.py`.

Running the `funes 1.14.0` release at `recall`'s defaults (8 hits reranked from 30 candidates, measured on an M2 Mac) gives:

| Set | Questions | Embedding model | `hit@1` | `hit@5` | `found@8` | MRR | Reply chars (p50) |
|---|---:|---|---:|---:|---:|---:|---:|
| `funes-memory` | 240 | `bge-small-en-v1.5` | 113 | 184 | 200 | 0.590 | 19.7k |
| `thomasmustier-pi-sessions` | 100 | `bge-small-en-v1.5` | 37 | 78 | 87 | 0.535 | 15.5k |
| `swe-chat` (Chinese) | 100 | `multilingual-e5-small` | 48 | 83 | 86 | 0.628 | 10.7k |
| `swe-chat` (Portuguese) | 36 | `multilingual-e5-small` | 16 | 31 | 32 | 0.619 | 16.3k |
| `sharegpt` (English) | 100 | `bge-small-en-v1.5` | 49 | 99 | 99 | 0.699 | 12.5k |
| `sharegpt` (Chinese) | 100 | `multilingual-e5-small` | 23 | 94 | 98 | 0.535 | 8.0k |

Across the iterations recorded in [`dacorvo/funes-recall-eval`](https://huggingface.co/datasets/dacorvo/funes-recall-eval), three retrieval choices accounted for most of the gain over single-message search on coding transcripts:

- **Hybrid search with local cross-encoder reranking.** Combining dense search (`bge-small-en-v1.5`, or `multilingual-e5-small` when `--multilingual` is set) with BM25 brings in answers that share no keywords with the question. Reranking a 30-candidate pool locally with `gte-reranker-modernbert-base` lifts the right passage into the top 8 without needing a large candidate pool.
- **Framing each hit by its exchange.** In a coding conversation, search often matches the discussion or check leading up to a decision rather than the short user reply ("go with the second option") or closing summary that settled it. Attaching the prompt that opened the exchange, the assistant's closing reply, and the user's next prompt pulls the actual decision or verdict into the hit, while keeping median replies between 8.0k and 19.7k characters, in the same range as 8 raw messages in the baseline.
- **Equal pool shares per block type.** When every block competed in a single pool, `tool_result` chunks took nearly half of the 30 candidates on `funes-memory` and `thomasmustier-pi-sessions`, crowding out dialogue before the reranker ever ran. Running the hybrid search once per block type (`text`, `thinking`, `tool_use` and `tool_result`) and giving each an equal share of the pool keeps tool logs searchable without letting them drown out prose.

### Try the benchmark, or try funes

If you are building a memory layer for coding agents, clone [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval), point your driver at its session lists and run `score.py` on your hits.

If you want to give your own coding agents a verbatim memory across conversations and machines, `funes` is a single local binary with no account or API key required, and optional sync to a private Hugging Face dataset you own. As of `v1.14.0`, it runs natively on **Windows** alongside macOS and Linux, and **Google Antigravity** (`funes add agy`) joins **Claude Code**, **Codex**, **pi** and **Hermes** (`claude`, `codex`, `pi` and `agy` run on all three operating systems, `hermes` on macOS and Linux).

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
