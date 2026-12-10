---
title: "Agent Distillation: let students learn from frontier teachers in the same harness"
thumbnail: /blog/assets/agent-distillation/thumbnail.png
authors:
- user: nielsr
---

# Agent Distillation: let students learn from frontier teachers in the same harness

Frontier open models like GLM-5.3 and Kimi K3.1 Pro are great at using tools, but expensive to run. We've created a small library called [agent-distill](https://github.com/NielsRogge/agent-distill) which allows you distill these powerful models into small, open students that are trained against the same agent harness, like [Pi](https://pi.dev/) or [OpenCode](https://opencode.ai/). The idea is as follows:

1. Collect traces from a frontier model with a given harness, e.g. GLM-5.3 and Pi
2. Supervised Fine-Tuning (SFT). The student is fine-tuned on those traces using [LoRA](https://huggingface.co/docs/peft/en/package_reference/lora).
3. GRPO. Optionally, the student keeps training in the harness using reinforcement learning. This is done with TRL’s `HarnessAsyncGRPOTrainer` and [OpenEnv](https://github.com/openenv/OpenEnv), rewarded by a verifier.
4. Evaluation. Base student, SFT, GRPO and teacher are compared in the same harness on a held-out test set.

All training and evaluation is done on [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-overview), which offers serverless GPUs. Teachers are accessed via [Inference Providers](https://huggingface.co/docs/inference-providers/en/index).

We've tried it on 2 use cases relevant at Hugging Face: extracting URLs from arXiv papers, and answering general questions about the hub (using the [CLI](https://huggingface.co/docs/hub/en/agents-cli) and [MCP Server](https://huggingface.co/docs/hub/en/agents-mcp)). Below, you can find some of our major results.

| Use case | Teacher | Student | Harness | Training | Accuracy before → after | Tool calls before → after | Teacher accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| URL extraction from arXiv papers | GLM-5.2 | Qwen3.5-4B | OpenCode 1.2.4 | SFT + GRPO | 68.4% → **78.1%** | 12.2 → **4.4** | 81.8% |
| URL extraction from arXiv papers | GLM-5.3 | LFM3-1.7B ([CoT-Proxy](https://paperswithcode.co/paper/2611.33148) recipe) | OpenCode 1.2.4 | SFT + GRPO | 49.1% → **72.5%** | 8.5 → **5.3** | 74.7% |
| Open-ended Hugging Face Hub questions | GLM-5.3 + Qwen3.5-27B | Qwen3.5-4B ([CoT-Proxy](https://paperswithcode.co/paper/2611.33148) recipe) | Pi 1.6.0 | SFT | 62.7% → **78.7%** | 7.3 → **5.9** | *88.2%* |

Importantly, you can see that the students are able to get a large increase in accuracy, while also drastically reducing the number of tool calls.

The distillation recipe is general and can be applied to a wide variety of use cases and for different teacher/student/harness combinations.

## How it works

The library works by letting you write a task once in Python and pick a teacher, a student and a harness in a short TOML file; agent-distill runs the whole loop on Hugging Face Jobs.

A **task** is an HF dataset, a prompt, an answer contract and a set of rubrics written as plain functions:

```python
from agent_distill.task import DatasetSpec, Limits, Task, TextAnswer
from .rubrics import RUBRICS  # your task's rubrics, see below

task = Task(
    name="my-task",
    dataset=DatasetSpec(repo="org/my-dataset", splits={"train": "train", "eval": ["test"]}),
    prompt=lambda row: row["question"],
    answer=TextAnswer(),            # or a Pydantic model, or a file
    rubrics=RUBRICS,                # e.g. answered, exact_match
    tools=("shell", "read"),
    limits=Limits(timeout=300, max_tool_calls=15),
)
```

A **rubric** is one check on a finished episode. It is a Python function that looks at the agent's final answer, its tool calls and the dataset row, and returns a score between 0 and 1. Some rubrics are gates (fail one and the episode scores 0, whatever else it got right), some are weighted into the reward, and some are only recorded as metrics. The same set decides which teacher traces are kept for training, is the GRPO reward, and scores the evaluation, so all three always agree on what "good" means.

For the Hub questions use case, two of them look like this:

```python
from agent_distill.rubrics import RubricSet, facts, programmatic
from agent_distill.rubrics.grounding import grounded_score

# The task's own helpers: gates on the episode's shell commands, and the text of its tool output.
from .cli import answered, hf_calls, read_only, tool_text, used_hub

@programmatic(weight=1.0)
def fact_correct(answer, row):
    # Does the answer state the right value (e.g. the license, or the number of GGUF files)?
    return 1.0 if facts.check(row["kind"], row["gold"], answer) else 0.0

@programmatic(weight=0.25)
def grounded(answer, tool_events):
    # Of the Hub ids the answer names, the share the agent actually looked up.
    return grounded_score(answer, tool_text(tool_events))

RUBRICS = RubricSet([answered, read_only, used_hub, fact_correct, grounded, hf_calls])
```

Here `answered`, `read_only` and `used_hub` are gates: an answer from memory fails even if it is right, because the agent never called the Hub. `hf_calls` is only recorded. Open-ended tasks add a judge rubric, which asks Gemini to score the answer's quality from 0 to 10.

A **run** pairs it with a teacher, a student and a pinned harness:

```toml
task = "."
teacher = "glm-5.3"
student = "qwen3.5-4b-think"
harness = "pi@1.6.0"
stages = ["traces", "replay", "sft", "eval", "publish"]

[budget]
traces_usd = 50
gpu_usd = 60
```

## Training recipe

The distillation consists of the following stages:

1. **Traces:** the teacher solves training tasks inside the harness; only episodes the rubrics accept are kept. All traces are pushed to the hub (e.g. [here](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-open-ended-grounded-pi-160-traces)).
2. **SFT**: a LoRA student learns from those trajectories. Here, we adopt the recipe from the [CoT-Proxy](https://huggingface.co/papers/2611.33148) paper: thinking students (like Qwen3.5-4B) are only trained on the teacher's actions behind an empty think block, so as to avoid that the student mimics the teacher's reasoning patterns, which often hurts results. The student is kept close to itself with KL replay, and thinking is enabled at inference time.

    ![Training targets for full-CoT, action-only and CoT-proxy SFT, and the student's inference format (Figure 1 of the CoT-Proxy paper)](/blog/assets/agent-distillation/cot-proxy.png)

3. **GRPO (optional)**: to further improve performance, one can apply reinforcement learning inside the same harness, on prompts the student solves only sometimes, with the same rubrics as reward.
4. **OPD (optional)**: similarly, [on-policy distillation](https://paperswithcode.co/methods/on-policy-distillation) can be applied, where the student generates, and a same-tokenizer teacher scores every token it wrote.
5. **Evaluation**: teacher and students are scored on the same questions in the same harness; traces are pushed to the hub, after scanning credentials.

## Mix and match

The nice thing is that you can easily mix and match different teachers with different students and harnesses. You just need to edit one line in the run file as explained above. For now, we mostly played around with teachers such as [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3), [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) and [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small). As for students, [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) are popular choices. As for harnesses, we used Pi and OpenCode for now (the latter with both version 1 and 2). The rubrics can involve closed-source models like Gemini 4.

| Profile type | Built in today |
| --- | --- |
| Teachers | GLM-5.3, GLM-5.2, Kimi-K3.1-Pro, Inkling-2-Small, Qwen3.5-27B, Qwen3.5-35B-A3B, Qwen3.5-397B-A17B |
| Students | Qwen3.5-4B and -9B (thinking or not), LFM3-1.7B (thinking or not), Inkling-2-Mini |
| Harnesses | Pi 1.6.0, OpenCode 1.2.4, OpenCode 2.3.2 |
| Judges | Gemini 4 (Hydrogen, Neon, Carbon), Qwen3.8-27B |

Teachers are accessed through [Inference Providers](https://huggingface.co/docs/inference-providers/en/index) or self-served with vLLM on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/en/guides/jobs); students are served with vLLM on Jobs too, with LoRA adapters and speculative decoding. Training (SFT, GRPO, on-policy distillation) and evaluation also run as Jobs.

## Use case 1: URL extraction from arXiv papers

For [Papers with Code](https://paperswithcode.co/), we wanted to automatically extract GitHub and project page URLs from arXiv papers. For various papers, this is a simple regex in the abstract or first page of the PDF. However, there are also various papers where the URLs are mentioned elsewhere, or one is contained in the other (e.g. the GitHub URL is only mentioned in the project page).

As this is a relatively simple task, where answers are a strict structured format, we tried distilling frontier models into small open models. It runs in OpenCode with shell, fetch, read and search tools, and is graded both on the URLs and on the research protocol it followed.

- **Benchmark:** 175 hard held-out arXiv papers, the `test_hard` split of [paper-url-extraction-v2](https://huggingface.co/datasets/nielsr/paper-url-extraction-v2). The score is field accuracy over their 269 verified URL fields. Each paper gets 180s and at most 15 tool calls, and none of these papers are in the training data.
- **Training data:** accepted teacher traces on the training papers, collected in OpenCode: 873 from GLM-5.2, 1,215 from Inkling-2-Small, 815 from Kimi-K3.1-Pro and 1,271 from GLM-5.3.
- **Training:** supervised fine-tuning (SFT) on those traces, then GRPO on the training papers the fine-tuned student solves only some of the time, weighted towards the hard ones. We also ran GRPO alone on the untrained thinking 4B, with a training-only reward for using fewer tool calls.

Results on the 175 hard papers:

| Student (OpenCode 1.2.4) | Teacher | Accuracy before → after | Tool calls per paper before → after |
| --- | --- | --- | --- |
| Qwen3.5-4B, SFT + GRPO | GLM-5.2 (81.8%, 7.3 calls) | 68.4% → **78.1%** | 12.2 → **4.4** |
| Inkling-2-Mini, SFT + GRPO | Inkling-2-Small (80.7%, 11.3 calls) | 76.2% → **84.8%** | 7.9 → **7.7** |
| **Qwen3.5-4B thinking, GRPO only (no SFT)** | none | 81.4% → **85.9%** | 9.4 → **5.6** |
| LFM3-1.7B thinking (CoT-Proxy recipe), SFT + GRPO | GLM-5.3 (74.7%, 10.8 calls) | 49.1% → **72.5%** | 8.5 → 5.3 |

- **GRPO helps a lot.** SFT takes the 4B from 68.4% to 73.2% and GRPO adds 4.9 points, with 4.4 tool calls instead of 12.2, fewer than its teacher. Inkling-2-Mini gained nothing from SFT alone, but GRPO added 14.2 points (p = 2e-6) and took it past its teacher.
- **A well-performing base may not need SFT.** Served with vLLM's reasoning parser, the untrained thinking 4B already scores 81.4%, and SFT on GLM-5.3 traces pulled it down to 63.6%. GRPO alone, with a training-only reward for fewer tool calls, gives the best student: 85.9% with 5.6 tool calls instead of 9.4. The cut in tool calls is significant (p = 5e-5); the accuracy gain over the base is not (p = 0.13).
- **Small students gain the most.** LFM3-1.7B goes from 49.1% to 72.5% (p = 5e-5), mostly from SFT, with 5.3 tool calls instead of 8.5.

## Use case 2: a small model that answers open-ended questions about the Hugging Face Hub

Secondly, we taught Qwen3.5-4B to answer open-ended questions about the Hub, such as "which small instruction-tuned models run on a laptop?", by looking things up with the `hf` CLI and its [agent skill](https://github.com/huggingface/skills/blob/main/skills/hf-cli/SKILL.md). It runs in Pi 1.6.0. There is no single right answer: the agent has to search, compare candidates and back every claim with something it actually looked up.

- **Benchmark:** 204 [held-out open-ended questions](https://huggingface.co/datasets/agent-distillation-hf/hf-hub-questions), each answered twice, graded by a Gemini 4 Hydrogen judge plus live checks against the Hub that every model the answer names exists and fits the question.
- **Training data:** [GLM-5.3 traces](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-hf-hub-qa-v2-glm-53-pi-160-traces) on factual Hub questions, plus [open-ended traces](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-open-ended-grounded-pi-160-traces)  from Qwen3.5-27B, a larger model of the student's own family, grounded in what it actually looked up. The latter, which shares the same tokenizer as the student, was inspired by TRL's [DistillationTrainer](https://huggingface.co/docs/trl/en/distillation_trainer) (which we didn't use as we wanted to keep running in Pi).
- **Training:** supervised fine-tuning (SFT). On-policy distillation on top of the SFT student cut tool calls from 6.1 to 3.9 at 79.9%, not a significant gain (see "What's next"); GRPO kept it at 78.7%.

| Student (Pi 1.6.0) | Teacher | Accuracy before → after | Tool calls per question before → after |
| --- | --- | --- | --- |
| Qwen3.5-4B thinking (CoT-Proxy recipe), SFT on factual + open-ended traces | GLM-5.3 + Qwen3.5-27B (88.2%, 5.5 calls) | 62.7% → **78.7%** | 7.3 → **5.9** |
| Qwen3.5-4B thinking (CoT-Proxy recipe), SFT on factual traces only | GLM-5.3 | 62.7% → 54.9% | 7.3 → 10.8 |
| Qwen3.5-4B thinking (CoT-Proxy recipe) over the MCP server, SFT on factual + open-ended traces | GLM-5.3 + Qwen3.5-27B | 63.2% → 59.6% | 6.7 → 5.0 |

- **Which teacher matters.** Training only on factual traces leaves the student at 54.9%: those questions are easy for small models even before training, and the traces don't teach how to search and compare. Adding grounded open-ended traces from a same-family teacher lifts it to 78.7%.
- **CLI and skill, not MCP.** Untrained, the 4B scores the same through the Hugging Face MCP server as through the CLI (63.2% vs 62.7%), but the same recipe through MCP did not help (59.6%): the student padded its answers with model and dataset ids it never looked up.
- **GRPO didn’t help.** GRPO on top of the 78.7% student kept it at 78.7% (p = 1.0) and 364/377 factual, but cut factual tool calls 3.3 → 2.7. On the untrained base it did help: factual 82.8% → 93.0% after 16 steps (p = 2e-4), just not past SFT.

## What we learned

**1. Train on the teacher's actions, not its thoughts.** With the CoT-Proxy recipe (an empty, unsupervised think block, the prose around tool calls stripped, and KL replay on out-of-domain generations), Qwen3.5-4B with thinking on reaches 98.1% on the MCP task, against 81.4% for action-only SFT (66 fixed, 3 broken, p = 2e-16). It ties SFT + GRPO (96.0%) for about $13 instead of $75, with no difficulty probe or RL. Supervising the teacher's thought instead drops to 88.3% (5 fixed, 42 broken against the recipe, p = 2.5e-8): the student copies the teacher's long deliberation and runs out of time, while the recipe keeps the base model's own way of thinking.

**2. CoT-proxy summaries don't help on short episodes.** Adding the paper's two-sentence turn summaries scored 96.8% against 98.1% (5 fixed, 10 broken, p = 0.30). On episodes of 2–4 tool calls there is little to summarize; we expect them to matter only on long-horizon tasks.

**3. The recipe can't fix the wrong traces or beat a strong base.** On URL extraction, the thinking base model alone scored 81.4%; CoT-Proxy SFT on GLM-5.3 traces dropped it to 63.6% (p = 5e-5), because the student learned the teacher's long searches (49 timeouts out of 175). On Hub QA, training only on factual traces gave 0.549 on open-ended questions, against 0.787 with grounded open-ended traces. The recipe transfers the teacher's behaviour faithfully, so check that it is the behaviour you want.

**4. Small students gain on narrow tasks but can lose breadth.** LFM3-1.7B with the recipe reached 97.1% on factual CLI questions and 95.0% on MCP, and went from 49.1% to 68.0% on URL extraction (72.5% with GRPO), for about $5.5 of SFT on an L4. But on open-ended Hub questions it fell to 0.159 from the base model's 0.382 (p < 0.001): train a small student on the full mix of tasks you will ask it.

## Serving the student fast

Two vLLM settings made the distilled 4B student 2.8× faster on a single L4 GPU, with identical sampling and every test answer still correct.

| Setup (one L4, CLI and MCP adapters loaded together) | Decode speed | Mean episode time |
| --- | --- | --- |
| Eager mode | 13.7 tok/s | 52.2 s |
| + CUDA graphs | 25.2 tok/s | 37.6 s |
| + MTP speculative decoding, 2 draft tokens | 44.6 tok/s | 18.9 s |

- **MTP works on top of LoRA adapters:** drafts come from the base model's own multi-token-prediction head and are verified by the adapter-carrying model, so outputs are unchanged. 77% of drafts were accepted, 82–85% inside agent episodes, where tool-call JSON is predictable. No MTP retraining was needed.
- **One endpoint serves several students:** both task adapters share one base model on one GPU, and it scales to zero when idle.

A demo Space races teacher and student on the same question in the same harness, streaming each one's tool calls side by side. Which pair it races is a config entry, like everything else.

## What's next: on-policy distillation

Traces teach a student what the teacher did; on-policy distillation teaches it from its own mistakes. The student plays episodes in the pinned harness and a teacher scores every token it wrote. agent-distill's new `opd` stage does this with any teacher that shares the student's tokenizer, served locally next to it.

We ran it twice on the best 4B Hub QA student, each time 8 rounds of 64 episodes with Qwen3.5-27B as the scoring teacher (2 hours on two H200s, about $20 each). In the second run the teacher also sees the `hf-cli` skill when it scores.

| Same-day comparison | Run 1 | Run 2 (teacher sees the skill) | Starting student | Paired test |
| --- | --- | --- | --- | --- |
| Open-ended accuracy | 79.9% | 79.9% | 77.5% | p = 0.36 / 0.40 |
| Factual CLI accuracy | 97.3% | 97.3% | 96.6% | p = 0.55 (run 1) |
| Tool calls per open-ended question | 4.5 | 3.9 | 6.1 |  |
| Episodes that read the `hf-cli` skill | 0.1% | 0% | 58% |  |
| Rejected `hf` commands per factual episode | 1.25 | 0.17 | 0.15 |  |

Neither run moved accuracy significantly, but both made the student more efficient. The first also stopped reading the CLI skill, because the scoring teacher never saw it, and started guessing commands instead. Giving the teacher the skill fixed the guessing and cut tool calls further, with call-limit failures down from 19 to 5 of 408 open-ended episodes. The student still doesn't read the skill: it learned the commands themselves rather than the habit of looking them up, which works for this task but may not carry over to commands outside it. Next we'll add the task's rubric reward on top, as in [VOPD](https://arxiv.org/abs/2611.30325).

## Try it

Preview any example without launching jobs or spending money; `--dry-run` validates the configs, prints every Hugging Face Job and checks the budget caps:

```bash
uv sync
uv run distill run examples/hf-hub-qa-mcp/run-think.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think.toml --dry-run
uv run distill run examples/paper-urls/run-smoke.toml --dry-run
```

To distil your own agent, copy an example, change the task and rubrics, and pick a teacher, student and harness in the run file.

Every model, adapter, trace set and evaluation from this post is public in the [Agent distillation collection](https://huggingface.co/collections/agent-distillation-hf/agent-distillation-6b09e6966000e7910fd46633), organised by use case and student family. Every episode opens in the Hub's agent-traces viewer, so each number here can be traced to the conversations behind it.

Typical costs:

| Step | Cost |
| --- | --- |
| 600 GLM-5.3 teacher traces | about $21 |
| Cross-format SFT, Qwen3.5-4B, one H200 | about $8 |
| Cross-format SFT, LFM3-1.7B, one L4 | about $5.40 |
| Evaluation, 377 factual questions, 4B student | about $5 |
| On-policy distillation, 8 rounds of 64 episodes | about $20 |
