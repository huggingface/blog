---
title: "Swarms, Solos, Messageboards, and Artifactory: When does it help to let a swarm talk?"
thumbnail: /blog/assets/training-swarms-part-2/thumbnail.png
authors:
- user: burtenshaw
- user: kashif
---

# Swarms, Solos, Messageboards, and Artifactory: When does it help to let a swarm talk?

*Part 2 of a blog series on how to build Agent Swarms from scratch. [Read part 1](https://huggingface.co/blog/training-swarms#our-first-experiment-four-agents-ordering-numbers).*

In this series, we want to train agents to collaborate in multi-agent systems. We want to do it locally, and we want to do it cheaply, so that it can be fun! In Part 1, each of four small agents received one number, and training helped them share their numbers and return a sorted list. That shows a small model can learn to communicate, but the task is somewhat contrived. No single agent could see all four numbers, so there was no single-agent baseline to measure the team against. That leaves the question this series keeps asking: when agents communicate, does it help, or did we only spend more compute?

In Part 1, each agent held information the others needed. Here we ask when it’s worth spending tokens on communication. At the same generation budget, does sharing lead to better answers? At the same answer quality, does it get us there sooner? We start with the first question on a laptop. We run the same questions with clues split across agents and with every clue visible to everyone.

## What do we expect from a multi-agent system?

We want agents to solve harder tasks together or solve the same tasks faster. The sketch shows what that could look like using the same model in every setup. Higher means more tasks solved. Farther left means less time to answer.

<iframe src="https://huggingface-training-swarms-part-2-figures.static.hf.space/quality-latency.html" title="Illustrative comparison of answer quality and time" width="100%" height="560" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>

In this sketch, the team moves up by sharing useful clues and left by doing work in parallel. In practice, the time saved has to outweigh the time spent coordinating. We have a **solo** agent performing the task, a slower **serial solo**, an improved but slower **independent vote of 4 agents**, and an improved faster **communicating team**.

To measure what communication adds, compare the team with independent agents at the same token budget. To measure speed, compare how long each setup takes to reach the same solve rate.

## What’s the baseline for a swarm?

We’ll use the evaluation ladder from *[Recursive Collective Intelligence: Emergence on an Equal-Budget Ladder in Multi-Agent LLM Systems](https://huggingface.co/papers/2611.32606)*. The ladder tests when communicating agents beat independent attempts at the same cost.

We compare three ways to spend the same token budget on the same questions. **Serial solo** gives one agent the entire budget. An **independent vote** splits it across four agents and takes their most common answer. A **communicating team** adds a message board before the vote. Here’s what that looks like with 4,096 generated tokens per question.

| **System** | **What we buy with 4,096 tokens** |
| --- | --- |
| Serial solo (Solo) | Give one solver the whole allowance to work through the problem and submit an answer. |
| Independent vote (maj@4) | Give four copies up to 1,024 tokens each. Keep their work private and take the most frequent final answer, with a tie rule fixed in advance. |
| Communicating Team (Team@4) | Give the same four copies the same total allowance. They can spend some of it writing messages, read what the others sent, then submit answers under the same voting rule. |

Suppose four agents answer independently to some question and give answers **B, A, A, A**, whilst the correct answer is B. One agent got it right on its own, but the majority vote picks A. If the agents can talk, the agent that chose B could share the evidence behind its answer. If two others switch to B, the team gets it right. We want to measure **how often sharing evidence leads to a better answer than voting on independent attempts**.

| **Metric** | **How to read it** |
| --- | --- |
| **Solo accuracy (pass@1)** | The share of questions one independent attempt gets right. |
| **Majority vote (Maj@n)** | The share of questions the most common independent answer gets right. |
| **pass@n** | The share of questions where at least one of n independent attempts is correct. If just one of four gets it right, pass@4 counts that question as a success. |
| **Matched budget** | How many independent attempts the swarm’s generated tokens would buy. That number sets the vote and pass@n baselines. |
| **Margin** | Swarm accuracy minus pass@n at the matched budget. A positive margin means the swarm solved a larger share of questions. |

The evaluation ladder raises the bar at each level. At **level 1**, the swarm beats one ordinary independent attempt. At **level 2**, it beats the vote from as many independent attempts as its tokens would buy. At **level 3**, it beats **pass@n** at that same cost. Pass@n gives the independent group credit whenever *any* of its answers is correct. We can calculate it after the fact using the answer key. A team that clears this bar can do more than pick well from independent answers.

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/buckets/huggingface/training-swarms-blog-assets/resolve/part-2/evaluation-ladder.png" alt="Three levels of collective intelligence, from beating a single independent attempt to beating the vote and pass@n at the matched budget" width="100%">
  <figcaption>The equal-budget evaluation ladder. <a href="https://huggingface.co/papers/2611.32606">He et al., Figure 2</a>.</figcaption>
</figure>

For example, a team that generates as many tokens as six ordinary solo attempts faces maj@6 and pass@6. In our practical example below, Serial solo gets the whole team’s generation cap in one attempt. We calculate pass@4 from the four independent answers to see how often a correct answer was available.

Select@4 is another way to use four independent attempts. A separate model call reads the four answers and chooses one. Pass@4 tells us how often a perfect selector could succeed on those same answers. The laptop experiment uses the independent vote. Select@4 is a useful baseline for future runs, especially when answers are too different to vote on.

## How can agents communicate?

We’ll use HiddenBench to explore how four agents reach a decision. They all receive clues pointing to a plausible wrong answer, and each starts with different private evidence. In one evacuation-site problem, the shared-context protocol lets agents share facts with comments. One agent reports that three agents independently picked Lunar Base. Even the agent with all the facts follows that lead, and all four answer incorrectly. When fact forwarding is added, one agent passes along a clue about the cleared landing pads, and all four answer correctly in that run. [He et al., Figure 6(b)](https://huggingface.co/papers/2611.32606)

The figure below shows the accuracy margin for each communication protocol. Each protocol faces its own pass@n reference because each spends a different number of completion tokens.

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/buckets/huggingface/training-swarms-blog-assets/resolve/part-2/hiddenbench-protocols.png" alt="HiddenBench accuracy margins over token-matched pass@n for debate and evidence-sharing protocols, with 95% intervals" width="75%">
  <figcaption>HiddenBench communication protocols. <a href="https://huggingface.co/papers/2611.32606">He et al., Figure 5(b)</a>.</figcaption>
</figure>

Across those decisions, the ordinary blackboard, where agents send messages, scored **36.9%**. That was enough to beat the independent vote. Several agents voting for the same decoy make a surprisingly easy opponent. In the fact-forwarding protocol, the agents were told the facts were split and asked to pass along their own evidence. They scored **95.9%**, about 31 percentage points above independent pass@n, while spending the equivalent of 6.2 independent attempts. The ordinary board spent 8.6. For another point of comparison, a single agent given *all* the facts at equal budget scored 94.2%.

[Table 2](https://huggingface.co/papers/2611.32606). HiddenBench results by communication protocol

| Protocol | Accuracy | n<sub>B</sub> | Margin | Level |
| --- | ---: | ---: | ---: | ---: |
| *Debate: members exchange answers and reasons* |  |  |  |  |
| Blackboard | 0.369 | 8.6 | −0.331 | 2 |
| Debate, 2 rounds | 0.688 | 8.8 | −0.015 | 2 |
| Debate, 3 rounds + hint | 0.841 | 11.1 | +0.109 | 3 |
| *Evidence: members pass on their facts* |  |  |  |  |
| Shared context | 0.881 | 7.9 | +0.190 | 3 |
| Fact forwarding | 0.959 | 6.2 | +0.310 | 3 |
| Shared context + forwarding | **0.972** | 6.0 | **+0.328** | 3 |
| *Full-information agent, equal budget* | *0.942* |  |  |  |

A **facts-only blackboard** enforces the rule in software. An agent can copy a line of evidence to the shared board. If it adds its recommendation, the host rejects the post. An agent might still spend tokens arguing for Lunar Base in private. The board keeps that argument out of three other agents’ contexts, where each might spend more tokens following the same false lead.

## What changes when one agent can solve the problem?

If you give multiple agents the same hard science question, the same clues are less helpful. In He et al.’s tests across six benchmarks where agents all saw the same information, debate, a shared blackboard and a coordinator agent all scored at or below the token-matched vote for Qwen3.5-9B.

In DocSweep, every agent could open the same documents, but the facts needed for an answer were spread across more documents than one agent could read within its limit. The team assigned different documents to different readers, then combined their findings into one answer. It beat pass@n at a matched generation budget. In other words, the team answered more questions correctly than the independent runs could cover, even if we used the answer key to pick a correct response whenever any of those runs produced one. [DocSweep results and setup, Section 5.2](https://huggingface.co/papers/2611.32606)

He et al. also trained a 9B model on turns from its own group conversations. After one generation, a solo agent scored the same. Yet on questions that both generations could solve alone, the trained team gained 17.7 percentage points when the facts were split. It got better at using the other agents.

Accuracy is only half the decision if you’re waiting for an answer. In General Reasoning’s preliminary Avalon-M1 report, one agent tackling AIME 2026 was allowed to think for as many output tokens as an organisation with up to eight hires. Both reached **96.7%**. [General Reasoning](https://www.gr.inc/releases/avalon-m1) estimates latency by replaying the run, accounting for tokens and tool time along the longest chain of dependent work.

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/buckets/huggingface/training-swarms-blog-assets/resolve/part-2/avalon-aime.png" alt="AIME 2026 accuracy versus derived latency for a single agent, extended thinking, and an organisation with up to eight hires" width="75%">
  <figcaption>AIME 2026 in the preliminary Avalon-M1 release. <a href="https://www.gr.inc/avalonm1.pdf#page=21">General Reasoning, Figure 6</a>.</figcaption>
</figure>

The ordinary Solo run finished in about five minutes with a lower score. Serial solo took about 32 minutes with the organisation’s token budget. The organisation reached the same score in about ten minutes. To see how much of that speedup comes from communication, we’d also compare with independent agents running in parallel and include the time needed to pick a result.

We can ask two questions about the same swarm. Give each setup the same generation budget and see which produces better answers. Then give each setup the same deadline and see what quality it reaches. The second comparison also works for tasks scored on a scale. If we grade code by the fraction of tests it passes, we can compare how long Serial solo, Select@4, and Team@4 each take to reach the same score. For derived latency, count the longest chain of dependent work, including the final selection step.

Even when every agent starts with the same information, they can discover different things as they work. If one agent tries a change and measures an improvement, the others can test it in their own solutions. A failed experiment can save teammates from repeating it. On tasks where we can score each submission automatically, we’d compare the best result from independent agents with the best result from several small teams, using the same number of agents and the same deadline. In short, this shows us whether sharing improves results at the same time.

## Practical: Swarm on a laptop

To understand this properly, let’s run a small swarm on your laptop and evaluate it. You’ll use one local model to compare Serial solo, an independent vote, and Team@4 sharing clues before it votes. Start with one question, then inspect the clues the agents posted and see whether reading them changed the team’s answer.

### 1. Set up and run one question

Install uv and llama.cpp first. On macOS, use Homebrew.

```bash
brew install uv llama.cpp
```

On Linux, follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) and the [llama.cpp installation guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md). On Windows, follow the uv guide and install llama.cpp with Winget. See the [llama.cpp Windows installation guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md#winget-windows). Open a new terminal and make sure `uv` and `llama-server` are on your PATH. The exercise calls `llama-server` directly to start the local model.

```powershell
winget install llama.cpp
```

Install the Hugging Face CLI, then pull the scripts and recorded results from the [public Hugging Face bucket](https://huggingface.co/buckets/burtenshaw/training-swarms). You can download them without signing in. These commands work in a terminal on macOS, Linux, or Windows PowerShell.

```bash
uv tool install --upgrade huggingface_hub
hf buckets sync hf://buckets/burtenshaw/training-swarms/part-02 ./swarm-evaluation
cd swarm-evaluation
```

Run the quick check. On first use it downloads the pinned 2.50 GB model and benchmark. The script starts a local model server and shuts it down when the run finishes.

```bash
uv run exercise.py --quick
```

The script runs one development question twice at a 64-token cap, once with split clues and once with shared clues. The terminal prints the results. Look for `swarm-results/dev/summary.json` for scores and `swarm-results/dev/records.jsonl` for the clues and answers.

### 2. Inspect what the agents shared

From the exercise folder, run `messageboard.py` to print the shared clues, individual answers, and final votes for both cases.

```bash
uv run messageboard.py
```

Start with the independent vote. If it picked the wrong answer but one of its four agents got it right, `pass@4` is `True`. Then compare `swarm` with `hidden_board`. Both spend tokens choosing clues to post, but only `swarm` gets to read the board before voting. Did reading the board change the answer?

### 3. Run the full 60 questions

To run both budgets on all 60 held-out questions, drop the flag. This took about 40 minutes on our 64 GB M3 Max, excluding the initial download.

```bash
uv run exercise.py
```

To explore our saved responses without loading a model, regrade the copy you pulled from the bucket.

```bash
python3 summarize.py results/heldout --output replay.json
```

### 4. Recreate the figures

From the exercise folder, run the [figure script](https://huggingface.co/buckets/burtenshaw/training-swarms/resolve/part-02/generate_figures.py) to draw the score heatmap and paired-interval plot from the saved results. Both PNGs are written to `figures/`.

```bash
uv run generate_figures.py
```

To plot your own run, use `uv run generate_figures.py --summary swarm-results/heldout/summary.json`.

### How the comparison works

We used one four-bit [Qwen3-4B-Instruct-2507](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) model. Each agent had its own context. We reserved HiddenBench questions 1–5 for development and used the remaining 60 as paired tests. Every system saw the same shuffled answer choices on the same question. The host kept the answer key for grading.

Serial solo uses one agent with the full token cap. With split evidence, it saw the shared clues and the private clues assigned to one seat, rotating seats across questions. Each member of a four-agent setup saw the clues for its own seat. With shared evidence, Serial solo saw every clue at once, as did each of the four agents. We ran both versions with 64- and 128-token caps. The four-agent setups divided the cap equally.

Each solver could think privately before choosing a letter. In the communicating team, agents had to decide which fact to forward. Each agent had up to four generated tokens to name a clue it could see, or pass. The host copied the original text to the board, dropped duplicates and rejected anything outside that agent’s packet. Each agent then spent its remaining allowance thinking and voting. A seeded tie rule was identical across teams.

We also ran a **hidden-board control**. We took the very same forwarding decisions, charged their tokens, and let each agent remember what it had tried to send. We hid the delivered board and ran the private reasoning and voted again. Comparing these two teams tests what a teammate gained by *reading* the messages. Comparing the visible board with the independent vote tests whether the whole exchange was worth its cost.

### What did communication achieve?

Each entry is the number of questions solved out of the same 60. The chart labels Serial solo as Solo. Pass@4 gives the independent team credit if any member chose the correct answer. All 7,200 model calls completed, and all 3,120 final answers were valid choices.

<iframe src="https://huggingface-training-swarms-part-2-figures.static.hf.space/heldout-scores.html" title="Held-out HiddenBench scores by system, token cap, and evidence setting" width="100%" height="500" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>

With **split evidence**, the visible board beat the vote by 10 questions at the larger cap. It recovered 15 that the vote missed and lost five that the vote got right. That’s a gain of 16.7 percentage points, with a paired 95% interval from +3.3 to +30.0. This shows that agents were more likely to incorporate correct information and disregard misleading clues.

With **shared evidence**, every board delivered zero new facts. Yet the team solved 29 questions at either cap, 11 more than the independent vote. At the 128-token cap, Serial solo saw every clue and solved 24 questions. The board’s gain over the independent vote was 18.3 points (paired 95% interval +6.7 to +30.0). Hiding the board reduced the score from 29 to 17. This reveals that agents were also likely to update their context based on facts.

<iframe src="https://huggingface-training-swarms-part-2-figures.static.hf.space/paired-intervals.html" title="Paired accuracy differences with 95% intervals" width="100%" height="790" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>

The visible board tied independent pass@4 on split facts at the larger cap (22 each) and exceeded it on shared facts (29 versus 21). With split clues, forwarding could supply an agent with new information. With shared clues, it could draw the agent’s attention back to a fact it already had.

The laptop run used the same model weights throughout. To test whether a team can learn to coordinate, we’d run Team@4 before and after fine-tuning on successful traces from its own conversations. Then we’d compare it with a checkpoint trained on solo traces from the same tasks. That would help us tell whether training on team experience improves how the agents work together.

## Conclusion

On HiddenBench, a facts-only board helped four agents beat independent voting at the same generation cap, even when everyone started with the same clues. Sharing can bring in a missing fact or bring an overlooked clue back into focus. Next, we’d test whether training on successful team conversations improves coordination on new tasks.
