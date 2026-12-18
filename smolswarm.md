---
title: "SmolSwarm: learning to collaborate through self-distillation"
thumbnail: /blog/assets/smolswarm/thumbnail.png
authors:
- user: loubnabnl
- user: lewtun
- user: edbeeching
- user: cmpatino
- user: aminediroHF
- user: lvwerra
---

# SmolSwarm: learning to collaborate through self-distillation

> *We show how a simple training recipe can turn open models into effective teammates, matching the performance of larger swarms with a fraction of the tokens.*



In an agent swarm, multiple agents work towards a common goal in parallel, exploring different approaches and building on each other's findings. While this allows swarms to tackle complex problems faster, the number of tokens consumed can quickly add up. For example, it took 1,000 agents nearly half a trillion tokens to build [PyBot](https://huggingface.co/spaces/HuggingFaceSwarms/scaling-swarms), a pure Python chatbot that rivaled SmolLM-360M on everyday conversations. That's a lot of tokens! At this scale, token efficiency becomes a critical question. **How much of what we achieve by scaling the number of agents could we achieve by training them to collaborate more effectively?**



To investigate this question, we developed **SmolSwarm**, a simple, open recipe for training agents to collaborate via a message board. We fine-tuned Qwen3.5-9B on examples of its own successful collaborations, a simple form of self-distillation, and evaluated the resulting model in swarms of up to 16 agents on two math benchmarks.

<div style="width: 100%; aspect-ratio: 640 / 250; max-height: 410px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/hero-scaling-curves-static.html" title="AoPS Bench accuracy by swarm size and derived latency" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>

### Our key findings



- **Self-distillation makes smaller swarms more token-efficient.** A team of four post-trained agents achieves comparable accuracy to a team of sixteen base-model agents while consuming substantially fewer tokens.
- **You can train small and swarm big.** Despite training exclusively on teams of four, the benefits of self-distillation persist as we scale to sixteen agents. On the hardest AoPS problems, the gap between the trained and base models grows to 11.2 percentage points.
- **Collaboration improves the accuracy–latency trade-off.** Four collaborating agents outperform a single agent given the same token budget while achieving more than a 2.4× speedup in derived latency on both benchmarks.
- **Better problem-solvers aren't necessarily better teammates.** Fine-tuning on individual solutions improves solo accuracy but reduces team performance. Training on collaborative trajectories improves both.



To make it easy for others to train their own swarms, we're open-sourcing the full recipe behind SmolSwarm, including:



- [**SmolSwarm-9B**](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B), our self-distilled version of Qwen3.5-9B optimised for multi-agent collaboration.
- [**Training datasets**](https://huggingface.co/collections/HuggingFaceSwarms/smolswarm), including curated trajectories from successful swarm collaborations.
- [**Training and evaluation code**](https://github.com/huggingface/smol-swarm), covering the full recipe from data generation and filtering to post-training and evaluation.
- [**Pi Swarm**](https://github.com/huggingface/pi-swarm), a Pi extension for running your own agent swarms directly from the terminal.



Although we tested this recipe on mathematics, there's nothing inherently mathematical about it. In principle, it applies to any task where agents can collaborate and their solutions can be verified. **So how do you train a swarm of your own?**

## From individual to collective reasoning

When faced with a difficult problem, there are several ways to spend additional inference compute. We can let a single agent think for longer, sample multiple independent solutions and take a majority vote, or allow multiple agents to work together and share their findings.



The latter approach is particularly appealing because agents can benefit from each other's discoveries while working in parallel. It also introduces a new challenge: agents need to decide what to communicate, when to communicate it, and how to incorporate information from their teammates.



To see what this looks like in practice, let's follow a team of four Qwen3.5-9B agents as they tackle a math problem. We run our swarms using [Legion](https://github.com/huggingface/legion), the same open-source framework we developed for PyBot. Each agent receives the same problem, its own sandboxed Python environment and access to a shared message board. **There is no hierarchy or predefined division of labour.** Agents decide for themselves how to approach the problem, what to share with their teammates and whether to revise their answers based on what they learn.

<div style="width: 100%; aspect-ratio: 640 / 600; max-height: 600px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/clean-replay.html" title="A team of four Qwen3.5-9B agents collaborating on competition math problems" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



But today's open models are predominantly trained as solo agents. How often does this kind of collaboration emerge out of the box? And how do we know whether it's a better use of inference compute than letting a single agent think for longer? Recent work such as [Avalon-M1](https://www.gr.inc/releases/avalon-m1) and [s³](https://scalingswarms.com/) has shown that agents can learn to coordinate through reinforcement learning with collective rewards. We were curious how far we could get with a much simpler approach: **learning from the model's own successful collaborations.**



Before diving into the training recipe, let's first establish how to measure whether collaboration actually pays off.

## Evaluating collaboration

The challenge in evaluating a swarm is disentangling the benefits of collaboration from those of simply spending more inference compute. After all, four agents working independently get four chances to solve a problem, even if they never exchange a single message.



Following [Recursive Collective Intelligence](https://arxiv.org/abs/2611.32606) and [Avalon-M1](https://www.gr.inc/releases/avalon-m1), we compare three strategies for spending an inference budget (extended reasoning, independent sampling and collaborative reasoning) along three dimensions: accuracy, token efficiency and latency.

| Group | Metric | Budget | What it measures |
| --- | --- | --- | --- |
| Single agent | **Solo** | 1 agent | Mean accuracy of one agent working alone |
| Single agent | **Serial solo** | Full team (sequential) | One agent given the team's combined token budget in one run |
| k independent agents | **Vote@k** | Full team (parallel) | Majority vote across k non-communicating runs |
| Swarm (k teammates) | **Team@k** | Full team (parallel) | Mean accuracy of k agents collaborating on the shared board |

Our primary metric is **Team@k**, the average accuracy of the individual agents in a team of size *k*. Each agent submits its own final answer, with no majority vote or external selector. This allows us to measure whether agents become better problem-solvers through interaction with their teammates.

### Token efficiency and latency

Two strategies can consume the same number of tokens but take very different amounts of time to arrive at an answer. For example, four agents generating 10,000 tokens each in parallel could, in principle, finish four times faster than a single agent generating 40,000 tokens sequentially.

<div style="width: 100%; aspect-ratio: 640 / 280; max-height: 350px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/derived-latency.html" title="derived latency" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



As the example above illustrates, the speedup from parallelism depends on how much of the work can be performed independently. An agent that needs to wait for a teammate's result introduces a sequential dependency, reducing the potential speedup. We therefore track two complementary measures of inference efficiency:



- **Total output tokens.** We sum the tokens generated by all agents over the course of a task, including those used for communication. For our token-matched baselines, we allocate the same aggregate output token budget to a single agent or multiple independent agents.

- **Derived latency.** Following [Avalon-M1](https://arxiv.org/html/2611.32539v1#A3.SS2), we replay each swarm's execution at fixed inference speeds of 15,000 prefill and 50 decode tokens per second, retaining the measured execution time of tool calls. Each agent has its own clock, which advances independently until it receives a message from a teammate. The swarm's latency is given by the longest chain of dependent work across all agents.



This allows us to compare inference strategies independently of fluctuations in serving load and request queuing.

### Collaboration dynamics

Accuracy alone tells us little about how agents work together. A swarm might arrive at the correct answer because its members build on each other's discoveries, or because they independently solve the same problem in silence.



To better understand how collaboration emerges and evolves during training, we track several behaviours on the shared message board:



- **Messages per team.** How frequently do agents communicate?
- **Silent agents.** What fraction of agents never post a message?
- **Silent teams.** What fraction of teams complete a task without a single agent posting a message?
- **Reply rate.** How often do agents respond when a teammate mentions them?
- **Coordination share.** What fraction of all tool calls are devoted to communicating with teammates?



These metrics give us a way to study how prompting and training change the behaviour of a swarm, even when its overall accuracy remains similar.

### Benchmarks

We focus on competition mathematics, where problems are challenging, answers are readily verifiable, and the cost of generating training trajectories is relatively low. We evaluate on two benchmarks:



- **AoPS Bench.** 400 held-out competition math problems from the Art of Problem Solving subset of Nemotron-SFT-Math-v4.
- **SmallMath.** 600 problems from MathArena spanning six difficulty levels, which we use to measure generalisation beyond the training distribution.

## Prompting smol models to collaborate

Our first attempt at building a swarm was rather anticlimactic. We gave four copies of Qwen3.5-9B a shared message board, asked them to solve a problem together, and waited. In over half of the runs, no agent posted a single message.



Much like the early days of language models before instruction tuning, we suspected that careful prompting could go a long way towards eliciting the behaviours we wanted. So before embarking on training, we set out to answer a simpler question: **how far can we get with prompting alone?**

### From solo agents to study groups

We started by framing the swarm as a study group, encouraging agents to share intermediate results, cross-check each other's work and resolve disagreements before submitting their answers.



This simple change substantially increased communication and pushed team accuracy well ahead of independent majority voting. However, roughly half of the agents still remained silent, while others were all too willing to agree with their teammates without independently verifying their claims.

### Encouraging independent verification

To address these failure modes, we refined two components of the agent's instructions: the shared team prompt (`team.md`) and the wake-up prompt (`loop.prompt`) that agents receive when they pause before finishing a task.



We focused on three behaviours:



- **Share early.** Communicate an initial approach before diving into lengthy calculations.
- **Verify independently.** Check a teammate's claim using a different method before agreeing.
- **Avoid blind agreement.** Stick with your own answer unless a teammate identifies a concrete error.



The evolution of our team prompts is shown below.



<div style="width: 100%; aspect-ratio: 640 / 1290; max-height: 1270px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/prompt-compare.html" title="Prompt progression: Minimal, Stage 1, and Stage 2 (final)" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



Over the course of these two iterations, the proportion of silent agents fell from 84% to 37%, while the fraction of mentions receiving a reply tripled. Team@4 accuracy on AoPS Bench improved by 12.6 percentage points, surpassing both independent majority voting and token-matched serial reasoning.



<div style="width: 100%; aspect-ratio: 640 / 650; max-height: 790px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/prompt-steering-plots.html" title="Three-stage prompt steering on AoPS benchmark and board collaboration diagnostics" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



We use this final prompt for all subsequent swarm experiments, including those with the base model.

### From prompting to training

Prompt engineering gave us something particularly useful: a way to generate examples of successful collaboration using the very model we wanted to improve. **Could we distil these behaviours back into the model itself?**

## Learning from successful collaborations

With a prompt that reliably elicits collaboration, we now have all the ingredients for a simple self-distillation recipe. We run the model in teams, collect the resulting trajectories, and fine-tune it on examples of successful collaboration.



<div style="width: 100%; aspect-ratio: 640 / 325; max-height: 410px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/smolswarm-recipe.html" title="A recipe for training a swarm through self-distillation" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



The tricky part is deciding which trajectories to keep. After all, an agent can arrive at the correct answer without ever interacting with its teammates, or simply copy a correct answer from the message board. Neither behaviour is particularly useful for teaching a model to collaborate.

### Generating swarm trajectories

We start with competition math problems from the Art of Problem Solving (AoPS) subset of NVIDIA's Nemotron-SFT-Math-v4 dataset. After removing duplicates, problems with missing figures or ambiguous wording, and setting aside our evaluation set, we're left with 4,703 training problems.



For each problem, we launch a swarm of four Qwen3.5-9B agents using the prompts developed in the previous section. Each swarm produces up to four training trajectories, one from the perspective of each agent, giving us a total of 18,098 trajectories.

### What makes a good teammate?

We filter these trajectories along three axes:



- **Correctness.** Both the individual agent and its team must arrive at the correct answer.
- **Trajectory quality.** We discard trajectories containing broken tool calls, repetitive loops, empty agreements or unverified changes of answer, as well as those exceeding the model's context window.
- **Collaboration.** The agent must share its answer on the message board, and the swarm must exhibit at least one interaction between teammates, such as a direct reply, a mention or an answer revision after reading the board.



Interestingly, requiring agents to share their answers alone eliminates roughly a third of the correct trajectories. Even with our improved prompts, many agents still prefer to solve problems in silence.

<div style="width: 100%; aspect-ratio: 640 / 390; max-height: 500px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/filter-demo.html" title="SFT trace filtering animation" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



This leaves us with **FineSwarms-Math**, a dataset of 4,119 trajectories covering 1,953 unique problems and 102.4 million tokens.

### Self-distillation

We then fine-tune Qwen3.5-9B on these trajectories using [TRL](https://github.com/huggingface/trl). Each training example captures the interaction from a single agent's perspective. We compute the loss only on that agent's own responses, masking out tool outputs and messages from its teammates.



This distinction is important. We want the model to learn how to respond to information shared by its teammates, while treating their contributions as part of its environment. The main hyperparameters are shown below:



| Training parameter | Value |
| --- | --- |
| Base model | Qwen3.5-9B |
| Training method | Full-parameter SFT |
| Training trajectories | 4,119 |
| Total tokens | 102.4M |
| Tokens contributing to the loss | 52.6M |
| Learning rate | 1 × 10⁻⁵ |
| Learning rate schedule | Cosine |
| Effective batch size | 32 |
| Epochs | 3 |
| Context length | 131,072 |
| Hardware | 1 × NVIDIA B300 |
| Training time | ~13 hours |

## Results

How much of a difference does training on 4,119 self-generated trajectories make? We evaluated SmolSwarm-9B and its base model, Qwen3.5-9B, across two competition math benchmarks, varying both the number of agents and how they spend their inference budget.



### Self-distillation makes swarms more efficient

Let's return to the question we posed at the beginning of this article. How much of what we achieve by scaling the number of agents can we achieve by training them to collaborate more effectively?



On AoPS Bench, four SmolSwarm-9B agents achieve 76.0% accuracy using an average of 75,600 output tokens per problem, outperforming sixteen base-model agents (74.6%) that consume approximately 360,000 output tokens, a 4.8× reduction in output tokens (see the opening figure).



The benefits of self-distillation also extend beyond the training distribution. Despite training exclusively on AoPS problems, SmolSwarm-9B improves Team@4 accuracy on SmallMath from 80.5% to 85.2%, with virtually no change in derived latency.



<div style="width: 100%; aspect-ratio: 640 / 380; max-height: 485px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/sft-vs-base-results.html" title="Qwen3.5-9B vs SmolSwarm-9B Team@4 results" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>

### Train small, swarm big

All of our training trajectories were generated with teams of four agents. What happens when we increase the size of the swarm at inference time?



Encouragingly, the benefits of self-distillation persist as we scale to teams of eight and sixteen agents. On AoPS Bench, SmolSwarm-9B continues to improve with team size, reaching over 82% accuracy with sixteen agents.



But these aggregate scores hide an interesting pattern. To see where the gains are coming from, we break down performance by problem difficulty.



<div style="width: 100%; aspect-ratio: 640 / 320; max-height: 340px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/aops-difficulty-scaling.html" title="AoPS Bench accuracy by difficulty" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



On easy problems, both models quickly approach perfect accuracy. On hard problems, however, the gap between them widens as we add more agents. With four agents, SmolSwarm-9B outperforms the base model by 7.8 percentage points. With sixteen agents, this gap grows to **11.2 percentage points**.



We observe a similar pattern on SmallMath, despite training exclusively on AoPS problems. While both models achieve near-perfect accuracy on the three easiest levels, self-distillation improves the accuracy of eight-agent swarms by 7–13 percentage points on the three hardest levels.



<div style="width: 100%; aspect-ratio: 640 / 475; max-height: 535px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/smallmath-difficulty-scaling.html" title="SmallMath accuracy by difficulty" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



Taken together, these results suggest that **training agents to collaborate can improve the returns to inference-time scaling**, particularly on challenging problems.

### When does collaboration pay off?

So far, we've compared swarms of different sizes. But given the same token budget, would we be better off letting a single agent think for longer or sampling several independent solutions?

Across both benchmarks, communicating teams consistently outperform majority voting over four independent attempts. They also outperform a single agent given the entire team's token budget, while taking less than half the time to arrive at an answer.



On AoPS Bench, four collaborating SmolSwarm-9B agents achieve 76% accuracy compared with 65% for token-matched serial reasoning. On SmallMath, the corresponding figures are 85.2% and 80.3%.



In other words, collaboration allows us to improve accuracy and reduce latency simultaneously.

### Better problem-solvers aren't necessarily better teammates

There's a possible alternative explanation for these results. By fine-tuning on thousands of successful math trajectories, we may simply have trained a better math model. Would we see similar improvements in swarm performance if we trained on solutions generated by individual agents?



To find out, we trained a second model, **Solo-SFT**, using the same training recipe and pool of problems as SmolSwarm-9B. This time, we generated four independent solutions per problem and applied the same correctness and quality filters.



The resulting dataset contained 8,059 trajectories and 66 million supervised tokens, giving Solo-SFT roughly 25% more training tokens than SmolSwarm-9B.

<div style="width: 100%; aspect-ratio: 640 / 375; max-height: 480px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/solo-sft-ablation.html" title="Solo SFT ablation on AoPS Bench: accuracy across Solo, Serial solo, and Team@4 alongside Team@4 board communication diagnostics" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



The results were surprising. While Solo-SFT improved individual accuracy from 50.5% to 54.2%, its performance in a team of four **fell from 69.8% to 60.6%**.



Looking at the message board gives us a clue as to why. Nearly 80% of Solo-SFT agents never posted a message, and over half of all teams completed their task without exchanging a single message.



|  | Qwen3.5-9B | Solo-SFT | SmolSwarm-9B |
| --- | --- | --- | --- |
| Solo accuracy | 50.5% | 54.2% | **58.0%** |
| Team@4 accuracy | 69.8% | 60.6% | **76.0%** |
| Silent agents ↓ | 37.2% | 79.1% | **14.8%** |
| Silent teams ↓ | 11.0% | 57.6% | **5.3%** |
| Messages per team | 6.2 | 1.6 | **8.8** |



Fine-tuning on individual solutions appears to reinforce the tendency of agents to work in isolation. Training on collaborative trajectories, on the other hand, improves both individual and collective performance.



## What's next?

So far, we've taught agents to collaborate by showing them examples of successful teamwork. How much further can we push things by rewarding them directly for the performance of their team?



We've started exploring this question using reinforcement learning (RL). Following [s³](https://scalingswarms.com/), we initialise our policy with SmolSwarm-9B and train teams of four agents using GRPO, with each agent receiving the same reward based on the team's average accuracy. This gives agents an incentive to help their teammates succeed, even when they've already solved the problem themselves.



<div style="width: 100%; aspect-ratio: 640 / 375; max-height: 480px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/rl-reward-curve.html" title="Multi-agent RL reward curve" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>

After an initial increase in average reward in the first 20 steps, the training curve is rather flat and progress has stalled. However, when we evaluate an early checkpoint on our downstream benchmarks, a more interesting picture emerges.



<div style="width: 100%; aspect-ratio: 640 / 375; max-height: 490px;">
<iframe src="https://huggingfaceswarms-smol-swarm-figures.static.hf.space/rl-vs-sft.html" title="Base vs SFT vs RL Team@4 comparison" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" referrerpolicy="same-origin" loading="lazy"></iframe>
</div>



We see improvements in team accuracy on both benchmarks, alongside fewer silent agents and greater participation on the message board.



These are preliminary results, and we're still exploring how to scale multi-agent RL effectively. Stay tuned!

---
