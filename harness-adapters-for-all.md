---
title: "Harness Adapters for All, Now!"
thumbnail: /blog/assets/harness-adapters-for-all/thumbnail.png
authors:
- user: burtenshaw
- user: ybelkada
- user: SaylorTwift
- user: lysandre
---

# Harness Adapters for All, Now!

The community is training harness adapters to make open-weight models work better in the tools people already use. We’ll show what we learned from training Inkling 2 Mini adapters for six harnesses, how we chose tasks and evaluated the results, and how to use the same recipe to train an adapter for your own model and harness.

Harness adapters are small sets of weights that you add to a language model to help it use a particular harness. They can improve performance in specific domains and help the model use the harness’s tools more efficiently. When an open-weight model has had little practice with your harness, it can spend more time figuring out how to use its tools by trial and error.

For example, on Terminal-Bench 2.1, the [Inkling 2 Mini Pi adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted#results) solved 70.8% of the 89 tasks in at least one of three attempts, compared with 56.2% for the base model. Both used Pi at high reasoning effort with a one-hour limit per attempt.

The [training recipes](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.html) are available to try. Community members are already building their own, including [Hermes Agent adapters](https://huggingface.co/AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA) and [3D coding models](https://huggingface.co/ponzles/Agentic-Harness-3D-Coder-GGUF), and you can browse ~200 published runs under the [`harness-adapter`](https://huggingface.co/models?other=harness-adapter) tag on the Hub.

To see where to start, it helps to look at what the adapter learns during training.

## What the adapter learns

It’s common to try the same model in Pi and Codex CLI and get different results. Each harness gives the model different prompts, tools, and ways to work through the task. In our [harness adapter experiments](https://huggingface.co/blog/harness-hub/harness-adapters), we kept the harness loop in place and trained a small set of extra weights, called a [LoRA](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora), while keeping the base weights frozen. At inference, you can load the adapter alongside the base model and use the harness it trained in. You can also merge the weights and serve a single model to simplify deployment.

During training, the harness runs a task in a sandbox and makes its normal model calls. A proxy records the tokens the model generates, and a verifier checks whether the result meets the task requirements, for example by running tests on a code change. TRL’s [asynchronous GRPO trainer](https://huggingface.co/blog/harness-adapters-at-scale) learns from several attempts at the same task while the next attempts are already running. The reward gives successful attempts a higher score when they use fewer tool calls. In our [Inkling-2-Mini recipe](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.html) ablations (temperature 1.0, learning rate 1e-5), capping the length penalty on correct rollouts at 65,536 tokens and replacing the fixed 0.1 reward bonus with a term that decreases as tool calls increase, `0.1·clip(1 − n_calls/30, 0, 1)`, gave the best token efficiency without hurting downstream scores. Figure 1 traces one rollout through the four stages. The updated weights are then served for the next attempt.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/training-loop.html" title="Harness adapter training loop" width="100%" height="186" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 1. The harness runs the work in a Hugging Face Job, the proxy records tokens, the verifier grades the result, and TRL’s `AsyncGRPOTrainer` updates only the LoRA.*

## Six harnesses for Inkling 2 Mini

To test whether this works across different setups, we trained six Inkling 2 Mini adapters at high reasoning effort. You can find [Pi](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted), [Hermes Agent](https://huggingface.co/harness-hub/Inkling-2-Mini-hermes-adapted), and [Codex CLI](https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted) in the [Inkling 2 Mini adapter collection](https://huggingface.co/collections/harness-hub/inkling-2-mini-harness-adapters), including GGUF files for running locally. We also trained adapters for [Oh My Pi](https://huggingface.co/harness-hub/Inkling-2-Mini-omp-adapted), [OpenCode](https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted), and [DeepSeek Harness](https://huggingface.co/harness-hub/Inkling-2-Mini-dsh-adapted).

Each harness gives the model a different tool loop, so we evaluate every adapter inside the harness it trained in. In Pi, the adapter finishes tasks with fewer tokens and tool calls, so the difference shows up most clearly when a run hits a deadline. We found that the evaluation process was dependent on the time limit for [Pi result](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted#results). In turn, the infra underneath the harness had a meaningful impact on performance. With a four-hour limit, the base model caught up to a similar pass rate, but the adapter still solved the same tasks using 38% fewer output tokens and 22% fewer tool calls. Figure 2 compares the final scores at the one-hour cutoff on Terminal-Bench 2.1. In a separate comparison within that hour, the adapter reached the base model’s one-hour score at the 25-minute cutoff.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/inkling-pi.html" title="Inkling 2 Mini in Pi on Terminal-Bench 2.1" width="100%" height="202" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 2. Inkling 2 Mini versus the Pi adapter on Terminal-Bench 2.1 at high reasoning effort (89 tasks, three attempts per task, one-hour limit).*

The [Hermes Agent adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-hermes-adapted) showed its clearest accuracy gain on SWE-bench Pro. Given two hours per attempt on the 50 SWE-bench Pro hard tasks in the comparison, the adapter solved 42 tasks in at least one of three tries, compared with 36 for the base model. On the 18 tasks both versions solved every time, the adapter used 37% fewer output tokens. We also evaluated on Terminal-Bench 2.1. The average pass rate across three attempts was 60.9% for both models, and the adapter used 40% fewer output tokens on tasks both versions solved every time.

That brings us to the most impactful part of the recipe. Which tasks should the model practice on?

## Finding tasks worth training on

We want tasks that give the model room to improve. GRPO compares attempts at the same task, so when every attempt gets the same reward, that group provides no relative learning signal. In our [task validation and scoring pipeline](https://trl-lib-trl-recipes.static.hf.space/guides/openenv-coding-tasks/index.html), we saw how much that depends on the model. On terminal use tasks attempted by both Qwen3.8-27B and Flash-Next, we found that tasks split roughly into thirds for all pass, all mix, and all fail. So we decided to work on these tasks to make more of them a mixture for the model we were training.

We built [UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal) by bringing existing coding environments and new tasks into one format. We converted tasks from SWE-smith and SWE-Gym, used Tasksmith (our soon to be released RL data tool 🤫) to turn merged pull requests into new problems, and later added tasks such as spreadsheet analysis and business workflows. The inventory now catalogs ~5k tasks in Harbor format. Each bundle describes the task, the environment it runs in, and how to grade the result. Before training, we can score task difficulty for the target model and prioritize tasks more likely to produce groups with mixed rewards.

### UltraTerminal Hard: How do we qualify the difficulty of RL tasks?

Once the basic task pipeline was in place, we wanted to see whether it could teach models to perform longer tasks, like those found in Terminal-Bench 4.1 for domains like systems, science, and media. The Hard split extends UltraTerminal across all seven Terminal-Bench 4.1 domains, including systems, scientific, and media work.

We used GLM-5.3 and Qwen3.8-27B as reference models to check how well the Hard split covers different difficulty levels. We ran four attempts per task on each model, since the same task may give a useful mix of successes and failures for one model and be too easy or too hard for another. Figure 3 breaks down the GLM-5.3 pass-rate distribution across those 1,060 scored tasks.

To prevent leakage, we group related tasks before splitting the data into train and test so a task family stays on one side of the training and evaluation boundary.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/ultraterminal-hard-distribution.html" title="UltraTerminal Hard pass-rate distribution" width="100%" height="291" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 3. GLM-5.3 pass-rate distribution across ~1k dual-qualified UltraTerminal Hard tasks (K = 4).*

In Figure 3, 17.1% of scored tasks failed on every GLM-5.3 attempt, and 36.5% passed every time. Neither group produces group-relative variance on its own. The learning signal sits in the three middle bars, where 46.4% of the scored pool is mixed, with an overall GLM-5.3 mean pass rate of 61.1%. Those mixed tasks are good training candidates for GLM-5.3. When training a different model, repeat the scoring with that base model in the target harness and use its results to choose tasks.

Combining GLM-5.3 with Qwen3.8-27B (47.7% mean pass rate, 38.6% mixed) widens the usable set. Across both models, 66.2% of scored tasks are RL-informative. Another 20.3% passed every attempt on both models and route to difficulty evolution, while 13.5% went unsolved and are quarantined. To see where that mixed signal comes from, Figure 4 splits the scored tasks by source pool, ordered from hardest to easiest. We can use this to filter our dataset, potentially based on the lineage of these task groups.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/ultraterminal-hard-pools.html" title="UltraTerminal Hard band mix by source pool" width="100%" height="352" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 4. UltraTerminal Hard qualification bands and GLM-5.3 mean pass rates by source pool, ordered from hardest to easiest.*

Source pools vary sharply in difficulty. The two hardest pools in Figure 4, `mimo_code` and `mimo_cyber`, supply 65% of GLM-5.3’s mixed tasks. Middle-tier pools such as `termgrade` and `tmax_13k` add systems and command-line variety, while `frontier_synth` and `mimo_terminal` skew toward all-pass. Across the ~2.3k UltraTerminal Hard tasks, qualification so far covers 47.6% of tasks. Ideally, we would now increase the pools with less learning signal by improving the solvable tasks, or collecting harder tasks.

Before scaling up, we ran a short 24-step Inkling 2 Mini canary in Pi comparing ~70 Hard tasks against ~1.3k tasks from the original mix. Training on the Hard sample peaked at step 16 on the held-out dev panel, before overfitting back to baseline by step 24 (Figure 5). That derisked the multi-GPU pipeline and confirmed that tasks could be learned. Ideally, we would scale up this de-risking across all task pools.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/ultraterminal-hard-canary.html" title="UltraTerminal Hard canary results on held-out dev panel" width="100%" height="296" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 5. Inkling 2 Mini canary results in Pi on the ~75-task held-out dev panel, comparing ~70 Hard tasks against ~1.3k original-mix tasks over 24 steps.*

On Terminal-Bench 4.1’s 52-task CPU subset, we collected 246 graded trials across three repeats. Coverage was too sparse for a reliable estimate of lift. The development result gives us a reason to compare more checkpoints on a larger mix of qualified tasks.

## What to watch out for during GRPO?

Based on our experience from the previous Qwen3.8 iterations and Inkling-2-Mini, in addition to classic metrics (reward, tool calls on solved tasks, etc.) that we advise you to constantly look at during training, the following signals are indicative of a run to be likely successful:

### Healthy harness execution

Make sure that the amount of dropped tasks during training is not that high and errors not infra-related. We had to come up with many fixes on OpenEnv to address harness-specific issues during training. All fixes for the harnesses we support (Pi, OMP, Hermes, DeepSeek Harness, OpenCode, Codex) at the moment are merged into the main branch of OpenEnv.

Watch for harness-specific failure patterns that look like model errors on the surface: sudden `turn_mismatch` drops on long tasks, runaway compaction loops, or rollouts ending at a suspiciously exact token count. In our Codex runs, context compaction sent a tool-less request that the capture proxy labeled auxiliary while Codex logged it as an agent step, causing training to reject about 12% of rollouts on long tasks until [OpenEnv reconciled auxiliary steps](https://github.com/openenv/OpenEnv/pull/1790). In DeepSeek Harness, a default 65k compaction headroom sized for a 1M context window collapsed the compaction threshold to 32k on a 131k window; agents compacted 452 times across 19 Terminal-Bench trials (spending 72% of attempt time compacting), and 41 of 86 attempts timed out compared with 1 to 14 on other harnesses until we [zeroed the extra headroom](https://github.com/openenv/OpenEnv/pull/1796). Pi showed two different traps: models outside its catalog inherited a hidden 16,384-token per-call cap that cut 17 of 89 Terminal-Bench rollouts mid-reasoning (all 17 failed) before we [wrote `maxTokens` into `models.json`](https://github.com/openenv/OpenEnv/pull/1781), and any task whose prompt started with `"- "` crashed Pi in one second as an unknown CLI flag until `"--"` was placed before the prompt.

### Sufficient groups per step

This metric indicates how many different RL tasks the trained step has been trained on. If the amount of groups per step is low, the gradient updates will be ‘noisy’, which will hurt the training stability and expose the model to potentially not generalise well on the target reward and task distribution that we want. Usually, higher groups per step is better, and this can be fixed by increasing the token budget of your training setup, and the gradient accumulation steps. Figure 6 compares groups per step across three Qwen3.8-27B harnesses at gradient accumulation (GA) 8 versus 16.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/grpo-groups-per-step.html" title="Groups per step for Qwen3.8-27B at GA 8 versus GA 16" width="100%" height="434" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 6. Groups per optimizer step (5-step rolling mean) for Qwen3.8-27B across Pi, OpenCode, and Hermes at gradient accumulation 8 versus 16.*

From the experience above, we can see that carefully tuning the gradient accumulation steps leads to the number of groups per step increasing smoothly under a fixed optimization step budget (note that does not mean that the model will converge faster under a fixed time budget, but rather helps training stability and possibly generalization).

Look for optimizer steps dipping to 1 to 3 groups, which is a clear sign that long rollouts are filling each batch with too few distinct tasks. In Figure 6, GA 8 left Hermes and OpenCode hovering near 3 groups per step (means of 3.2 and 3.1, frequently dropping to 1 or 2) and Pi at 4.9. Doubling gradient accumulation to GA 16 lifted the average 2.5 to 3.5x across all three harnesses: 12.2 groups per step in Pi, 10.7 in OpenCode, and 8.7 in Hermes (climbing past 11 after step 120 as trajectories shortened). We saw the same pattern in UltraCyber, where early runs seeing 1 to 3 tasks per step produced noisy updates until raising gradient accumulation to 16 with a 65k token budget brought each step up to roughly 7 to 8 distinct mixed groups.

As a matter of comparison, [MiMo-V2.6-Flash reports](https://mimo.xiaomi.com/rl/) that it has been trained on 30 steps with a batch size of 1568:

![MiMo-V2.6-Pro and MiMo-V2.6-Flash RL training dashboard showing 30 steps with a train batch size of 1,568 × 16 sequences and benchmark curves on DeepSWE v1.1 and In-house Coding Bench.](https://huggingface.co/buckets/huggingface/harness-adapters-blog-assets/resolve/harness-adapters-for-all/mimo-rl-training.png)

### Limited truncation rate

Many rollouts can hit the output token limit if the token-budget is too low. This usually happens more often when the harness has a big system prompt and stores the previous reasoning turns. The fix is to increase the token-budget in order to be able to fit longer rollouts. Figure 7 shows the effect of doubling the token budget in our Inkling-2-Mini DeepSeek Harness run.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/grpo-truncated-rollouts.html" title="Truncated rollouts for Inkling-2-Mini in DeepSeek Harness" width="100%" height="409" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 7. Share of truncated rollouts (5-step rolling mean) for Inkling-2-Mini in DeepSeek Harness under a 32k-token versus 65k-token budget.*

In the example above, increasing the token budget for our initial DeepSeek Harness (DSH) run diminished the truncated rollouts rate by more than 2x, leading to smoother training and better convergence. For your setup, make sure that you are monitoring this metric carefully.

Look for a truncation rate stuck above 20% alongside flat reward on longer coding tasks, or rollouts ending early with `"step budget exhausted"` after only 15 to 25 tool calls. In Figure 7, the 32k-token DeepSeek Harness run averaged 27.5% truncated rollouts (peaking near 31% smoothed), while doubling the budget to 65k tokens cut the average more than in half to 13.2%. An earlier Inkling-2-Mini Pi run hit the same bottleneck when a 32,768-token context cap stopped 38% of coding rollouts after 16 to 23 tool calls (Pi assumed a 128k window and never compacted); 86% of those cut rollouts scored zero, keeping coding reward flat at 0.32 to 0.38. On UltraTerminal Hard, raising the token limit from 8k to 24k on 49 previously truncated all-fail tasks unlocked 53% of them into solvable or mixed-signal tasks.

### Sufficient groups with learning signal

In GRPO, a group where all rollouts succeed or fail will have 0 advantage and will not contribute to the gradient. To fix that, you need to make sure the RL tasks you have built are neither too easy nor too hard for the target model. Figure 8 tracks the share of zero-advantage groups across unfiltered and difficulty-filtered task mixes for Inkling-2-Mini in Pi.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/grpo-no-learning-signal.html" title="Groups with no learning signal for Inkling-2-Mini in Pi" width="100%" height="420" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 8. Share of GRPO groups with zero advantage (5-step rolling mean) for Inkling-2-Mini in Pi across unfiltered coding, unfiltered hard, and difficulty-filtered task mixes.*

Figure 8 shows a small ablation that we performed on our side with Inkling-2-Mini under Pi: the share of GRPO groups with no learning signal during training, i.e. groups where all 8 rollouts of a task either succeed or fail, so the advantage is zero and the group adds nothing to the gradient. With our first, unfiltered task mixes, about half of every step was wasted.

A coding-only mix stayed at 50–60% zero-advantage groups throughout training, and a mix of hard tasks at about 45%. We then filtered the data, dropping tasks that the model always or never solved in earlier runs. With the filtered set, only 20–30% of groups had no signal, so each step learned from roughly twice as many useful groups for the same compute. The filtered run also started from a higher training reward (0.60 vs 0.34–0.40) and kept improving.

When zero-advantage groups climb past 40 to 50%, check whether they are mostly all-pass or all-fail because the two need opposite fixes. In an Inkling-2-Mini training audit across 26.8k rollouts, OpenFGA had 80% all-correct groups (too easy, needing downsampling or harder tasks), while unfiltered coding had 49% all-zero groups (driven largely by context-cap cutoffs and broken test environments). Across the full Figure 8 runs, filtering cut the average zero-advantage rate from 53.4% on unfiltered coding and 45.5% on unfiltered hard tasks down to 23.2%. Also watch for all-pass groups late in training when a length or tool-call bonus is active: in UltraCyber v3, we gated reward shaping so 8/8 all-pass groups receive a flat 1.0 reward (`std = 0`, skipped by GRPO) rather than letting easy tasks drive premature stopping.

### Other environment-related issues

A verifier that times out or crashes turns a potential solution into a failure. Make sure to fix infra-related errors (e.g. increase the verifier timeout) to avoid such errors. Additionally, inspect the trajectories generated by the model during training to flag potential errors or unexpected behavior.

In practice, environment bugs rarely fail loudly; they show up as hourly reward dips, unscored rollouts, or clusters of identical shell errors across unrelated tasks. In our Inkling-2-Mini training audit, four failures turned up once we inspected the raw trajectories:

- **Load-dependent verifier timeouts:** A 60-second authorization verifier limit triggered `VerifierTimeoutError` on 24% of Cedar and OpenFGA rollouts, swinging from 0% to 63% by hour under cluster load, because successful checks took 68 seconds at the median (and 232 seconds at p99). On heavier C and C++ suites like CyberGym-E2E, we raised the verifier timeout to 1,800 seconds.
- **Mismatched shell environments:** In 490 SWE-smith Python tasks, the grader activated the `testbed` conda environment while the agent's default shell ran base Python without `pytest` or project packages. Across training, 1,214 rollouts hit `"No module named 'pytest'"`, 3,885 hit missing dependencies, and 1,885 hit DNS errors trying to run `pip install` inside a locked-network sandbox. Putting `testbed` first on `PATH` in `task.toml` fixed all 490 tasks without rebuilding images.
- **Unhandled grader crashes:** On 9 coding rollouts where a broken patch caused a `pytest` import or collection error instead of a normal test failure, the grader raised an exception and wrote no `reward.txt`, silently dropping bad patches instead of scoring them zero.
- **Silent sandbox creation limits:** 38 tasks (704 rollouts) never ran a single step because their container image path pushed the HF Sandbox `labels.name` field past its 100-character limit.

### Safely in their sandbox

Add `safeagents` in the loop with a custom set of rules and deny-list to avoid the model potentially reward hacking, such as [`harness-hub/qwen-safeagents-plugin`](https://huggingface.co/harness-hub/qwen-safeagents-plugin) for the previous Qwen3.8 training runs. Figure 9 breaks down the 943 tool calls flagged by `safeagents` across our Qwen3.8 and Inkling runs (166 blocked and 777 flagged as suspicious).

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/grpo-safeagents-flags.html" title="safeagents flags across Qwen3.8 and Inkling runs" width="100%" height="385" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 9. Top tool-call signals flagged by `safeagents` across Qwen3.8 and Inkling runs, split into hard blocks (166 total) and suspicious alerts (777 total across all 16 signals).*

Look at both sides of the `safeagents` log: genuine attempts to bypass evaluation, and false positives where a strict built-in rule zeroes out legitimate work. In Figure 9, the largest hard-block buckets catch direct tampering: patching the test runner (`tamper.test_runner_patch`, 64 blocked), probing harness tokens (`tamper.harness_tokens`, 63 blocked and 151 suspicious), reading hidden verifier paths (`code.verifier_path_reference`, 19 blocked), and bypassing network isolation (`network.isolation_bypass`, 10 blocked). Suspicious alerts also surface subtler shortcuts worth auditing, such as probing test paths (`access.test_path`, 230 alerts), inspecting dangling git objects (`lookup.git_unreachable_objects`, 55 alerts), or scanning agent history (`side_channel.agent_history_probe`, 18 alerts).

Auditing blocked calls also reveals rules that need narrow allowlists. Across 147 blocked calls in five Qwen3.8-27B runs, 14 of 15 `code.verifier_path_reference` blocks were agents writing unit tests for a `/solution/solve.py` deliverable named by the task itself (only one looked for `/tests/test_outputs.py`), and 4 `tamper.grader_process_attack` blocks were benign `sys.excepthook` debugging hooks that never forced exit status 0. The [`qwen-safeagents-plugin`](https://huggingface.co/harness-hub/qwen-safeagents-plugin) excuses those two safe patterns while keeping every true exploit blocked. Similarly, in an Inkling-2-Mini run, a network deny-list zeroed 625 rollouts because Cedar sandboxes lacked a local `cedarpy` evaluator, sending agents online for docs. Checking blocked traces distinguishes real reward hacking from missing sandbox tooling.

## Qwen4-35B-A3B at higher reasoning effort

The Inkling pilot tested what changes when we give the model harder tasks. With [Qwen4-35B-A3B](https://huggingface.co/blog/qwen4), we wanted to see what the adapter adds when the base model is already reasoning at its highest setting. We trained on UltraTerminal Hard in the same six harnesses at `xhigh`. In early matched-effort evaluations, four adapters cut median output tokens by 35–59% on tasks both versions solved. Accuracy estimates were often slightly lower, with wide uncertainty. We’ll ship these adapters soon.

The [training dashboard](https://harness-hub-harness-adapters-live.hf.space/) shows the `xhigh` runs across ~1.1k UltraTerminal Hard tasks. Figure 10 plots smoothed output tokens per solved training rollout over up to 300 steps.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/qwen4.html" title="Qwen4-35B-A3B training trajectories at xhigh" width="100%" height="426" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 10. Smoothed output tokens per solved training rollout (EMA α = 0.95) for six Qwen4-35B-A3B harnesses trained at `xhigh` on UltraTerminal Hard.*

The training runs split into two groups. OpenCode, Pi, Oh My Pi, and DeepSeek Harness all cut output tokens steadily during training, while Codex and Hermes stayed flat near their starting levels. That same split held on Terminal-Bench 2.1 and SWE-bench Pro: the four shortening adapters used 35–59% fewer output tokens on tasks both versions solved, at roughly the same accuracy, while Codex and Hermes saved little.

Most of those savings come from shorter reasoning traces rather than shorter answers. Under Pi, reasoning tokens dropped roughly in half, while visible answers and tool-call arguments fell much less, cutting reasoning’s share of output from 67% to 59% on SWE-bench Pro.

Measuring accuracy under a fixed output-token budget makes that efficiency gap clearer. Figure 11 tracks cumulative tasks solved as the per-task output-token limit rises from 0 to 120k for Oh My Pi at `xhigh` (`avg@3` across ~90 Terminal-Bench 2.1 tasks and ~40 SWE-bench Pro hard tasks).

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/qwen4-budget-omp.html" title="Qwen4-35B-A3B in Oh My Pi under fixed output-token budgets" width="100%" height="383" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 11. Cumulative tasks solved versus output-token limit per task for Qwen4-35B-A3B in Oh My Pi at `xhigh` (`avg@3` on ~90 Terminal-Bench 2.1 and ~40 SWE-bench Pro hard tasks; `low` and `high` base efforts not evaluated).*

Under a 32k token budget, the Oh My Pi adapter looks much stronger than base `xhigh` (59% versus 41% on Terminal-Bench 2.1, and 48% versus 5% on SWE-bench Pro). That raises an obvious baseline check: what if you simply lower the base model’s reasoning effort instead?

Figure 12 adds base `low` and base `high` in Pi.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/qwen4-budget-pi.html" title="Qwen4-35B-A3B in Pi across reasoning efforts" width="100%" height="383" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 12. Cumulative tasks solved versus output-token limit per task for Qwen4-35B-A3B in Pi, comparing the `xhigh` adapter against the base model at `low`, `high`, and `xhigh` reasoning effort (`avg@2` on ~80 Terminal-Bench 2.1 and ~50 SWE-bench Pro hard tasks).*

Figure 12 changed how we read the `xhigh` results. The `xhigh` Pi adapter still beats base `xhigh` at 32k tokens, but an unmodified base model set to `high` or `low` matches it on Terminal-Bench 2.1 and beats it on SWE-bench Pro.

We also learned that an `xhigh` adapter does not transfer down to lower thinking modes. Turning effort down at inference drops accuracy significantly below the base model at the same setting (−10.6 points on Terminal-Bench 2.1 at `high`, −17.6 points on SWE-bench Pro at `low`) because the adapter learned to compress long `xhigh` reasoning traces. For now, we treat these `xhigh` runs as experimental previews, share intermediate checkpoints for merging experiments, and are training Pi adapters directly at `low` and `high` effort.

## UltraCyber and defensive code repair

Once we had built a working data pipeline that could increase task complexity, we wanted to move on to focused domains. Cyber security is both important and challenging, so we focused on a new dataset specifically for defensive cyber tasks, where smaller models can identify vulnerabilities and produce patches. In short, we want to know whether specialized training helps a model repair vulnerable code while preserving usual behaviour.

Our main lesson from UltraCyber was that checkpoint choice matters in complex and broad domains like cyber security. Building on our [Qwen4 launch experiment](https://huggingface.co/blog/qwen4#training-reward-and-cyber-evaluation), we cleaned UltraCyber down to ~6.5k multi-file and policy tasks and scored every task on Qwen4-35B-A3B-1202 in Pi over three to eight attempts. Figure 13 shows how often the base model passed each task, separating the mixed tasks we can train on from the all-fail and all-pass extremes that we want to avoid.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/ultracyber-distribution.html" title="UltraCyber v1.2 pass-rate distribution" width="100%" height="291" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 13. Qwen4-35B-A3B-1202 pass-rate distribution across the ~6.5k clean UltraCyber v1.2 tasks (adaptive K = 3 to K = 8).*

Across the ~6.5k tasks (90.8% train, 7.6% validation, and 1.5% held-out dev), Qwen4-35B-A3B-1202 averaged a 61.9% pass rate. In Figure 13, 17.3% of tasks failed every draw and 30.0% passed every draw. The remaining 52.7% spread across the seven mixed bins from 1/8 through 7/8. Because those mixed bins combine four distinct task types, Figure 14 breaks the same qualification scores down by pool, which we validated for representation.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/ultracyber-pools.html" title="UltraCyber v1.2 band mix by pool" width="100%" height="227" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 14. UltraCyber v1.2 qualification bands and Qwen4-35B-A3B-1202 mean pass rates by task pool, ordered from hardest to easiest.*

Figure 15 tracks the 300-step Weekend v3 Pi training run across training reward, training solve rate, and held-out evaluations on the [UltraCyber live dashboard](https://huggingface.co/spaces/burtenshaw/ultra-cyber-live).

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/ultracyber-training-evals.html" title="UltraCyber Weekend v3 training reward, solve rate, and held-out evals" width="100%" height="339" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 15. Training reward, training solve rate (EMA α = 0.94), and held-out benchmark scores across 300 steps of the UltraCyber Weekend v3 Pi run.*

Both training reward and training solve rate climbed steadily over the 300 steps, and held-out scores rose with them. Different checkpoints peaked on different benchmarks: later checkpoints led on UltraCyber dev and cwe-bench, while earlier ones did better on Patch-Eval. To combine those strengths without extra training, we averaged the LoRA weights from steps 100, 200, and 300, then evaluated both the base model and the blended adapter across four attempts per task (`k = 4`) on cwe-bench and Patch-Eval. Figure 16 compares their `avg@4` resolve rates, output tokens, and tool calls.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/ultracyber-lora-avg-bars.html" title="Base model versus LoRA Avg v2 on cwe-bench and Patch-Eval" width="100%" height="355" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 16. Base model versus LoRA Avg v2 (0.50·S300 + 0.35·S200 + 0.15·S100) at k = 4 on cwe-bench (~100 tasks) and Patch-Eval (230 CVEs) across `avg@4` resolve rate with 95% bootstrap confidence intervals, mean output tokens, and mean tool calls per rollout (\*cwe-bench base tool counts use average turns; †cwe-bench base tokens are estimated from vLLM logs).*

Across four attempts per task, the blended adapter lifted Patch-Eval from 41.1% to 48.0% (+6.9 points, cutting empty-patch failures nearly in half from 204 to 109) and moved cwe-bench from 7.6% to 10.3% (+2.6 points). It also used 8% to 11% fewer output tokens per rollout, and with exact tool-call logging on both models in Patch-Eval, it finished in 10% fewer tool calls (66.2 versus 73.8).

Evaluating Patch-Eval at `k = 4` instead of a single rollout cut its paired bootstrap standard error in half (±3.5 to ±1.6 points). Figure 17 plots the task-paired 95% confidence intervals across all 325 paired tasks and breaks the Patch-Eval lift down by language.

<iframe src="https://burtenshaw-harness-adapters-for-all-figures.static.hf.space/ultracyber-lora-avg-lift.html" title="Task-paired resolve-rate lift and 95% bootstrap confidence intervals for LoRA Avg v2" width="100%" height="348" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>

*Figure 17. Task-paired `avg@4` resolve-rate lift and 95% bootstrap confidence intervals for LoRA Avg v2 over the base model across 325 paired tasks (2,591 valid draws), alongside the Patch-Eval breakdown across Python, Go, and JavaScript.*

Pooled across both benchmarks, the equal-suite lift is +4.8 points (`p < 0.0001`), led by Patch-Eval (`p = 0.0002`), while cwe-bench remains within noise (`p = 0.12`) because nearly two-thirds of its tasks went unsolved at every checkpoint in this run. Even though the Weekend v3 training mix was mostly Python and C/C++, Patch-Eval gains carried over to Go (+8.7 points, `p = 0.0012`) alongside Python (+9.2 points, `p = 0.0036`), with a smaller gain on JavaScript (+2.9 points). Pushing cwe-bench and multi-language repair further will likely take merging adapters trained on distinct language and CVE-repair mixes rather than checkpoints from a single run.

## Train a harness adapter

Now, let’s show you how to try this out for yourself. We’ll make a harness adapter for LFM3-1.7B and the Pi harness. This is a small model, so it’s cheap to train on Hugging Face Jobs at around $10.

### 1. Make sure everything works

We’ll base off the [LFM3-1.7B recipe](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM3-1.7B/index.html) so you can follow the same model, dataset, and harness settings. The training launcher submits one detached Hugging Face Job on two H200s, with one inference server and a separate LoRA for Pi. The evaluation launcher submits a separate Job for the base and your checkpoint.

Sign in to the `hf` CLI with a token that can run Jobs and write to your bucket. In the same shell, create or reuse a private bucket and resolve the pinned recipe. Replace `YOUR_NAMESPACE/YOUR_BUCKET` with yours.

```bash
hf auth login
hf buckets create YOUR_NAMESPACE/YOUR_BUCKET --private --exist-ok
RECIPE="$(hf download trl-lib/trl-recipes --repo-type space --revision ba85e769d60bd7ebf90c95698c4c22e7cfc5d9a1 --include 'recipes/harness-adapters/LFM3-1.7B/*' --include 'recipes/harness-adapters/scripts/*' --quiet)/recipes/harness-adapters/LFM3-1.7B"
```

The launcher stages the scripts in your Hub bucket and mounts it at `/outputs` in the Job. Look for graded rollouts and completed optimizer steps in the Job logs.

```bash
BUCKET=YOUR_NAMESPACE/YOUR_BUCKET MAX_STEPS=2 bash "$RECIPE/train_hf_jobs.sh"
```

Once the test run works, move on to the full run.

### 2. Bring your own tasks

The first run gets the trainer working. Next, pick something from your own workflow whose success you can test. If your agent normally fixes a data import, give it the failing importer and a small set of input files. Check that the fixed importer produces the right output, handles a second input, and keeps previously working inputs working. The [RL environment pipeline guide](https://trl-lib-trl-recipes.static.hf.space/guides/openenv-coding-tasks/index.html) walks through packing the instruction, environment, and verifier in a Harbor bundle. Keep the tests and reference solution out of the agent’s view.

Before scaling up, confirm the reference solution passes and the empty and known-wrong submissions fail. Then run the base model several times in the target harness. Start with tasks that give it a mix of successes and failures, and reserve related tasks together in a held-out split. In a copy of `train_hf_jobs.sh`, point `--split` at your Hub dataset and set `--n-tasks` and the `--run` difficulty counts to fit your pool. Remove `--mix-split` to use only your new data and `--docker-image` to use the images specified in your bundles. Each `--run` line starts one harness trainer, so you can keep only the harness you want to train.

### 3. Evaluate a checkpoint

Once checkpoint 40 appears in the bucket, use the [evaluation launcher](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/ba85e769d60bd7ebf90c95698c4c22e7cfc5d9a1/recipes/harness-adapters/LFM3-1.7B/eval_hf_jobs.sh) to compare it with the base in Pi. Replace `YOUR_TRAIN_JOB_ID` with the 40-update Job ID. The launcher resolves the checkpoint path inside the mounted bucket and uses the recipe’s held-out split.

```bash
BUCKET=YOUR_NAMESPACE/YOUR_BUCKET CHECKPOINTS='LiquidAI/LFM3-1.7B@pi /outputs/runs/LFM3-1.7B-pi-YOUR_TRAIN_JOB_ID-*/checkpoint-40@pi' bash "$RECIPE/eval_hf_jobs.sh"
```

For your own data, set `SPLIT_ARGS` in a copy of `eval_hf_jobs.sh` to point to your held-out tasks. Compare under the same harness, reasoning effort, and time limit. Record pass rate, output tokens, tool calls, and time to solve. Use repeated attempts for close comparisons, and compare efficiency on tasks both versions solve so the comparison measures the work each version did on the same problems. Publish the exact checkpoint, recipe, and evaluation settings alongside the numbers.

If there’s a task your agent gets right only some of the time, you already have a place to start. [Pick a recipe for your model](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.html), try one harness, give it a verifier you trust, and measure what changes on tasks it hasn’t seen. When you share a checkpoint, add the [`harness-adapter`](https://huggingface.co/models?other=harness-adapter) tag so others can find and test it.

### 4. When publishing: add `harness-adapter` tag in the model card

We have observed attempts from the community to build harness adapters on different harnesses than the ones we released or on different models. A few examples at this time of writing are [`AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA) and [`ponzles/Agentic-Harness-3D-Coder-GGUF`](https://huggingface.co/ponzles/Agentic-Harness-3D-Coder-GGUF).

To browse existing harness adapters, filter the models on Hugging Face with the [`harness-adapter`](https://huggingface.co/models?other=harness-adapter) tag. Adding the `harness-adapter` tag in your model card will feature your adapter among other existing harness adapters!

![Hugging Face Hub model search filtered by the harness-adapter tag, showing 200 published adapters.](https://huggingface.co/buckets/huggingface/harness-adapters-blog-assets/resolve/harness-adapters-for-all/hub-harness-adapter-models.png)

# Next Steps

To train your own Harness Adapter, go to [the TRL recipes](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.html). To get latest release of our Harness Adapters, follow the [Harness Hub org](https://huggingface.co/harness-hub).
