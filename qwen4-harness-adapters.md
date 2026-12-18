---
title: "The finest Qwen4 harness adapters: a single LoRA adapter for efficient agentic coding at every reasoning level"
thumbnail: /blog/assets/qwen4-harness-adapters/thumbnail.png
authors:
- user: ybelkada
- user: burtenshaw
- user: SaylorTwift
- user: lysandre
- user: joelniklaus
- user: lewtun
---

# The finest Qwen4 harness adapters: a single LoRA adapter for efficient agentic coding at every reasoning level

Think like `high`, spend like `low`. On SWE-bench Pro Hard, our Qwen4-35B-A3B harness adapter at `high` reasoning effort uses **21% fewer output tokens per solved attempt** than the base model at `low`. At `high`, both models achieve a solve rate of **69.3%** (avg@3, the mean solve rate over three attempts per task).

Figure 1 shows how accuracy and token use change as you switch between `low`, `high` and `xhigh`. The [model card](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted#results) compares the adapter with the base model. The chart uses a different set of tasks for token counts because it includes only those solved by every model shown.

<div style="width: 100%; max-width: 860px; height: max(555px, calc(830px - 55vw));">
<iframe src="https://harness-hub-harness-adapters-figures.static.hf.space/pareto-anim.html" title="Accuracy and output tokens per solved attempt on SWE-bench Pro and Terminal-Bench 2.1" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>
</div>

*[Figure 1](https://huggingface.co/buckets/huggingface/harness-adapters-blog-assets/resolve/qwen4-harness-adapters/pareto-anim.png). Each line connects the three reasoning levels for one model. Switch benchmarks to compare the runs.*

[Get the adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) or run the [merged GGUF](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF) locally with llama.cpp.

## What is Qwen4-35B-A3B-pi-adapted?

[Harness adapters](https://huggingface.co/blog/harness-adapters-at-scale) are small sets of weights trained with reinforcement learning (RL) inside an agent harness, the software that gives the model its prompts and tools. We use [low-rank adaptation (LoRA)](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) to train those weights while keeping the base model frozen. An adapter can reduce the number of output tokens and tool calls per solved task. It can also improve scores on benchmarks like Terminal-Bench 2.1 and SWE-bench Pro.

Since releasing our [first harness adapters](https://huggingface.co/harness-hub/models), we’ve added support for more harnesses, higher reasoning efforts and newer models you can run locally.

Our goal with Qwen4-35B-A3B-pi-adapted was to train **one adapter for all three reasoning levels** in the [Pi coding agent](https://github.com/earendil-works/pi). We’re also sharing the training recipe. We used TRL’s [`AsyncGRPOTrainer`](https://huggingface.co/docs/trl/main/en/async_grpo_trainer) to train on software engineering and terminal tasks from our [UltraTerminal dataset](https://huggingface.co/datasets/harness-hub/UltraTerminal).

The community has built adapters for other harnesses and models, too. You can browse them on the Hub with the [`harness-adapter` tag](https://huggingface.co/models?other=harness-adapter).

## GRPO training at a single reasoning level

Our previous recipes used [Group Relative Policy Optimization (GRPO)](https://huggingface.co/docs/trl/main/en/grpo_trainer) at a single reasoning level. We trained the first Pi adapter for Qwen3.8-27B with thinking disabled. Later runs used the default reasoning level in the chat template, and the [Qwen4 preview adapters](https://huggingface.co/collections/harness-hub/qwen4-35b-a3b-harness-adapters) trained at `xhigh`.

With [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), we found that gains at one reasoning level didn’t reliably transfer to the others. One possible explanation lies in the chat template. It changes a sentence in the system prompt to tell the model how much effort to use. An adapter trained at a single effort sees only one version of that instruction.

We saw better transfer across harnesses at the same reasoning level in our early Qwen3.8-27B experiments. Community members reported similar results. Figure 2 illustrates the difference.

<div style="width: 100%; max-width: 860px; height: max(505px, calc(800px - 55vw));">
<iframe src="https://harness-hub-harness-adapters-figures.static.hf.space/effort-transfer.html" title="How a single-effort adapter transfers across reasoning levels and across harnesses" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>
</div>

*[Figure 2](https://huggingface.co/buckets/huggingface/harness-adapters-blog-assets/resolve/qwen4-harness-adapters/effort-transfer.png). An adapter trained at `high` sees a different instruction at `low` and `xhigh`.*

## Related work

How do other teams train models that support multiple reasoning levels? We compared how they select the effort, how they organize RL training and how they reward efficiency. Table 1 summarizes the approaches.

<details>
<summary>Table 1. How reasoning models control effort and reward efficiency</summary>

| Work | Effort control | Training | Reward or loss |
|---|---|---|---|
| [Nibbling (Base Labs)](https://labs.baseten.co/articles/nibbling-open-source-post-training) | Discrete levels from low to xhigh on Inkling 2 Small | Domain-specific GRPO, then multi-teacher on-policy distillation (MOPD) with \\(\beta = 0.2\\) | Mean-centered rewards, no division by the standard deviation or response length, and an importance sampling cap of 2. Coding cost counts output tokens, 0.2 × input tokens and 50 × tool seconds. STEM tasks penalize correct solutions only above the 75th percentile. |
| [MiniMax-M4, §6.2.3](https://huggingface.co/papers/2612.11484) | Discrete levels for agents | Joint CISPO training, then MOPD | Capped token and turn penalties above each prompt and budget group’s lower quantiles. The penalties decay exponentially, with \\(C_{\max} < 1\\). |
| [Baidu ERNIE](https://huggingface.co/papers/2611.32131) | Discrete levels | Joint GSPO with a dense KL penalty | A length penalty with a buffer at low and medium. The highest level uses a token-summed reverse KL penalty against a frozen reference policy with \\(\beta = 0.5\\) and no length penalty. |
| [DeepSeek-V4.1-Flash, §5.1.4](https://huggingface.co/papers/2609.19969) | Scalar budget \\(b \in [1,100]\\) | Joint RL, then on-policy distillation (OPD) | Capped linear token penalty with an exponentially decaying price \\(k(b) = k_0 \exp(-(b-b_{\min})/\tau)\\). Rewards are centered per prompt and budget. |
| [Kimi K3](https://huggingface.co/papers/2607.24653) and [DeepSeek-V4](https://huggingface.co/papers/2606.19348) | Discrete levels | Specialist RL, then multi-teacher OPD | Separate teachers per domain and effort use threshold or length penalties. Kimi counts tool arguments. Reverse KL distillation combines the teachers. |
| [ORBIT](https://huggingface.co/papers/2601.08310) | Discrete levels from low to xhigh | Sequential RL, weight averaging, then multi-teacher OPD | Binary, verifiable rewards with progressively shorter limits (32k, 16k, 8k and 4k) and no length penalty. Distillation uses reverse KL. |
| [Nemotron 3](https://huggingface.co/papers/2512.20848) and [Inkling](https://thinkingmachines.ai/news/introducing-inkling/) | Discrete levels or a scalar in \\([0,0.99]\\) | Supervised fine-tuning (SFT), then joint RL | An effort tag in the prompt and an effort-dependent per-token cost. NVIDIA also teaches hard budgets by truncating 3–12% of SFT examples. |
| [ThinkDial](https://huggingface.co/papers/2508.18773) | Three discrete modes | Mode-specific SFT, then DAPO | A tier-weighted min–max length reward covers reasoning and answer tokens. A separate penalty (±0.5) discourages moving reasoning into the answer. |
| [L1 / LCPO](https://huggingface.co/papers/2503.04697), [BudgetThinker](https://huggingface.co/papers/2508.17196), [e1](https://huggingface.co/papers/2510.27042) and [LASER-DE](https://huggingface.co/papers/2505.15612) | Token budget or relative budget \\(r \in [0.2,1]\\) | Budget-conditioned GRPO | Exact or maximum lengths (L1), quadratic penalties (BudgetThinker), hard thresholds (e1) or step rewards (LASER-DE). |

</details>

Most of these methods train jointly across reasoning levels, but their reward functions vary. Some cap the efficiency reward to avoid a collapse in output length. Others tune the length reward for each reasoning level.

Nibbling also counts input tokens to encourage the model to inspect its inputs more efficiently. Some methods, including ERNIE and ORBIT, omit the length penalty at the highest effort. Others, including DeepSeek-V4.1-Flash, MiniMax-M4 and Nibbling, apply a small penalty that decays as effort increases. Either way, the model has more room to reason at the highest effort.

## Baseline

We continued to use GRPO for the RL stage and started with a simple baseline. We duplicated each of the 447 tasks from the hard subset of [UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal) across all three reasoning levels.

During a GRPO step, the model runs the same task at `low`, `high` and `xhigh`. Each effort gets its own group of attempts, called rollouts. As Figure 3 shows, we compare rollouts within each group and average the three losses for a single update.

<div style="width: 100%; max-width: 860px; height: max(485px, calc(775px - 55vw));">
<iframe src="https://harness-hub-harness-adapters-figures.static.hf.space/multi-effort-grpo.html" title="One GRPO step for the same task at low, high and xhigh reasoning effort" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>
</div>

*[Figure 3](https://huggingface.co/buckets/huggingface/harness-adapters-blog-assets/resolve/qwen4-harness-adapters/multi-effort-grpo.png). Each reasoning level contributes one third of the loss.*

We use the same tool-call budget at every effort. The length penalty grows linearly from the first token and reaches its cap at 8k, 16k and 32k tokens for `low`, `high` and `xhigh`, respectively.

Let \\(E\\) be the set of three reasoning levels. Averaging over \\(e \in E\\) gives the final loss

$$
\mathcal{L}_{\mathrm{multi}}(\theta)
= \frac{1}{3} \sum_{e \in E} \mathcal{L}_{\mathrm{GRPO}}^{(e)}(\theta).
$$

<details>
<summary>Expand the GRPO loss for each reasoning level</summary>

For a task \\(x\\) sampled from \\(\mathcal{D}_e\\), the old policy generates a group of \\(G\\) rollouts at effort \\(e\\). We compute each rollout’s advantage \\(\hat{A}_i^{(e)}\\) relative to the other rollouts in that group.

$$
y_1,\ldots,y_G \sim \pi_{\mathrm{old}}(\cdot \mid x,e)
$$

The token importance ratio compares the probability of the same token under the current and old policies, given the preceding tokens.

$$
\rho_{i,t}(\theta) =
\frac{\pi_\theta(y_{i,t} \mid x,e,y_{i,\lt t})}
{\pi_{\mathrm{old}}(y_{i,t} \mid x,e,y_{i,\lt t})}
$$

Writing \\(\rho = \rho_{i,t}(\theta)\\) and \\(A = \hat{A}_i^{(e)}\\), the clipped objective for one token is

$$
s_{i,t} = \min\bigl(\rho A,\ \mathrm{clip}(\rho,1-\varepsilon,1+\varepsilon) A\bigr).
$$

We average over the tokens in each rollout and then over the group. The expectation is over tasks and sampled rollouts.

$$
\mathcal{L}_{\mathrm{GRPO}}^{(e)}(\theta)
= -\mathbb{E}\left[
\frac{1}{G} \sum_{i=1}^{G}
\frac{1}{|y_i|} \sum_{t=1}^{|y_i|} s_{i,t}
\right].
$$

</details>

The baseline uses the default GRPO advantage normalization. It subtracts the group’s mean reward from each reward and divides the result by the group’s standard deviation.

## Variants inspired by the literature

On solved tasks, the baseline’s output length at `high` began to approach that of `low`. [Baidu ERNIE](https://huggingface.co/papers/2611.32131) and [ORBIT](https://huggingface.co/papers/2601.08310) report similar behavior. We tested changes to the advantage calculation, the length penalty and the mix of training tasks.

### Remove the default GRPO normalization

For a group of \\(G\\) rollouts sampled for a fixed prompt and effort \\((x,e)\\), standard GRPO computes the advantage of rollout \\(i\\) from its reward \\(r_i\\) and the group mean \\(\bar r\\).

$$
\hat{A}_i = \frac{r_i-\bar r}{\mathrm{std}(r)+\varepsilon},
\qquad \bar r = \frac{1}{G}\sum_{j=1}^{G} r_j
$$

The verifier gives each rollout a score \\(v_i\\) of 1 for a pass or 0 for a failure. For correct rollouts, we add a length term that depends on the reasoning effort and a bonus for using fewer tools. Together, these two terms form an efficiency adjustment \\(b_i\\) that is small relative to the reward for correctness.

$$
b_i = \alpha_{\mathrm{len}} s_{\mathrm{len}}(y_i;e)
+ \alpha_{\mathrm{tool}} s_{\mathrm{tool}}(y_i)
$$

$$
r_i = v_i(1+b_i)
$$

What happens when every rollout in a group solves the task? All rollouts earn the same correctness reward of 1. That constant cancels when we subtract the mean and has no effect on the standard deviation.

$$
r_i-\bar r = b_i-\bar b, \qquad
\mathrm{std}(r) = \mathrm{std}(b)
$$

Substituting these terms into the GRPO advantage gives the following approximation when \\(\mathrm{std}(b) \gg \varepsilon\\).

$$
\hat A_i^{\mathrm{GRPO}}
= \frac{b_i-\bar b}{\mathrm{std}(b)+\varepsilon}
\approx \frac{b_i-\bar b}{\mathrm{std}(b)}
$$

This creates two failure modes in groups where every rollout passes, as analyzed in [Baidu ERNIE, Proposition 4.1](https://huggingface.co/papers/2611.32131).

1. **Small efficiency differences get amplified.** In a group with both passes and failures, the standard deviation of rewards might be 0.50. An efficiency difference of 0.02 then contributes about 0.04 to the advantage. If every rollout passes and the standard deviation falls to 0.02, the same difference contributes about 1. That’s as large as a typical pass/fail signal.
2. **The penalty loses its effort dependence.** The length penalty grows half as fast at `high` as at `low`. When length dominates \\(b_i\\), the same factor scales both the numerator and denominator of \\((b_i-\bar b)/\mathrm{std}(b)\\) and cancels out. As more groups solve the task on every attempt, `high` comes under the same pressure to shorten its outputs as `low`.

Dropping the standard deviation from the denominator (`scale_rewards="none"`) gives the mean-centered advantage used in our Dr. GRPO run. When every rollout passes, it reduces to

$$
\hat A_i^{\mathrm{Dr.\,GRPO}} = r_i-\bar r = b_i-\bar b.
$$

The correctness term still cancels, but \\(b_i-\bar b\\) stays at its original scale. This preserves the gentler length penalty at `high`. Figure 4 compares the two calculations on the same rollouts.

<div style="width: 100%; max-width: 860px; height: max(505px, calc(790px - 55vw));">
<iframe src="https://harness-hub-harness-adapters-figures.static.hf.space/std-inflation.html" title="Standard GRPO and mean-centered advantages for mixed and all-correct groups" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>
</div>

*[Figure 4](https://huggingface.co/buckets/huggingface/harness-adapters-blog-assets/resolve/qwen4-harness-adapters/std-inflation.png). Switch from a mixed group to one where every rollout passes to see how normalization changes the advantages.*

### Adapt the length penalty to each reasoning level

Some methods put a floor under the length penalty. Below that threshold, shortening an answer earns no further reward. This can prevent the model from producing excessively short answers.

Our baseline penalty grows linearly up to the 8k, 16k and 32k token caps. We also tested caps based on the median number of tokens the base model used on tasks it solved at each reasoning level.

### Keep a small penalty at `xhigh`

We also wanted some efficiency gains at `xhigh`. Following DeepSeek-V4.1-Flash, MiniMax-M4 and Nibbling, we kept a length penalty at every effort but reduced its weight as effort increased.

In the Dr. GRPO run (J1), we measured both output tokens \\(T_i\\) and tool calls \\(N_i\\) relative to the other passing rollouts in the group. Let \\(P\\) be the set of passing rollouts. We penalized only the excess above the 25th percentile of each measure, scaled by the token and tool-call budgets \\(L_e\\) and \\(B_e\\). Here \\([z]_+ = \max(0,z)\\).

$$
g_i =
\frac{[T_i-Q_{0.25}(T_P)]_+}{L_e}
+ \frac{[N_i-Q_{0.25}(N_P)]_+}{B_e}
$$

We applied the penalty only to passing rollouts in groups with at least two passes.

$$
r_i = v_i - \mathbb{1}[v_i=1]\,\mathbb{1}[|P|\ge 2]\,
\min(0.6,k_e g_i)
$$

We set \\(k_e\\) to 0.4, 0.1 and 0.03 for `low`, `high` and `xhigh`, respectively. The cap of 0.6 ensures a pass always earns more than a failure. We then centered the rewards without dividing by the standard deviation.

### Limit the share of tasks the model always solves

When every rollout passes, the only differences in reward come from efficiency. In the filtered runs, we dropped every task the base model solved on all three attempts at a given effort and kept only 10% of the tasks it never solved. In J1, we brought back 5% of the always-solved tasks so the model still had a small incentive to shorten answers on easy tasks.

### Summary of experiments

Table 2 shows how we combined these changes. Values separated by slashes correspond to `low`, `high` and `xhigh`, in that order.

| Run | Advantage | Length penalty and tool reward | Floor | Tasks |
|---|---|---|---|---|
| Baseline | Standard GRPO | Length penalty \\(0.2\min(1,T/L_e)\\) with \\(L_e\\) = 8k / 16k / 32k. Tool bonus \\(0.2\max(0,1-N/30)\\). | None | All 447 tasks at all three efforts |
| Filtered data + adapted reward | Standard GRPO | Same form with base model medians of 8,192 / 12,288 / 24,576 tokens and 14 / 15 / 21 tool calls | None | Drop always-solved tasks and keep 10% of never-solved tasks |
| Filtered data + floored reward | Standard GRPO | Same as the adapted reward | 8,192 tokens at `high` and 12,288 at `xhigh` | Same filtered data |
| Dr. GRPO (J1) | Mean-centered | Group-relative penalty with weights 0.4 / 0.1 / 0.03, capped at 0.6 | 25th percentile of passing rollouts | Filtered data + 5% of always-solved tasks |
| J1c | Mean-centered | Same as J1 | Same as J1 | Resume J1 from step 150 to 180 with 40% of always-solved tasks |

## Final results

We compared the training signals with end-to-end evaluations in Pi to see how much each run shortened the model’s answers and whether it still solved the tasks.

### Evaluation setup

We ran the candidate checkpoints and the base model through Pi on Terminal-Bench 2.1 (89 tasks, four hours per attempt) and the hard subset of SWE-bench Pro (51 tasks, two hours per attempt). Agent timeouts counted as failures. We ran three attempts per task at `low`, `high` and `xhigh` and report the mean solve rate (avg@3).

We compared accuracy on tasks graded for both models. For the [released checkpoint](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted#results), that covers 86 of 89 Terminal-Bench tasks and all 51 SWE-bench Pro tasks. For cost, we compared output tokens and tool calls per solved attempt on tasks both models solved at the same effort.

### Training signals

The baseline’s outputs got shorter at every effort. Comparing steps 1–20 with steps 101–120, mean output tokens per rollout went from 8.9k to 6.7k at `low` (−25%), from 10.3k to 8.4k at `high` (−19%) and from 18.8k to 16.2k at `xhigh` (−14%). The efforts stayed in order. By step 150, however, the 10-step averages at `high` and `low` were 6.5k and 6.4k tokens. We wanted to check how that affected accuracy.

Over the same period, the share of groups in which all rollouts got the same reward rose from 31% to 40%. Those groups contribute no gradient. In groups where every rollout passes but rewards still differ, dividing by the standard deviation can amplify small differences in length.

Output lengths barely changed over the same two windows in the Dr. GRPO run (J1). They went from 7.9k to 7.6k at `low` and from 9.8k to 9.5k at `high`, and stayed at 16.0k at `xhigh`. The solve rate went from 56% to 57%. With mean-centering, our per-effort weights and a penalty that starts only above the group’s 25th percentile, there was little incentive left to shorten answers. Figure 5 shows how the two runs diverged.

<div style="width: 100%; max-width: 860px; height: max(540px, calc(845px - 55vw));">
<iframe src="https://harness-hub-harness-adapters-figures.static.hf.space/training-signals.html" title="Output length by reasoning level and share of equal-reward groups over 150 training steps" width="100%" height="100%" frameborder="0" sandbox="allow-scripts" loading="lazy"></iframe>
</div>

*[Figure 5](https://huggingface.co/buckets/huggingface/harness-adapters-blog-assets/resolve/qwen4-harness-adapters/training-signals.png). The curves show 10-step trailing averages for the baseline and J1. The vertical line marks step 140.*

### Best checkpoint of each run

Table 3 reports the change in avg@3 relative to the base model in percentage points, along with the mean percentage change in output tokens per solved attempt. The three scores for each benchmark follow the order `low` / `high` / `xhigh`.

| Run and checkpoint | Terminal-Bench 2.1 | SWE-bench Pro Hard | Mean change in avg@3 | Output tokens |
|---|---|---|---:|---:|
| **Baseline, step 140** | −4.5 / +1.4 / +1.6 | −1.0 / 0.0 / 0.0 | **−0.4** | **−19%** |
| Filtered data + adapted reward, step 150 | +5.2 / +3.3 / −0.2 | +7.2 / +5.9 / −3.9 | +2.9 | −7% |
| Filtered data + floored reward, step 100 | −0.8 / +1.4 / −0.6 | +3.9 / +4.6 / +1.6 | +1.7 | −6% |
| J1c, step 180 | 0.0 / +5.2 / +2.4 | +2.9 / +1.3 / −2.9 | +1.5 | −5% |

The runs that did best on accuracy saved the fewest tokens. Filtering out always-solved tasks, putting a floor under the penalty and dropping the standard deviation from the denominator all weakened the length signal. These runs gained a few points at `low` and `high` on SWE-bench Pro but cut output tokens by only 5–7%.

At `xhigh`, all runs stayed within about four points of the base model. The baseline at step 140 was the only checkpoint in Table 3 that used fewer output tokens and made fewer tool calls than the base model in all six settings.

### Why we chose step 140

Table 4 shows how the trade-off between accuracy and output length changed over the baseline run.

| Baseline checkpoint | Mean change in avg@3 (points) | Output tokens per solved attempt |
|---|---:|---:|
| Step 100 | +0.7 | −12% |
| Step 120 | −12.8 | −28% |
| **Step 140** | **−0.4** | **−19%** |
| Step 150 | −1.0 (Terminal-Bench at `low` only partly evaluated) | About −21% |

At step 120, the model used 28% fewer output tokens per solved attempt than the base model, but its average score fell by 12.8 points. By step 140, the gap had narrowed to 0.4 points, and the model still used 19% fewer tokens. Step 150 saved slightly more, but its score on SWE-bench Pro at low effort was 7.8 points below the base model’s.

We chose step 140 because it used fewer output tokens and made fewer tool calls per solved attempt than the base model at each reasoning level on both benchmarks. The 95% bootstrap interval for the difference in accuracy included zero in all six comparisons. The largest drop was on Terminal-Bench 2.1 at low effort (−4.5 points, 95% interval from −10.7 to +1.9).

On tasks both models solved at the same effort, the [final paired evaluation](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted#results) showed 9–11% fewer output tokens per solved attempt on Terminal-Bench 2.1 and 19–33% fewer on SWE-bench Pro.

Before release, we checked that the requests reached the intended model and the grades matched the trial logs. We found no evidence of answer leakage on SWE-bench Pro. On Terminal-Bench, both the base model and the adapted model looked up published solutions on a few tasks. Removing those tasks changed the results by less than one percentage point.

## Conclusion

To train one Qwen4 adapter for all three reasoning levels, we ran the same RL tasks at each effort, computed the GRPO losses separately and averaged them.

With our task mix and roughly 150 optimization steps, the simplest recipe gave us the best balance of accuracy and token savings. We suspect that consistently reducing output length required a strong enough length penalty. Keeping solved tasks in the mix, retaining the default GRPO normalization and applying the penalty from the first token all helped preserve that signal.

Start with a simple baseline and test each change on end-to-end benchmarks. In our case, the training curves alone couldn’t tell us whether the model was still solving the same tasks. Comparing checkpoints at each reasoning level is how we chose [step 140](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted).
