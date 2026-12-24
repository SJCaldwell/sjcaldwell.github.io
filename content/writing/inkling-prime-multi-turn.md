---
title: "Hill Climbing Harness Fit with Agentic Judges"
date: 2026-12-24T00:00:00Z
author: "Shane Caldwell"
categories: ["llms", "training", "rl"]
tags: ["llms", "training", "rl"]
description: "Wherein turn level credit assignment increases the efficiency of our harness adapter."
summary: "Wherein turn level credit assignment increases the efficiency of our harness adapter."
ShowToc: true
TocOpen: false
draft: false
---

The last post covered modern RL-for-LLM fundamentals for single turn python problems. Single turn python problems are not exciting, but the fundamentals that get you to generalized evaluation gains in single turn python extend to areas more modern. This December, I worked on the "advent of RL" over on my twitter. Single turn lasted for the first 12 days, so multi turn went from the [13th to Christmas day](https://x.com/shanejcaldwell/status/2132128664418742769). This blog post represents a long form treatment of the two week sprint, adapting [Thinking Machines' `inkling-2-mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) to function well within [Prime Intellect's `prime-agent`](https://github.com/PrimeIntellect-ai/prime-agent).

I think [RLMs](https://arxiv.org/abs/2512.24601) are under-explored. Conceptually they're solving the problem of context in a very forward-thinking way. Specifically, I like that they seem designed to take advantage of a non-human intelligence. This year I worked on all sorts of eval projects from lean proof quality to agent monitoring, and in each of them I spent a significant amount of time reading rollouts for quality control. I found LLMs did not speed this work up much because they tried to act like a "human" intelligence. For example, if I pointed out some quality problem I'd observed, a model might go through a few data examples and find an _example_ of the _class_ of problem I had expressed. Then it would write some sort of regular expression overfit to that _example_ and run it against all of the data. It would then bring me the results of that and conclude its investigation.

It's frustrating. You can literally spawn _n_ copies of yourself who have a rubric for what good and bad looks like! There's no reason for you to skip reading the data. I'm a human being, so it might take weeks to read all this. You could do it near instantly! But instead they solve this problem in a very _human_ way. I am holding out hope models trained to be more "RLM-aware" will solve this problem for me.

## Initial Concept

The inspiration to adapt a harness came from the [pi adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) project, which adapted inkling-2-mini for the pi harness. It gave me a decent estimate on level of effort for the adaptation. Also, [LoRA without regret](https://thinkingmachines.ai/blog/lora/#layers-where-lora-is-applied) had shown that attention-only LoRA underperforms MLP/all LoRA. vLLM, on the other hand, doesn't support dynamic lora loading of MoE models. So I knew at the start of the project I would be leaving some performance on the table for convenience of evals. If I wanted to LoRA the MoE layers, I would've had to fuse the adapters into the weights and it just would've made everything far heavier and less easy to distribute. `pi adapted` being an existence proof of something with nice benchmarks with attention only LoRA convinced me to just get on with it.

`prime-agent` is a particularly interesting harness because it's fairly _different_ from say pi, claude code, etc, in two ways. The first is, the agent interacts with a python REPL. All the tools are exposed there. So at the tool call level it has one "tool" which is that repl, and all the other tools are exposed through that. That helps handle context programmatically, which is one of the big RLM benefits. The other is all the recursive bits where you can recursively invoke subagents programmatically. Large models in this harness can play ball, but it's a fairly big difference from what models are used to, so we might expect smaller ones to struggle.

Loading inkling mini, pretty much any request goes as follows:

{{< figure src="img1-tool-call-failure.png" alt="Inkling tries to run pwd, gets a Tool bash not found error, then switches to Python." >}}

It believes it can call a tool called bash, tries to do it, gets corrected about how to use the repl, and proceeds to call it correctly after that. I see this regardless of the request. So this is a nice _qualitative_ change I'd like to make to the model fit in the harness.

As for evals, we primarily tracked evals we expected to rise with RLM abilities, with a small sample of agentic coding to make sure we didn't fry any of the capabilities inkling prime started with.

- [BrowseComp+](https://arxiv.org/abs/2508.06600): a Deep Research eval. Lower tool calls here would track with efficient search.
- [CodeQA](https://arxiv.org/abs/2109.08365): Source code comprehension.
- [OOLONG](https://arxiv.org/abs/2511.02817): Long context reasoning.
- [OOLONG-pairs](https://github.com/SJCaldwell/inkling-prime-rl/blob/main/rlm_evals/oolong_pairs_spec.py): Modified OOLONG from the RLM paper.
- [Terminal Bench Subset](https://www.tbench.ai/): About 20 problems from terminal bench 2.

We also intended to track [S-NIAH](https://arxiv.org/abs/2504.04713) throughout but it was already entirely saturated at a perfect 100% score before any tuning, so it's dropped from any further metrics.

Let's see where we started:

| Checkpoint | Stage | 5-Bench Avg | 4-RLM Avg | BrowseComp+ | CodeQA | OOLONG | OOLONG-Pairs | TB2-Coding (20) | TB2 Wall p50 | T1 Unk (60) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | Base | 55.46% | 54.33% | 90.0% (41.6s) | 80.0% (15.0t) | 0.0% | 47.31% (420.0s) | 60.0% (12/20) | 229.2s | 19/60 |

Our overall goal was to push forward this five benchmark average, and ideally see a lot more use of the RLM abilities of prime-agent. Also, very immediately, to get rid of that ugly initial wrong tool call. The model also frequently called `asyncio.sleep()` which goes against the way `prime-agent` has been designed, leading to high wall clock times for tasks where RLMs _were_ used.

## Stage One: 100 Step RLVR

First thought, just see if doing RL with a REPL naturally increases the efficacy of working within `prime-agent`. Based on the results of [our last post](https://hackbot.dad/writing/breaking-rlvr-single/), we went with Dr. GRPO with CISPO and `2e-5` as the learning rate. In order to accommodate the agentic rollouts with a batch size of 8 tasks and a group size of 4.

We ran this for 100 steps on the following dataset:

We had 350 tasks broken down as follows:

- `termgrade` - 120, Harbor tasks.
- `scale800` - 100, Python SWE tasks
- `RLM Audit` - 90, these were custom tasks looking through agentic evals for reward hacks or evaluation cheating.
- `Scoping Tasks` - 40, These are tasks made to look over long trajectories for scope violations.

When we ran the held out evals, we found step 25 was the best, so we wasted about 75 steps of compute.

| Stage / Run | Post #1 (Qwen3-8B single-turn) | Stage 1 (prod-100step) |
| --- | --- | --- |
| Objective | Dr. GRPO + CISPO | Dr. GRPO + CISPO |
| LR | 1e-5 (or 2e-5) | 2e-5 |
| Batch × Group (Eps/Step) | 16 × 16 (256) | 8 × 4 (32) |
| Off-Policy / Lag | sub=4 (or lag=2/4/8) | Async lag=1 (sub=1) |
| CISPO Clip | 0.2 / 0.28 | 0.2 / 0.2 |
| k1 KL (beta) | 0.0 (or 0.04) | 0.01 (→ Base) |
| Dr. GRPO Const | 2048 | 8192 |
| Steps | 100 | 100 (best: 25) |

I was actually less frustrated by the wasted optimizer steps than that the bash tool calls hadn't moved.

In retrospect, this makes a lot of sense. This broken tool call wasn't persistent - it only occurred at the start of each rollout, and it wasn't really getting in the way of the model receiving reward for its work. So why should it move?

## Stage 2: Fixing the Bash Tool Call

I tried a few things at this point to punish the initial broken bash tool call. The model had certainly improved a bit, but it's just a bad user experience to release something that's that obviously broken. It was a good opportunity to try a bit of "model surgery", working off a checkpoint that mostly works but has some kind of issue with it.

First, I ran some more RLVR with a similar data distribution but with a small episode level penalty if the unknown tool call was present. Dr. GRPO applies that advantage to all tokens in the trajectory, so after a successful trajectory the broken tool turn still had positive advantage. It was such a pervasive behavior there were still basically two advantages - one for success, and one for failure (shifted mildly by our broken tool punishment). The bash call went from starting 50% of trajectories to 56.2% after 10 optimizer steps, so I killed the run at that point.

Next, I made sure advantage was strictly negative on the assistant turn that emit a broken tool call. No matter what, regardless of the rest of the episode reward. That also didn't work. Even though the advantage was the value we wanted for that turn, those tokens were still a really small part of a long successful episode. One optimizer step took about 450k tokens, of which 2k total were these negative tool call formatting punishment tokens. That means our desired signal was getting drowned out by being 225x smaller than the training tokens.

Finally, I settled on something more surgical and tried single turn rollouts. First we asked for coding tasks and provided reward for a repl tool call, punishment for the broken bash. Then we added some prompts of normal conversation with a reward penalty for a tool call, reward for responding in an assistant turn without tool calls. These were pretty broad buckets and very inexpensive compared to the long rollouts we'd been working on. In less than 15 optimizer steps, the behavior had basically disappeared with no observable decrease in coding ability. And more importantly than those numbers:

{{< figure src="img2-tool-call-positive.png" alt="Inkling Prime v1 starts with Python calls in prime-agent without first trying the unavailable bash tool." >}}

It doesn't look ugly anymore. That means more than any bar chart.

| Checkpoint | Stage | 5-Bench Avg | 4-RLM Avg | BrowseComp+ | CodeQA | OOLONG | OOLONG-Pairs | TB2-Coding (20) | TB2 Wall p50 | T1 Unk (60) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | Base | 55.46% | 54.33% | 90.0% (41.6s) | 80.0% (15.0t) | 0.0% | 47.31% (420.0s) | 60.0% (12/20) | 229.2s | 19/60 |
| inkling-prime-v1 | Stage 1+2 RLVR + Turn-1 | 56.89% | 56.12% | 80.0% (38.4s) | 80.0% (9.5t) | 0.0% | 64.47% (348.9s) | 60.0% (12/20) | 206.2s | 0/60 |

On the other hand, not a lot of improvement at being an RLM. Besides OOLONG-Pairs that barely moved. What gives?

Well it turns out our training environment was slightly different than our inference environment.

## Training/Inference Mismatch, TITO, and You

Pop quiz: why doesn't everyone just train right in the same harness they expect to use at inference time?

Harnesses, like `prime-agent`, do not speak in tokens and log probs. They are looking to attach to `chat/completions` http endpoint, and they'll get back completions in the form of JSON. At the end of that rollout, you'll have passed these JSON strings back and forth many times, maybe compacted them, and so on. At that point you'll need to tokenize them. If you've ever looked at HuggingFace's chat templates, you'll understand this is non-trivial. BPE, whitespace normalization, tool call key ordering, reasoning tag formatting, all of that can shift in a subtle way that diverges your rollout tokens from your actual trainer/sampling tokens. Then your rollouts aren't truly on policy. This will hurt the importance sampling and result in logprob spikes, bad for your KV prefix cache, just a problem.

The solution to this is TITO (Tokens in tokens out). Instead of applying a chat template at each turn, keep an append-only log the sampled tokens. All the tool output, user prompts, etc, are set to their proper advantages.

Prime actually has already solved for this with their `verifiers` project, for what it's worth. But for our purposes, Tinker speaks in tokens, and without writing an http proxy in front of tinker that was stateful and managed `openai-to-tinker` it seemed more advantageous to write a replica of the REPL.

Anyway, that bit me in the butt when I discovered there were several mismatches that showed up when doing evals against the real `prime-agent` binary. Three biggest ones were:

1. `RLMChildResult.name` vs. `.session_name`: Our replica named the child handle field .name, while real prime-agent exposes .session_name. That had consequences.
2. Didn't correctly implement `await rlm.end_turn()`, so our model didn't learn event-driven yielding. Instead it uses for loops and ugly `sleep` stuff.
3. Subagents did not have the default prime-agent prompt, which affected their performance when they were invoked in evals.

At any rate, I'm glad I strictly do evals in `prime-agent` against vLLM, otherwise this could've all been worse. These bugs in our REPL were fixed, but now we had a model that had learned the API wrong and had no inclination to sample it correctly, so there were no reward tricks to do.

### Solving with SFT

In order to teach this new "corrected" API such that we could sample it correctly (and then reward it), supervised finetuning seemed like a very cheap solution to our problem.

I chose Inkling Small 2 as the teacher. I gave it a few tasks but added around six lines to the prompt specifying how to use the RLM api appropriately. Then I rejection sampled based on using the API correctly and we had 27 good traces. Then I removed those six lines from the prompt. This resulted in 5 SFT epochs and cost about five dollars, and it fixed the `sleep()` polling and the attribute name problems, and we could get back to work.

| Checkpoint | Stage | 5-Bench Avg | 4-RLM Avg | BrowseComp+ | CodeQA | OOLONG | OOLONG-Pairs | TB2-Coding (20) | TB2 Wall p50 | T1 Unk (60) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | Base | 55.46% | 54.33% | 90.0% (41.6s) | 80.0% (15.0t) | 0.0% | 47.31% (420.0s) | 60.0% (12/20) | 229.2s | 19/60 |
| inkling-prime-v1 | Stage 1+2 RLVR + Turn-1 | 56.89% | 56.12% | 80.0% (38.4s) | 80.0% (9.5t) | 0.0% | 64.47% (348.9s) | 60.0% (12/20) | 206.2s | 0/60 |
| s3a-sft | Context-Distilled RLM SFT | 55.88% | 53.60% | 80.0% (65.6s) | 80.0% (11.6t) | 0.0% | 54.40% (250.6s) | 65.0% (13/20) | 209.3s | 0/60 |

In the future, I'd put the effort into whipping up a tito intercept proxy and just doing all the training directly in an agent harness, even if it's a bit "heavier". It's worth it to not run into this stuff. Fun fix, though.

### RLM-Specific RLVR

Now that we fixed our REPL and we could sample correct uses of the API, it was time for RLVR again. Specifically, we sampled batches of 8 tasks with the following breakdown.

- 3 general RLM tasks across multi hop research problems, map reducing problems, etc.
- 2 subagent specific pieces where the subagent could not invoke a further subagent to ensure our return semantics were correct.
- 1 RLM problem where we punished unnecessary spawning from the root where it wasn't necessary.
- 2 harbor coding tasks to prevent losing basic coding ability.

Similar to our first RLVR pass, the first 25 steps showed improvements on the evals before falling off.

| Checkpoint | Stage | 5-Bench Avg | 4-RLM Avg | BrowseComp+ | CodeQA | OOLONG | OOLONG-Pairs | TB2-Coding (20) | TB2 Wall p50 | T1 Unk (60) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | Base | 55.46% | 54.33% | 90.0% (41.6s) | 80.0% (15.0t) | 0.0% | 47.31% (420.0s) | 60.0% (12/20) | 229.2s | 19/60 |
| inkling-prime-v1 | Stage 1+2 RLVR + Turn-1 | 56.89% | 56.12% | 80.0% (38.4s) | 80.0% (9.5t) | 0.0% | 64.47% (348.9s) | 60.0% (12/20) | 206.2s | 0/60 |
| s3a-sft | Context-Distilled RLM SFT | 55.88% | 53.60% | 80.0% (65.6s) | 80.0% (11.6t) | 0.0% | 54.40% (250.6s) | 65.0% (13/20) | 209.3s | 0/60 |
| inkling-prime-v2-rlvr | Stage 3b Binary RLVR (25s) | 62.80% | 62.25% | 80.0% (51.7s) | 80.0% (13.6t) | 0.0% | 88.98% (232.9s) | 65.0% (13/20) | 185.6s | 0/60 |
| s3b-step50 | Stage 3b Binary RLVR (50s, overfit) | 52.45% | 50.56% | 80.0% (41.8s) | 60.0% (14.4t) | 0.0% | 62.25% (282.6s) | 60.0% (12/20) | 134.9s | 0/60 |

OOLONG still hadn't seen any progress and coding was now getting _worse_ as we started to overfit on our task distribution. We also experienced some painful side effects of some of our reward function choices. As we saturated on our training tasks and we started getting groups that all scored the same (1) on the main task reward, so then our additional reward edits started to be a problem. For example, we tried to award using `rlm.end_turn()` because it was appropriate, but then we started getting premature exits. Which, duh, pretty straightforward reward hack. These things require a light touch.

So, we could try to run it again but with even more careful reward or harder training tasks to shape the behavior, but I wanted to take a swing with one of my pet interests: models to handle reward.

## Agentic RULER

We locked in step 25 of this RLVR run as the checkpoint for future runs. We knew what it looked like when we ran 25 optimizer steps of the same run (it got worse). What if we tried something else? We stripped everything besides the binary RLVR rewards (meaning things like the `end_turn` shaping). Then there was a reward budget that an agentic judge could assign to rollouts based on which was, in the context of the task "better".

This work is inspired by [RULER](https://openpipe.ai/blog/ruler) which feels like it came out 100 years ago but was actually last Summer. The idea was, to ensure you didn't waste any rollouts sampling saturated reward, have a judge read the task and all the groups rollouts and decide which was best and assign some reward to each. The model would then ensure that every group was usable from a reward perspective. For us, RULER came after mechanical verification and had a smaller reward budget than binary verification. This meant that a rollout that failed mechanical verification could never receive a higher advantage than a passing one if the judge was hacked.

However, if a model was succeeding in all groups (in example, for coding tasks) or failing at all of them (OOLONG), you could additionally reward those rollouts that were more turn efficient, wrote higher quality code, or made the _most_ progress in the direction of an unsolved problem.

This advantage was applied completely at the episode level for all turns.

| Checkpoint | Stage | 5-Bench Avg | 4-RLM Avg | BrowseComp+ | CodeQA | OOLONG | OOLONG-Pairs | TB2-Coding (20) | TB2 Wall p50 | T1 Unk (60) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | Base | 55.46% | 54.33% | 90.0% (41.6s) | 80.0% (15.0t) | 0.0% | 47.31% (420.0s) | 60.0% (12/20) | 229.2s | 19/60 |
| inkling-prime-v1 | Stage 1+2 RLVR + Turn-1 | 56.89% | 56.12% | 80.0% (38.4s) | 80.0% (9.5t) | 0.0% | 64.47% (348.9s) | 60.0% (12/20) | 206.2s | 0/60 |
| s3a-sft | Context-Distilled RLM SFT | 55.88% | 53.60% | 80.0% (65.6s) | 80.0% (11.6t) | 0.0% | 54.40% (250.6s) | 65.0% (13/20) | 209.3s | 0/60 |
| inkling-prime-v2-rlvr | Stage 3b Binary RLVR (25s) | 62.80% | 62.25% | 80.0% (51.7s) | 80.0% (13.6t) | 0.0% | 88.98% (232.9s) | 65.0% (13/20) | 185.6s | 0/60 |
| s3b-step50 | Stage 3b Binary RLVR (50s, overfit) | 52.45% | 50.56% | 80.0% (41.8s) | 60.0% (14.4t) | 0.0% | 62.25% (282.6s) | 60.0% (12/20) | 134.9s | 0/60 |
| inkling-prime-v2-ruler | Stage 4a 8t Episode RULER | 63.72% | 60.91% | 90.0% (49.9s) | 90.0% (10.3t) | 0.0% | 63.62% (267.4s) | 75.0% (15/20) | 112.3s | 0/60 |

And it rocks. Best scores in almost everything, no tuning whatsoever, coding _and_ RLM tasks got better, no wasted groups. It didn't even increase costs much. This was an RLM judge running Inkling-2-Small running in `prime-agent`. The judge got access to a file system with files representing the individual trajectories in the group, as well as data about the task and environment. The outputs were just a list in the order of the file.

Now that's pretty good, but worked out _so_ well I wanted to try out an extension.

## Turn Level Agentic RULER

We extended the Agentic RULER to be turn level, so its reward budget could be dispersed for particular tool calls based on whether they had been effective or not. That way a judge could decide not just whether one episode was better than another, but start to apply a naive credit assignment to which turns had been essential in the solution, or directionally correct in the case of a failure. Remember, episode level mechanical verification still applies.

| Checkpoint | Stage | 5-Bench Avg | 4-RLM Avg | BrowseComp+ | CodeQA | OOLONG | OOLONG-Pairs | TB2-Coding (20) | TB2 Wall p50 | T1 Unk (60) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | Base | 55.46% | 54.33% | 90.0% (41.6s) | 80.0% (15.0t) | 0.0% | 47.31% (420.0s) | 60.0% (12/20) | 229.2s | 19/60 |
| inkling-prime-v1 | Stage 1+2 RLVR + Turn-1 | 56.89% | 56.12% | 80.0% (38.4s) | 80.0% (9.5t) | 0.0% | 64.47% (348.9s) | 60.0% (12/20) | 206.2s | 0/60 |
| s3a-sft | Context-Distilled RLM SFT | 55.88% | 53.60% | 80.0% (65.6s) | 80.0% (11.6t) | 0.0% | 54.40% (250.6s) | 65.0% (13/20) | 209.3s | 0/60 |
| inkling-prime-v2-rlvr | Stage 3b Binary RLVR (25s) | 62.80% | 62.25% | 80.0% (51.7s) | 80.0% (13.6t) | 0.0% | 88.98% (232.9s) | 65.0% (13/20) | 185.6s | 0/60 |
| s3b-step50 | Stage 3b Binary RLVR (50s, overfit) | 52.45% | 50.56% | 80.0% (41.8s) | 60.0% (14.4t) | 0.0% | 62.25% (282.6s) | 60.0% (12/20) | 134.9s | 0/60 |
| inkling-prime-v2-ruler | Stage 4a 8t Episode RULER | 63.72% | 60.91% | 90.0% (49.9s) | 90.0% (10.3t) | 0.0% | 63.62% (267.4s) | 75.0% (15/20) | 112.3s | 0/60 |
| inkling-prime-v2-turn-ruler-8t | Stage 4b 8t Turn RULER | 62.61% | 59.51% | 90.0% (35.1s) | 80.0% (9.5t) | 0.0% | 68.04% (237.0s) | 75.0% (15/20) | 196.9s | 0/60 |

This was a bit disappointing, since CodeQA went down. It was cool to see the increased speed of outputs, but overall I thought this was an underwhelming result for my pet credit assignment method.

### Judge Auditing

I was disappointed in the initial results of turn-level agentic RULER. Of course, it was a little silly to be disappointed when I had never even audited how the judge ran or what the rollouts looked like. Going over that made a few things clear.

First, the agentic judge was just running out of tool calls. It had to examine a group size of four, look at a rubric, and assign a final score for all relevant tool calls with only 8 tool calls. That was just too few and a cursory review of the rollouts showed the model didn't have enough time to really come to grips with the trajectories. The judge was providing credit assignment correctly in only 83% of cases. I bumped the tool call limit to 20, and the judge was now outputting properly formatted values in 99.5% of rollouts. It cost an additional dollar compared to the 8 tool call limit.

Another little trick I've learned to use with agentic judges that I hadn't implemented here is removing access to tools once the tool call limit is reached. Models don't always respect how much time is left, so once they're out of tools removing the tool calls and inserting a user message letting them know it's time for the answer helps. Also, a retry so it has multiple shots at formatting the JSON correctly for the turn level scores. With those edits, I kicked off another run from the RLVR base endpoint to see where it got.

| Checkpoint | Stage | 5-Bench Avg | 4-RLM Avg | BrowseComp+ | CodeQA | OOLONG | OOLONG-Pairs | TB2-Coding (20) | TB2 Wall p50 | T1 Unk (60) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | Base | 55.46% | 54.33% | 90.0% (41.6s) | 80.0% (15.0t) | 0.0% | 47.31% (420.0s) | 60.0% (12/20) | 229.2s | 19/60 |
| inkling-prime-v1 | Stage 1+2 RLVR + Turn-1 | 56.89% | 56.12% | 80.0% (38.4s) | 80.0% (9.5t) | 0.0% | 64.47% (348.9s) | 60.0% (12/20) | 206.2s | 0/60 |
| s3a-sft | Context-Distilled RLM SFT | 55.88% | 53.60% | 80.0% (65.6s) | 80.0% (11.6t) | 0.0% | 54.40% (250.6s) | 65.0% (13/20) | 209.3s | 0/60 |
| inkling-prime-v2-rlvr | Stage 3b Binary RLVR (25s) | 62.80% | 62.25% | 80.0% (51.7s) | 80.0% (13.6t) | 0.0% | 88.98% (232.9s) | 65.0% (13/20) | 185.6s | 0/60 |
| s3b-step50 | Stage 3b Binary RLVR (50s, overfit) | 52.45% | 50.56% | 80.0% (41.8s) | 60.0% (14.4t) | 0.0% | 62.25% (282.6s) | 60.0% (12/20) | 134.9s | 0/60 |
| inkling-prime-v2-ruler | Stage 4a 8t Episode RULER | 63.72% | 60.91% | 90.0% (49.9s) | 90.0% (10.3t) | 0.0% | 63.62% (267.4s) | 75.0% (15/20) | 112.3s | 0/60 |
| inkling-prime-v2-turn-ruler-8t | Stage 4b 8t Turn RULER | 62.61% | 59.51% | 90.0% (35.1s) | 80.0% (9.5t) | 0.0% | 68.04% (237.0s) | 75.0% (15/20) | 196.9s | 0/60 |
| inkling-prime-v2 | Stage 4c 20t Turn RULER | 65.86% | 66.07% | 90.0% (29.7s) | 90.0% (9.1t) | 10.0% | 74.28% (214.2s) | 65.0% (13/20) | 139.5s | 0/60 |

It ended up great, and was the only run to get on the board with `OOLONG`. Turn level efficiency went up in general, even our dev evals for coding shot up quite high. This ended up being the model I was most happy with _as an RLM_ and is the adapter we shipped as [Inkling Prime V2](https://huggingface.co/SJCaldwell/inkling-prime-v2).

## The Future of Reward

As models continue to improve it seems clear to me that their use for rewarding future agents will continue to become more common and more straightforward for the same reason RLHF became popular. Writing down a firm fixed rule to describe reward is just insufficiently expressive for capturing interesting qualities of success and failure. For now, I'm excited about anchoring judge based reward with mechanical verification, but I suspect the need for mechanical verification will continue to be reduced as cheaper models with longer contexts are just more capable of reading trajectories.

For turn level credit assignment in particular, it would be natural to imagine that being able to reward specific turns would decrease "wasted" turns, that would tend to be boosted just by belonging to the same episode as successful turns.

| Checkpoint | RLM Passing (score ≥ 0.5) | RLM Pass Turns (Tool Calls) | CodeQA / BC+ / OOP Pass Turns | TB2 Passing (score = 1) | TB2 Pass Turns (wall p50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base (Inkling-2-Mini) | 22/40 | 18.59 (17.68) | 15.2 / 17.1 / 26.6 | 12/20 | 20.25 (132.9s) |
| Binary RLVR (s3b-step25) | 26/40 | 16.73 (14.00) | 14.4 / 15.9 / 19.3 | 13/20 | 21.08 (153.3s) |
| Episode RULER (4a) | 25/40 | 15.44 (13.48) | 10.8 / 14.4 / 22.7 | 15/20 | 19.47 (91.6s) |
| 8t Turn RULER (4b) | 25/40 | 14.56 (12.32) | 10.1 / 11.6 / 22.4 | 15/20 | 18.33 (121.4s) |
| 20t Turn RULER (4c / v2) | 27/40 | 13.44 (11.41) | 9.7 / 12.7 / 18.5 | 13/20 | 16.15 (94.4s) |

We actually see that in the number of tool calls in passing trajectories going down with turn level credit assignment.

There's a lot of work to be done around the ideal conditions of the judge, calibrating that judge to human taste, and creating rubric sufficient for training tasks, but overall I'm quite pleased with the experiments.

If you're interested in trying any of these checkpoints, the adapters are all over in a [HuggingFace](https://huggingface.co/collections/SJCaldwell/inkling-prime-multi-turn-rlvr-and-agentic-ruler) collection. The codebase is on [github](https://github.com/SJCaldwell/inkling-prime-rl). The [wandb project](https://forge.coreweave.com/wandb/sjcaldwell/Inkling-2-Mini-prime-adapted) is also public.

This and the single turn blog post were both part of an 'advent of RL' I did on [twitter this year](https://x.com/shanejcaldwell/status/2128991631869092049). It was fun to work out round after round of a new run on these continuing checkpoints. Post-training while working with agents, in particular, was just incredibly fertile ground for trying things. Thanks to [Tinker](https://tinker.thinkingmachines.ai/) this was also relatively affordable from an infrastructure experience. I'll definitely work to write more training blogs in 2027, ideally around more speculative methods than the relatively well documented stuff in the blog above.

Thanks for reading, and Merry Christmas.
