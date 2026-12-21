---
title: "Making & Breaking Single Turn RLVR: A Telemetry Field Guide"
date: 2026-12-20T00:00:00Z
author: "Shane Caldwell"
categories: ["llms", "training", "rl"]
tags: ["llms", "training", "rl"]
description: "Know a failed RL run in charts before you have to pay for it in evals."
summary: "Know a failed RL run in charts before you have to pay for it in evals."
ShowToc: true
TocOpen: false
draft: false
---
Most people interested in reinforcement learning for LLMs broadly understand the "API" of RL. You have the model act in an environment, sample interactions with that environment, and have some way of grading whether the model acted correctly or not. These 'compile' through a training process, and at the end you get a bigger bar chart. This is true, but not sufficient. I think most people with that level of understanding would find themselves anxious if they opened up wandb and looked at a dashboard for training in progress. They would not know whether it was a good idea to let the run finish or cancel it and change some parameters.

It can be difficult to get a feel for the training dynamics of models because individual runs can be very expensive, especially for models big enough to be interesting (say, >=8B) at context sizes that are relevant (say, >=128k).

In this post I'll share a reproducible setup to experiment with training Qwen3-8B loras for single-turn python problems using Tinker. Each run, including evaling 4 checkpoints, cost about $58. This allows us to try many different algorithms, advantage calculations, clipping strategies, and off-policy lag, which you can check out [here](https://forge.coreweave.com/wandb/sjcaldwell/rlvr-single-turn-lab). If I've succeeded, you should feel more comfortable understanding the telemetry of these training runs by the end of this post.

# Problem Selection & Initial Evals

The particular problem didn't matter so much, but here's what I was looking for.

- Enough problems to be able to pull 100 or so as a dev set and still have enough for 100 optimization steps with a batch size of 16.
- Hard enough that my dev set pass@1 was less than 60% but greater than 10%.
- Similar numbers on the held out eval set, for testing generalization at the end of training.

GSM8K was too saturated on Qwen3-8B for this. I ended up trying a few single turn python datasets and landed upon a training/dev set built on [TACO-verified](https://huggingface.co/datasets/likaixin/TACO-verified) and [KodCode](https://huggingface.co/KodCode). The eval was a mix of easy and medium [LiveCodeBench](https://livecodebench.github.io/) problems.

 I also intentionally turned off native thinking in the prompt template. Qwen is pretty good at using inference time reasoning, which has two effects:

1. It makes these problems too easy
2. It makes them very long.

I replaced the prompt with one asking for a brief plan before the python block and capped the generation at 2048 tokens.

We ended up starting with:

| Evaluation Split | Mode | Problems | `pass@1` | `pass@16` | Output Tokens `p50` | Output Tokens `p95` |
|---|---|---:|---:|---:|---:|---:|
| **In-loop dev** | Non-thinking (`off_reason`) | 150 | 40.3% | 76.0% | 613.5 | 1,141 |
| **In-loop dev** | Native thinking | 150 | 76.4% | 92.7% | 8,105 | 23,271 |
| **LiveCodeBench combined** | Non-thinking (`off_reason`) | 95 | 50.1% | 65.3% | 481 | 890 |
| **LiveCodeBench combined** | Native thinking | 95 | 76.2% | 87.4% | 6,990.5 | 26,018 |
| LiveCodeBench easy | Non-thinking (`off_reason`) | 43 | 83.9% | 90.7% | 347.5 | 537 |
| LiveCodeBench easy | Native thinking | 43 | 96.9% | 100.0% | 2,727 | 10,534 |
| LiveCodeBench medium | Non-thinking (`off_reason`) | 52 | 22.2% | 44.2% | 599.5 | 983 |
| LiveCodeBench medium | Native thinking | 52 | 59.0% | 76.9% | 13,101 | 27,876 |

### Training Dynamics

This also provides us with an (ambitious) goal. How close can we get to the performance of native thinking mode using rlvr using about 15x less tokens?

## GRPO

GRPO (Group Relative Policy Optimization) is pretty "old school" these days, but it's worth examining briefly to understand its common variants and put us in the mindset for looking at what objective we're optimizing for. It's easy to think at the level of "I am optimizing for the reward" and concern ourselves exclusively with environments and their hackability. We're trying to look more at the recipe used to compress that into a model. Also, my good friend Tori at Dreadnode made this sticker for me and this post is a good a place as any to memorialize it.

{{< figure src="img1_grpo_or_gtfo.png" alt="" caption="" >}}

The big deal about GRPO was that previous RL methods required you to run separate model (called the critic), usually as large as the model being trained, to estimate advantage. Instead it was replaced with a relatively simple calculation.

{{< figure src="img2_grpo.png" alt="" caption="" >}}

$r$ is the vector representing the reward from a group of prompts. In our experiments, each prompt is sampled 16 times and graded. Our reward here is 1 if the tests pass for the coding problem, and 0 if the tests fail or the code fails to run, etc. To calculate an example, let's say 8 of our samples pass and 8 fail. That makes our mean for the group 0.5 and the standard deviation of the group 0.5.

Advantage for a passing example is then:

$$
A_i = \dfrac{1-0.5}{0.5} = 1
$$

Advantage for a failing example is:

$$
A_i = \dfrac{0-0.5}{0.5} = -1
$$

If all of the samples are either 1, or 0, it is easy to see we would then calculate a 0 advantage and the group wouldn't be useful. These advantages then end up rolling up into a proximal policy optimization, which we'll talk about later.

## Choosing Hyperparameters

It's best to choose common values to start with. A batch size of 16 tasks per optimizer step and a group size of 16 for advantage estimation was a reasonable place to start. [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) established choosing a learning rate 10x what a full model finetuning rate would be works well, and we landed on `2e-5`.

## What to Plot

We could rip the run at that, run for 100 optimizer steps, and then check at the end whether the model did better on our held out eval, but that wouldn't give us very much to look at and might be boring. What do we want to see?

### Pass@K

Unlike SFT jobs, you're not really looking at dev set loss go down. You want to run some tasks on a given checkpoint's policy to see if they're improving.

Pass@1 is generally the value people are most excited about.

{{< figure src="img3-pass@1.png" alt="" caption="" >}}
In this run our base model had a pass@1 on dev tasks around 42%. At the end of the run it was about 48%. For 150 dev tasks, that amounts to 9 more problems in our dev set.

That's nice to know, and makes it seem we must have learned something. But pass@1 can hide things from you that you'd rather know. For example, you may have lost some diversity in your policy's sampling ability. With just this chart there's not enough information to know. Let's look at pass@16.

{{< figure src="img4-pass@16.png" alt="" caption="" >}}
This tells a less flattering story how training went. Our pass@16 has stayed about the same, maybe risen very slightly. So we may have become more consistent at solving some problems (easy ones?) but we have not gained a lot of capability. It's not as bad as it could be - pass@16 could have gone down. This sounds a bit strange, but it's worth covering because there are some intuitions around mode sharpening vs capability expansion in there.

Say your eval set was two tasks that you had probability 0.5 of solving. Your pass@1 would be 0.5, which is just the average over those two prompts. In that same scenario, your average pass@16 for one of those prompts is

$$
1 - (1 - p)^{16} \approx 0.999
$$

If your policy collapsed such that it was entirely deterministic and now solved one of your tasks 100% of the time and not at all for the other, your pass@1 overall would be 1.0 + 0.0/2, or 0.5, so would stay the same. On the other hand, your pass@16 for the first prompt would now be 1.0 (you'll always pass the one you're deterministically designed to solve) and the second 0.0 (no matter how much you sample, you'll never solve it). This would make the average pass@16 in your eval set go down.

All that to say, you want more than just pass@1. But our pass@16 looks ambiguous. Certainly the range seems so small as to say we're basically not going anywhere. What else can we look at to determine how training is going?

### Entropy (Proxy)

$$
\hat{H} = -\frac{1}{N_{\text{tokens}}} \sum_{i,t}
\log \pi_{\text{samp}}(y_{i,t} \mid x_i, y_{i,\lt t})
$$

With Tinker, we only get the log-probability of the sampled tokens, not the entire vocabulary. So not textbook entropy, but a good enough estimate that we can use to get a sense of the variety inherent in our policy.

As a quick intuition grounding, _maximum entropy_ would be all tokens being equally likely, just picking out of a bag with replacement in sequence. _Minimum entropy_ would be a deterministic policy, that took the same series of actions (read, wrote the same python function) in response to any query.

How's our entropy look? Based on the pass@16, we would expect it not to have collapsed, though we have no sign that its grown much either. And yet:
{{< figure src="img5-entropy.png" alt="" caption="" >}}

So our entropy is going down, which suggests our completions are becoming less varied. Our pass@1 is more consistent, but we're not solving new problems. We also see.

{{< figure src="img6-truncation.png" alt="" caption="" >}}
Ahhh, here's a plausible answer. Our token use is growing throughout the GRPO process, but we're being truncated. This is easy to believe since our maximum token generation is 2048 tokens.

It's possible that we _could_ solve these problems if we had a longer budget, but we don't. We're seeing that 16% of our generations are being truncated, up from nearly 0% at our base. This is a training dynamics problem. There is no data mix to solve this. One could possibly allow the maximum generation size to rise, but is there something algorithmic?

## DR GRPO

DR GRPO ([GRPO Done Right](https://arxiv.org/pdf/2503.20783)) is an alternative to "vanilla" GRPO, that aims to solve two biases within the advantage calculation.

1. Question-level difficulty bias.
2. Response-level length bias

Our current telemetry does not suggest a motivation for the question-level difficulty bias, and it is treated well elsewhere. We'll focus on the response-length level bias, which we're in more dire need of.

in vanilla GRPO, each responses summed token loss is divided by the length of that response. So we're effectively optimizing for the ratio of the advantage to reward length, which effects the positive and negative case differently.

For positive rewards, what makes the ratio biggest? A high advantage with a small denominator of length. That means short correct answers are preferred over long correct answers. Great, sounds like what we want. What about negative ones? Well, our ratio gets _less_ negative as we increase the response size. So if we're going to be wrong, it's better to be long and wrong. Dr GRPO instead divides by a fixed constant, like the generation budget (2048 tokens). This eliminates the preference both for short correct responses, but also long wrong responses. Let's see the effect of that on the telemetry.

{{< figure src="img8-dr-vanilla-trunc.png" alt="" caption="" >}}

So with this we arrive at a principled decision for using DR GRPO for advantage calculation. How's the eval look?

{{< figure src="img9-eval-dr-vanilla-pass16.png" alt="" caption="" >}}
Not very inspiring. Don't suppose that did anything for our entropy numbers then?

{{< figure src="img9b-dr-vanilla-entropy.png" alt="" caption="" >}}

Unsatisfied, we now look to other things to fiddle with.

# Loss Objectives & Off-Policy

The cratering of our entropy makes it looks like we might be learning too fast. We "converge" very quickly and then don't move much. It makes sense then to reduce the learning rate. At the same time, our current always on policy approach is dodging a large amount of "real" RL machinery, which is specifically designed to handle the async nature of RL.

As you scale up RL and as it gets agentic, you have two separate "jobs". There is the trainer, which should update the weights of your policy. The weights will be updated based on a loss, calculated with an advantage, of samples taken off of inference/rollout generation. These processes can't be done by the same GPUs at the same time. Rollouts can also take a long time to run, so you might even have many inference workers focused on rollouts.

Well imagine you finally update the weights in your trainer after getting a batch, and you have a new model. You have to move these (maybe rather large) weights. If you wanted to be strictly on policy, you would send a message to each inference server to stop what it was doing - you don't want those rollouts anymore. Then wait patiently for the rollout servers to pick up the new weights, and then start again. That's slow and leaves a lot of idle GPUs you're paying for not doing anything. For this reason, we want to be able to learn from "off policy" rollouts, which is just to say rollouts that were generated by your policy maybe a few steps ago.

This is a very natural situation, and a large amount of RL research is based on different ideas with what we might do with that off policy data. In order to explore it, we have to be off-policy ourselves.

So going forward, graphs seen in this post will be based on a new learning rate `1e-5.` Each point on the x-axis will now refer to one "step" that now contains four optimizer steps based on "minibatches". This lets us go "low and slow" in the sense that we can more slowly converge our policy, as well as letting us play with off policy methods. In this case, minibatch 0 will be on policy but then 1-3 will be slightly off policy.

It is worth noting that we are seeing the _same amount_ of data at each part of the x-axis, just taking more (and smaller) optimizer steps, so from the perspective of spend this is equivalent.

## Unclipped Importance Sampling

Up to this point we've discussed how reward is calculated, and how reward is normalized within a group to become the advantage. To understand the different clipping methods we'll discuss, you have to understand one more value. All of these different policy gradient methods are built around *importance sampling*, $r_t$.

$$
r_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{\lt t})}{\pi_{\text{old}}(y_t \mid x, y_{\lt t})}
$$

In its unclipped form, the loss looks like this.

$$
\mathcal{L}_{\text{IS}}(\theta) = - r_t(\theta) A_i
$$

So you have this token level advantage that is being scaled by $r_t$ (and then negative, because it's a loss function). $\pi_{\theta}$ is the current policy of the LLM. $\pi_{\text{old}}$ is the version of the weights a given rollout was sampled from. So in this case, you're getting a ratio asking "how much more or less likely is the current weights generating this token, compared to the older version of the model the tokens came from".

In on-policy RL, there is no difference between  $\pi_{\text{old}}$ and $\pi_{\theta}$. This ratio is always 1. As we get off policy, the value starts to change. If you're updating on "old" rollouts, one or two optimizer steps ago, $r_t$ can change dramatically. A ratio greater than one means the current policy $\pi_{\theta}$ prefers this token to the older policy. That makes it more surprising this token was generated, so its advantage gets more weight. Less than one, the token gets less weight.

$r_t$ that gets lower than 0.1 or greater than 10, there's been a divergence on the token. This can result in extreme updates on certain tokens that have disastrous policy consequences.
{{< figure src="img10-unclipped-is.png" alt="" caption="" >}}

What's sort of interesting about this is how per token it is. From the same run, we can look at the _average_ value of $r_t$.

{{< figure src="img10-unclipped-is-avg.png" alt="" caption="" >}}
The mean of the whole sequence barely moves. And this for relatively _short_ rollouts. Worth keeping in mind as you get to longer rollouts.

Note that to get to these values you actually need to push staleness a bit. The above values are after _eight_ optimizer steps. For only being a bit off policy, one or two optimizer steps, not a lot happens.

So letting $r_t$ get out of control is problematic. Let's look at a few strategies for handling it.

## PPO Clip Higher

One strategy for handling these spikes is to watch for when $r_t$ takes a certain value and just zero the gradients of tokens that get that high. Cap the acceptable values around $[0.8, 1.28]$. Keeps things stable.

But is it possible to choose a clipping range that works for every situation?

Consider this. For a token that's low probability in an old policy and becomes preferred, it's very easy for the ratio to be quite a bit greater than one. Since we're capping what $r_t$ can be, we're actually capping how much the token can change in preference. This means that low probability tokens with positive advantage (which are helpful) are likely to have their gradients zeroed. One might imagine reasoning tokens for example that are low probability as they emerge as useful. We don't want to zero those rollouts. Increasing that value helps keep entropy alive.

$$
\mathcal{L}_{\text{PPO}}(\theta) = -\min\!\Big(r_t(\theta) A_i,\, \operatorname{clip}\big(r_t(\theta),\, 1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}\big) A_i\Big)
$$

In the event of negative advantage, we're going to pick the unclipped side anyway. So for tokens that the policy is confident in that _weren't_ helpful, it's not clipping anyway.

As we've observed, $r_t$ values are going to get higher naturally as we train on "staler" rollouts. So zeroing out the gradients every time we get outside of the clipped range means that we're going to end up stable, but we're going to be throwing a lot of good information away. What can we do about that?

## CISPO

$$
\mathcal{L}_{\text{CISPO}}(\theta) = -\operatorname{sg}\!\Big(\operatorname{clip}\big(r_t(\theta),\, 1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}\big)\Big)\, A_i \log \pi_\theta(y_t \mid x, y_{\lt t})
$$

CISPO introduces a "stop gradient", which is less strict. The idea here is that when an $r_t$ indicates a "clip", instead of zeroing the gradient, just cap the size of the gradient so it won't be an absolutely massive spike. This lets you learn safely from staler policies, in theory.

## GSPO

GSPO takes another bend entirely. Instead of looking at the token level, we're looking at the sequence level. Take the geometric mean of $r_t$ and base your clipping on the values of the entire sequence.

As you might expect from looking at our relatively tame `is_ratio/mean` values, even fairly large individual token ratios gets swallowed. So the paper bounds for the method are $[3 \times 10^{-4} \,/\, 4 \times 10^{-4}]$. Fun story about this, I tried to run training with these values and over 70% of the sequences were getting clipped before any learning started. Widening these bounds to $[5 \times 10^{-3} \,/\, 6 \times 10^{-3}]$ had training go smoothly. In fact, it resulted in the highest pass@1 of the whole ablation study.
# Our "Golden" Config
Most of these methods looked pretty similar at relatively low levels of staleness. As we increased it, CISPO was most stable. In terms of the run with the highest eval scores, it was actually standard importance sampling with no clipping at all. So what we present below will be the _best run_ but as we face forward to multi-turn rl with longer rollouts and a necessarily larger focus on off-policy learning, CISPO becomes most stable.

# Did we Generalize?

We did. A bit, anyway.

{{< figure src="day11_lcb_transfer.png" alt="" caption="" >}}

With a small token budget and ~70 bucks, we were able solve several problems we previously couldn't, improving pass@1 and pass@16 with entropy to spare. We could likely run it longer (and perhaps increase the token budget a bit) and see even more improvement.

Really, though, I'm not going to use this lora in production or anything, this was just a test environment for looking at RL telemetry. I hope this provided some flavor into the investigations of training dynamics and some of the various knobs available to you.

If you want to recreate these experiments, they can be reproduced on [Thinking Machines' Tinker](https://thinkingmachines.ai/tinker/) using the [rlvr-single-turn-lab](https://github.com/SJCaldwell/rlvr-single-turn-lab). The training data is [here](https://huggingface.co/datasets/SJCaldwell/rl-lab-code-train-dev) and the evals are a subset of [LiveCodeBench](https://huggingface.co/datasets/SJCaldwell/rl-lab-livecodebench-holdout) problems of easy/medium difficulty. If you want to examine the runs yourself, they can be viewed on [wandb](https://forge.coreweave.com/wandb/sjcaldwell/rlvr-single-turn-lab).

Next we'll be extending this to the agentic, multi-turn domain.
