# Training on human pairwise preferences - research note

*2026-11-02. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Literature pull only: no code, no
pre-registration yet. Papers were found by web search and read from abstracts and snippets, not in full; claims
below are what those pages state. Nothing here is a result of this project.*

## The question

(1) Train on the owner's pairwise preferences instead of only the validator. (2) The owner likes some imitation (P1),
some RL and some validator-searched buildings: find a common ground to train on all of them.

## Papers

| need | paper | what it gives |
|---|---|---|
| pairwise labels -> reward | Christiano et al. 2017, *Deep RL from human preferences* (not retrieved in this pull; verify) | the standard recipe: a reward model fit to human comparisons of short clips with a Bradley-Terry (softmax) loss, then RL on it |
| pairwise + demonstrations | [Ibarz et al. 2018, NeurIPS](https://proceedings.neurips.cc/paper/2018/hash/8cbe9ce23f42628c98f80fa0fac8b19a-Abstract.html) (arXiv 1811.06521) | uses demonstrations and preferences together to train one reward model; beat the imitation baseline on 7 of 9 Atari games; also documents reward hacking and label noise |
| one framework for many signals | [Jeon, Milli, Dragan 2020, *Reward-rational (implicit) choice*](https://papers.nips.cc/paper/2020/hash/2f10c1578a0706e06b6d7db6f0b4a6af-Abstract.html) | demonstrations, comparisons and other feedback are all "a person chose one option from a set"; each is a likelihood over one shared reward. Gives a probabilistic interpretation, not by itself a scalable method |
| the same, more recent | [arXiv 2602.15206](https://arxiv.org/pdf/2602.15206) (snippet only) | argues existing methods add feedback types with hand-set loss weights, proposes Bayesian inference over a shared latent reward |
| why the validator exploit happens | [Gao, Schulman, Hilton 2023, *Scaling laws for reward model overoptimization*](https://proceedings.mlr.press/v202/gao23h.html) | a proxy reward's gold score rises then falls as you optimise it; best-of-n and RL follow different curves; more preference data and a KL penalty change the curve. Same shape we saw (validator up, statistics and best-picks down) |
| no reward model | [Rafailov et al. 2023, DPO](https://huggingface.co/docs/trl/main/en/dpo_trainer) (TRL docs); IPO (Azar et al. 2023) | fit the policy directly to pairs, with a reference model as anchor. Offline, so it never sees its own new outputs; IPO targets DPO overfitting |
| ensembles | [Coste et al. 2024, ICLR](https://openreview.net/forum?id=NiQYQEPUsA); [Eisenstein et al. 2023, *Helping or herding?*](https://arxiv.org/abs/2312.09244) | worst-case or uncertainty-weighted ensemble reduces overoptimisation, with a small KL penalty it removed it in their setup. Herding paper: ensembles share error patterns, vary pretraining seeds, hacking is reduced, not eliminated |
| combining policies | [Rame et al., *Rewarded soups*](https://arxiv.org/html/2306.04488v2) | train one policy per reward from a shared start, average the weights. Works when the weights stay linearly connected; weaker for conflicting rewards |
| fewer labels | [arXiv 2512.19057](https://arxiv.org/pdf/2512.19057.pdf), [arXiv 2602.01581](https://www.alphaxiv.org/abs/2602.01581) | choose which pairs to ask by information gain; fewer queries than random. Found images and LLMs only |

Not found: a paper on pairwise human preference for 3D building or layout generation, and no single paper that joins
demonstrations, preferences and a learned proxy in one method.

## Common ground (a proposal)

The shared object is **one reward over whole buildings**, and each source is a different kind of evidence about it:

- **Imitation data (real buildings):** positives. The imitation policy stays as the anchor (the KL reference), not a
  competing reward.
- **Validator:** one reward model among several, trained from real vs swapped. It is known to be exploitable, so it is an
  ensemble member and a feature, not the judge.
- **Owner pairs:** the label that decides. Candidates for the comparisons come from all of P1, RL-A, RL-B,
  validator-searched and real, so the reward model sees the buildings you like and dislike from every source.
- **Method:** Bradley-Terry reward ensemble on the pairs (ideas: Ibarz, Coste), policy fine-tuned against the
  ensemble's lower bound with a KL penalty to P1 (Gao, Coste); or DPO/IPO on the pairs as an offline first step.
  Alternate: collect pairs, retrain, regenerate, collect pairs from the new policy, so the reward is checked on what
  the policy now makes (the lesson of Gao and Ibarz).

## Why this must be pre-registered first

Honest limits: one rater, so the reward learns one person's taste; the owner's yes/no audits did not separate real
from random, so the label has to be forced-choice pairs; the number of pairs needed is unknown and must be found by
holding some out; the policy can still overoptimise the human reward model (Gao), which is why a fresh blind pairwise
test against P1 is the gate, not the reward model's own score.
