# Reward systems that could fit the voxel-placement generator - research note

*2026-10-30. Triggered by `generator-test-results.md`: best-of-N against the frozen validator inflates its score
(3.9 real, 15.3 at N = 512) and drives buildings tall and off the ground. Builds on the existing prior-art tickets
[#190](https://github.com/danvisai/SDFusion/issues/190) (learned judge) and
[#195](https://github.com/danvisai/SDFusion/issues/195) (plausibility scoring); it adds mitigation of the exploit
we measured. **Evidence level: web search and abstract-level fetches only. Details marked (abstract) were not
checked against the full paper; none of this has been run here.**

## What the exploit looks like, so the options can be judged against it

Height at the grid ceiling, ground contact near zero, footprint left empty, thin columns with cantilevered slabs,
validator score saturating by N = 64. The validator mostly reads footprint, candidate and overall extent and
height (`prefix-ablation-results.md`). Our best-of-N harness is a reusable "exploit test" for any reward below.

## Options

| # | system | idea | fit to our exploit | cost here | known weakness |
|---|---|---|---|---|---|
| 1 | **Pessimism / novelty penalty** ("caution" for best-of-N; anti-exploration by random network distillation in offline RL; density or score penalties) | train an error model on real states; subtract its prediction error from the reward so atypical states score lower | high: a tower with no ground contact is atypical of real buildings; applies directly to best-of-N, which is what we ran | low: one small model, no change to the validator | OOD detectors can assign low uncertainty to OOD data; debated efficacy; penalty weight is a free choice |
| 2 | **Adversarial negatives, iterated** (Adv-RM; reward learning on policy samples; online retraining as #192 intends) | add the generator's high-reward outputs as negatives, retrain, repeat | high: our N = 512 buildings are exactly such samples | medium: generation plus retraining loop | retraining can amplify exploited errors (iterated-RLHF analyses); needs fresh negatives each round |
| 3 | **Reward-model ensembles with a conservative rule** (worst case, or uncertainty-weighted) | several validators, score by minimum or mean minus spread | medium: helps, but ensemble members share error patterns, so it mitigates and does not remove hacking | medium: 3 to 5 validator trainings (about 35 min each, in parallel) | members agree on the same shortcut (height) |
| 4 | **Computable structural and rule terms** (PCGRL-style metric rewards; stability as the minimum per-brick score in brick work; ground-connection and footprint coverage) | hand-written constraints added to or gating the learned score | high for the specific exploit (ground contact, coverage, cantilevers), cheap proxies exist now | low for proxies; physics stability needs a solver and a corpus pass-rate first (#195) | rules alone can be satisfied by wrong buildings ("physhack": valid but geometrically wrong); weights need iteration |
| 5 | **KL or search-budget limit** (cap N or add a KL term to a policy) | limit optimisation pressure | medium: our reward saturated by N = 64, so a cap near there limits damage but not the direction | trivial | does not fix a wrong reward, only slows it |
| 6 | **Discriminator-as-reward (GAIL / AIRL)** | a real-vs-generated discriminator trained online against the generator | it is what the validator already is; the online version adds generated negatives (option 2) | medium | overconfident discriminators, reward ambiguity, instability; fixes are regularisers |
| 7 | **Quality-diversity search (MAP-Elites, FI-2Pop)** | no scalar reward; keep a grid of elites over descriptors like height, ground contact, volume | audit value: exploits show up as their own niche instead of winning outright | medium | not a reward for training; no learned-fitness precedent found for buildings |
| 8 | **Preference or human clicks** | #192's plan | needed in the end | needs a usable audit unit (single blocks failed) | label cost; judge drift |

## Recommended order (testable with the existing harness)

1. **Option 1 + the cheap parts of option 4** first, with no validator retraining: reward = validator score minus
   a novelty penalty trained on real states, with ground-contact and footprint-coverage terms as separate,
   reported components. Rerun the generator test and compare the exploit signature (height, ground contact KS,
   score inflation) to the current baseline.
2. **Option 2** next, directly using the 300 x 4 arms already generated as negatives, then retrain and rerun.
3. **Option 3** as a comparison arm, since it is easy to run in parallel.
4. **Option 7** as an audit view over the same outputs.

Each step is judged by the same pre-registered exploit readings, so the comparison between reward systems is on
equal terms. Nothing here is a recommendation to adopt one system; it is the order in which they can be tested.

## Sources

- Coste et al., Reward Model Ensembles Help Mitigate Overoptimization (ICLR 2024):
  https://proceedings.iclr.cc/paper_files/paper/2024/hash/dda7f9378a210c25e470e19304cce85d-Abstract-Conference.html
- Gao, Schulman, Hilton, Scaling Laws for Reward Model Overoptimization (ICML 2023): https://arxiv.org/abs/2210.10760
- From Curiosity to Caution: Mitigating Reward Hacking for Best-of-N with Pessimism (2026, abstract): https://arxiv.org/abs/2604.04648
- Exploration by Random Network Distillation: https://arxiv.org/pdf/1810.12894
- Anti-Exploration by Random Network Distillation (offline RL): https://arxiv.org/pdf/2301.13616.pdf
- Reward Model Overoptimisation in Iterated RLHF: https://arxiv.org/abs/2505.18126
- Adv-RM and reward learning on policy (aggregator summaries, not the papers): see
  https://www.alignmentforum.org/posts/Ge55vxEmKXunFFwoe/ and https://arxiv.org/pdf/2409.13156 (RRM)
- Learning Robust Rewards with Adversarial Inverse RL (AIRL): https://arxiv.org/pdf/1710.11248
- C-GAIL, stabilising GAIL with control theory: https://arxiv.org/html/2402.16349v2
- PCGRL: https://arxiv.org/abs/2001.09212 ; Learning Controllable 3D Level Generators (Minecraft): https://arxiv.org/pdf/2206.13623 ;
  PCGRLLM, LLM-driven reward design: https://arxiv.org/pdf/2502.10906
- LegoGPT (stability rollback at inference): https://arxiv.org/pdf/2505.05469v1 ; BrickAnything (preference post-training on
  buildability, abstract): https://arxiv.org/abs/2605.26182 ; PVPO (physical plus voxel-geometry rewards, "physhack",
  abstract): https://arxiv.org/abs/2606.07602
- ARCH-Elites, quality-diversity for urban design: https://ar5iv.labs.arxiv.org/html/2104.08774 ; FI-MAP-Elites:
  https://github.com/konsfik/FI-MAP-Elites
