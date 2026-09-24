# #190 - Prior art: learning a real-or-valid judge from human labels plus a real-data corpus, used as reward

Part of map #186 (footprint-only voxel placement, "Tetris" framing). Feeds #192 (how clicks and the corpus judge combine into the reward).

Sources are primary papers (arXiv or proceedings pages) and, where noted, official code pointers. Each claim carries the paper that owns it. Where I only read an abstract, the table in "Evidence depth" says so, and I do not attribute numbers to those papers. Nothing here reuses any prior effort's code.

## Question

What existing research learns an "is this a valid/real X" judge from a mix of human binary feedback and a large real-data corpus, and uses it as a reward for a sequential generator? For each family: label efficiency, failure modes (reward hacking, judge accepting garbage), how agreement with humans was measured, and how partial (unfinished) structures get scored.

## Short answer

1. No single paper does exactly our thing (binary human "can this be a building" clicks plus a positive-only real corpus, scoring partial stacks). The nearest full recipe is a composition of four pieces that each have primary evidence: a discriminator trained on real data as reward (GAIL/AIRL family), a human-label reward model trained online with the policy (Christiano et al.), step-level (process) labels with a first-error convention and active selection (Lightman et al.), and Monte Carlo completion to score unfinished states (SeqGAN, Math-Shepherd).
2. Label counts are small only if labels are queried online against what the generator currently produces. Hundreds to low thousands of human labels sufficed in the best cases (Christiano: 700 for MuJoCo, 5,500 for Atari). A reward model stays near chance below about 2,000 comparisons in Gao et al.'s setup.
3. Every learned judge that is optimized against gets exploited. The documented mitigations are: keep labeling online so exploits get labeled as they appear (Christiano, Ibarz), ensembles with conservative aggregation (Coste), more labels and a larger judge (Gao), and stop or regularize the optimization (KL, best-of-n limits).
4. Partial structures: the literature offers three workable scorings, ordered by cost: a direct per-step classifier with a first-error convention (Lightman), a discriminator score on the completed rollout averaged over N Monte Carlo completions (SeqGAN, Math-Shepherd), and a rule-based monotone check (our own #117 contract functions, not from the literature).

## 1. Adversarial imitation: discriminator as reward

### GAIL (Ho and Ermon 2016, arXiv 1606.03476)

- Mechanism: a discriminator D(s,a) is trained to separate expert from policy samples; the policy is trained by RL on a reward derived from D (the paper writes the objective as E_pi[log D] + E_piE[log(1-D)] minus a causal-entropy term, eq. 16). This is a GAN where the generator is a policy.
- Label efficiency: no human labels at all, only expert trajectories. Their dataset-size sweep uses 1, 4, 7, 10 expert trajectories on control tasks (Figure 1 axis), and reports at least 70% of expert performance on most MuJoCo tasks across dataset sizes. Behavioral cloning needed far more data, except on Reacher where it beat GAIL.
- Cost: needs environment interaction (policy rollouts) even though it needs no expert queries. For us that is free (the game or a simulator).
- Failure modes noted in the paper: it is a min-max game, so training stability is inherited from GANs; the paper tunes with entropy regularization on some tasks.

### AIRL (Fu, Luo, Levine 2017, arXiv 1710.11248; abstract only)

- Claim from the abstract: recovers a reward that is robust to changes in dynamics, i.e. the reward is disentangled from the policy. Relevance: if the judge is to be reused as a fixed scorer (e.g. as an automatic corpus judge of novel stacks, per the map), a disentangled reward is the closer fit than GAIL's discriminator, whose value depends on the current policy.

### Discriminator-Actor-Critic (Kostrikov et al. 2018, arXiv 1809.02925; abstract only)

- Names the "implicit bias in the reward functions" of adversarial imitation: absorbing states and survival bias. A reward that is always positive rewards staying alive; one that is always negative rewards ending early.
- Direct lesson for us: in a build game the episode ends when the building is finished or rejected. A judge-derived reward with a fixed sign biases the generator toward stopping early or toward never finishing. The reward's sign convention and terminal handling must be chosen deliberately.
- Reports about ten times fewer environment interactions from off-policy learning (abstract).

### What Matters in Adversarial Imitation Learning (Orsini et al. 2021, arXiv 2106.00672; abstract only)

- More than 50 design choices and more than 500,000 trained agents. Headline: synthetic demonstrations are not a good proxy for human data, so algorithms tuned on synthetic demos may underperform on realistic human ones.
- Lesson for us: validate the judge on human clicks, not only on corpus-derived corrupted stacks.

### Discriminator overfitting when real data is scarce (Karras et al. 2020, arXiv 2006.06676; abstract only)

- A discriminator overfits when real examples are few, and adaptive augmentation stabilizes it. Relevance: the real-corpus side here is large (real.h5 / BuildingWorld), so this matters for the human-label side, which will be small.

## 2. Preference and human-label reward models

### Christiano et al. 2017 (arXiv 1706.03741)

- Mechanism: a reward predictor is trained from human comparisons of 1 to 2 second clips (Bradley-Terry style probability), an ensemble of predictors is used, and queries are chosen where ensemble members disagree. The policy is trained on the predicted reward while labels keep arriving.
- Label efficiency (full text): feedback on under 1% of interactions; about an hour of human time for novel behaviors; real human feedback required between 30 minutes and 5 hours of labeling for the runs reported. With 700 queries to a human rater the agent nearly matches RL on true reward for MuJoCo, and by 1,400 synthetic labels it slightly exceeds it. Atari used 5,500 queries. Novel behaviors were trained with 800 to 1,300 queries.
- Agreement measurement: they compare against synthetic oracle labels (350, 700, 1,400 queries) and against RL on the true reward; human labels are reported as sometimes worse than the same number of synthetic labels, attributed to human error, inconsistency across contractors, and uneven labeling rates.
- Ablations: random queries instead of disagreement queries, no ensemble, and offline-only labels all hurt.
- Reward hacking (full text): with the predictor trained offline on a fixed set, the predictor captures only part of the true reward and maximizing it gives bizarre behavior; on Pong the agent avoids losing points but never scores, producing endless volleys. Their conclusion: human feedback needs to be intertwined with the RL, not provided statically. Also: comparisons were easier for humans to give consistently than absolute scores, and predicting comparisons worked better than predicting scores on continuous control.
- Clip length: longer clips were more useful per clip, less useful per frame; very short clips cost raters time just to understand the situation. Analogue for us: a click on a single piece with no context is hard to judge; show the whole partial stack.

### Ibarz et al. 2018, demonstrations plus preferences (arXiv 1811.06521)

- Combines human demonstrations, trajectory preferences, and "autolabels" (demonstrations automatically labeled as preferred over agent trajectories). The autolabel idea is the closest published analogue to using a real corpus as free positives against generated negatives.
- Result: demonstrations were essential for hard-exploration games (Hero, Montezuma's Revenge, Private Eye); autolabels helped in most games but hurt in Enduro.
- Reward hacking (full text): with a frozen, fully trained reward model, performance in Hero, Montezuma and Private Eye was much worse than with online training, because the agent found loopholes that dramatically increased predicted reward while the true score fell. Online training fixes this because exploit behaviors get annotated as soon as they show up in the policy, "similar to adversarial training". They also report reward misalignment from human attempts at reward shaping, and temporary performance drops with rising model reward under noisy labels.
- Agreement measurement: correlation plots of predicted reward against true reward per game (Figure 3 and appendix D).

### Reward overoptimization (Gao et al. 2022, arXiv 2210.10760)

- Setup: a fixed large "gold" reward model stands in for human labels; proxy reward models of varying size and data are trained on labels from the gold model, then optimized against by best-of-n or PPO. Gold reward as a function of d = sqrt(KL): R_bon(d) = d(alpha - beta d), R_RL(d) = d(alpha - beta log d). Proxy reward keeps rising while gold peaks and then falls.
- Label efficiency: below about 2,000 comparisons every RM size stays near chance loss; running 4 epochs on the same data changed nothing, whereas 4 times the data helped substantially. Beyond the threshold, more data gives better gold score and less over-optimization; the coefficients scale smoothly with RM size (data size scaling is less clean).
- A KL penalty raised the proxy score reachable at a given KL but did not measurably improve the gold-versus-KL frontier in their RL setup.
- Method note: the paper measures agreement with "humans" by substituting a gold model, so its numbers describe the shape of the failure, not real human agreement.

### Coste et al. 2023, ensembles (arXiv 2310.02743, ICLR 2024)

- Worst-case optimization (WCO) and uncertainty-weighted optimization (UWO) over an ensemble, with 25% label noise added to mimic humans. They report the conservative objectives practically eliminate over-optimization and improve best-of-n performance by up to 70%; for PPO they always reduce it, and a small KL penalty on top prevents it at no performance cost.

### Formal caution (Skalse et al. 2022, arXiv 2209.13085; abstract only)

- Over all stochastic policies, two reward functions can be "unhackable" relative to each other only if one is constant. So a learned proxy judge cannot be made hack-proof by construction; only mitigated.

## 3. Positive-unlabeled and one-class learning

This family matches our corpus setting best (real buildings are positives; stacks the generator produces or corruptions are unlabeled), but I read only abstracts.

- nnPU (Kiryo et al. 2017, arXiv 1703.00593): the unbiased PU risk estimator goes negative when the model is flexible, which overfits severely; a non-negative estimator fixes this and makes deep networks usable with limited positives. Failure mode to carry forward: a flexible judge on PU data can memorize the positive set. The class prior (fraction of real inside the unlabeled pool) must be known or estimated. I did not read the Elkan and Noto 2008 paper, so no claim from it.
- Deep SVDD (Ruff et al. 2018, PMLR v80 ruff18a): a one-class objective trained on normal data only, validated on MNIST, CIFAR-10 and adversarial-example detection. The abstract says the network and training must satisfy certain properties; the specific properties (the bias-free constraint against trivial collapse) are in the full text, which I did not read.
- Density-based judging is not safe: Nalisnick et al. 2018 (arXiv 1810.09136) show flow, VAE and PixelCNN density models assign higher likelihood to out-of-distribution data than to training data (CIFAR-10 models scoring SVHN higher). So "likelihood under a generative model of real buildings" should not be the judge; use a discriminative real-versus-negative judge with negatives that look like the generator's failures.
- Label efficiency of PU/one-class judges: none of these papers reports a human-label count, because they use no human labels. The human click stream adds labeled negatives, which is the piece PU alone lacks.

## 4. Active learning for human labeling

- Lightman et al. 2023 (arXiv 2305.20050): a small selector model scores many samples, and the labeled set is 80% the most convincing wrong-answer samples and 20% the most convincing remaining ones. They estimate this is about 2.6 times more data efficient than uniform labeling. Caveat from the paper: the largest active-learning dataset underperformed the trend, which they attribute to needing iterative retraining. The resulting dataset is biased toward wrong answers, so it cannot train an outcome-level model unbiasedly.
- Christiano: query where an ensemble of predictors disagrees (crude approximation to variance, ablated: random queries were worse).
- BALD (Houlsby et al. 2011, arXiv 1112.5745) and deep BALD with MC dropout (Gal et al. 2017, arXiv 1703.02910): information-theoretic acquisition; Houlsby et al. also cast binary preference learning as classification. Abstract-level evidence only; no label counts recorded here.
- Translation to the game: the most valuable clicks are on stacks the current judge finds convincing but might be wrong (hard negatives that pass the corpus judge) and on stacks where judge ensemble members disagree. Uniformly random stacks are mostly obvious garbage.

## 5. Scoring partial (unfinished) structures

| Approach | Source | What it scores | Cost | Caveat |
|---|---|---|---|---|
| Per-step correctness classifier, with sequence score = product of step probabilities | Lightman et al. (PRM), section 2.6 | Each intermediate step, trained with labels up to the first incorrect step | Human labels per step; 800K step labels over 75K solutions and 12K problems for the large release | Labeling stops at first error, so later steps carry no signal; labeling long uninteresting runs wastes effort |
| Monte Carlo completion: complete the partial state N times with a roll-out policy, score each completion with the judge, average | SeqGAN (Yu et al. 2016, arXiv 1609.05473), eq. 3 | Partial sequence, because the discriminator only scores complete ones | N roll-outs per step | Variance and cost; depends on the roll-out policy being competent |
| Automatic step labels from completions: hard (any completion reaches a correct answer) or soft (fraction that do) | Math-Shepherd (Wang et al. 2023, arXiv 2312.08935) | Step quality estimated as probability of eventually succeeding | N completions per step (they use N=8 in one setting) | Label quality depends on the completer, which they check by hand-annotating 160 steps |
| Trajectory-level judge applied to whole partial trajectory | Christiano (clip comparisons) | Short clips, with context | Human comparison | Single frames were poor, longer clips better per clip |

Direct translation for "can this still be a building": that question is a completability judgement, which is exactly what the Monte Carlo value in SeqGAN and the soft estimate in Math-Shepherd approximate. Human click on a partial stack is the process-supervision label; label only up to the first "no" and treat later layers as unlabeled. The corpus can supply free completions: a real building's prefix sequences are positive partial states with known completion.

## 6. Reward hacking and garbage-accepting failure modes, consolidated

| Failure | Evidence | Mitigation with evidence |
|---|---|---|
| Static (offline) judge is exploited; agent finds behaviors the judge over-rates | Christiano (Pong endless volleys), Ibarz (Hero, Montezuma, Private Eye loopholes) | Keep labeling online, annotate exploits as they appear (Christiano, Ibarz) |
| Proxy reward rises while true reward falls with more optimization | Gao (functional forms above) | More labels and larger judge help; KL penalty did not move the gold frontier in their RL runs; best-of-n is gentler than RL by their fits |
| Single-judge idiosyncrasy | Coste | Ensemble with worst-case or uncertainty-weighted aggregation, up to 70% best-of-n gain, robust to 25% label noise |
| Sign or terminal bias in a discriminator reward (early stop or never stop) | Kostrikov et al. abstract | Unbiased reward form for terminal and absorbing states |
| Flexible PU judge memorizes positives or overfits | nnPU abstract | Non-negative risk estimator |
| Density judge prefers simple out-of-distribution inputs | Nalisnick et al. | Use a discriminative judge trained against realistic negatives |
| Discriminator overfits with few real samples | Karras et al. abstract | Augmentation; here relevant to the small human-label set |
| Synthetic-only tuning does not transfer to human data | Orsini et al. abstract | Evaluate on human clicks |
| No hack-proof proxy exists in general | Skalse et al. abstract | Mitigate, do not expect elimination |
| Human noise and inconsistency | Christiano (contractor inconsistency), Coste (25% noise), Lee et al. B-Pref (teacher irrationality, abstract) | Comparisons over absolute scores; ensembles |

## 7. How agreement with humans was measured

- Synthetic oracle standing in for humans: Christiano, Gao, Coste, and B-Pref (Lee et al. 2021, arXiv 2111.03026, simulates imperfect teachers). Cheap, but Christiano found real humans did worse than the same number of synthetic labels, and Orsini et al. warn synthetic data misleads.
- Predicted versus true reward correlation per task: Ibarz (Figure 3 and appendix D).
- Downstream policy performance on the true reward: Christiano, Ibarz.
- Best-of-N selection accuracy on held-out problems as the reward-model score: Lightman.
- Gold-versus-proxy gap as a function of optimization pressure: Gao.
- Nobody in this set reports inter-rater agreement of a binary validity judgement as such; I did not find that in the text I read. For our game, held-out human clicks scored against the judge, plus a repeated-item subset to estimate rater consistency, is a measurement gap the map should own.

## Most relevant approaches for #186

1. Online preference or binary-label reward model with ensemble and disagreement-based query selection (Christiano; Coste for the conservative aggregation). Most direct fit for the human-click side.
2. Process supervision with first-error convention and active selection of convincing-but-wrong samples (Lightman). Direct fit for per-piece "can this still be a building" labels.
3. Discriminator on real-corpus data as reward with Monte Carlo completion for partial states (GAIL/AIRL/DAC plus SeqGAN). Direct fit for the corpus side.
4. Autolabels from demonstrations as free positives (Ibarz). Direct fit for real build sequences from the corpus.
5. nnPU-style risk estimation if the corpus judge is trained with real as positives and generated stacks as unlabeled.

## Open items and limits

- Abstract-only reading: AIRL, DAC, What Matters, Karras, Nalisnick, nnPU, Deep SVDD, BALD, deep BALD, Skalse, B-Pref, PEBBLE. Numbers are attributed only to papers whose text I extracted (Ho and Ermon, Christiano, Ibarz, Gao, Coste, Lightman, SeqGAN, Math-Shepherd). PEBBLE (Lee et al. 2021, arXiv 2106.05091, code at the B_Pref repository) is relevant for feedback-efficient query selection with unsupervised pretraining and relabeling but I read only the abstract.
- Not covered: Elkan and Noto 2008 (PU), Settles' active learning survey, and any 3D or voxel-specific learned validity judge. I did not find one in the primary sources searched; that gap is itself a finding.
- Official code found in the paper texts: PRM800K at github.com/openai/prm800k (Lightman appendix B), B_Pref (Lee et al.). I did not run any code.
- Label counts above come from RL and language settings; transfer to voxel building validity is an assumption to test in the game prototype, not something the sources show.
