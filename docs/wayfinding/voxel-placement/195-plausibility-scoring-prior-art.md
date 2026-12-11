# #195 - Prior art: additional ways to score plausibility of partial and finished buildings

Part of map #186 (footprint-only voxel placement, "Tetris" framing). Feeds #192 (how clicks and the corpus judge combine into the reward). Complements #190 (`docs/wayfinding/voxel-placement/190-learned-judge-prior-art.md`, on branch `research/learned-judge-prior-art`), which already covers the learned real-or-valid judge, PU learning, ensembles, active labeling and reward hacking. Nothing from #190 is repeated here. Nothing here reuses any prior effort's code.

Settled context this note takes as given: the reward is a learned per-piece "can this still become a building" score; hard contract rules (ground-connected, footprint-contained, minimum thickness) reject silently; hollow interiors with thick walls are legal and neutral. The question is which EXTRA signals could shape the reward or audit it.

## Short answer

1. No source scores a partial voxel building for plausibility. Every set-level metric (COV, MMD, 1-NNA, FID/FPD, precision/recall, density/coverage) is defined on finished shapes and compares two populations. Applying them to prefixes (real prefixes of layer k versus generated prefixes of layer k) is my extrapolation, not something a source shows.
2. The strongest extra signals are audit signals, not reward terms: (a) an independent classifier two-sample test of generated versus real buildings, (b) set-level fidelity and diversity in a domain feature space, (c) physical static-equilibrium checking, calibrated on the real corpus first, (d) partial-symmetry statistics, (e) a sampled VLM judge calibrated against human clicks.
3. Only two candidates could plausibly enter the reward, both with conditions: a stability veto or penalty (only if a large share of the real corpus passes it, which is unmeasured) and a batch-level diversity term against mode collapse (my suggestion, no source uses it that way).
4. Grammar or program likelihood needs a grammar for massing that does not exist here; it is deferred.
5. No voxel- or building-specific plausibility score exists in the sources I found beyond Building-GAN's FID with a domain-trained 3D descriptor network and a connectivity score. That absence is itself a finding.

## Evidence depth

"Full text read" means I downloaded the arXiv or publisher PDF, extracted all text, and read the sections cited below (metric definitions, limitations, results tables). It does not mean every page was read line by line. "Abstract only" or "not read" is stated per source.

| Source | Depth |
|---|---|
| Achlioptas et al. 2018, arXiv 1707.02392 (COV, MMD, JSD) | Full text; metrics section read |
| Yang et al. 2019 PointFlow, arXiv 1906.12320 (COV, MMD, 1-NNA critique) | Full text; metrics section read |
| Lopez-Paz and Oquab 2017, arXiv 1610.06545 (C2ST) | Full text extracted; abstract and intro read, results not read in detail |
| Kynkaanniemi et al. 2019, arXiv 1904.06991 (improved precision/recall) | Full text; related-work and method opening read |
| Naeem et al. 2020, arXiv 2002.09797 (density and coverage) | Full text; sections 3.1 and 3.2 read |
| Shu et al. 2019 TreeGAN, arXiv 1905.06292 (FPD) | Full text; FPD definition read |
| Heusel et al. 2017 FID, arXiv 1706.08500; Binkowski et al. 2018 KID, arXiv 1801.01401 | Text extracted, only skimmed by keyword; treated as not read. FID's Gaussian form is taken from the FPD equation in Shu et al. |
| Chang et al. 2021 (Building-GAN), arXiv 2104.13316 | Full text; metrics section, ablation note and appendix 9 read |
| Nauata et al. 2021 House-GAN++, arXiv 2103.02574 | Full text; metrics and user-study protocol read |
| Wu et al. 2024 GPTEval3D, arXiv 2401.04092 | Full text; criteria, Tables 1 and 2, limitations and failure cases read |
| Pun et al. 2025 LegoGPT (BrickGPT), arXiv 2505.05469 | Full text; stability analysis, Algorithm 1, results table read |
| Whiting, Ochsendorf, Durand 2009, SIGGRAPH Asia (structural soundness), MIT CSAIL PDF | Full text; method, block-size and limitations paragraphs read |
| Mitra, Guibas, Pauly 2006, partial and approximate symmetry, TOG 25(3) | Full text; introduction, results and limitations read |
| Talton et al. 2011, Metropolis Procedural Modeling, TOG 30(2), Stanford PDF | Full text; problem formulation, optimization, limitations, performance table read |
| Salge et al. 2018 GDMC, arXiv 1803.09853 | Full text; evaluation-criteria sections read |
| Ledoux 2018, val3dity, Open Geospatial Data, Software and Standards 3(1) | Full text; introduction and validity definitions read |
| Jones et al. 2020 ShapeAssembly, arXiv 2009.08026 | Title page and program listing only; no claim depends on it |
| Sajjadi et al. 2018 (precision/recall distributions) | Only as characterized in Kynkaanniemi et al.; not read |
| Mitra et al. 2013 symmetry survey, Ritchie et al. 2015 SMC, BuildingNet, other floor-plan metrics papers | Not read |

## 1. Set-level shape-quality metrics for generated 3D

### 1.1 Coverage, MMD, JSD (Achlioptas et al. 2018)

- Measures: COV is the fraction of reference shapes that are the nearest neighbor of at least one generated shape (Chamfer or EMD distance). MMD averages, over reference shapes, the distance to the closest generated shape. JSD compares marginal occupancy over a canonical voxel grid, so it needs aligned data (the paper says this explicitly).
- Partial stacks: no. Defined on two populations of finished shapes. JSD on a voxel grid is the one that transfers trivially to occupancy volumes; the others need a shape distance for voxels (IoU or Chamfer on surface points), which I would have to choose.
- Cost: nearest-neighbor search over all pairs, O(N_gen * N_ref) distance evaluations, EMD much more expensive than Chamfer.
- Failure modes, stated in Yang et al. 2019: JSD only compares marginals, so a model that always outputs the average shape can score perfectly. COV can be perfect even when generated shapes are arbitrarily far from references. MMD is insensitive to low-quality samples, since bad samples are never a nearest neighbor: a set of mostly garbage plus one good sample per mode can score well. Yang et al. also report all of these metrics sometimes rate generated sets better than real ones.
- Role: audit only. Its only useful reward-adjacent reading is COV as a mode-collapse alarm on batches.

### 1.2 1-NNA and classifier two-sample tests (Lopez-Paz and Oquab 2017; Yang et al. 2019)

- Measures: 1-NNA is the leave-one-out accuracy of a 1-nearest-neighbor classifier separating real from generated shapes pooled together; 50 percent means indistinguishable. Yang et al. state that unlike COV and MMD it takes both quality and diversity into account. C2ST generalizes this: train any classifier real versus generated and read held-out accuracy against chance. Lopez-Paz and Oquab list interpretable test statistics, simple null distribution, and that predictive uncertainty shows how P and Q differ.
- Partial stacks: not in the sources. Nothing prevents training a separate real-versus-generated classifier per layer depth; that is my extension.
- Cost: 1-NNA needs pairwise distances; C2ST needs a classifier trained and held-out data. Cheap relative to human labels.
- Failure modes: 1-NNA depends on the shape distance chosen (Chamfer or EMD in the source). A strong classifier will find cheap artifacts and report "distinguishable" without saying which matter; a weak one reports 50 percent because it is weak. Kynkaanniemi et al. note that the kNN-based two-sample test of Lopez-Paz et al. cannot correctly interpret many samples packed together (mode collapse or truncation).
- Why it matters here: our judge is already a real-versus-other classifier, so it is a C2ST that is being optimized against. A second, independently trained critic that the generator never sees is the audit version of the same idea. If the reward judge is being exploited, the independent critic's accuracy should rise while the reward judge's score rises. This use is my inference from combining C2ST with the exploitation evidence in #190.
- Role: audit (top-ranked).

### 1.3 Precision and recall, density and coverage (Kynkaanniemi et al. 2019; Naeem et al. 2020)

- Measures: real and generated manifolds are approximated by hyperspheres out to each sample's k-th nearest neighbor in a feature space. Improved precision is the share of generated samples inside the real manifold (fidelity); recall is the share of real samples inside the generated manifold (diversity). Density (Naeem et al.) counts how many real-neighborhood spheres contain each generated sample, so it rewards regions where real samples are packed and can exceed 1. Coverage is the fraction of real samples whose sphere contains at least one generated sample, with the manifold built on the real set only.
- Partial stacks: no; population-level.
- Cost: kNN in a feature space, quadratic in sample count; density and coverage avoid recomputing generated-set manifolds per model (Naeem et al. give O(kM log M) per model for recall).
- Failure modes: Naeem et al. show precision is inflated by a single real outlier (their Figure 1a: generating many samples around one outlier raises precision; density gives 60 percent where precision gives 100 percent) and recall is inflated because generated manifolds overestimate the true generated distribution. Everything depends on the feature extractor. Both papers were validated on images, not voxel buildings.
- Role: audit. Density and coverage is the better pair given the outlier behavior, and real buildings will contain outliers.

### 1.4 Frechet distances on learned shape features (FPD, Building-GAN's FID)

- Measures: the 2-Wasserstein distance between Gaussians fitted to features of real and generated sets: ||m_P - m_Q||^2 + Tr(S_P + S_Q - 2 (S_P S_Q)^(1/2)) (Shu et al. eq. 10, using a PointNet classifier as extractor). Building-GAN computes FID on 10,000 samples using a 3D descriptor network they trained on their own voxel data (their appendix 9).
- Partial stacks: no.
- Cost: feature extraction plus a covariance matrix square root; small.
- Failure modes: the Gaussian assumption on features; the quality of the extractor (Shu et al. use a PointNet trained on ShapeNet classes, which knows nothing about buildings). Building-GAN itself gives a warning sign: it reports that a higher connectivity accuracy came from noisy, fragmented outputs, so a graph-connectivity score alone can be gamed by garbage.
- Role: audit at the end of training, using an extractor trained on the building corpus. Not a reward term: it is a population statistic with no per-piece decomposition.

## 2. Architectural and floor-plan quality metrics

- House-GAN++ (Nauata et al. 2021) uses three metrics: realism (a pairwise user study, +1 win, -1 loss, 0 tie, 100 pairs per method pair, 10 amateurs and 10 professional architects), diversity (FID on rendered layouts), and compatibility (graph edit distance between the input bubble diagram and the graph extracted from the output). Compatibility needs a program graph as input; our generator is footprint-only, so it does not apply. The human protocol does transfer: pairwise "which is more realistic or tie" with an expert subgroup.
- Building-GAN (Chang et al. 2021) evaluates volumetric massing designs with FID (on a domain-trained 3D network), connectivity accuracy against the input program graph, and a study with architects. Same dependence on a program graph for connectivity; the FID part transfers (section 1.4).
- GDMC (Salge et al. 2018), the Minecraft settlement competition, states that no formalized evaluation criteria exist and uses human judges on adaptivity, functionality, evocative narrative and aesthetics. Relevance: the closest voxel-building community also fell back on human judgment, which supports keeping the periodic human audit rather than replacing it.
- Partial stacks: none of these.
- Role: audit protocol only (pairwise human realism, expert subgroup).

## 3. Structural and physical plausibility

### 3.1 Static equilibrium of block assemblies

- Whiting et al. 2009: model a structure as rigid blocks with contact forces; static equilibrium and friction cone constraints (friction coefficient typically 0.7, linearized as a pyramid) give linear constraints A_eq f = -w and a friction inequality; a structure stands if a compression-only force solution exists. Tension is penalized and its magnitude is the objective, so "zero tension" means stable. Interactive updates under five seconds for their model.
- LegoGPT (Pun et al. 2025): per-brick stability scores from a nonlinear program for static equilibrium with friction capacity; zero score means the brick would cause failure. About 0.35 seconds on average for structures under 200 bricks. Result: 98.8 percent stable with physics-aware rollback versus 24.0 percent without (Table, their method, 100 percent valid in both).
- Partial stacks: partly. Any partial stack is a structure and can be analyzed, but LegoGPT explicitly declines a check after every brick because many structures are unstable during construction and become stable when complete, and a per-step check over-constrains exploration. They analyze the finished design and roll back to just before the first unstable brick. For a bottom-up layer game the intermediate state is a self-supporting prefix, which is a better fit than their arbitrary brick order, but I did not find a source that shows a prefix's stability predicts the final building's.
- Cost: LP or nonlinear program over contact forces; sub-second at under 200 blocks. A 64^3 stack has tens of thousands of voxels, so it would need coarsening into bricks or blocks. Whiting et al. show block size matters: using fewer, larger blocks can over-estimate stability (arches and vaults), and one model became unstable only when the vault was subdivided further. Cost at our scale is my extrapolation, not measured.
- Failure modes: rigid-block, idealized-friction assumptions; Whiting et al. note a feasible equilibrium found does not exclude alternative equilibria that violate friction, and that a feasible structure does not always exist under the given rules. Real LoD2 and BuildingWorld buildings were not designed as block assemblies: thin slab roofs, cantilevers and floating volumes may legitimately fail a rigid-block check. That is an inference, not a source claim, but it is the main risk of rejecting unusual valid buildings.
- Recommended first step: run the check on the real corpus and report the pass rate before deciding its role. If most real buildings pass, a stability penalty or veto on finished stacks is defensible; if not, it is audit only.
- Role: audit first; possible terminal veto or penalty conditional on the calibration above; not a per-piece reward.

### 3.2 Validity of decoded meshes

- val3dity (Ledoux 2018) validates 3D primitives against ISO 19107 (the CityGML standard), and explicitly handles solids with inner shells (voids). Open-source, GPLv3 per its abstract. Measures topological and geometric validity of a solid (closed, oriented, non-self-intersecting shells), not architectural plausibility.
- Partial stacks: not applicable; it checks an exported mesh.
- Role: audit of the final mesh export ("meshes in decent architecture" is the stated end product). Inner shells being valid is consistent with the settled rule that hollow interiors are legal. It overlaps the contract rules and adds no plausibility signal by itself.

## 4. Grammar or program likelihood

- Talton et al. 2011 define a posterior p(delta | I) proportional to L(I | delta) pi(delta), where the prior pi is the product of the grammar's stochastic production probabilities and parameter distributions, so it is proportional to the probability of the derivation being drawn from the grammar. They use it forward (find a derivation matching a target), with MCMC over derivations; the building example needed 850k iterations and 30 minutes on a 2 GHz Core 2. They note the result hinges on the grammar: if the grammar cannot produce the target the results are unsatisfactory, and predicting that needs experimentation.
- What is missing: scoring an arbitrary given shape needs the inverse problem, parsing it into a derivation, which the paper does not do. There is no massing grammar in this project. Learning one is a research project of its own.
- Partial stacks: in principle a derivation prefix has a prior probability, but no source scores a partial geometric state this way.
- Failure modes: rejects any valid building outside the grammar; likelihood-based scores can prefer simple or out-of-distribution inputs (Nalisnick et al. is cited in #190, not re-read here).
- ShapeAssembly (Jones et al. 2020) shows learned programs for part structure; I read only the front page, so I make no claim about scoring with it.
- Role: deferred. Not a reward term or a near-term audit.

## 5. Vision-language-model judges on renders

- GPTEval3D (Wu et al. 2024): GPT-4V compares pairs of multi-view renders on user-defined criteria, and pairwise outcomes are turned into Elo ratings. One of five criteria is "3D plausibility" (no Janus faces, no floaters). Against expert human rankings, Kendall's tau for plausibility is 0.641 versus 0.484 (PickScore), 0.282 (CLIP-S) and 0.410 (Aesthetic-S); pairwise agreement with humans on plausibility is 0.826 versus 0.721, 0.644 and 0.698.
- Partial stacks: not tested. The evaluated objects are finished text-to-3D assets; renders of half-built stacks are out of the tested regime.
- Cost: API calls per pair; the authors state the method needs a quadratically growing number of comparisons.
- Failure modes, stated by the authors: small-scale user study, hallucination, systematic bias toward image position, susceptibility to adversarial patterns ("un-gamable" is not met), miscounting (failure case with balloons), and API limits. It was validated on object-like assets, not architecture.
- Role: audit only, on a sample, with its agreement against the human clicks measured before it is trusted. It must not be a reward term: it is gameable by a generator that is optimized against it, which is the exploitation pattern documented in #190.

## 6. Symmetry, regularity, compactness statistics

- Mitra et al. 2006 detect partial and approximate symmetries by matching local shape signatures and clustering in transformation space. They target partial and approximate symmetry explicitly and show an architectural model where repeated elements at several scales are recovered. Complexity depends mainly on the number of symmetries, with pair matching in O(n log n) after pruning.
- Partial stacks: yes in the sense that partial symmetry is the point of the method; no source runs it on unfinished builds.
- Failure modes: the method finds only discrete symmetries (no continuous ones), may miss small partial symmetries under sampling noise, and needs tuning of patch radii. More importantly, a symmetry statistic is a property that many valid buildings lack, so it cannot be a validity criterion.
- Compactness and regularity: I found no primary source that defines a compactness or regularity statistic for building massing and validates it as a plausibility signal. The reference distribution of any such statistic would come from the real corpus (my suggestion). I did not read Mitra et al.'s later symmetry survey.
- Role: audit statistic. Compare the distribution of symmetry, compactness and similar statistics between real and generated buildings; a mismatch flags a failure mode without judging individual buildings. Using it as a reward term would push toward boxy, symmetric output.

## 7. Ranked scoring signals

| Rank | Signal | Measures | Works on partial stacks | Cost | Failure modes | Recommended role |
|---|---|---|---|---|---|---|
| 1 | Independent classifier two-sample test / 1-NNA (Lopez-Paz and Oquab; Yang et al.) | How distinguishable generated buildings are from real, with a critic the generator never sees | Not shown in sources; per-layer prefix classifiers are an untested extension | Train one classifier; cheap | Detects cheap artifacts; weak critic reads as "indistinguishable"; 1-NNA depends on the distance chosen | Audit; run alongside training to catch judge exploitation |
| 2 | Static equilibrium / stability (Whiting; LegoGPT) | Whether the structure can stand under gravity with friction | Partly; transient instability in intermediate states (LegoGPT); prefix-to-final relation unshown | Under 1 s at under 200 blocks; needs coarsening at 64^3 (my extrapolation) | Rigid-block and friction idealization; block-size sensitivity; likely rejects thin or cantilevered real buildings | Audit first; measure real-corpus pass rate; terminal veto or penalty only if that rate is high |
| 3 | Density and coverage (Naeem et al.), with COV (Achlioptas) | Fidelity and diversity of the generated set in a feature space | No; population-level | kNN in feature space; quadratic | Feature-extractor dependent; validated on images; COV alone can be perfect with garbage | Audit; possibly a batch-level diversity term against mode collapse (my suggestion) |
| 4 | Partial-symmetry and regularity statistics (Mitra et al.) | Repetition and symmetry structure | Partial symmetry is native; not run on unfinished builds | O(n log n) per shape after pruning | Discrete symmetries only; sampling noise; many valid buildings are asymmetric | Audit statistic compared against the real corpus; never a reward |
| 5 | VLM judge on renders (GPTEval3D) | Human-aligned 3D plausibility from images | Untested | API calls, quadratic in pairs | Hallucination, position bias, gameable, small validation, not architecture | Sampled audit, calibrated on human clicks; never a reward |
| 6 | Frechet distance on domain features (FPD, Building-GAN FID) | Distance between real and generated feature Gaussians | No | Feature extraction; small | Gaussian assumption; extractor quality; connectivity metrics inflated by fragmented output | End-of-training audit with a corpus-trained extractor |
| 7 | val3dity mesh validity (Ledoux) | Topological validity of the exported solid | No, final mesh only | Low | Not a plausibility measure; overlaps contract | Audit of the mesh export |
| 8 | Human pairwise realism protocol (House-GAN++; GDMC) | Human realism with an expert subgroup | Depends on what is shown | Highest per item | Small panels; rater variance | The periodic audit design |
| 9 | Grammar or program likelihood (Talton) | Probability of a derivation under a grammar | In principle; unshown | Inverse parsing unsolved; MCMC minutes to hours | Needs a grammar; rejects out-of-grammar valid buildings | Deferred |

## What this means for #192

- The reward should not gain a new term from this survey by default. The additions worth carrying into #192 are audit instruments: an independent critic, set-level density and coverage, a stability pass-rate measured on the real corpus, symmetry and regularity distribution comparisons, and a sampled VLM check against human clicks.
- Two cheap real-corpus measurements decide whether stability can ever enter the reward: the stability pass rate on real buildings at a workable coarsening, and the pass rate on real build-sequence prefixes.
- The audit signals should be computed on a fixed evaluation population, not on the batches the generator was trained against, or they inherit the exploitation problem described in #190.

## Limits

- I read PDFs by extracting text, not by viewing figures; numbers come from tables and prose I quoted or paraphrased above.
- No source in the set tests any signal on voxel buildings at our scale. Transfer to 64^3 building occupancy is untested throughout. Statements marked "my extrapolation", "my inference" or "my suggestion" are not source claims.
- Not covered: 2D-image plausibility detectors, learned physics simulators, Sajjadi et al. precision-recall curves, the Mitra 2013 symmetry survey, Ritchie et al. sequential Monte Carlo for grammars, and BuildingNet-style part labeling as a plausibility signal.
