# 189 - Prior art: piece-wise 3D and building construction, and how each placement is trained

Map: #186 (footprint-only voxel placement). Ticket: #189. Date: 2026-09-23.
Sources are primary papers (arXiv, CVF open access, publisher pages) and official code repos. Every claim below carries its source. Where I could only reach the abstract or an HTML rendering, that is stated in "Verification gaps".

## Short answer

1. Every learned builder that places pieces one at a time is trained in one of three ways: (a) imitation of a fixed or human-chosen order with cross-entropy (VoxelCNN, LegoGPT, PQ-NET, ShapeAssembly, CSGNet pretraining, Fusion 360 Gallery policy); (b) reinforcement learning with a reward computed against a target or a packing objective (Zhao 3D-BPP, AssemblyComplete, CSGNet fine-tuning); (c) no neural training of the placement at all, only search against a black-box score (Kim et al., Bayesian optimization).
2. Partial states are almost never judged by a learned "is this still a building" model. They are judged by hand-written rules at generation time: collision, support, physics stability, or overlap with a known target. The one strong data point for the #186 design is LegoGPT: the same model with a per-step stability check and rollback gives 98.8% stable designs, without it 24.0%.
3. No prior work found takes a 2D footprint as the sole input to a piece-by-piece builder that ends in a whole building. The closest are ArchComplete (floor-plan or partial-grid completion, but latent-token, not piece placement), Building-GAN (site plus a program graph, not sequential) and Scaffold Diffusion (needs a full 3D occupancy map).

## Approaches

### A. Autoregressive brick and voxel assemblers

**LegoGPT / BrickGPT** (Pun et al., CMU, arXiv 2505.05469; project page avalovelace1.github.io/BrickGPT)
- Vocabulary: 8 LEGO brick types (1x1, 1x2, 1x4, 1x6, 1x8, 2x2, 2x4, 2x6), each written as text "{h}x{w} ({x},{y},{z})".
- State and action: a 20x20x20 grid world; the action is the next brick token; bricks are ordered raster-scan bottom to top.
- Trained by: LoRA (rank 32) next-token fine-tuning of LLaMA-3.2-1B-Instruct on StableText2Lego, 47,000+ structures from 28,000+ ShapeNetCore objects (21 categories), built by voxelizing meshes, legolization, and keeping only designs that pass a static-equilibrium check. Captions from GPT-4o.
- Partial states judged by: at inference, rejection of malformed bricks, bricks outside the inventory, and collisions; then a nonlinear-program static-equilibrium analysis assigns each brick a stability score; on an unstable brick the design rolls back to the state before the first unstable brick and resamples.
- Result: 98.8% stable with physics-aware rollback, 24.0% without; 1.2% of generations exceeded the rollback limit.
- Limits stated: 20^3 grid, 21 categories, fixed brick set.
- Note: the stability check is a hand-written physics solver, not learned, and the training data is pre-filtered by the same solver.

**VoxelCNN / 3D-Craft** (Chen et al., ICCV 2019; code github.com/facebookresearch/voxelcnn)
- Vocabulary: single Minecraft blocks placed one at a time.
- Data: 3D-Craft, 2,500 houses each built sequentially from scratch by human players, so the order is a human order.
- Trained by: imitating the human next-action order with spatial awareness (the abstract frames this as learning from human actions instead of physical constraints, and contrasts it with unordered models and heuristic raster orders). It transfers to ShapeNet.
- Judged by: acc@1/5/10 of the next placement, cumulative Chamfer accuracy, mean topological consistency (repo README).
- Verification gap: the paper PDF returned HTTP 403, so the exact loss, context window size and ablation numbers are not confirmed here; only the Meta abstract page and the repo README were read.
- Follow-up: Scaffold Diffusion (arXiv 2509.00062) reports that an autoregressive baseline on the same dataset "generates collapsed structures that contain only a few different block categories".

**ShapeFormer** (Yan et al., CVPR 2022, arXiv 2201.10326) and **AutoSDF** (Mittal et al., CVPR 2022, arXiv 2203.09516)
- Not piece placement; autoregressive over VQ latent tokens. AutoSDF uses a randomly permuted order during training so it can complete from arbitrary observed regions, trained with VQ-VAE reconstruction, quantization and commitment losses plus a likelihood objective; it states that conditional inference only approximates the joint and is sensitive to alignment (arXiv 2203.09516). ShapeFormer models a short sequence of sparse-voxel discrete variables (arXiv 2201.10326, abstract).
- Relevance: evidence that order is a free design choice for latent-token models, and that conditioning on partial observations is natural.

### B. Assembly-based and program-based shape generation

**PQ-NET** (Wu et al., CVPR 2020, arXiv 1911.10949): part autoencoder plus a Seq2Seq (bidirectional RNN encoder, RNN decoder) that emits a shape one part at a time. Only the abstract page was read; loss, ordering rule and data are not confirmed here.

**ShapeAssembly** (Jones et al., SIGGRAPH Asia 2020, arXiv 2009.08026)
- Vocabulary: cuboid declarations, attach, and macros (reflect, translate, squeeze), hierarchical.
- Trained by: teacher-forced hierarchical sequence VAE on programs extracted from PartNet (3,835 chairs, 6,536 tables, 1,551 storage); cross-entropy 1.0, L1 50.0, KL 0.1.
- Judged by: programs must reconstruct with F-score >= 0.75, be a single connected component, stay within bounds, and have at most 12 leaf cuboids; invalid predicted lines are backtracked or rejected at generation.
- Limit: cannot express floating parts.

**CSGNet / Neural Shape Parsers** (Sharma et al., CVPR 2018, arXiv 1712.08290; extended arXiv 1912.11393)
- Vocabulary: primitives (square, circle, triangle; sphere, cube, cylinder) with discrete position and size, plus union, intersection, subtraction and a stop symbol (396 instructions in 2D, 6,635 in 3D).
- Trained by: supervised cross-entropy on up to 1.25M synthetic programs, then REINFORCE with a reward from Chamfer distance to the target, R = (1 - d)^20, using no program labels.
- Partial states: the executed stack of intermediate shapes is fed back with the target each step. Programs capped at 13 (2D) and 7 (3D) instructions.
- Requires the full target shape as input.

**Fusion 360 Gallery** (Willis et al., SIGGRAPH 2021, arXiv 2010.02392): 8,625 human sketch-and-extrude sequences and an MDP gym; reconstruction uses a graph-network policy trained by imitation with neurally guided search, to recover a program from a target geometry. Only the abstract was read (the PDF exceeded the fetch size limit). Relevant as the closest example of real human build sequences used as demonstrations, but it needs the target.

**Neurally-Guided Procedural Models** (Ritchie et al., NeurIPS 2016, arXiv 1603.06143): a neural net controls the random choices of a procedural model, trained to maximize likelihood of outputs found by Sequential Monte Carlo under a constraint; up to 10x faster than unguided SMC on L-system-like models with image constraints. Relevant to grammar steps judged by a constraint.

**Modeling 3D Shapes by Reinforcement Learning** (arXiv 2003.12397): primitive parsing then mesh editing; trained by a mix of heuristic policy, imitation and RL. Reward details are not stated in the abstract.

### C. Minecraft builders

- **World-GAN** (Awiszus et al., CoG 2021, arXiv 2106.10155; code github.com/Mawiszus/World-GAN): multiscale single-example 3D GAN over block2vec embeddings; generates whole snippets, not pieces. The authors state that "semantic correctness of structures is not enforced" (missing doors and windows).
- **Scaffold Diffusion** (arXiv 2509.00062): masked discrete diffusion over up to 1,024 occupied voxels on 3D-Craft, conditioned on a boolean occupancy map, trained with the MDLM weighted cross-entropy. No quantitative validity metric; limits are the fixed occupancy map (occupancy is not generated) and the 1,024 length cap.
- **Minecraft Collaborative Building and CraftAssist** (Narayan-Chen 2019; Gray et al. 2019): instruction-following builders trained from dialogue plus builder action sequences, judged against a target structure. Seen only in search results, primary papers not opened, so they are not compared here.

### D. RL for 3D packing and tetromino-like placement

**Online 3D bin packing with constrained DRL** (Zhao et al., AAAI 2021, arXiv 2006.14978)
- Vocabulary: boxes of arbitrary size arriving one at a time, restricted to at most half the bin per dimension.
- State: an L x W height map of the bin plus the current item size (and lookahead items), an L x W x 4 tensor.
- Action: choose the front-left-bottom corner cell, L*W actions (doubled for two orientations).
- Reward: 10 * item volume / bin volume for each successful placement; the episode ends on a failure.
- Trained by: ACKTR actor-critic. A separate feasibility predictor MLP is trained with MSE against a ground-truth mask (a placement needs >= 60% base support with all four corners, or >= 80% with three corners, or >= 95%), and that mask modulates the policy probabilities (infeasible actions get 1e-3) plus an infeasibility penalty.
- Results: 66.9% space utilization on the CUT-2 benchmark; a 50-person user study gave 68.9% AI versus 52.1% human.
- Limits: grids up to 30x30, a conservative stability model, about 16 hours GPU at 10x10, weaker on unseen item types (49% versus 50.5%).
- Relevance: the closest match to "judge each placement right or wrong", where the right/wrong label comes from a rule and is learned as a mask.

**Combinatorial 3D shape generation via sequential assembly** (Kim et al., arXiv 2004.07414)
- Single primitive: 4x2 LEGO brick, position plus one of two orientations.
- Not neural: Gaussian-process Bayesian optimization over placements, with an occupiability score (target voxels newly covered) and a physics-simulation stability score (time to stabilization). Target voxel grid and a step budget are inputs. Results on 14 classes; a car takes 118 bricks.
- Limits: combinatorial blowup (915 million combinations for 6 bricks), fixed brick type, rollback needs tuned thresholds.

**AssemblyComplete** (arXiv 2410.15469)
- Vocabulary: the same 8 LEGO bricks, action = (type, 3D position, orientation), 1.77M actions in a 48^3 space, with masking for collision, inventory, stability and hooking.
- State: (current voxels, matched reference target, remaining inventory).
- Reward: voxel overlap with the target plus a structural similarity term; a step must raise similarity by a threshold beta.
- Trained by: PPO with no pretraining or imitation; a non-learned library matching step supplies the target.
- Results: 67.7 to 73.2 (plane) up to 82.5 to 98.8 (table) similarity. Limits: cannot rebuild features blocked by stability constraints, large references may lose stability mid-construction, depends on library matching.

### E. Building-massing generators

**Building-GAN** (Chang et al., ICCV 2021, arXiv 2104.13316)
- Representation: a voxel graph (nodes are voxels with coordinate and size, edges are shared faces, node labels are program types).
- Not sequential: a cross-modal GNN with 12 message-passing steps and a pointer module every 2 steps refines the whole design at once.
- Inputs: a program graph (with target program ratio and floor area ratio), a site voxel graph, and noise.
- Trained by: WGAN-GP with building-level and story-level discriminators on 120,000 synthetic designs (96,000 train, 24,000 test). No connectivity loss.
- Failures listed: missing nodes, missing edges, disconnected rooms, because the discriminator lacks program-graph context.

**ArchComplete** (arXiv 2412.17957)
- Data: 1,500 house models; 64^3 coarse voxels (75 cm) up to 256^3 (18 cm).
- Stage 1: 3D VQGAN with 512 codes, then an autoregressive transformer over the r^3 latent grid. Stage 2: conditional hierarchical diffusion upsampling.
- VQGAN loss: reconstruction (100), 2.5D perceptual (10), commitment (0.25), 3D PatchGAN (0.1).
- Conditioning: shape completion from a partial grid, floor-plan completion (a user draws a 2D plan in a voxel editor), and half-grid masks.
- Judged by: COV 74.50 versus 30-35 for competitors, MMD, 1-NNA, UHD, TMD, plus an iterative voxel cleanup that removes artifact voxels.
- Limits: small, free-standing houses only; artifacts from a lower level cannot be fixed at a higher one; topological inconsistency after upsampling.

## What this means for #186

- **Order.** Bottom-up raster order (LegoGPT) and the human order (VoxelCNN) are both used. AutoSDF shows random order works for latent tokens. Layer-by-layer is consistent with LegoGPT. No source read reports a layer-versus-voxel order ablation at a matched budget; VoxelCNN's comparison to heuristic orders could not be read (403).
- **Judge.** Prior art uses rule-based judges at generation time (LegoGPT physics, Zhao support rules, AssemblyComplete masks). A learned "can this still be a building" validator has no direct precedent in the sources read. The nearest is Zhao's learned feasibility mask, trained against rule-derived labels. LegoGPT's 98.8% versus 24.0% supports using the judge as a rollback signal during generation, not only as an end check.
- **Demonstrations.** 3D-Craft (human voxel orders), Fusion 360 Gallery (human CAD orders) and StableText2Lego (algorithmic legolization orders) show three ways to get sequences: human, human-with-tools, and synthetic decomposition.
- **What failed.** Autoregressive collapse to few block types (Scaffold Diffusion's report on an AR baseline), unstable structures without a stability check (LegoGPT 24.0%), no semantic correctness (World-GAN), disconnected rooms (Building-GAN), lower-level artifacts not recoverable (ArchComplete), combinatorial blowup (Kim et al.), long-horizon stability (AssemblyComplete).
- **Joint-void relevance.** Conditioning each step on the whole built state is what LegoGPT (full sequence in context), Zhao (full height map) and AssemblyComplete (full current voxels) do; none of them uses per-voxel independent heads.

## Which could take a footprint as the only input

| Approach | Footprint-only feasible? | Why |
|---|---|---|
| LegoGPT | Yes, with a new conditioning input | Already a conditional sequence model (text); a footprint token or prompt swaps the condition. Needs footprint-to-building training pairs, which the corpora supply. Physics rollback would be replaced by the #117 contract. |
| VoxelCNN | Yes, with a new conditioning channel | Unconditional as published; its context can carry an extra footprint plane. |
| Zhao 3D-BPP RL | Partly | The height-map state and column-wise action are footprint-shaped, but there is no target shape; a reward against corpus occupancy would have to be added. |
| ArchComplete | Yes, as a one-layer partial grid | It conditions on a drawn 2D floor plan or partial voxel grid. It is latent-token based, not piece placement, so it is a baseline rather than the mechanism. |
| Scaffold Diffusion | No as published | Needs a full 3D occupancy map; a footprint would have to be extruded first. |
| Building-GAN | No as published | Needs a program graph as well as the site. |
| Kim et al., AssemblyComplete, CSGNet, Fusion 360 | No | All need the target shape (or a matched reference) to compute their placement score or reward. |

## Verification gaps

- VoxelCNN paper PDF (CVF) returned 403; only the Meta abstract page and the repo README were read. Loss, context size and ordering ablations are unconfirmed.
- Fusion 360 Gallery PDF exceeded the fetch size limit (abstract only). Zhao's details come from the arXiv HTML rendering.
- PQ-NET details beyond the abstract are unconfirmed.
- CraftAssist and the Minecraft Collaborative Building papers were not opened.
- The GDMC competition and other 3D-shape RL work were not surveyed.
- The footprint-feasibility judgments in the last table are my inference from the inputs each paper documents, not claims made by the papers.
