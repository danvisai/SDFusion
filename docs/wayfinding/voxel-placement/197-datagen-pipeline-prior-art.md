# 197 - Prior art: open-source pipelines for build-order data generation at scale

Map: #186 (footprint-only voxel placement). Ticket: #197. Date: 2026-09-27.
Sourcing: primary sources (repo code, official READMEs, license files, GitHub API metadata) over
secondary write-ups wherever possible; each claim below is cited to the specific repo/file/URL it
came from, and every source is marked **read in full** (cloned and read the actual code, or read a
full README/LICENSE end to end) vs **skimmed** (search-result snippet, abstract, or metadata call
only). No em dashes are used anywhere in this document; "-" is used instead.

## Short answer

1. Two real, runnable dataset-release repos exist for build-order-labeled 3D corpora -
   `facebookresearch/craftassist` (hosts the 2,500+ house `house_data.tar.gz`, i.e. 3D-Craft) and
   `facebookresearch/voxelcnn` (the loader/parser for it) - but both are **archived**, the dataset
   license is **CC-BY-NC 4.0 (non-commercial)**, and what they release is literal chronological
   human-action logs, not a sampled/synthetic build order.
2. `AvaLovelace1/BrickGPT` (the LegoGPT repo, renamed; MIT, very active, 1,710 stars, pushed within
   months) ships a complete, runnable mesh-to-brick "legolization" pipeline (`mesh2brick`), including
   greedy placement and stability-driven repair - but its order-assignment step
   (`plan_robotic_operation`) hard-codes a **fixed** bottom-up, raster-within-layer order. It is not a
   random-legal-order sampler.
3. `rkjones4/ShapeAssembly`'s `attach_order.py` likewise computes **one deterministic canonical
   order** per shape (BFS depth from the bounding box plus semantic tie-breaks), not a random sample;
   `daerduoCarey/partnet_dataset` itself ships no part-order tooling at all.
4. No project surveyed ships a released, maintained "sample a uniformly random linear extension of a
   DAG" library function. The closest reusable primitive, independently reimplemented across several
   unrelated open-source projects (Google's `quantumlib/cirq`, Meta's own `facebookresearch/iGSM`,
   and smaller repos), is a ~10-line Kahn's-algorithm-plus-`random.choice` function operating on a
   `networkx.DiGraph`. `networkx` itself has no such function built in.
5. Nothing found is directly reusable for #186's actual pipeline (the support-rule DAG over
   power-of-two blocks and the "many random legal orders from one static structure" requirement are
   both unaddressed by prior art). Reuse only the order-sampling *primitive*; the DAG construction and
   the demonstration-prefix generation loop are genuinely bespoke.

## 1. 3D-Craft / VoxelCNN (data + loading tooling, not just the training method)

**What it is.** 3D-Craft is a corpus of human-built Minecraft houses, each recorded as a
chronological log of individual block place/break events. `facebookresearch/craftassist` is the
canonical *release* repo (the dataset itself, plus two sibling datasets); `facebookresearch/voxelcnn`
is the official *consumer* repo (PyTorch dataset loader + VoxelCNN model, ICCV 2019, Chen et al.).

**Repos and activity (checked via `gh repo view` / `gh api`, today):**

| Repo | License | Archived | Stars | Forks | Open issues | Last push |
|---|---|---|---|---|---|---|
| `facebookresearch/craftassist` | MIT | **yes** | 629 | 75 | 0 | 2020-11-09 |
| `facebookresearch/voxelcnn` | CC-BY-NC 4.0 (own `LICENSE` file, read in full) | **yes** | 80 | 9 | 0 | 2021-08-18 |

Both repos are archived (no further commits will land), but both are still fully functional as
frozen artifacts: I `curl -I`'d the dataset URL used by both
(`https://craftassist.s3-us-west-2.amazonaws.com/pubr/house_data.tar.gz`) today and got `200 OK`,
562,618,483 bytes, `Last-Modified: 2019-06-27` - the data host is still live.

**Dataset format (read in full from `voxelcnn/voxelcnn/datasets.py`, cloned and read completely, not
skimmed).** Each house is a `placed.json` file: a list of
`[timestamp, annotator_id, coordinate, block_info, action]` tuples, where `action == "B"` means the
block at that coordinate was broken (removed) and anything else means it was placed. The loader
(`Craft3DDataset._load_annotation`) replays this log forward, tracking the final surviving block at
each coordinate, and returns the blocks **in the order humans actually placed them** - this literal
event log is the "build order" 3D-Craft supplies; there is no order-*sampling* step anywhere in this
code, because the order is not synthesized, it is recorded. `splits.json` (also read) lists train/val/
test house IDs by directory name (e.g. `workdir.2018-06-09-18:05:52.ip-172-31-28-32`). The dataset auto
-downloads on first use (`Craft3DDataset._download`, `requests.get` + `tarfile.extractall`, no auth).

**License caveat.** The `voxelcnn` repo's own code+dataset license is Creative Commons
**Attribution-NonCommercial 4.0** (read `LICENSE` in full) - this rules out any direct reuse of the
dataset itself if the project ever has a commercial dimension, independent of whether the data's shape
(human logs) is even useful to us.

**Reuse vs reimplement.** Nothing here is reusable code for #186: there is no demonstrator to record
from (we only have static voxel grids, not human build sessions), so the "collection tooling" concept
does not transfer. The one thing worth borrowing as a *convention*, not code, is the compact event-log
schema (`timestamp, actor, coordinate, block_type, action`) as a reasonable format if we ever want to
log/replay our own random-order rollouts for debugging.

**Read-in-full vs skimmed.** `voxelcnn/voxelcnn/datasets.py` (cloned, read completely, 374 lines) and
`voxelcnn/README.md`/`LICENSE` (read in full). `craftassist/README.md`'s Datasets section (read in
full via `gh api ... --raw`); the rest of `craftassist` (its Minecraft-bot/dialogue code) was only
skimmed via directory listing, since it is out of scope for #197 (it is #189/#190 territory, not data-
generation infra).

## 2. CraftAssist / droidlet-fairo generation code, and the Minecraft Dialogue Corpus

**CraftAssist's own generation code**, beyond serving the pre-built 3D-Craft tarball, is the live
Minecraft-server recording infrastructure described in the CraftAssist paper (arXiv 1907.08584) - I
did not re-read that paper's PDF in this pass (#189 already treated CraftAssist paper text as
unopened/unread in its pass; I did not open it either, so this remains **skimmed only**, via search
snippets and the repo's own README). The repo's `data_scripts/` directory (checked via `gh api`
listing) contains only download/checksum shell scripts (`fetch_aws_datasets.sh`, etc.) - no order-
sampling or synthesis code lives there.

**`facebookresearch/fairo`** (droidlet's current name/home, same org) is the *actively maintained*
successor: MIT license, **not archived**, 929 stars, 123 forks, **280 open issues**, last pushed
2026-03-27 (this year). It still contains an `agents/craftassist` subdirectory. I did **not** clone
this repo (it is a large multi-agent-robotics monorepo, mostly out of scope for data-generation infra)
- this entry is **skimmed only** (README/metadata via `gh`), and I could not verify whether it ships
any *new* build-order-dataset generation tooling beyond what `craftassist` already released. Flagged
as a gap below.

**Minecraft Dialogue Corpus (Narayan-Chen et al., 2019)**, "Collaborative Dialogue in Minecraft":
repo `prashant-jayan21/minecraft-dialogue`, MIT license, 7 stars, 0 open issues, last pushed
2021-05-10, not formally archived but dormant for 5 years. It is 509 human-human dialogues (an
architect instructing a builder) over 150 target structures, with the builder's discrete block-
placement actions logged. Like 3D-Craft, this is a **literal recorded human action log**, not
sampled/synthesized order - and it is dormant, five-year-old code. **Skimmed only** (search-result
snippets and `gh api` metadata check); I did not clone or read its loader source.

## 3. GDMC and GDPC (programmatic Minecraft building infrastructure)

The GDMC (Generative Design in Minecraft) competition (`mcgreentn/GDMC` and its wiki, various yearly
team-submission repos such as `Niels-NTG/GDMC2023`) is a settlement-generation competition judged on
adaptation to arbitrary terrain and aesthetics, not on build-order data generation. **GDPC**
(`avdstaaij/gdpc`, the "Generative Design Python Client") is the actual reusable artifact here: MIT
license, **not archived**, actively maintained (pushed 2026-04-15, 33 stars, 29 open issues), `pip
install gdpc`-installable, with Read the Docs documentation. Per its README (fetched and read via
`WebFetch`, **skimmed, not cloned**): it is a Python binding for the GDMC HTTP Interface Minecraft mod,
giving programmatic primitives to edit a *live* Minecraft world while a player is in it. It has **no
concept of build order, sequencing, or dataset generation** - it is a live-editing client, not a batch
pipeline. Relevant only as confirmation that "programmatic building at scale" tooling for Minecraft
exists and is maintained; it does not touch #197's actual question.

## 4. LegoGPT / BrickGPT / StableText2Lego (now StableText2Brick): the full data pipeline

**Naming note.** The repo `AvaLovelace1/LegoGPT` and the repo `AvaLovelace1/BrickGPT` are **the same
repository**, renamed (`gh repo view AvaLovelace1/LegoGPT` redirects to and reports identical metadata
as `AvaLovelace1/BrickGPT`); the Hugging Face dataset was likewise renamed from `StableText2Lego` to
`StableText2Brick` (now at `huggingface.co/datasets/AvaLovelace/StableText2Brick`), almost certainly
because "LEGO" is a registered trademark of the LEGO Group and the paper explicitly frames the work as
"toy brick" structures generally.

**Repo and activity:** `AvaLovelace1/BrickGPT`, MIT license (core code, model, dataset - a few vendored
submodules like `ImportLDraw` carry their own license, noted explicitly in the README), **not
archived**, 1,710 stars, 113 forks, **3 open issues**, last pushed 2026-05-21. This is by a wide margin
the most actively maintained repo surveyed for this ticket. Paper: arXiv 2505.05469, ICCV 2025 Best
Paper (Marr Prize) - I read the Hugging Face dataset card in full via `WebFetch`, but did **not**
re-read the arXiv PDF in this pass (#189 already covers paper-level numbers; treated as established).

**Dataset construction numbers (from the HF dataset card, read in full, cross-checking #189's already-
established figures):** 28,000+ unique ShapeNetCore objects across 21 categories went in; 47,389 total
brick structures came out (multiple structures/resolutions per object); each row carries 5 GPT-4o
captions, a `bricks` text field, and a `stability_scores` 20x20x20 per-voxel array from the paper's
physics-based static-equilibrium check.

**The legolization + ordering pipeline itself (`src/mesh2brick/`, cloned and read in full, not
skimmed):**

- `voxel2brick.py`'s `Voxel2Brick` class is the actual mesh->brick algorithm: greedy per-z-layer brick
  placement (`_brickify_layer_greedy`), prioritized by a hand-tuned cost function (fewest dangling
  supports, fewest gaps beneath the brick, largest area, etc. - see `_greedy_priority`), followed by
  two repair loops that find the "weakest" connectivity point or stability point in the structure and
  locally re-brickify its k-ring neighborhood (`_find_critical_voxels_connectivity`,
  `_find_critical_voxels_stability`), retrying up to `max_failures` times. This is a greedy-plus-local-
  repair heuristic, not a learned method and not a DAG-based order sampler.
- `planning.py`'s `plan_robotic_operation()` is the order-assignment step: it sorts bricks by
  **ascending z-layer**, then **descending (x, y)** within each layer, with an inventory-cap skip rule.
  This is a **fixed** raster order, not a random sample over legal orders - directly relevant to #186:
  it is the same "canonical/fixed order" pattern #193 already flagged as teaching an arbitrary,
  non-generalizing order when the true space of legal next-placements is large (36-777 choices per
  step in our own corpus).
- The pipeline is documented as runnable end to end: `uv run mesh2brick [INPUT_MESH_FILE]
  [OUTPUT_BRICK_FILE]` (README, read in full). I did not execute it (no GPU/training touched, and mesh
  processing is orthogonal to this ticket's scope), but the install/run instructions are complete and
  self-contained (uv-managed, auto-installs dependencies).
- I searched the whole repo for `multiprocessing`/`joblib`/`concurrent.futures`/`Pool(`/
  `ProcessPoolExecutor`/`Ray` and found **none** - the released pipeline code is single-process-per-
  mesh. Whatever parallelization Ava Pun et al. used to legolize 28,000+ meshes into 47,389 structures
  was not included in the released repo (likely an external batch/SLURM harness); unverified.

**Reuse vs reimplement.** Reuse only the *design idea* (greedy placement scored by a cost function,
plus targeted local repair passes) as inspiration if we ever need a repair-style corruption/rejection
mechanism (a pointer for #199, not for this ticket). The actual code is brick/LDraw-catalog-specific
(fixed brick dimensions, `brick_library.json`, LDraw export) and does not transfer to our power-of-two
octree blocks. The order-assignment code (`plan_robotic_operation`) should specifically **not** be
ported - it is precisely the fixed-order anti-pattern #193 already ruled out.

## 5. ShapeAssembly / PartNet: part-order tooling

**`rkjones4/ShapeAssembly`** (SIGGRAPH Asia 2020, Jones et al.): license is a Brown University
research-only license (own `LICENSE` file, read in full - "Permission to use... for any purpose
**other than** its incorporation into a commercial product or service"), **not archived** but dormant
(last push 2023-05-05), 58 stars, 4 forks, 0 open issues.

`code/attach_order.py` (cloned and read in full, 521 lines) is exactly the "part-order tooling" the
ticket asks about, and the answer is: it **assigns one deterministic canonical order**, it does not
**sample** an order. The core function `getAttOrder` groups part-attachment pairs by BFS distance from
the bounding-box root (`getDistToBBox`), then within each depth-group resolves ties with a chain of
semantic heuristics (axis-alignment, prior attachment count, canonical face index, coordinate
comparison - see `getMemRank`, `orderMembers`, `findDualBestOrder`). It imports `networkx`, but only
uses it for `shortest_path_length` bookkeeping, never for topological-sort or randomization. There is
no `random`-module usage anywhere in this file.

**`daerduoCarey/partnet_dataset`** (CVPR 2019, Mo et al.): "Other" license (own research-style
license, similar restriction pattern to ShapeAssembly's), **not archived**, dormant since 2023-02-02,
424 stars, 48 forks, 12 open issues. Its README (read in full) confirms this is a pure hierarchical
part-segmentation dataset release (573,585 part instances, 26,671 models, 24 categories, gated download
via ShapeNet registration) with **zero** part-order tooling of its own - any ordering only appears
downstream, in ShapeAssembly, which consumes PartNet trees and adds its own heuristic order on top.

**Reuse vs reimplement.** Nothing code-reusable for order *sampling*; useful as a second, independent
confirmation (alongside BrickGPT) that published piece-assembly pipelines default to one deterministic
heuristic canonical order rather than sampling many random legal orders from a single static structure
- reinforcing that #186's actual requirement is not something we can borrow from this literature.

## How to sample a random legal build order at scale

**`networkx` has no built-in uniform random linear-extension sampler.** Confirmed via docs (`stable`
branch reference pages for `topological_sort`, `lexicographical_topological_sort`,
`topological_generations`, `all_topological_sorts`) and via a GitHub code/issue search:

- `topological_sort` / `lexicographical_topological_sort`: deterministic, not random.
- `topological_generations`: groups nodes into antichains/BFS-depth layers - a useful primitive for a
  *cheap* random order (shuffle within each layer, embarrassingly parallel per structure), but this is
  **not** uniform over the full set of legal linear extensions, only uniform among same-depth ties.
- `all_topological_sorts`: enumerates *every* linear extension - combinatorially explodes and is
  useless at our scale (#193 measured 36-777 legal choices per step over thousands of pieces per
  building).
- A 2018 feature request on the `networkx` tracker asking for exactly this
  (`networkx/networkx#2720`, "Return all permutations of topological_sort", closed) was resolved by
  adding the enumerate-everything `all_topological_sorts`, not a sampler.

**The practical, ubiquitous approach found across unrelated open-source projects is Kahn's algorithm
with `random.choice`/`random.shuffle` applied to the "ready" (zero-in-degree) frontier at each step.**
This is not shipped as a reusable library function anywhere found; it is independently reimplemented as
a short (~10-15 line) local function in multiple repos, confirmed via a GitHub code search for
`random_topological_sort`:

- **`quantumlib/cirq`** (Google's quantum computing SDK): Apache 2.0, **not archived**, 5,074 stars,
  129 open issues, pushed 2026-09-25 (yesterday - very actively maintained).
  `cirq-core/cirq/contrib/acquaintance/topological_sort.py::random_topological_sort(dag)` (fetched and
  read in full via `gh api`): operates directly on a `networkx.DiGraph`, `random.shuffle`s the frontier
  list and pops one node each iteration, extending the frontier with newly-ready successors. This is a
  small, dependency-light, directly copy-able reference implementation from a large, well-tested,
  actively-maintained codebase.
- **`facebookresearch/iGSM`** ("Physics of Language Models Part 2.1/2.2" synthetic data generator,
  Meta): MIT, **not archived**, 91 stars, 0 open issues, pushed 2025-01-12.
  `tools/tools.py::random_topological_sort(graph)` (fetched and read in full via `gh api`): the same
  Kahn's-plus-`random.choice` pattern, used to linearize a per-example dependency DAG (a synthetic
  grade-school-math computation graph) into a randomized problem-statement order at data-generation
  scale, via `IdGen`'s `perm_level` parameter (README, read in full). This is the closest real-world
  analog found to #186's actual need: build a DAG per independent example, then call
  `random_topological_sort` to get one randomized-but-legal linearization, repeated over very many
  independent examples. I did **not** verify the exact corpus scale or parallelization mechanism used
  for the paper's pretraining runs (only the repo README and `tools.py` were read; the papers
  themselves were not re-opened in this pass) - flagged below.
- The same ~10-15-line pattern turns up independently in several smaller, unrelated repos found via
  code search (`wlruys/task4feedback`, `mo-alhaidary/neural-instruction-scheduling`,
  `andystats/causal-shap-target-dags`, among others) - a strong signal that the wider ecosystem treats
  this as a "just write it, it's 10 lines" utility rather than something to pull in a library for.

**Uniformity caveat.** Kahn's-plus-random-choice is simple and is what every found project actually
ships, but it is **not** a provably uniform sample over the full set of linear extensions of a DAG
(some extensions are reachable via more random-choice paths through the algorithm than others, which
biases the induced distribution). The combinatorics literature has theoretically-correct samplers -
the Bubley-Dyer Markov chain (Bubley & Dyer, mixing time O(n^3 log n)) and the Karzanov-Khachiyan chain
with Huber's bounding-chain perfect sampler (Huber, 2006) - found via `WebSearch` as Springer/
ScienceDirect/arXiv listing pages, **skimmed only (abstracts/search snippets), not read in full, and
no maintained open-source Python implementation of either was found** in this pass. If one exists, this
search did not surface it.

**Parallelization.** No project surveyed parallelizes the sampling step itself (it is O(n) per
structure and effectively free). What gets parallelized is generating *many independent structures*,
and the pattern observed everywhere is the same: one process per independent generation task, farmed
out over a simple `multiprocessing.Pool` / batch array job / manual shard script. Neither `BrickGPT`
nor `ShapeAssembly` ships any such multiprocessing/Ray/joblib code in their public repos (explicitly
grepped for and not found), meaning the parallelization used to actually build their released datasets
happened with infrastructure outside the released code - unverified, noted as a gap below.

## Recommendation for our pipeline

Corpus: `real.h5` (1.56M rows, 64^3 SDF), pieces = aligned power-of-two blocks (#193), positives = real
build-sequence prefixes in a random legal order (a random linear extension of the support-rule DAG).

- **Reuse:** the Kahn's-algorithm-plus-`random.choice` order-sampling *primitive* (as in `cirq`'s or
  `iGSM`'s `random_topological_sort`), applied to our own support-rule DAG (nodes = pieces from #193's
  decomposition, edges = "supports"/"is supported by"). This is small enough (~10-15 lines, pure
  `random` stdlib, optionally `networkx.DiGraph` as the graph container if we want its bookkeeping) to
  copy the pattern directly rather than adopt any of these projects as a dependency. If we want a
  cheaper, more structured alternative, `networkx.topological_generations` (shuffle within each BFS-
  depth layer) is a viable fallback primitive, but given #193 measured 36-777 legal choices per step,
  full Kahn's-random-choice is almost certainly the better source of order diversity than layer-
  shuffling alone.
- **Reuse the parallelization pattern**, not any code: parallelize at the structure level (one process
  per building / per prefix sample), via a plain `multiprocessing.Pool` or embarrassingly-parallel
  batch script over `real.h5`'s 1.56M rows - this matches the only pattern actually observed across
  every source surveyed, and nothing more sophisticated (Dask/Spark/Ray) was found in active use by any
  of these projects for this kind of workload.
- **Reimplement (no viable reuse found):**
  1. The support-rule DAG construction itself over power-of-two aligned blocks. Nothing surveyed
     builds a comparable per-piece legality/dependency DAG from an SDF/voxel grid - `BrickGPT`'s
     "brick graph" is a physical connectivity/stability graph for a different geometric primitive
     (fixed-catalog LEGO bricks), built by a fixed greedy heuristic, not a legal-order DAG; ShapeAssembly's
     graph is a part-attachment graph for hierarchical cuboid programs, likewise ordered by a fixed
     heuristic, not our support relation.
  2. The demonstration-generation loop itself: turning one random linear extension into a training-
     ready positive prefix example, repeated many times per static structure. Every comparable released
     project either hard-codes one fixed canonical order (`BrickGPT`'s `plan_robotic_operation`,
     ShapeAssembly's `attach_order.py`) or simply replays a single literal recorded human order
     (3D-Craft/CraftAssist, Minecraft Dialogue Corpus) - none of them sample *many* random legal orders
     from *one* static structure, which is exactly #186's requirement. This is the genuinely novel
     piece of engineering here, not something available off the shelf.
- **Do not reuse:** 3D-Craft/CraftAssist data or code (CC-BY-NC 4.0 non-commercial dataset license, and
  it is literal human demonstration logs rather than sampled orders - the wrong shape of artifact for
  our problem even setting the license aside); `BrickGPT`'s `mesh2brick` pipeline end to end (wrong
  geometric primitive, catalog- and LDraw-specific, and its order step is exactly the fixed-order
  anti-pattern to avoid); ShapeAssembly's code (Brown University non-commercial-only license, and again
  a fixed canonical order rather than a sampled one).
- **Pointer for #199 (out of scope here, noted per instructions only):** `BrickGPT`'s
  `stability_analysis` module (Gurobi-based static-equilibrium check, with a lighter connectivity-based
  fallback when Gurobi is unavailable) is the closest thing found in this pass to an automatic pass/
  fail rule over an assembled structure, and may be worth a look for #199's corruption/rejection design
  - though note it scores a *fully assembled* structure's physical stability, not prefix-legality
  against a support rule like ours, so it is a pointer, not a transferable component.

## Verification gaps / Limits

- Did not download or execute the actual 3D-Craft `house_data.tar.gz` (out of scope; only the loader
  code that consumes it was read). Confirmed via `curl -I` that the S3 URL is still live today
  (200 OK, 562,618,483 bytes) so the dataset remains fetchable in practice, but its internal contents
  were not independently inspected beyond what the loader code implies.
- `facebookresearch/fairo` (the droidlet/CraftAssist successor, still actively maintained, 280 open
  issues) was only skimmed at the metadata/README level, not cloned; whether it contains any *newer*
  build-order-dataset-generation tooling beyond what `craftassist` already released was not verified.
- The Minecraft Dialogue Corpus (`prashant-jayan21/minecraft-dialogue`) was only checked at the
  metadata/search-snippet level; its release tooling and human-action-log format were not directly
  inspected the way 3D-Craft's `datasets.py` was.
- The GDMC competition framework and individual team-submission repos were only skimmed via search
  snippets, not cloned. No GDMC-adjacent build-*order* sampling code was found, but this was not an
  exhaustive search of every past submission repo.
- The BrickGPT/LegoGPT paper (arXiv 2505.05469) was not re-read as a full PDF in this pass; the
  dataset-construction numbers cited above come from the Hugging Face dataset card (read in full), not
  the paper text itself. #189 previously treated paper-level numbers as established; this pass did not
  re-verify them against the PDF.
- Could not confirm how `BrickGPT`'s actual 47,389-structure dataset construction was parallelized in
  practice; no multiprocessing/Ray/joblib code exists in the released repo, so whatever was used lives
  outside it and is unverified.
- Did not independently verify `iGSM`'s claimed corpus scale for the "Physics of Language Models"
  pretraining runs; only the repo README and `tools.py` were read, not the accompanying papers.
- The theoretically-uniform linear-extension samplers (Bubley-Dyer; Karzanov-Khachiyan/Huber) were
  found only as paper abstracts and search-listing snippets (Springer, ScienceDirect, arXiv). No
  maintained open-source Python implementation of either was found in this pass; this is a negative
  search result, not proof that none exists.
