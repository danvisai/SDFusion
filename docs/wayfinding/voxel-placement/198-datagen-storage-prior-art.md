# #198 - Storage/streaming for a billion-frame piece-placement corpus, and how IL/RLHF pipelines source negatives

Part of map #186 (footprint-only voxel placement, "Tetris" framing). Feeds the data-engineering plan for turning #193's piece-build sequences (1.56 million buildings x thousands of piece placements each) into training data for the judge/generator described in #190. Does not re-research #190's judge-reward territory or #189's placement-order territory; both are read in full below and referenced, not repeated.

Sources are primary: official docs, source repos, and papers/specs, fetched directly wherever possible. Per source below I state whether I read the fetched page/doc in full, only the search-result snippet (skimmed), or only an abstract. I do not attribute a specific number to a source I only skimmed or abstract-read. Nothing here was verified by running code; no git, GPU, or training commands were used, only `git show` to read the two prior-findings documents named in the ticket.

## Question

For a synthetic sequential-decision-making dataset at millions of buildings x thousands of steps each (from real.h5, 1.56M 64^3 voxel buildings): what do open-source ML data-engineering projects actually use to store/stream it, and how do open-source IL/RLHF pipelines generate negative/corrupted examples from positive demonstrations? Cover storage/streaming formats and tradeoffs, negative/curriculum generation mechanisms with any documented throughput numbers, and any documented throughput for decomposing a static 3D corpus into sequential data, to sanity-check "roughly 1 building/sec/core" from #193's prototype.

## Short answer

1. **Storing one full dense 64^3 occupancy grid per step does not scale and no source below does this.** Back-of-envelope (my own arithmetic, not sourced): bit-packed, one 64^3 frame is 32,768 bytes. At #193's median slab-granularity step count (2,098 steps/building) across 1.56M buildings that is ~3.27 billion frames -> ~107 TB just for observations, ignoring compression; at tetromino granularity (12,568 steps/building) it is ~642 TB; at cube granularity (47,853 steps/building) it is ~2.4 PB. This is the real storage-format problem, and it is a delta/checkpoint problem, not a codec problem.
2. **The formats actually used for large chunked N-dimensional/voxel data in production are Zarr (and its C++/multi-backend sibling TensorStore), not a general-purpose ML data-loading library.** The concrete existing large-scale deployment of "many chunked 3D/4D+ volumes, cloud object storage, partial-region access" is OME-Zarr in bioimaging, built directly on the Zarr spec. HDF5/h5py is the older, single-file, single-writer analogue with the same chunk-cache tradeoffs, well documented by the HDF Group but with no zero-copy sharding-into-one-object solution built in the way Zarr v3's sharding codec provides.
3. **WebDataset and Lance solve a different half of the problem (epoch-order throughput and row/point random access), not the dense-array half.** WebDataset trades random access for 3-10x sequential throughput over tar shards (its own docs' figure); Lance is a row/columnar format claiming 100x random access over Parquet, built for point and prefix access into variable-length records, which is the right shape for a sequence of small piece-placement records, not for a dense voxel grid.
4. **RLDS is the one library purpose-built for exactly this data model (episodes of steps, e.g. observation/action/reward/is_terminal, stored to TFRecord via TFDS) but it was archived by its owner (read-only, no further development) as of the GitHub repo state fetched during this research.** Its episode-of-steps schema is still the right mental model to imitate; the library itself is not a safe foundation to build on now.
5. **No IL/RLHF library pre-materializes a static "negatives" dataset comparable in size to the positive corpus.** Every mechanism found generates negatives on the fly from the current policy/generator: GAIL/AIRL train a discriminator against a replay buffer of the policy's own freshly-sampled rollouts (imitation library, read in full); SQIL assigns reward 1 to expert transitions and reward 0 to the agent's own generated transitions in a shared replay buffer (imitation library docs, read in full); d3rlpy does not generate negatives at all, it consumes offline datasets whose reward/terminal labels already exist (docs, read); TRL's DPO/preference format expects a `chosen`/`rejected` pair supplied by the caller with no corruption mechanism inside TRL itself (docs, read in full) - the negative-sourcing (weaker model, rejection sampling, human labels) happens entirely outside the library.
6. **No documented items/sec, GPU-hour, or wall-clock throughput number was found, from any primary source read or skimmed, for the specific operation "generate negatives/corruptions" in imitation, d3rlpy, or TRL.** This is because these are algorithm libraries whose negative-generation cost is bounded by environment/policy rollout speed, which is task-specific and not a library-level constant; none of the docs read publish a generic figure.
7. **No primary source publishes a throughput number for "decompose/replay a static 3D corpus into sequential build data."** I checked LegoGPT's paper (abstract), its official GitHub repo, and its HuggingFace dataset card for the StableText2Brick legolization pipeline specifically because #189/#190 name it the closest analogue - none states a throughput figure. VoxelCNN/3D-Craft (per #189, not re-derived here) uses human-recorded sequences, not programmatic decomposition. VPT's and MineDojo's published numbers are human-collection/curation costs (video hours, contractor dollars), not decomposition throughput, so they cannot sanity-check a CPU decomposition rate even loosely. I also could not find an aggregate items/sec figure recorded in #193's own file or script (see section 3) - the "~1 building/sec/core" in this ticket is not independently verifiable from any source found; get a real measured number from the prototype script's own elapsed-time output rather than treating "roughly" as settled.

## 1. Storage/streaming formats

### 1.1 WebDataset (webdataset/webdataset)

Read in full: the GitHub README/docs page fetched directly, plus the sharding docs page indexed in search.

- What it is: a Python `IterableDataset` implementation that reads training samples from tar-file "shards," where files sharing a basename inside one tar form one sample.
- License: BSD-3-Clause.
- Activity: 1,123 commits on main, 117 open issues, 21 open PRs at time of fetch - actively maintained.
- Access pattern: purely sequential. The docs' own framing is that sequential reads of a shard "stream at the full bandwidth of the disk or network link," which the docs state is "3x-10x" faster than random access over many small files, on local drives.
- Random access: not native to the core library. A companion library, `wids`, ships alongside WebDataset specifically to give "fully indexed/random access to the same datasets that webdataset accesses using iterators/streaming" - i.e. the project itself treats streaming and random access as two different libraries with two different data-access contracts, not one format that does both well.
- Compression: relies on whatever compression the contained files use (e.g., per-file gzip inside the tar); no columnar/array-level chunk compression the way Zarr or Parquet have.
- Partial/prefix sequence handling: not designed for it. A "sample" in WebDataset is normally one full item (e.g., one image + label); a variable-length building's full step sequence would have to be one sample (one set of files under one basename), meaning a worker must pull the entire sequence off disk/network to read even a short prefix of it, unless you additionally shard by building and step (losing the "one basename = one sample" convention) or use `wids`.

### 1.2 Zarr, the sharding codec, and OME-Zarr as the closest applied precedent for large voxel volumes

Read in full: zarr-python's "Optimizing performance" docs page (fetched directly), the Zarr sharding codec spec page and ZEP0002 (via search + one direct fetch), and the OME-Zarr/NGFF spec and PMC paper abstract (via search). Skimmed only: the OME-Zarr paper's full text (only the abstract/summary content returned by search was read, not the full paper).

- What it is: chunked, compressed, N-dimensional array storage. An array is divided into chunks along each axis; each chunk is compressed and stored as an independent object/file (or, with the sharding codec, bundled with other chunks into one object).
- License: BSD-3-Clause (zarr-python, confirmed on the GitHub page).
- Activity: 4,747 stars, 2,055 commits in the past year at time of fetch, 451 open issues, 397 open PRs - actively and heavily maintained (Zarr-Python 3.x is current).
- Chunking guidance (from the performance docs, read in full): chunks should be at least ~1 MB uncompressed for compressors like Blosc to work efficiently; chunk shape should be chosen to match the dominant access pattern (e.g., full-row chunks if you always read along one axis).
- Sharding (ZEP0002/the sharding-codec spec, read directly): Zarr traditionally maps one chunk to one storage key/file, which becomes impractical when an array needs very many small chunks (their own worked example: a 100 GB array at 1 MB chunks is 100,000 files without sharding; wrapping those into 1 GB shards drops that to 100 files while each 1 MB inner chunk stays independently addressable and readable). This is the direct answer to "how is partial-sequence/prefix data typically chunked" for a dense array shape: choose the chunk (and shard) boundary along the sequence/step axis so a prefix read touches only the leading chunks, not the whole array.
- Compression: built-in Blosc, Zstandard, Gzip; more codecs (LZ4, Zlib, BZ2, LZMA) via the separate `numcodecs` package.
- Concrete applied precedent at voxel scale: OME-Zarr, the bioimaging community's format for large 3D/4D/5D microscopy volumes, is built directly on the Zarr spec (v3 per the NGFF v0.5 spec page). Its own guidance: chunks are small N-dimensional blocks (its own example: 128x128x64), as small as 1 MB, stored per multiscale level, designed for cloud object storage (S3/GCS) and HTTP range access. This is the closest thing found in this research to "a real, actively used, large-scale, chunked 3D voxel-volume pipeline," and it uses Zarr, not WebDataset/HDF5/Lance.

### 1.3 TensorStore (google/tensorstore)

Read in full (via WebFetch of the GitHub repo and the Google Research blog summary returned by search; the full C++/Python API docs were not read beyond the landing/driver pages).

- What it is: a C++/Python library for reading/writing large multi-dimensional arrays with a uniform API across backends including Zarr (v2 and v3) and N5.
- License: Apache 2.0 (per the repo).
- Activity: actively maintained by Google; used internally for JAX/T5X/Pathways checkpointing.
- Relevant capability: async, high-throughput access to high-latency remote object storage, optimistic-concurrency multi-writer/multi-reader support, and read/write-back caching with ACID-ish guarantees - i.e. it is the production answer to "many workers writing/reading the same chunked array concurrently," which a bare HDF5 file is not (see 1.4). Its own case study: TPU-partitioned JAX checkpoints are stored in Zarr via TensorStore with chunk shape chosen so each TPU partition reads/writes its own chunk independently in parallel - directly analogous to many decomposition workers each owning a shard of buildings.

### 1.4 HDF5 / h5py chunking

Read in full: the HDF Group's official "Chunking in HDF5" advanced-topics page (fetched directly) and h5py's dataset/chunk-cache guidance (via search summaries, the docs.h5py.org landing page fetched directly for license/scope but not the full chunking prose).

- What it is: the classic single-file, chunked, optionally-compressed N-dimensional array container; h5py is the Pythonic binding.
- License: h5py is BSD-3-Clause (confirmed on the GitHub repo page). HDF5 itself (the underlying C library, the HDF Group) is BSD-style; I did not fetch the HDF Group's own license page directly, so I state this with lower confidence than the h5py claim (marked "skimmed" in the evidence table).
- Activity: h5py: 2,300 stars, 5,356 commits, 293 open issues, 50 open PRs at fetch time - actively maintained.
- Chunking guidance (HDF Group's own page, read in full): chunks too small -> excessive per-chunk lookup/I/O/metadata overhead; chunks too large -> a query on a small subset still pays for reading/decompressing the whole chunk if it evicts from cache. Their own worked example: a 10x1 chunk shape lets a single-column read happen in one I/O instead of many row-spanning seeks - i.e. choose chunk shape to match the dominant query shape, same principle as Zarr's guidance.
- Compression interaction (same page): compression requires chunking, and "the entire chunk must be filtered every time disk I/O occurs," which makes the chunk cache load-bearing for compressed datasets - disabling the cache with a compressed dataset is impractical.
- Cache sizing (from search-summarized h5py/HDF Group pages, not independently re-verified by direct fetch beyond the above): recommended chunk sizes of 10 KiB-1 MiB uncompressed, and a chunk cache of at least a few MiB, configurable in h5py via `rdcc_nbytes`.
- Concurrency tradeoff not covered by the pages read here but relevant to a multi-worker decomposition job: classic HDF5 is single-writer/multiple-reader per file without SWMR mode, and even SWMR is one-writer; this is the practical reason production pipelines at this scale use per-shard/per-worker files (or Zarr/TensorStore's multi-writer object-store model) rather than one giant HDF5 file with many concurrent writers. (This concurrency point is my own inference from the documented single-writer model, not a numbered claim from a specific page fetched.)
- No source read here states a chunking strategy specific to a "time/sequence" axis beyond the general "match chunk shape to the dominant access pattern" principle above; the HDF Group page explicitly does not cover sequence-axis chunking as a special case.

### 1.5 Lance (lance-format/lance, formerly lancedb/lance)

Read in full: the GitHub repo README fetched directly.

- What it is: a modern columnar data format for ML/LLM data, implemented in Rust, positioned as a Parquet/Iceberg alternative for random access plus scan performance, with native vector-index support.
- License: Apache 2.0.
- Activity: 7.1k stars, 866 forks, 5,366 commits on main - actively developed.
- Random access vs streaming: the README's own claim is "100x faster than Parquet or Iceberg for random access without sacrificing scan performance," and a worked SIFT benchmark (1M vectors, 128D, <1ms average query response on a 2023 MacBook Air) for vector search specifically, plus "50-100x better than reading raw metadata" for an Oxford Pet analytics benchmark. These are the format's own numbers, not independently reproduced here.
- Fit for our payload: Lance's row/columnar model (one row per record, e.g. building_id, step_idx, piece fields, label) is the right shape for a sequence of small heterogeneous piece-placement records, where you want both a fast full scan (training epoch) and fast point/prefix access (sample a random prefix of one building's sequence). It is not, in any source read, presented or benchmarked as a dense-voxel-array format the way Zarr/TensorStore are; using it for the dense 64^3 occupancy grids themselves (rather than the piece-placement records, with grids stored as periodic blob columns) would be extrapolating past what its own documentation demonstrates.

### 1.6 HuggingFace `datasets` (Arrow/Parquet streaming)

Read in full: the "Stream" and "Streaming datasets" doc pages content returned by search (I did not do a separate direct WebFetch beyond what the search tool's summarizer returned, so I mark this "skimmed" rather than "read in full" in the evidence table, despite the material being fairly complete).

- What it is: a Python library over Apache Arrow (in-memory/on-disk) with first-class Parquet support; `streaming=True` returns an `IterableDataset` that reads progressively instead of downloading the whole dataset first.
- License: Apache 2.0 (well-known, not independently re-verified by a direct fetch in this session).
- Parquet vs Arrow tradeoff stated in the docs: Parquet is compressed, columnar, has multi-level metadata for fast filtering, and is divided into row groups (~100 MB each) that let loaders stream progressively row-group by row-group; Arrow is uncompressed, faster to reload for local/ephemeral use, but larger and slower to move over a network, so less suited to long-term/shared storage.
- Sharding: `dataset.shard(num_shards, index)` splits a dataset into fixed shards, the same coarse mechanism WebDataset uses.
- Fit: this is a reasonable read path once data is in Parquet, but it is a consumption-side library, not itself an argument for a storage layout different from "Parquet, row-per-step, sharded" which is materially the same recommendation as Lance's row-per-step shape without Lance's vector-index/versioning machinery.

### 1.7 RLDS / TFDS, and Reverb

RLDS read in full (GitHub repo fetched directly); Reverb skimmed (search summaries plus the repo's own top-level description, not a full doc read).

- RLDS (google-research/rlds): purpose-built for exactly our episode/step data model - episodes carry metadata (episode_id, agent_id, environment_config, invalid flag) plus a nested dataset of steps; steps carry `is_first`/`is_last` plus optional observation/action/reward/discount/`is_terminal`. Storage is TFRecord via TFDS integration (`tfds.load`). License: Apache 2.0. **Status: the repository was archived by its owner (read-only, no further development) as of the GitHub page fetched during this research** - i.e. it is not a safe library to depend on going forward, even though its schema is the right one to imitate (episode-of-steps, with an explicit terminal flag and reward/label per step, which maps directly onto "one piece placement per step with a judge label"). The Open X-Embodiment project's use of RLDS to unify 60+ robot datasets into 1M+ episodes (cited in the RLDS blog post, not independently re-verified by a direct fetch of that project's own materials) is evidence the schema scales to millions of episodes; it says nothing about the archived library's current maintainability.
- Reverb (google-deepmind/reverb): an experience-replay transport/storage system (FIFO/LIFO/priority queue semantics) for online RL, Apache 2.0, appears actively maintained (recent repo content, no archive notice found), Linux-only. It is explicitly not hardened for production ("things may break or segfault," per its own README as summarized by search). It solves a different problem than ours: a live, in-training replay buffer for an active RL loop, not long-term storage of a static billion-frame corpus. Not a storage-format recommendation for this ticket's problem, included because the ticket named it.

### Comparison table

| Format | License | Maintained (as read) | Access pattern | Chunk/shard mechanism | Compression | Prefix/partial-sequence fit |
|---|---|---|---|---|---|---|
| WebDataset | BSD-3-Clause | Yes, active | Sequential streaming (3-10x over random per its own docs); random access via separate `wids` library | Tar shards, brace-numbered | Per-file, whatever the contained format uses | Poor unless you also index by (building, step) outside the basename-per-sample convention |
| Zarr (+ sharding codec) | BSD-3-Clause | Yes, very active | Both: chunked reads are inherently random-accessible; sequential scan is also efficient | N-d chunks, optionally bundled into shards (ZEP0002) | Blosc/Zstd/Gzip built in, more via numcodecs | Good: chunk the step axis, a prefix read touches only leading chunks |
| TensorStore (Zarr/N5 driver) | Apache 2.0 | Yes, active (Google) | Both, with async high-latency-tolerant remote access and multi-writer concurrency | Same as Zarr/N5 backend | Same as backend | Good, plus safe concurrent multi-worker writes (unlike bare HDF5) |
| HDF5/h5py | BSD-3-Clause (h5py); HDF5 itself BSD-style (not independently confirmed here) | Yes, active | Chunk-cache-bound random and sequential access, single-writer | N-d chunks, one chunk per file-internal key, no built-in sharding-into-one-object | gzip/LZF/szip via filters, requires chunking | Good in principle (chunk the step axis) but no native multi-writer story for many parallel decomposition workers |
| Lance | Apache 2.0 | Yes, active | Row/columnar random access (claimed 100x Parquet) plus scan | Row groups / fragments, versioned | Yes (columnar) | Good for row-per-step records; not demonstrated for dense voxel arrays |
| HF `datasets` (Parquet) | Apache 2.0 | Yes, active | Row-group progressive streaming | Row groups (~100 MB), `shard()` | Parquet compression | Good for row-per-step records, coarser than Lance's random access |
| RLDS/TFDS | Apache 2.0 | **Archived, no further development** | Sequential (TFRecord) | Episode-of-steps nesting | TFRecord-level | Schema fits; library itself unsafe to build on now |
| Reverb | Apache 2.0 | Yes, active, "not hardened for production" | Live replay-buffer transport, not static-corpus storage | N/A | N/A | Not applicable to this problem |

## 2. IL/RLHF negative/corrupted-example generation

### 2.1 `imitation` library (HumanCompatibleAI/imitation) - GAIL and AIRL

Read in full: the GitHub repo README (fetched directly) and the GAIL algorithm docs page (fetched directly, including its code-level description of the training loop).

- License: MIT. Activity: 1.8k stars, 305 forks, 685 commits at fetch time - actively maintained.
- Algorithms implemented: BC, DAgger, density-based reward modeling, MCE-IRL, AIRL, GAIL, deep RL from human preferences, SQIL.
- Mechanism (GAIL, read directly from the docs): training alternates `train_gen()` (roll out the current policy in the environment to generate new trajectories) and `train_disc()` (train the discriminator on those freshly generated trajectories vs. the expert demonstrations). Generated samples are held in a replay buffer whose default capacity equals one round's generator timesteps, i.e. "we sample only from the most recent batch of generator samples" - the negatives are not a static stored dataset, they are continuously regenerated from the current policy and mostly discarded after use.
- This directly matches #190's finding (read in full per this ticket's instructions, not re-derived): the discriminator's negatives depend on the current policy, so a frozen/offline judge trained once on stale negatives is exactly the failure mode #190 documents from Christiano/Ibarz (reward hacking against a static judge). The storage implication for #186: if the judge is trained GAIL/AIRL-style, you do not need to pre-generate and store a corrupted-example corpus at all - negatives are produced online, at whatever rate the placement environment can be rolled out, and only need to be cached if you want reproducibility/offline evaluation.
- Throughput: no items/sec, GPU-hour, or wall-clock number is stated anywhere in the README or the GAIL docs page read. The docs' own example configs use step counts (e.g. training for "20000" timesteps) with no attached wall-clock.

### 2.2 `imitation` library - SQIL

Read in full: the SQIL algorithm docs page (fetched directly).

- Mechanism (read directly): the replay buffer is split between expert demonstrations and environment-generated transitions; expert transitions get reward 1, environment-generated (self-play) transitions get reward 0, and the policy is trained (via SB3's DQN) to imitate the demonstrations while avoiding states not seen in them. This is the single clearest primary-source example found of "negatives are literally the policy's own on-policy transitions, relabeled with a fixed low reward" - a mechanism directly transferable to #186's judge: real-corpus states get label 1, the current generator's self-play states get label 0, with no separate corruption logic needed.
- Caveat stated in the docs: the library's SQIL only supports discrete action spaces because it is built on SB3's DQN.
- No throughput numbers found on this page.

### 2.3 `imitation` library - BC and DAgger

Not separately fetched beyond the README's algorithm list (skimmed only for this pair). BC needs no negatives at all (pure supervised regression to expert actions). DAgger's correction mechanism (query the expert on states the current policy visits) is not a negative-example mechanism in the GAIL/SQIL sense - it produces more positive labels on policy-visited states, not corrupted/negative examples. I did not find, in the pages read, DAgger being used for anything resembling curriculum generation of negatives; noting this as a scope boundary, not a finding.

### 2.4 d3rlpy (takuseno/d3rlpy)

Read: the GitHub repo README (fetched directly) and the tutorials/dataset-construction docs (fetched directly).

- License: MIT. Activity: 1.7k stars, 1,688 commits, 52 open issues at fetch time - actively maintained, benchmarks tracked in a companion `d3rlpy-benchmarks` repo (not itself fetched).
- Mechanism: d3rlpy is an **offline** RL library. Its `MDPDataset` requires observations, actions, rewards, and terminal flags to already exist in the input data (its own "Create Your Dataset" tutorial instructs users to build the dataset from logged data with existing reward/terminal labels). **It does not generate negative or low-reward examples from positive demonstrations itself** - it consumes whatever reward signal the input dataset (e.g., D4RL) already encodes. This is a negative finding worth recording precisely: unlike imitation's GAIL/SQIL, d3rlpy is not a source of a negative-generation mechanism at all; it is a consumer of pre-labeled data, useful for #186 only after a reward/label already exists per state (e.g., from the #190 judge), not as a way to produce that label.
- No throughput/scale numbers found in the pages read (the README references benchmark results in a separate, unfetched repo).

### 2.5 TRL (huggingface/trl) - DPO and preference datasets

Read in full: the `dataset_formats` doc page (fetched directly, full content).

- License: Apache 2.0 (well-known; not independently re-verified by a direct fetch of TRL's license file in this session).
- Mechanism: DPO/KTO/RewardTrainer/ORPO/CPO all expect a **preference** dataset type: `{"prompt", "chosen", "rejected"}` (paired) or `{"prompt", "completion", "label"}` (unpaired). Critically, **TRL's own docs do not describe or implement any mechanism for producing the `rejected`/negative completion from the `chosen` one** - the docs explicitly warn that before unpairing a preference dataset into `label: True/False` rows, "please ensure that all `chosen` completions can be labeled as good and all `rejected` completions as bad," i.e. that judgment (and however it was produced - a weaker model's sample, rejection sampling, a worse checkpoint, human A/B choice) happens entirely upstream of TRL, in the dataset the user supplies. TRL is a consumer of already-constructed pairs, structurally the same finding as d3rlpy's "consumer, not generator" role, for a different training paradigm.
- No throughput or dataset-construction-cost numbers found on this page (expected: it is a trainer-configuration doc, not a data-generation pipeline description).

### 2.6 trlx (CarperAI/trlx)

Read: repo README (fetched directly, top-of-file content) and the commits page (fetched directly) for activity; releases page skimmed via WebFetch summary but cross-checked against the commits page because the two fetches gave inconsistent staleness signals.

- License: MIT. Implements PPO and ILQL for RLHF-style LLM fine-tuning, "from the ground up" for a provided reward function or reward-labeled dataset.
- Status: **the most recent commit on `main`, per the commits page fetched directly, is dated January 8, 2024** (with the prior four commits clustered in October 2023). No explicit "archived"/"deprecated" banner was found at the top of the README as fetched. Given no commits in roughly two years nine months as of this research (today's date 2026-09-27), treat trlx as de facto unmaintained even though GitHub does not show it formally archived; do not build new work on it. I found no documented mechanism in the README for negative/corrupted-example generation beyond "provide a reward function or a reward-labeled dataset" - i.e. like TRL and d3rlpy, it is a consumer of an already-scored dataset, not a generator of negatives.
- No throughput numbers found in the README content read.

## 3. Throughput for decomposing a static 3D corpus into sequential data

### #193's own numbers (from the prior-findings document, read in full per this ticket's instructions - restated precisely, not paraphrased)

n = 300 buildings, 3 piece vocabularies (cube, tetro, slab), from `scripts/foundations/prototype_piece_decomposer.py` on branch `prototype/piece-decomposition`:

| | cube | tetro | slab |
|---|---|---|---|
| median pieces per building | 47,853 | 12,568 | 2,098 |
| p90 / max pieces | 85,597 / 151,661 | 22,394 / 38,162 | 4,677 / 7,168 |
| mean legal choices per step | 777 | 202 | 36 |

I read the decomposer script directly (`git show prototype/piece-decomposition:scripts/foundations/prototype_piece_decomposer.py`). It times the whole run with `time.time()` and prints elapsed seconds every 10 buildings and once at the end (`"done", len(res), f"{time.time() - t0:.0f}s"`), but **that aggregate wall-clock number was not captured in the committed doc or in the commit messages for `5d3b6f5`, `530c062`, or `9aa5471`** (the three prototype commits on that branch) - only the per-building result JSON (voxel/piece counts) was committed, not the script's own printed timing log. I could not find the actual elapsed-seconds figure anywhere in the repository history reachable from that branch. This means the "~1 building/sec/core" figure named in this ticket is not something I can independently confirm or refute from primary sources in this repo; it is not written down anywhere I could find outside this ticket's own text.

### External comparables checked, and why none of them substitutes for a direct measurement

- **LegoGPT / StableText2Lego (Pun et al., CMU, arXiv 2505.05469).** Named by #189/#190 as the closest structural analogue (an autoregressive piece-placement model trained on a programmatically "legolized" dataset of 47,000+ structures from 28,000+ ShapeNet objects). I checked three primary sources for a data-pipeline throughput figure: the arXiv abstract (read in full - no throughput stated), the official GitHub repo `AvaLovelace1/BrickGPT` (fetched directly - no timing/throughput content found anywhere in the README), and the HuggingFace dataset card for `StableText2Brick` (fetched directly - dataset size (47,389 rows, 44.3 MB) and construction method (legolization pipeline) are stated, no throughput). **No throughput number exists in any of these three sources.** This is itself the finding: the closest published analogue to our decomposition problem does not publish a comparable rate, so there is no external number to sanity-check against, only the internal one.
- **VoxelCNN / 3D-Craft** (per #189, not re-derived here): uses human-recorded build sequences from 2,500 houses, not a programmatic decomposition of static geometry. Not comparable to a CPU decomposition rate at all - the data-generation cost there is human play time, not decomposition compute.
- **VPT (Video PreTraining), OpenAI, arXiv 2206.11795 (skimmed via search summaries only, not fetched in full in this session).** Its published costs are human-collection costs: ~4,500 contractor-hours (~$90k) of labeled gameplay to train an inverse-dynamics model, then that model labels ~70k hours of unlabeled internet video, with total contractor compensation cited at ~$160k. These are data-*collection* costs, not decomposition-*compute* costs; they cannot sanity-check a per-core CPU decomposition rate for a static voxel grid, and I only skimmed this source so I would not cite these dollar/hour figures as fully verified without a full-text read.
- **MineDojo (arXiv 2206.08853, skimmed via search summaries only).** 730K YouTube videos, curated Dec 2021-May 2022 by the paper's coauthors; again a human-curation timeline, not a decomposition-throughput figure, and only skimmed here.

### What this means for sanity-checking "~1 building/sec/core"

No primary source found gives a comparable per-item programmatic-decomposition rate, so there is nothing to validate the prototype's number against externally. The only thing available is complexity reasoning from #193's own algorithm description (greedy raster-order tiling with a per-layer `scipy.ndimage.label` connected-components call, read directly in the script): each building does on the order of tens of thousands of small greedy placement steps (cube-granularity median 47,853) across up to 6 decompose() calls (3 vocabularies x 2 scan directions) per building in the n=300 run. A rate anywhere from a few tenths of a second to several seconds per building for that amount of pure-Python per-voxel/per-layer work is plausible on its face, but "plausible" is as far as reasoning alone can go - it is not a verification. **The concrete recommendation is to re-run the existing prototype script once with its own timing output captured (it already prints exactly this), rather than continuing to cite an unrecorded "roughly 1/sec" figure**, since that is a five-minute measurement against the actual code, not something the literature can supply.

## Recommendation

**Do not store one dense 64^3 occupancy grid per step.** The arithmetic above (section "Short answer," item 1) puts that at 107 TB (slab granularity) to 2.4 PB (cube granularity) for observations alone, bit-packed, uncompressed-equivalent, ignoring the piece/label metadata. This is not a compression problem to be solved by picking a better codec; it is an encoding problem, because consecutive steps differ by one small piece (a handful to a few dozen voxels), so storing the full grid at every step is storing >99.9% redundant information at every single step.

1. **Store piece-placement deltas, not grids, as the primary per-step record.** A record needs roughly: building_id (implicit if the record lives in that building's shard/partition), step_idx (implicit if rows are ordered), piece_type (1 byte), position x/y/z (1 byte each for a 64-range grid), orientation (1 byte), and a label/reward field (1-4 bytes depending on whether it's a discrete class or a float). That is roughly 6-20 bytes per step depending on how many extra fields you keep. At that size: slab granularity is ~26-65 GB for the full 1.56M-building corpus, tetromino granularity ~157-392 GB, cube granularity ~0.6-1.5 TB. All three are one to four orders of magnitude smaller than the dense-grid figures above, and the cube-granularity worst case still fits on a single large local SSD. (This arithmetic is mine, built from #193's own median-pieces figures; it is not sourced from any of the storage-format docs above, which is why it is here rather than in section 1.)

2. **Pick the storage format by what you're actually storing, which is two different shapes:**
   - **The piece-placement/label records are row-shaped** (small, heterogeneous, one row per step). Use a Parquet/Arrow-family row-columnar format, partitioned/sharded by building_id (so a prefix read of one building's sequence touches only that building's shard). Between the two row-shaped candidates read here, **Lance** (Apache 2.0, active, 100x-Parquet random access per its own benchmark, native versioning) is the better fit if random point/prefix access into individual (building, step) tuples at training time is a first-class need (e.g., sampling arbitrary prefixes for the judge, per #190's Monte-Carlo-completion-style scoring of partial states); plain **Parquet via HuggingFace `datasets`** is the simpler, more conservative choice if the dominant access pattern stays "stream whole shards in epoch order," since it needs no extra infrastructure beyond what most training stacks already read.
   - **The periodic full-occupancy checkpoints are array-shaped** (a dense or sparse-boolean 64^3 tensor). Do not store one per step; store one every K steps (e.g., every 250-1000 steps, tuned once you have a real per-building step-count histogram), the way a video codec keeps keyframes and computes the frames between them from deltas - reconstructing any in-between step at train time means replaying at most K deltas forward from the nearest checkpoint, and applying one piece placement to a 64^3 boolean array is cheap (touches only the placed piece's own cells, not all 262,144). Store these checkpoint tensors in **Zarr (v3, with the sharding codec)**, chunked along the step/checkpoint axis so a prefix read of a building's checkpoints doesn't require touching later ones; this is the format with both an active, primary-source-documented sharding mechanism for exactly this many-small-chunks problem (ZEP0002) and a real large-scale precedent for chunked 3D volumes (OME-Zarr). If cross-worker concurrent writers become a bottleneck during generation (many parallel decomposition processes writing shards at once), put **TensorStore** in front of the same Zarr backend for its documented async/multi-writer/object-store support rather than hand-rolling file-locking on top of bare Zarr or HDF5.
   - Do not use WebDataset or RLDS/TFRecord as the primary storage format here. WebDataset's own docs frame it as a sequential-streaming trade against random access (useful later, only as a read-time wrapper if network/object-store sequential-scan throughput to GPU workers becomes the actual bottleneck, not as the source-of-truth store); RLDS is schema-appropriate but archived and unmaintained.

3. **Do not pre-generate a static negative/corrupted-example corpus at 1x-Nx the size of the positive corpus.** Every IL/RLHF mechanism read here that actually produces negatives from positives (imitation's GAIL/AIRL discriminator training, imitation's SQIL 1/0 relabeling) does it online, against the current policy/generator's own rollouts, and treats the result as ephemeral (imitation's own default replay-buffer capacity keeps only the latest batch). Follow that pattern for #186's judge: real-corpus prefixes are the positive side (label 1, per SQIL's convention), and negatives are produced at train/label time from the generator's or a random-corruption process's own current output (label 0), not pre-materialized and stored at corpus scale. Only cache negatives that you specifically need to be reproducible (e.g., a fixed held-out evaluation set, analogous to a DPO `chosen`/`rejected` pair) - and when you do, store them in the exact same row-shaped schema as the positive piece-placement records (with a label column), not a separate format or schema, since neither TRL nor d3rlpy nor imitation gives any reason to keep positives and negatives in structurally different stores.

4. **Get a real decomposition-throughput number before budgeting fleet-hours for 1.56M buildings.** No source found in this research substitutes for it. The prototype script (`scripts/foundations/prototype_piece_decomposer.py`) already prints exactly the wall-clock/building-count data needed; the "~1 building/sec/core" figure in this ticket should be replaced with that script's own measured number, at whichever piece-vocabulary granularity (cube/tetro/slab) the map ultimately picks, since cube-granularity decomposition (median 47,853 placements/building) is doing roughly 23x more per-step work than slab-granularity (median 2,098), and no external source read here can tell you which of those rates the current implementation actually achieves.

## Evidence depth

| Source | Type | Depth | Key claims used |
|---|---|---|---|
| webdataset/webdataset (GitHub) | Repo/docs | Read in full (direct fetch) | License, activity, tar-shard model, 3-10x sequential-vs-random figure, `wids` for random access |
| zarr-python "Optimizing performance" docs | Official docs | Read in full (direct fetch) | Chunk-size guidance, empty-chunk write benchmark |
| Zarr sharding codec / ZEP0002 | Spec | Read in full (direct fetch of one, search-summarized for the other) | Sharding mechanism, 100k-files-to-100-shards worked example |
| zarr-developers GitHub org | Repo listing | Skimmed (search) | License, stars, commit activity |
| OME-Zarr / NGFF spec (ngff.openmicroscopy.org) | Spec | Skimmed (search summary) | Chunk shape example (128x128x64), cloud-object-store design |
| OME-Zarr paper (PMC) | Paper | Abstract/summary only (search), not full text | Cited as existing at-scale precedent only, no numeric claims attributed |
| google/tensorstore (GitHub) | Repo | Read in full (direct fetch) | License, JAX/T5X checkpoint use case, multi-writer/async design |
| HDF Group "Chunking in HDF5" | Official docs | Read in full (direct fetch) | Chunk-size tradeoffs, compression-cache interaction, 10x1 worked example |
| h5py docs landing page | Official docs | Read in full (direct fetch, license/scope only) | h5py wraps HDF5 |
| h5py GitHub repo | Repo | Read in full (direct fetch) | License (BSD-3-Clause), activity |
| lance-format/lance (GitHub) | Repo | Read in full (direct fetch) | License, activity, random-access benchmark claims |
| HuggingFace `datasets` streaming/stream docs | Official docs | Skimmed (search summary, not separately re-fetched) | Parquet row-group streaming, Arrow vs Parquet tradeoff, `shard()` |
| google-research/rlds (GitHub) | Repo | Read in full (direct fetch) | Episode/step schema, TFRecord/TFDS backend, **archived status** |
| RLDS Google AI/Research blog post | Blog | Skimmed (search summary) | Open X-Embodiment 1M+-episode figure, not independently re-verified |
| google-deepmind/reverb (GitHub) | Repo | Skimmed (search summary) | License, "not hardened for production," scope (live replay, not static storage) |
| HumanCompatibleAI/imitation (GitHub) | Repo | Read in full (direct fetch) | License, activity, algorithm list |
| imitation docs, GAIL algorithm page | Official docs | Read in full (direct fetch) | Train-gen/train-disc loop, replay-buffer capacity/recency |
| imitation docs, SQIL algorithm page | Official docs | Read in full (direct fetch) | 1/0 reward relabeling mechanism, discrete-only limitation |
| takuseno/d3rlpy (GitHub) | Repo | Read in full (direct fetch) | License, activity |
| d3rlpy tutorials/dataset docs | Official docs | Read in full (direct fetch) | MDPDataset requires pre-existing reward/terminal labels; no negative-generation mechanism |
| huggingface/trl `dataset_formats` docs | Official docs | Read in full (direct fetch) | Preference dataset schema, chosen/rejected, explicit "ensure chosen is good/rejected is bad" caveat |
| CarperAI/trlx (GitHub repo, README, commits page) | Repo | Read in full (direct fetch, README + commits page) | License, last-commit date (2024-01-08), no explicit archive banner found, no negative-generation mechanism beyond consuming a reward-labeled dataset |
| CarperAI/trlx releases page | Repo | Skimmed (fetch gave an inconsistent/likely-unreliable date; cross-checked against, and superseded by, the commits-page fetch) | Not used for any final claim; commits page used instead |
| LegoGPT / BrickGPT arXiv abstract (2505.05469) | Paper | Read in full (abstract only; not the full PDF) | No throughput figure present |
| AvaLovelace1/BrickGPT (GitHub, official repo) | Repo | Read in full (direct fetch) | License, no throughput/timing content found |
| AvaLovelace/StableText2Brick (HuggingFace dataset card) | Dataset card | Read in full (direct fetch) | Dataset size, construction method named, no throughput content found |
| VoxelCNN/3D-Craft, LegoGPT prior-art context | This repo, #189 (`docs/wayfinding/voxel-placement/189-piecewise-construction-prior-art.md`) | Read in full (`git show research/piecewise-construction-prior-art:...`) | Not re-derived; cited for context only, per ticket instructions |
| #190 learned-judge prior art | This repo, #190 (`docs/wayfinding/voxel-placement/190-learned-judge-prior-art.md`) | Read in full (`git show research/learned-judge-prior-art:...`) | Not re-derived; cited for context only, per ticket instructions |
| #193 piece-decomposition prior art + prototype script | This repo, #193 (`docs/wayfinding/voxel-placement/193-piece-decomposition.md`, `scripts/foundations/prototype_piece_decomposer.py`) | Read in full (`git show prototype/piece-decomposition:...`, both the doc and the script) | Median/p90 piece and voxel counts; confirmed no aggregate throughput number is recorded in the committed artifacts |
| VPT (OpenAI, arXiv 2206.11795) | Paper | Skimmed (search summaries only) | Contractor-hours/cost figures cited with explicit low-confidence caveat, not treated as fully verified |
| MineDojo (arXiv 2206.08853) | Paper | Skimmed (search summaries only) | Video-count/curation-timeline figures, not treated as a throughput comparable |

## Limits

- No code was run; all format claims (random-access multipliers, chunk-size guidance, benchmark figures) are as stated by each project's own docs/README, not independently reproduced.
- Several sources (HF `datasets` streaming docs, OME-Zarr paper, RLDS blog post, VPT, MineDojo, trlx's releases page) were only reached through search-engine summaries rather than a direct full-page fetch in this session; those claims are marked "skimmed" above and are not load-bearing for the Recommendation's core numeric argument (the delta-vs-dense-grid arithmetic and the Zarr/Lance format choice), which rests only on sources marked "read in full."
- I did not find and did not fabricate a throughput number for #193's prototype; the recommendation to re-run its own timing output stands in place of a number I could not locate.
- HDF5 (the C library, not h5py) license was not independently confirmed by a direct fetch of the HDF Group's own license page; stated with explicit lower confidence.
