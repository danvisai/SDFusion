# Data

Every method reads one data file: `data/real_massing_v1/real.h5`, one row per building (footprint, heights, SDF volume and
the meshes and identity they came from). `methods/common/utils/frozen_corpus.py` is the one reader; the frozen train and
test splits are in `data/splits_v1/`.

The file is large, so it is not in git:

| Where | What |
|---|---|
| `data/real_massing_v1/real.h5` (this machine) | The working file with every row and field, 1.5 TB |
| Hugging Face dataset `danvisimhadri/sdfusion-massing-data`, `real_massing_v1/` (private) | The paper's corpus: 35,776 buildings, 31 GB, with `corpus_identity.h5`, `corpus_ledger.h5`, `splits_manifest.json` and `surfaces_{bag3d,nrw,plateau}.h5` |

Rebuild it from the national sources with the scripts in `methods/data_pipeline/` (`data_sources.py` lists them).
Tracked here: `corpus_identity.h5` and `surfaces_*.h5`, the small files the rebuild starts from.
