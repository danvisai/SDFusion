"""Write the paper's corpus as a standalone dataset directory, ready for a Hugging Face dataset repository.

The paper's buildings (3D BAG, NRW LoD2, PLATEAU) are the first rows of real.h5; the rows after them are
BuildingWorld, which no result in the paper trains on and which is too large to publish this way (1.5 TB).
Row numbers are kept, so the training scripts read the copy exactly like the original.

Run: python hf/export_corpus.py <data/real_massing_v1> <output directory>
"""
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

NATIONAL = (0, 1, 2)  # source_id of the three national sources; BuildingWorld is -1
COPIED_WHOLE = ["corpus_identity.h5", "surfaces_bag3d.h5", "surfaces_nrw.h5", "surfaces_plateau.h5"]
BLOCK = 256


def main(source: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(source / "real.h5", "r") as src:
        national = np.isin(src["source_id"][:], NATIONAL)
        rows = int(national.sum())
        if not national[:rows].all():
            sys.exit("the national rows are not a prefix of real.h5; copying would change row numbers")

        part = out / "real.h5.part"
        with h5py.File(part, "w") as dst:
            for name, data in src.items():
                chunks = (1, *data.shape[1:]) if data.ndim > 1 else None
                made = dst.create_dataset(name, (rows, *data.shape[1:]), data.dtype, chunks=chunks,
                                          compression="lzf" if chunks else None)
                for start in range(0, rows, BLOCK):
                    stop = min(start + BLOCK, rows)
                    made[start:stop] = data[start:stop]
                    if data.ndim == 4 and start % (BLOCK * 16) == 0:
                        print(f"{name}: {start}/{rows}", flush=True)

        with h5py.File(part, "r") as dst:
            for name, data in src.items():
                for start in range(0, rows, BLOCK):
                    stop = min(start + BLOCK, rows)
                    if not np.array_equal(dst[name][start:stop], data[start:stop]):
                        sys.exit(f"{name}: rows {start}-{stop} differ from the original")
                print(f"{name}: {rows} rows identical", flush=True)
        part.rename(out / "real.h5")

    with h5py.File(source / "corpus_ledger.h5", "r") as src, h5py.File(out / "corpus_ledger.h5", "w") as dst:
        keep = src["row"][:] < rows
        for name, data in src.items():
            dst.create_dataset(name, data=data[:][keep])
        dst.attrs.update({k: v for k, v in src.attrs.items() if k != "buildingworld_cities"})
        print(f"ledger: {int(keep.sum())} rows")

    for name in COPIED_WHOLE:
        shutil.copy2(source / name, out / name)
    shutil.copy2(source.parent / "splits_v1" / "manifest.json", out / "splits_manifest.json")
    print("done:", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
