"""Export the height-map generator to ONNX for the browser demo (site/demo/model.onnx).

Run: env -u LD_PRELOAD -u LD_LIBRARY_PATH PYTHONPATH=. ./sdfusion/bin/python scripts/site/export_demo_model.py
Needs `onnx`; `onnxruntime` is optional and, if present, checks the export against torch.
"""
from pathlib import Path

import numpy as np
import torch

from scripts.foundations import train_height_map_generator as hm

REPO = Path(__file__).resolve().parents[2]
CKPT = REPO / "weights/massing-heightmap/heightmap_ce.pt"
OUT = REPO / "site/demo/model.onnx"


def main() -> None:
    ck = hm.load_checkpoint(CKPT)
    net = hm.build_model(hm.head_channels(ck["objective"]), width=ck["width"])
    net.load_state_dict(ck["state"])
    net.eval()
    x = torch.zeros(1, hm.COND_CHANNELS, 64, 64)
    torch.onnx.export(net, x, OUT, input_names=["x"], output_names=["logits"], opset_version=17)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    try:
        import onnxruntime as ort
    except ImportError:
        return
    fp = np.zeros((64, 64), bool)
    fp[14:50, 10:44] = True
    x = hm.condition_channels(fp, 25, 9.0, 1)[None]
    with torch.no_grad():
        want = net(torch.from_numpy(x)).numpy()
    got = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    diff = float(np.abs(want - got).max())
    assert diff < 1e-3, f"ONNX differs from torch by {diff}"
    print(f"onnxruntime matches torch (max abs diff {diff:.2e})")


if __name__ == "__main__":
    main()
