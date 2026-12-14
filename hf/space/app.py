"""Gradio demo of the height-field massing model: footprint + height + region -> building mass."""
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image

import geometry as geo

try:  # A ZeroGPU Space refuses to start without one @spaces.GPU function. The model itself runs on CPU.
    import spaces

    @spaces.GPU
    def _zero_gpu_placeholder():
        pass
except ImportError:
    pass

HERE = Path(__file__).resolve().parent
SESSION = ort.InferenceSession(str(HERE / "model.onnx"), providers=["CPUExecutionProvider"])
PRESETS = {  # corners in metres, (x, z)
    "Rectangle": "0,0; 14,0; 14,18; 0,18",
    "L shape": "0,0; 18,0; 18,9; 9,9; 9,20; 0,20",
    "T shape": "0,0; 22,0; 22,8; 15,8; 15,21; 7,21; 7,8; 0,8",
    "U shape": "0,0; 20,0; 20,18; 13,18; 13,7; 7,7; 7,18; 0,18",
}
REGIONS = ["Netherlands", "Germany", "Japan"]  # index = the model's region id
DECODES = ["median", "mode"]


def parse_corners(text):
    try:
        pts = np.array([[float(v) for v in pair.split(",")] for pair in text.split(";") if pair.strip()])
    except ValueError:
        raise gr.Error("Write the corners as x,z pairs separated by semicolons, for example 0,0; 12,0; 12,9")
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        raise gr.Error("A footprint needs at least three x,z corners.")
    return pts


def plan_image(h, extent):
    """Height field seen from above: blue is low, red is high."""
    t = (h / extent)[..., None]
    rgb = (1 - t) * np.array([50, 90, 200]) + t * np.array([225, 90, 60])
    rgb[h == 0] = 245
    return Image.fromarray(rgb.astype(np.uint8)).resize((384, 384), Image.NEAREST)


def generate(corners, height, region, how):
    pts = parse_corners(corners)
    if np.ptp(pts, axis=0).max() <= 0:
        raise gr.Error("The corners do not enclose any area.")
    mask, extent, cell = geo.footprint_grid(pts, height)
    if not mask.any():
        raise gr.Error("That footprint is too thin. Try a larger one.")
    x = geo.condition_channels(mask, extent, height, REGIONS.index(region))
    logits = SESSION.run(None, {"x": x[None]})[0][0]
    h = geo.decode(logits, mask, extent, how)
    out = Path(tempfile.mkdtemp()) / "building.glb"
    geo.to_mesh(h, cell).export(out, include_normals=True)
    removed = 1 - h.sum() / (extent * mask.sum())
    stats = f"{removed:.1%} of the extruded block removed. 1 voxel = {cell:.2f} m."
    return str(out), plan_image(h, extent), stats


with gr.Blocks(title="Generative Towns") as demo:
    gr.Markdown(
        "# Generative Towns\nBuilding massing from a footprint, a height and a region, using the height-field "
        "model. It is one of several approaches in the study, and its roofs come out rounded. "
        "[Project page](https://danvisai.github.io/SDFusion/) · [Code](https://github.com/danvisai/SDFusion)")
    with gr.Row():
        with gr.Column(scale=1):
            preset = gr.Dropdown(list(PRESETS), value="L shape", label="Footprint")
            corners = gr.Textbox(PRESETS["L shape"], label="Corners in metres (x,z; x,z; ...)")
            height = gr.Slider(3, 30, value=9, step=0.5, label="Height (m)")
            region = gr.Radio(REGIONS, value="Netherlands", label="Region")
            how = gr.Radio(DECODES, value="median", label="Decode")
            button = gr.Button("Generate", variant="primary")
        with gr.Column(scale=2):
            model = gr.Model3D(label="Building", clear_color=(0.55, 0.61, 0.69, 1.0), height=460)
            stats = gr.Markdown()
            plan = gr.Image(label="Heights seen from above", height=300)
    with gr.Accordion("Videos: the town editor, the approaches and the SDF Sculptor", open=False):
        for name, label in [("town", "Town editor"), ("arms", "Approaches compared"), ("sculptor", "SDF Sculptor")]:
            gr.Video(str(HERE / "videos" / f"{name}.mp4"), label=label, height=420)

    inputs, outputs = [corners, height, region, how], [model, plan, stats]
    preset.change(PRESETS.get, preset, corners).then(generate, inputs, outputs)
    button.click(generate, inputs, outputs)
    demo.load(generate, inputs, outputs)

if __name__ == "__main__":
    demo.launch()
