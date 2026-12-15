"""Generative Towns demo: the town editor, the arm comparison, the SDF Sculptor and voxel placement.

One gradio.Server app over the repository's own services. CPU work is served as plain HTTP routes; work that needs a
GPU (the latent-set model and voxel placement) goes through the Gradio queue so it can run on ZeroGPU, and
web/space.js sends the pages' requests there.
"""
import json
import os
import sys
from pathlib import Path

try:  # must be imported before torch on ZeroGPU
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import torch
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "methods").is_dir() else HERE.parents[1]  # the Space, or this repository
sys.path.insert(0, str(ROOT / "methods"))
import paths  # noqa: E402  (methods/paths.py: which folders each method imports from)

# The demo runs three methods side by side; each brings its own folder and what it declares in DEPENDS.
sys.path[:0] = [str(HERE), *paths.paths("town_service", "sculptor", "voxel_placement")]

# The project's weights live in a model repository, under the same paths as here. While it is private the Space needs
# a read token in its HF_TOKEN secret.
WEIGHTS_REPO = "danvisimhadri/sdfusion-massing-weights"
WEIGHTS = [
    "weights/massing-heightmap/heightmap_ce.pt",
    "outputs/height_map_generator/heightmap_ce_slope.pt",
    "outputs/height_map_generator/heightmap_program.pt",
    "outputs/height_map_generator/height_fields.npz",
    "weights/massing-vecset/vecset_v4_surf.pth",
    "outputs/part_layout_planner_v2/planner.pth",
    "outputs/recipe_param_diffusion_b6/denoiser.pth",
    "outputs/recipe_param_diffusion_b6/scalers.npz",
    "voxel-placement/runs/A/model.pt",
]
# In the repository itself the voxel checkpoint is found beside it (../vp_data), see voxel.py.
missing = [p for p in WEIGHTS if not (ROOT / p).exists() and not (p.startswith("voxel-") and ROOT != HERE)]
if missing:
    snapshot_download(WEIGHTS_REPO, allow_patterns=missing, local_dir=ROOT)

DORA_CKPT = ROOT / "external" / "dora_vae_1_1.ckpt"
if not DORA_CKPT.exists():  # third-party codec, fetched from its authors' repository
    hf_hub_download("Seed3D/Dora-VAE-1.1", DORA_CKPT.name, local_dir=DORA_CKPT.parent)

import footprint_extract_service as extract  # noqa: E402
import inference_service as sculptor  # noqa: E402
import voxel  # noqa: E402
from recipe_inference import RecipeInferenceEngine  # noqa: E402
from refine import Refiner  # noqa: E402
import town_generate_service as town  # noqa: E402

# On ZeroGPU this is "cuda" here too: models are placed at start-up and get a real GPU inside @spaces.GPU calls.
GPU = "cuda" if spaces or torch.cuda.is_available() else "cpu"
town._load_heightmap_arms("cpu")
town.load_a2(GPU)
voxel.load(GPU)
sculptor._engine = RecipeInferenceEngine(device="cpu")  # the sculptor is geometry, it stays on CPU
sculptor._refiner = Refiner(sculptor._engine)

app = gr.Server()
for service in (town.app, sculptor.app, extract.app):
    for route in service.routes:
        if isinstance(route, APIRoute) and route.path not in {"/", "/health", "/arms", "/sculpt.html", "/town.html"}:
            app.router.routes.append(route)


def gpu_seconds(path: str, body: str) -> int:
    """ZeroGPU time to reserve: short calls queue sooner and use less of the visitor's quota."""
    if path == "/generate_town":
        return min(180, 20 + 8 * len(json.loads(body)["buildings"]))
    return 60


def replies(path: str, request: dict):
    """The same text the HTTP route would have sent, in the chunks it would have streamed."""
    if path == "/generate_town":
        yield from town.stream_town(town.TownReq(**request))
    elif path == "/generate_building":
        yield town.generate_building(town.GenerateReq(**request)).model_dump_json()
    elif path == "/compare_arms":
        yield json.dumps(town.compare_arms(town.CompareReq(**request)))
    elif path == "/voxel":
        yield json.dumps(voxel.build(**request))
    else:
        raise gr.Error(f"unknown request {path}")


def run_gpu(path: str, body: str) -> str:
    # The return annotation is required: without it gradio declares no output and drops every record.
    try:
        for number, reply in enumerate(replies(path, json.loads(body))):
            yield f"{number}\t{reply}"  # numbered, because gradio sends a generator's last value twice
    except town.HTTPException as exc:
        raise gr.Error(str(exc.detail))


if spaces:
    run_gpu = spaces.GPU(duration=gpu_seconds)(run_gpu)
app.api(name="gpu", concurrency_limit=1)(run_gpu)


def page(path: Path) -> HTMLResponse:
    """A page with web/space.js loaded ahead of its own scripts."""
    # After the doctype rather than inside <head>: not every page writes that tag.
    doctype, rest = path.read_text().split(">", 1)
    assert doctype.lower().startswith("<!doctype"), path
    html = f'{doctype}><script src="/space.js"></script>{rest}'
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


PAGES = {"/": HERE / "web" / "home.html", "/voxel": HERE / "web" / "voxel.html",
         "/town": town.WEB / "town.html", "/arms": town.WEB / "arms.html", "/sculpt": town.WEB / "sculpt.html"}
PAGES |= {"/town.html": PAGES["/town"], "/sculpt.html": PAGES["/sculpt"]}
for url, file in PAGES.items():
    app.get(url)(lambda file=file: page(file))


@app.get("/space.js")
def space_js():
    return FileResponse(HERE / "web" / "space.js", media_type="text/javascript")


@app.get("/health")
def health():
    return {**sculptor.health(), **town.health()}


for name, folder in [("samples", town.WEB / "samples"), ("vendor", town.WEB / "vendor"),
                     ("videos", ROOT / "videos" if (ROOT / "videos").is_dir() else ROOT / "site" / "media"),
                     ("paper", ROOT / "paper" if (ROOT / "paper").is_dir() else ROOT / "docs/research/paper")]:
    app.mount(f"/{name}", StaticFiles(directory=str(folder)), name=name)

if __name__ == "__main__":
    app.launch(server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
