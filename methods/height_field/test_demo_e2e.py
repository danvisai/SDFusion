"""Click through the demo and the project page in a real browser.

Run: serve the site (`python3 -m http.server 18555 --directory site`), then
     python3 methods/height_field/test_demo_e2e.py [base-url] [screenshot-dir]
Needs `playwright` with Chromium and Firefox, and network access for the two CDN libraries.
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18555"
SHOTS = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/site_e2e")


PLAY_ALL = """async () => Promise.all([...document.querySelectorAll('video')].map(async v => {
  v.muted = true; v.load();
  return new Promise(done => { const t = setTimeout(() => done('timed out'), 30000);
    v.onplaying = () => { clearTimeout(t); done('plays ' + v.currentSrc.split('/').pop()); };
    v.play().catch(e => { clearTimeout(t); done(e.message); }); }); }))"""


def check_videos(p, check):
    """Every clip has to play, also in a Firefox without the H.264 codec (usual on Linux)."""
    for name in ("chromium", "firefox"):
        browser = getattr(p, name).launch()
        page = browser.new_page()
        page.goto(BASE + "/")
        results = page.evaluate(PLAY_ALL)
        check(results and all(r.startswith("plays ") for r in results), f"{name} videos: {results}")
        links = page.eval_on_selector_all("a[href$='.mp4']", "a => a.map(x => x.getAttribute('href'))")
        check(not links, f"{name}: no link opens a bare MP4 {links}")
        browser.close()


def main() -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    problems = []

    def check(ok, what):
        print(("PASS  " if ok else "FAIL  ") + what)
        if not ok:
            problems.append(what)

    with sync_playwright() as p:
        check_videos(p, check)
        browser = p.chromium.launch(args=["--in-process-gpu", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))

        page.goto(BASE + "/demo/")
        status, stats = page.locator("#status"), page.locator("#stats")
        page.wait_for_function("document.getElementById('status').textContent.startsWith('Predicted')", timeout=90000)
        page.wait_for_timeout(1500)
        check("removed" in stats.inner_text(), f"first prediction: {stats.inner_text()}")
        page.screenshot(path=SHOTS / "demo.png", full_page=True)

        seen = {}
        for how in ("Extrusion", "Most likely", "Median"):
            page.get_by_role("button", name=how, exact=True).click()
            seen[how] = stats.inner_text()
        check(seen["Extrusion"].startswith("0.0%"), "extrusion removes nothing")
        check(not seen["Median"].startswith("0.0%"), "median carves")

        for name in ("Rect", "T", "U", "L"):
            page.get_by_role("button", name=name, exact=True).click()
            page.wait_for_timeout(700)
            check(status.inner_text().startswith("Predicted"), f"preset {name}")

        plan = page.locator("#plan")

        def at(mx, mz):
            box = plan.bounding_box()
            return box["x"] + mx / 32 * box["width"], box["y"] + mz / 32 * box["height"]

        page.locator("#level").fill("0.3")
        page.get_by_role("button", name="Layer", exact=True).click()
        # the plan and its tools have to be on screen together on a laptop
        top, tools = plan.bounding_box()["y"], page.locator("#obj").bounding_box()
        page.evaluate("window.scrollTo(0, 0)")
        span = page.locator("#obj").bounding_box()["y"] + tools["height"] - plan.bounding_box()["y"]
        check(span <= 800, f"plan and edit tools fit one screen ({span:.0f}px)")
        plan.scroll_into_view_if_needed()
        page.evaluate("document.getElementById('plan').scrollIntoView({block: 'start'})")
        page.mouse.move(*at(7, 6)); page.mouse.down(); page.mouse.move(*at(18, 14), steps=4); page.mouse.up()
        check(page.locator("#ops li").count() == 1, "drag adds a Layer")
        page.get_by_role("button", name="Ramp", exact=True).click()
        page.mouse.move(*at(7, 16)); page.mouse.down(); page.mouse.move(*at(17, 26), steps=4); page.mouse.up()
        check(page.locator("#ops li").count() == 2, "drag adds a Ramp")
        page.get_by_role("button", name="Hip roof").click()
        check(page.locator("#ops li").count() == 3, "hip roof adds a CutRoof")
        page.wait_for_timeout(800)
        page.screenshot(path=SHOTS / "demo_edited.png", full_page=True)

        with page.expect_download() as d:
            page.get_by_role("button", name="Save program").click()
        program = json.loads(Path(d.value.path()).read_text())
        check([o["op"] for o in program["ops"]] == ["Layer", "Ramp", "CutRoof"], "program download lists the three edits")
        with page.expect_download() as d:
            page.get_by_role("button", name="Save .obj").click()
        obj = Path(d.value.path()).read_text().splitlines()
        check(sum(l.startswith("f ") for l in obj) > 100, "obj download has faces")

        page.get_by_role("button", name="Undo").click()
        check(page.locator("#ops li").count() == 2, "undo removes one edit")
        page.get_by_role("button", name="Clear edits").click()
        check(page.locator("#ops li").count() == 0, "clear removes all edits")

        page.get_by_role("button", name="Draw my own").click()
        for mx, mz in ((6, 8), (26, 6), (24, 22), (12, 26)):
            page.mouse.click(*at(mx, mz))
        page.get_by_role("button", name="Finish shape").click()
        page.wait_for_timeout(1000)
        check(status.inner_text().startswith("Predicted"), "hand-drawn footprint generates")
        page.locator("#height").fill("18")
        page.locator("#region").select_option("0")
        page.wait_for_timeout(1000)
        check(page.locator("#hv").inner_text() == "18 m" and status.inner_text().startswith("Predicted"), "height and region")
        page.screenshot(path=SHOTS / "demo_drawn.png", full_page=True)
        check(not errors, f"no console errors {errors[:3]}")

        for label, kwargs in (("phone", dict(viewport={"width": 390, "height": 844})),
                              ("dark", dict(viewport={"width": 1280, "height": 900}, color_scheme="dark"))):
            for path, slug in (("/demo/", "demo"), ("/", "home")):
                pg = browser.new_page(**kwargs)
                pg.goto(BASE + path)
                pg.wait_for_timeout(6000)
                wide = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                check(wide <= 0, f"{label} {slug}: no sideways scroll ({wide}px)")
                pg.screenshot(path=SHOTS / f"{slug}_{label}.png", full_page=True)
                pg.close()

        home = browser.new_page(viewport={"width": 1280, "height": 900})
        home.goto(BASE + "/")
        home.wait_for_timeout(2500)
        broken = home.evaluate("[...document.images].filter(i => !i.naturalWidth).map(i => i.src)")
        check(not broken, f"all images load {broken}")
        local = home.evaluate("""[...document.querySelectorAll('a[href], video[src], video[poster], img[src]')]
            .flatMap(e => [e.getAttribute('href'), e.getAttribute('src'), e.getAttribute('poster')])
            .filter(u => u && !u.startsWith('http') && !u.startsWith('#'))""")
        for href in sorted(set(local) | {"demo/model.onnx"}):
            check(home.request.head(f"{BASE}/{href}").ok, f"{href} is served")
        for tag in ("arms", "sculptor", "town"):
            # the headless browser ships no H.264 decoder, so only check the file is a real MP4
            head = home.request.get(f"{BASE}/media/{tag}.mp4").body()[:12]
            check(head[4:8] == b"ftyp", f"{tag}.mp4 is an MP4")
        home.screenshot(path=SHOTS / "home.png", full_page=True)
        browser.close()
    print(f"== {len(problems)} problem(s) ==")
    return len(problems)


if __name__ == "__main__":
    sys.exit(main())
