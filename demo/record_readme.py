"""Record the README's clip of the chat window: a compared run with kept guesses marked, then its trace.

    python -m demo.server --device mps --port 8756 &
    python -m demo.record_readme --port 8756                   # writes docs/readme/app.gif and app.mp4

Needs Playwright with Chromium (`pip install playwright && playwright install chromium`) and ffmpeg. A real
browser is driven against a real server; the only edit is pacing: waiting for the model is played faster.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import bisect
import shutil
import subprocess
import tempfile
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).parent.parent
PROMPT = "Write a Python function that checks whether a string is a palindrome, ignoring spaces and punctuation."
VIEW = (1280, 800)
FPS = 24

# The headless browser draws no mouse pointer, so the page gets one that follows the mouse and rings on a click.
POINTER = """
(() => {
  const p = document.createElement("div");
  p.id = "rec-pointer";
  p.innerHTML = '<svg width="26" height="26" viewBox="0 0 22 22"><path d="M3 2l0 15 4.2-3.6 2.7 6 2.4-1.1-2.7-5.9 5.6-.4z"' +
                ' fill="#fff" stroke="#111" stroke-width="1.2" stroke-linejoin="round"/></svg><i></i>';
  const css = document.createElement("style");
  css.textContent = `#rec-pointer { position: fixed; left: 0; top: 0; z-index: 99999; pointer-events: none;
      transform: translate(-100px, -100px); will-change: transform; }
    #rec-pointer i { position: absolute; left: -11px; top: -11px; width: 28px; height: 28px; border-radius: 50%;
      border: 2px solid #fff; opacity: 0; }
    #rec-pointer.down i { animation: rec-ring .45s ease-out; }
    @keyframes rec-ring { from { opacity: .9; transform: scale(.4); } to { opacity: 0; transform: scale(1.25); } }`;
  document.head.append(css); document.body.append(p);
  addEventListener("mousemove", (e) => { p.style.transform = `translate(${e.clientX}px, ${e.clientY}px)`; }, true);
  addEventListener("mousedown", () => { p.classList.remove("down"); void p.offsetWidth; p.classList.add("down"); }, true);
})();
"""


class Recorder:
    """Screencast frames with their arrival times, and the speed each stretch of the take is played at."""

    def __init__(self, page, cdp, folder: Path):
        self.page, self.cdp, self.folder = page, cdp, folder
        self.times: list[float] = []
        self.cuts: list[tuple[float, float]] = []          # (time, speed from here on)
        self.mouse = (VIEW[0] / 2, VIEW[1] / 2)
        self.loop = asyncio.get_event_loop()

    def now(self) -> float:
        return self.loop.time()

    async def start(self):
        self.cdp.on("Page.screencastFrame", self._frame)
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "everyNthFrame": 1,
                                                      "maxWidth": 2 * VIEW[0], "maxHeight": 2 * VIEW[1]})
        self.speed(1.0)

    def _frame(self, event):
        # Frames arrive only when the page changes; each has to be acknowledged before the next is sent.
        (self.folder / f"{len(self.times):06d}.jpg").write_bytes(base64.b64decode(event["data"]))
        self.times.append(self.now())
        asyncio.ensure_future(self.cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]}))

    def speed(self, factor: float):
        self.cuts.append((self.now(), factor))

    async def wait(self, seconds: float):
        await asyncio.sleep(seconds)

    async def move(self, x: float, y: float, seconds: float = 0.6):
        """Glide the pointer there, easing in and out."""
        (x0, y0), start = self.mouse, self.now()
        while True:                                         # timed by the clock, so a slow step costs no extra time
            t = min((self.now() - start) / seconds, 1.0)
            e = t * t * (3 - 2 * t)
            await self.page.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e)
            if t >= 1.0:
                break
            await asyncio.sleep(1 / 60)
        self.mouse = (x, y)

    async def centre(self, selector: str, dx: float = 0.5, dy: float = 0.5) -> tuple[float, float]:
        box = await self.page.locator(selector).first.bounding_box()
        return box["x"] + box["width"] * dx, box["y"] + box["height"] * dy

    async def click(self, selector: str, seconds: float = 0.7, pause: float = 0.35, **where):
        await self.move(*await self.centre(selector, **where), seconds)
        await self.page.mouse.down()
        await asyncio.sleep(0.06)
        await self.page.mouse.up()
        await asyncio.sleep(pause)

    def timeline(self) -> list[int]:
        """For every output frame, the index of the screencast frame on screen at that moment."""
        end, out = self.now(), []
        for (start, factor), (stop, _) in zip(self.cuts, self.cuts[1:] + [(end, 1.0)]):
            length = (stop - start) / factor                # seconds of output this stretch fills
            first = len(out)
            while (len(out) - first) / FPS < length:
                at = start + (len(out) - first) / FPS * factor
                out.append(max(bisect.bisect_right(self.times, at) - 1, 0))
        return out


async def record(port: int, folder: Path) -> list[int]:
    async with async_playwright() as pw:
        # The screencast records the real surface, so the scale is forced on the browser, not emulated per page.
        browser = await pw.chromium.launch(args=["--force-device-scale-factor=2"])
        context = await browser.new_context(viewport={"width": VIEW[0], "height": VIEW[1]}, color_scheme="dark")
        page = await context.new_page()
        await page.goto(f"http://127.0.0.1:{port}/")
        await page.wait_for_function("document.querySelector('#head') && document.querySelector('#head').options.length > 0")
        await page.evaluate(POINTER)
        rec = Recorder(page, await context.new_cdp_session(page), folder)
        await rec.move(820, 430, 0.01)
        await rec.start()
        await rec.wait(0.5)

        # Settings: the draft head on a tree, compared with plain decoding, kept guesses marked.
        await rec.click("#toggle-settings", 0.7, 0.5)
        if await page.evaluate("state.settings.method") != "head-tree":
            await rec.click('#drafter button[data-v="head"]', 0.5)
            await rec.click('#shape button[data-v="tree"]', 0.4)
        await rec.move(*await rec.centre("aside.settings", 0.5, 0.75), 0.5)
        for _ in range(6):                                  # the two switches sit below the fold of the panel
            await page.mouse.wheel(0, 40)
            await rec.wait(0.05)
        await rec.wait(0.3)
        for box in ("#compare", "#tint"):
            if not await page.locator(box).is_checked():
                await rec.click(box, 0.5, 0.5)
        assert await page.evaluate("state.settings.compare && state.tint"), "the switches did not take"
        await rec.click("#toggle-settings", 0.6, 0.4)

        # The prompt, typed, then both runs. Waiting for the model is the only part played faster.
        await rec.click("#input", 0.6, 0.2)
        rec.speed(3.0)
        await page.keyboard.type(PROMPT, delay=28)
        rec.speed(1.0)
        await rec.wait(0.4)
        await page.keyboard.press("Enter")
        rec.speed(6.0)
        await page.wait_for_selector(".outcome .verdict, .turn .notice", timeout=300_000)
        if await page.locator(".turn .notice").count():
            raise SystemExit("the server reported: " + await page.locator(".turn .notice").first.inner_text())
        await page.wait_for_function("!state.running")
        rec.speed(1.0)
        await page.evaluate("document.querySelector('#scroll').scrollTo({top: 1e6, behavior: 'smooth'})")
        await rec.move(700, 560, 0.5)
        await rec.wait(1.3)

        # The trace: look along the strip, stop where a guess was wrong, step on, then let it play.
        await rec.click("[data-trace]", 0.7, 0.9)
        passes = await page.evaluate("""state.trace.run.rounds.map((r) => ({kept: r.trace.kept, missed: !!r.trace.missed,
            deepest: Math.max(...r.trace.nodes.map((n) => n.d), 0)}))""")
        late = [i for i, p in enumerate(passes) if p["missed"] and p["kept"] >= 2 and i > len(passes) // 4]
        wrong = max(late or range(len(passes)), key=lambda i: passes[i]["kept"])
        full = max(range(len(passes)), key=lambda i: (passes[i]["kept"], not passes[i]["missed"]))
        first_wrong = next((i for i, p in enumerate(passes) if p["missed"] and p["kept"] == 0 and i > 2), 0)

        async def over(i: int, seconds: float = 0.6):
            await rec.move(*await rec.centre(f'#strip .rnd[data-r="{i}"] .hit', dy=0.45), seconds)

        await over(1, 0.6)
        await over(len(passes) - 2, 2.0)                    # the tree follows the pointer along the strip
        await over(wrong, 0.8)
        await page.mouse.down(); await page.mouse.up()
        await rec.move(*await rec.centre("#tree", 0.62, 0.55), 0.7)
        await rec.wait(2.0)
        for _ in range(3):
            await page.keyboard.press("ArrowRight")
            await rec.wait(1.0)
        for target, pause in ((full, 1.5), (first_wrong, 1.2)):
            await over(target, 0.6)
            await page.mouse.down(); await page.mouse.up()
            await rec.wait(pause)

        # A word of the reply points at the pass that wrote it.
        top = (await page.locator("#trace").bounding_box())["y"]
        words = page.locator('.body[data-run="1"] .tk')
        for i in range(await words.count() - 1, -1, -1):
            box = await words.nth(i).bounding_box()
            if box and 90 < box["y"] < top - 30 and box["width"] > 24:
                await rec.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, 0.8)
                await rec.wait(1.2)
                break

        await over(max(first_wrong - 1, 0), 0.6)
        await page.mouse.down(); await page.mouse.up()
        await rec.click("#trace-play", 0.6, 0.2)
        await rec.move(*await rec.centre("#tree", 0.5, 0.8), 0.5)
        await rec.wait(4.2)
        await rec.click("#trace-play", 0.5, 0.3)
        await rec.move(*await rec.centre("#totals", 0.5, 0.4), 0.7)
        await rec.wait(1.7)
        await rec.click("#trace-close", 0.7, 0.7)

        frames = rec.timeline()
        await rec.cdp.send("Page.stopScreencast")
        await browser.close()
        return frames


def export(folder: Path, frames: list[int], out: Path, width: int, gif_fps: int):
    """The MP4 at full frame rate, and a GIF from it with one palette for the whole clip."""
    listing = folder / "frames.txt"
    listing.write_text("".join(f"file '{folder / f'{i:06d}.jpg'}'\nduration {1 / FPS:.6f}\n" for i in frames))
    out.mkdir(parents=True, exist_ok=True)
    mp4, gif = out / "app.mp4", out / "app.gif"
    run = lambda *args: subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)
    run("-f", "concat", "-safe", "0", "-i", str(listing), "-vf", f"fps={FPS},scale={width}:-2:flags=lanczos",
        "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4))
    # bayer dithering keeps flat dark panels flat; error diffusion would make them shimmer from frame to frame
    run("-i", str(mp4), "-vf", f"fps={gif_fps},split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", str(gif))
    for path in (mp4, gif):
        print(f"wrote {path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.1f} MB")
    print(f"{len(frames) / FPS:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8756)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "readme")
    ap.add_argument("--width", type=int, default=1160, help="pixels across in the exported clip")
    ap.add_argument("--gif-fps", type=int, default=12)
    ap.add_argument("--keep", type=Path, help="keep the captured frames in this folder")
    a = ap.parse_args()
    folder = a.keep or Path(tempfile.mkdtemp(prefix="slipstream-rec-"))
    folder.mkdir(parents=True, exist_ok=True)
    try:
        export(folder, asyncio.run(record(a.port, folder)), a.out, a.width, a.gif_fps)
    finally:
        if not a.keep:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
