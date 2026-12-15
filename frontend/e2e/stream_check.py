"""Drive the streaming score UI against e2e/mock_stream_server.py and save screenshots.

Usage: python e2e/stream_check.py BASE_URL AUDIO_FILE OUT_DIR
Checks: score shows on the first partial with the progress strip; re-renders never blank the
score; the user's scroll position survives re-renders; focus is reported; the final result
swaps in place and the strip goes away.
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

base, audio, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

VISIBLE_SVGS = """() => {
  const bufs = [...document.querySelectorAll('[data-score-buffer]')];
  const shown = bufs.filter(b => getComputedStyle(b).opacity === '1');
  return shown.length === 1 ? shown[0].querySelectorAll('svg').length : -shown.length;
}"""
SCROLLER = "document.querySelector('[role=region][aria-label^=Score]')"

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1366, "height": 900}, device_scale_factor=1)
    errors, focus = [], []
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: r.url.endswith("/focus") and focus.append((r.post_data, r.headers.get("x-musifind-token"))))
    page.goto(base)
    page.locator("input[type=file]").set_input_files(audio)
    page.get_by_role("button", name="Guitar").click()
    t0 = time.time()

    strip = page.get_by_text("Measures ready:", exact=False).first
    expect(strip).to_be_visible(timeout=15_000)
    page.wait_for_selector("[data-score-buffer] svg", timeout=15_000)
    page.wait_for_timeout(800)
    print(f"first partial on screen after {time.time() - t0:.1f}s: {strip.inner_text()!r}")
    page.screenshot(path=out / "stream-1-first-partial.png")

    def ready_text():
        loc = page.get_by_text("Measures ready:")
        return loc.first.inner_text() if loc.count() else ""

    # Half ready, score at the top: segments finish out of order, so the strip shows gaps.
    def half():
        t = ready_text().replace("Measures ready:", "").split(" of ")
        return len(t) == 2 and int(t[0]) * 2 >= int(t[1])
    while not half():
        page.wait_for_timeout(100)
    page.wait_for_timeout(1700)  # let the throttled re-render catch up
    page.screenshot(path=out / "stream-2-half-ready.png")
    page.get_by_role("button", name="Tab", exact=True).click()
    page.wait_for_timeout(1200)
    page.screenshot(path=out / "stream-2b-half-ready-tab.png")
    page.get_by_role("button", name="Notation", exact=True).click()
    page.wait_for_timeout(1200)

    # Scroll inside the score, then sample for blank frames and for the first visible bar
    # moving while partials keep arriving.
    page.evaluate(f"{SCROLLER}.scrollTop = 400")
    page.wait_for_timeout(200)
    blanks, samples, series = 0, 0, []
    while ready_text():
        n = page.evaluate(VISIBLE_SVGS)
        samples += 1
        blanks += n <= 0
        series.append((round(time.time() - t0, 1), page.evaluate(f"{SCROLLER}.scrollTop"), page.evaluate(f"{SCROLLER}.scrollHeight")))
        page.wait_for_timeout(100)
        if time.time() - t0 > 90:
            raise SystemExit("job did not finish")
    expect(page.get_by_role("heading", name="What was analyzed")).to_be_visible(timeout=10_000)
    page.wait_for_timeout(800)
    st = page.evaluate(f"{SCROLLER}.scrollTop")
    print(f"completed after {time.time() - t0:.1f}s; scrollTop after final swap = {st}")
    page.screenshot(path=out / "stream-3-completed.png")
    print(f"samples={samples} blank_frames={blanks}")
    print("scroll (t, scrollTop, scrollHeight):", [x for i, x in enumerate(series) if i == 0 or x[1:] != series[i - 1][1:]])
    print(f"focus posts: {focus}")
    print(f"console errors: {errors[:5]}")
    browser.close()
