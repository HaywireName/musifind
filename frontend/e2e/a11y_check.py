"""Run axe-core accessibility checks and a keyboard-only walk-through on the live UI.
Usage: python e2e/a11y_check.py BASE_URL AUDIO_FILE"""
import json, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

base, audio = sys.argv[1], sys.argv[2]
AXE = (Path(__file__).parent.parent / "node_modules/axe-core/axe.min.js").read_text()

def axe(page, label):
    page.add_script_tag(content=AXE)
    res = page.evaluate("async () => (await axe.run(document, {resultTypes: ['violations']})).violations.map(v => ({id: v.id, impact: v.impact, n: v.nodes.length, help: v.help}))")
    print(f"[{label}] axe violations: {json.dumps(res)}")

with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1280, "height": 860})
    pg.goto(base)
    axe(pg, "landing")
    # Keyboard: Tab to the upload zone and confirm it is focusable with a visible outline.
    pg.keyboard.press("Tab"); pg.keyboard.press("Tab")
    focused = pg.evaluate("document.activeElement.getAttribute('aria-label')")
    outline = pg.evaluate("getComputedStyle(document.activeElement).outlineStyle")
    print("[keyboard] focused:", focused, "| outline:", outline)
    pg.locator("input[type=file]").set_input_files(audio)
    pg.get_by_role("button", name="Guitar").wait_for()
    pg.wait_for_timeout(1500)
    axe(pg, "picker")
    # Keyboard select Piano.
    pg.get_by_role("button", name="Guitar").focus()
    pg.keyboard.press("Tab")
    print("[keyboard] after Tab from Guitar:", pg.evaluate("document.activeElement.textContent"))
    pg.keyboard.press("Enter")
    pg.get_by_role("heading", name="Piano score").or_(pg.get_by_role("heading", name="We couldn't produce a reliable score")).wait_for(timeout=900_000)
    pg.wait_for_timeout(2000)
    axe(pg, "score")
    b.close()
