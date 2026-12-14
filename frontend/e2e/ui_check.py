"""Drive the real UI in headless Chrome: upload, pick each instrument, wait for the score,
toggle guitar Tab, and save screenshots at desktop and mobile sizes.

Usage: python e2e/ui_check.py BASE_URL AUDIO_FILE OUT_DIR [instrument ...]
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

base, audio, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
instruments = sys.argv[4:] or ["guitar", "piano", "drums"]
out.mkdir(parents=True, exist_ok=True)
TIMEOUT = int(float(__import__("os").environ.get("UI_TIMEOUT_S", "900")) * 1000)

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    for label, vp in (("desktop", {"width": 1366, "height": 900}), ("mobile", {"width": 390, "height": 844})):
        page = browser.new_page(viewport=vp)
        errors = []
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(base)
        h1 = page.locator("h1")
        expect(h1).to_have_text("MusiFind")
        box = h1.bounding_box()
        print(f"[{label}] h1 center y = {(box['y'] + box['height'] / 2) / vp['height']:.2f} of viewport, "
              f"center x = {(box['x'] + box['width'] / 2) / vp['width']:.2f}")
        page.screenshot(path=out / f"{label}-1-landing.png")
        page.locator("input[type=file]").set_input_files(audio)
        expect(page.get_by_role("button", name="Guitar")).to_be_visible(timeout=120_000)
        for name in ("Guitar", "Piano", "Drums"):
            expect(page.get_by_role("button", name=name)).to_be_visible()
        page.screenshot(path=out / f"{label}-2-picker.png")
        for inst in instruments:
            t0 = time.time()
            page.get_by_role("button", name=inst.capitalize()).click()
            ok = page.get_by_role("heading", name=f"{inst.capitalize()} score")
            fail = page.get_by_role("heading", name="We couldn't produce a reliable score")
            if label == "desktop":
                page.wait_for_timeout(1500)
                page.screenshot(path=out / f"{label}-3-{inst}-processing.png")
            expect(ok.or_(fail)).to_be_visible(timeout=TIMEOUT)
            if fail.is_visible():
                print(f"[{label}] {inst}: FAILED in {time.time() - t0:.1f}s:", page.get_by_role("alert").first.inner_text())
                page.screenshot(path=out / f"{label}-4-{inst}-failed.png", full_page=True)
                continue
            page.wait_for_selector(".at-surface svg", timeout=60_000)
            page.wait_for_timeout(800)
            tab = page.get_by_role("button", name="Tab", exact=True)
            print(f"[{label}] {inst}: score in {time.time() - t0:.1f}s; tab button visible = {tab.is_visible()}")
            page.screenshot(path=out / f"{label}-4-{inst}-score.png", full_page=True)
            if inst == "guitar":
                assert tab.is_visible(), "Tab toggle missing for guitar"
                tab.click()
                page.wait_for_timeout(1500)
                page.screenshot(path=out / f"{label}-5-guitar-tab.png", full_page=True)
                page.get_by_role("button", name="Notation", exact=True).click()
                page.wait_for_timeout(800)
            else:
                assert not tab.is_visible(), f"Tab toggle should be hidden for {inst}"
        print(f"[{label}] console errors: {errors[:5]}")
        page.close()
    browser.close()
