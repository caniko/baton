"""Run against ./run in a disposable BATON_HOME, never against a working library."""

import os
import shutil
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

root = Path(os.environ["BATON_HOME"])
base = "http://127.0.0.1:" + os.getenv("BATON_PORT", "8765")


def walkthrough(browser):
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(12000)

    def click(text):
        page.get_by_role("button", name=text, exact=True).click()

    page.goto(base)
    page.get_by_label("Owner key").fill((root / "owner").read_text().strip())
    click("Connect")
    page.get_by_label("Project name").fill("Chromatic study")
    page.get_by_label("Canvas").select_option(label="854×480")
    click("Create project")
    click("Try synthetic clip")
    frame = page.get_by_label("Frame", exact=True)
    expect(frame).to_be_visible(timeout=20000)
    page.locator(".raster img").wait_for()
    click("Look Bible")
    click("Import reference")
    Image.new("RGB", (100, 80), "tan").save(root / "swatch.png")
    page.locator("input[type=file]").set_input_files(root / "swatch.png")
    click("Import 1")
    click("Pin")
    page.get_by_label("Visual intent").fill("Warm light")
    page.get_by_label("Preserve").fill("Faces")
    click("Pin revision")
    expect(page.get_by_text("Look Bible · r1")).to_be_visible()
    click("Note")
    page.get_by_title("Next frame").click()
    expect(frame).to_have_value("1")
    page.get_by_title("Play", exact=True).click()
    page.wait_for_function("document.querySelector('video')?.currentTime > 0.1")
    page.get_by_title("Pause").click()
    frame.fill("3")
    page.get_by_label("Operation").select_option("localized_edit")
    click("Lasso")
    canvas = page.locator("canvas")
    expect(canvas).to_have_css("pointer-events", "auto")
    rect = canvas.bounding_box()
    page.mouse.move(rect["x"] + rect["width"] * 0.3, rect["y"] + rect["height"] * 0.3)
    page.mouse.down()
    page.mouse.move(rect["x"] + rect["width"] * 0.6, rect["y"] + rect["height"] * 0.6, steps=6)
    page.mouse.up()
    expect(page.get_by_text("1 anchors", exact=False)).to_be_visible()
    page.get_by_label("Revision note").fill("Repair sign")
    page.get_by_role("button", name="Save note", exact=False).click()
    expect(page.get_by_role("button", name="Accept matte")).to_be_disabled()
    expect(page.get_by_alt_text("Authored matte and expanded support")).to_be_visible()
    click("Clear anchor")
    page.get_by_label("Operation").select_option("deterministic")
    page.get_by_label("Revision note").fill("Lift shadows")
    page.get_by_label("exposure").press("ArrowRight")
    for w, h in [(390, 844), (1280, 720), (1440, 900)]:
        page.set_viewport_size(dict(width=w, height=h))
        page.evaluate("document.fonts.ready")
        page.wait_for_function("Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)")
        print(
            browser.browser_type.name,
            browser.version,
            w,
            page.evaluate(
                """() => [document.body.scrollWidth,document.fonts.check('14px "IBM Plex Sans"'),document.fonts.check('13px "IBM Plex Mono"')]"""
            ),
        )
        assert page.evaluate("document.body.scrollWidth<=innerWidth")
        page.screenshot(path=str(root / f"{browser.browser_type.name}-{w}.png"), full_page=True)
    page.get_by_role("button", name="Save note", exact=False).click()
    click("Review plan")
    click("Run previews")
    page.reload()
    click("Review")
    expect(page.get_by_role("button", name="Accept preview")).to_be_visible(timeout=20000)
    click("Wipe")
    expect(page.locator(".raster img")).to_have_count(2)
    click("Accept preview")
    click("Finish accepted · 1")
    click("Render final candidates")
    expect(page.get_by_role("button", name="Accept final")).to_be_visible(timeout=20000)
    click("Accept final")
    click("Export")
    click("Build package")
    expect(page.get_by_role("link", name="ZIP")).to_be_visible(timeout=25000)
    assert not errors, errors
    print(
        browser.browser_type.name,
        "G26 deterministic path including file upload, Look Bible, exact step, playback, rectangle, incomplete matte refusal, reload, wipe and ZIP OK",
    )
    page.close()


with sync_playwright() as pw:
    for name in os.getenv("BROWSERS", "chromium,firefox").split(","):
        driver = getattr(pw, name)
        executable = shutil.which("chromium") if name == "chromium" else driver.executable_path
        env = dict(os.environ)
        if name == "firefox" and "FIREFOX_LIBS" in env:
            env["LD_LIBRARY_PATH"] = env["FIREFOX_LIBS"]
        browser = driver.launch(executable_path=executable, env=env)
        try:
            walkthrough(browser)
        finally:
            browser.close()
