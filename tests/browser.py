"""Run against ./run in a disposable BATON_HOME, never against a working library."""

import hashlib
import os
import shutil
from pathlib import Path
from zipfile import ZipFile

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
    owner = page.get_by_label("Owner key")
    owner.fill("invalid")
    click("Connect")
    expect(page.get_by_role("alert")).to_contain_text("owner key")
    owner.press_sequentially("x")
    expect(page.get_by_role("alert")).to_have_count(0)
    expect(owner).to_be_focused()
    owner.fill((root / "owner").read_text().strip())
    click("Connect")
    page.get_by_label("Project name").fill("Chromatic study")
    page.get_by_label("Canvas").select_option(label="854×480")
    click("Create project")
    click("Try synthetic clip")
    frame = page.get_by_label("Frame", exact=True)
    expect(frame).to_be_visible(timeout=20000)
    monitor = page.locator("#monitor")
    expect(monitor).to_have_accessible_name("Frame 0")
    project_url = base + "/api/v1/projects/" + page.url.split("#")[1]
    Image.new("RGB", (100, 80), "tan").save(root / "swatch.png")
    page.locator("canvas").first.drop({"files": root / "swatch.png"})
    expect(page.get_by_role("button", name="Import 1")).to_be_enabled()
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_have_count(0)
    assert not page.request.get(project_url).json()["assets"]
    click("Look Bible")
    click("Import")
    expect(page.get_by_label("Import as")).to_have_value("video")
    expect(page.get_by_role("button", name="Import 0")).to_be_disabled()
    page.keyboard.press("Escape")
    click("Import reference")
    expect(page.get_by_role("button", name="Close", exact=True)).to_be_focused()
    expect(page.get_by_label("Import as")).to_have_value("reference")
    page.locator("input[type=file]").set_input_files(root / "swatch.png")
    expect(page.get_by_role("button", name="Import 1")).to_be_enabled()
    page.keyboard.press("Escape")
    expect(page.get_by_role("button", name="Import reference")).to_be_focused()
    click("Import reference")
    page.locator("input[type=file]").set_input_files(root / "swatch.png")
    click("Import 1")
    click("Pin")
    page.get_by_label("Visual intent").fill("Warm light")
    page.get_by_label("Preserve").fill("Faces")
    with page.expect_response(lambda r: "/look-bibles" in r.url) as pinned:
        click("Pin revision")
    assert pinned.value.ok
    (look,) = page.request.get(project_url).json()["looks"]
    assert (look["intent"], look["preserve"]) == ("Warm light", "Faces")
    assert [ref["role"] for ref in look["references"]] == ["overall"]
    click("Note")
    click("+1")
    expect(frame).to_have_value("1")
    click("Play")
    page.wait_for_function("document.querySelector('video')?.currentTime > 0.1")
    click("Pause")
    frame.press("Control+a")
    frame.press("Backspace")
    expect(frame).to_have_value("")
    frame.press("3")
    page.get_by_label("Operation").select_option("localized_edit")
    click("Rectangle")
    expect(monitor).to_have_accessible_name("Frame 3")
    rect = monitor.bounding_box()
    page.mouse.move(rect["x"] + rect["width"] * 0.3, rect["y"] + rect["height"] * 0.3)
    page.mouse.down()
    page.mouse.move(rect["x"] + rect["width"] * 0.6, rect["y"] + rect["height"] * 0.6, steps=6)
    page.mouse.up()
    page.get_by_label("Revision note").fill("Repair sign")
    page.get_by_role("button", name="Save note", exact=False).click()
    expect(monitor).to_have_attribute("data-layers", "2")
    saved = page.request.get(project_url).json()
    (anchor,) = saved["notes"][saved["shots"][0]["note"]]["anchors"]
    assert anchor["frame"] == 3 and len(anchor["points"]) == 4
    expect(page.get_by_role("button", name="Accept matte")).to_be_disabled()
    click("Clear anchor")
    page.get_by_label("Operation").select_option("deterministic")
    page.get_by_label("Revision note").fill("Lift shadows")
    exposure = page.get_by_label("Exposure", exact=True)
    exposure.press("ArrowRight")
    expect(exposure).to_have_value("0.01")
    for w, h in [(390, 844), (1280, 720), (1440, 900)]:
        previous_width = monitor.bounding_box()["width"]
        page.set_viewport_size(dict(width=w, height=h))
        page.wait_for_function(
            """([w, previous]) => {
                const r = document.querySelector('#monitor').getBoundingClientRect();
                return r.width !== previous && r.width > w/2 && r.right <= w && r.height > 100 &&
                    (w > 780 ? r.width < w - 260 : r.width > w - 30)
            }""",
            arg=[w, previous_width],
        )
        print(browser.browser_type.name, browser.version, w, monitor.bounding_box())
        assert page.evaluate("document.body.scrollWidth<=innerWidth")
        page.screenshot(path=str(root / f"{browser.browser_type.name}-{w}.png"), full_page=True)
        if w == 390:
            review = page.get_by_role("button", name="Review", exact=True)
            review.press("Tab")
            note = page.get_by_label("Revision note")
            expect(note).to_be_focused()
            expect(note).to_be_visible()
            expect(note).to_be_in_viewport()
            note.press("Shift+Tab")
            expect(review).to_be_focused()
    page.get_by_role("button", name="Save note", exact=False).click()
    with page.expect_response(lambda r: "/plans?" in r.url) as plan:
        click("Review plan")
    assert plan.value.ok, plan.value.text()
    with page.expect_response(lambda r: "/authorizations" in r.url) as authorized:
        click("Run previews")
    assert authorized.value.ok
    page.reload()
    click("Review")
    expect(page.get_by_role("button", name="Accept preview")).to_be_visible(timeout=20000)
    click("Wipe")
    expect(monitor).to_have_attribute("data-mode", "Wipe")
    expect(monitor).to_have_attribute("data-layers", "2")
    click("Accept preview")
    click("Finish accepted · 1")
    click("Render final candidates")
    expect(page.get_by_role("button", name="Accept final")).to_be_visible(timeout=20000)
    click("Accept final")
    click("Export")
    click("Build package")
    download = page.get_by_role("button", name="Download ZIP")
    expect(download).to_be_visible(timeout=25000)
    with page.expect_download() as package:
        download.click()
    with ZipFile(package.value.path()) as archive:
        sums = archive.read("checksums.sha256").decode().splitlines()
        assert any(line.endswith("  manifest.json") for line in sums)
        for line in sums:
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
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
        flags = ["--enable-unsafe-swiftshader"] if name == "chromium" else []
        if name == "firefox":
            executable = env.get("FIREFOX_BIN", executable)
        browser = driver.launch(
            executable_path=executable,
            env=env,
            args=flags,
            headless=name != "firefox" or not env.get("WAYLAND_DISPLAY"),
        )
        try:
            walkthrough(browser)
        finally:
            browser.close()
