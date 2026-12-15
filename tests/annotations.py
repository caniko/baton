"""Use a disposable local workspace. Exercise real canvas coordinates and cut correction."""

import os
import shutil
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

root = Path(os.environ["BATON_HOME"])
base = "http://127.0.0.1:" + os.getenv("BATON_PORT", "8765")


def inspect(browser, dpr, zoom, side):
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=dpr)
    page.set_default_timeout(12000)

    def click(label):
        page.get_by_role("button", name=label, exact=True).click()

    page.goto(base)
    page.get_by_label("Owner key").fill((root / "owner").read_text().strip())
    click("Connect")
    page.get_by_label("Project name").fill("Flash and cut")
    page.get_by_label("Canvas").select_option(label="1080×1080")
    click("Create project")
    click("Import media")
    page.get_by_label("Import as").select_option("sequence")
    files = []
    for i, br in enumerate([0, 255, 0, 0, 255, 255]):
        file = root / f"cut_{i:03}.png"
        Image.new("RGB", (100, 150), (br,) * 3).save(file)
        files.append(file)
    page.locator("input[type=file]").set_input_files(files)
    page.get_by_label("PNG rate").select_option("24")
    click("Import 6")
    page.get_by_label("Operation").select_option("localized_edit")
    page.get_by_label("Revision note").fill("Repair region")
    page.get_by_label("Frame", exact=True).fill("3")
    layer = page.locator("canvas")
    expect(layer).to_have_css("pointer-events", "auto")
    layer.click(position={"x": 4, "y": 40})
    expect(page.get_by_text("Start inside the picture, not the bars.")).to_be_visible()
    page.get_by_title("Next frame").click()
    page.get_by_alt_text("Frame 4", exact=True).wait_for()
    page.get_by_title("Previous frame").click()
    page.get_by_alt_text("Frame 3", exact=True).wait_for()
    expect(page.get_by_role("alert")).to_have_count(0)
    # Clearing the alert resizes the stage before ResizeObserver updates the canvas.
    rect = page.locator(".stage").bounding_box()
    page.set_viewport_size({"width": 1440, "height": 900 + side - round(rect["height"])})
    if zoom == 2:
        click("2×")
    page.wait_for_function(
        "n=>Math.round(document.querySelector('canvas').getBoundingClientRect().width)===n",
        arg=side * zoom,
    )
    rect = layer.bounding_box()
    vertices = [(0.375, 0.25), (0.625, 0.25), (0.625, 0.375), (0.375, 0.375)]
    for i, (x, y) in enumerate(vertices):
        page.mouse.move(rect["x"] + rect["width"] * x, rect["y"] + rect["height"] * y)
        if i == 0:
            page.mouse.down()
    page.mouse.up()
    expect(page.get_by_text("1 anchors", exact=False)).to_be_visible()
    page.get_by_role("button", name="Save note", exact=False).click()
    page.get_by_alt_text("Authored matte and expanded support").wait_for()
    url = base + "/api/v1/projects/" + page.url.split("#")[1]
    project = page.request.get(url).json()
    (shot,) = project["shots"]
    (anchor,) = project["notes"][shot["note"]]["anchors"]
    assert anchor["frame"] == 3 and [(p["x"], p["y"]) for p in anchor["points"]] == vertices, (
        rect,
        anchor,
    )
    (mask,) = project["masks"].values()
    key = mask["anchors"]["3"]["effective"]
    page.screenshot(path=root / f"lasso-{dpr}-{zoom}.png")
    click("Trim / cuts")
    checks = page.get_by_role("dialog").get_by_role("checkbox")
    expect(checks).to_have_count(3)
    for index in (0, 1):
        checks.nth(index).uncheck()
    page.screenshot(path=root / f"cuts-{dpr}-{zoom}.png")
    click("Confirm cuts")
    expect(page.locator(".cell")).to_have_count(2)
    edited = page.request.get(url).json()
    assert [(s["start"], s["end"], s["note"]) for s in edited["shots"]] == [
        (0, 4, None),
        (4, 6, None),
    ]
    assert all(s["revision"] != shot["revision"] for s in edited["shots"])
    print(
        "G07/G09",
        browser.version,
        "DPR",
        dpr,
        "zoom",
        zoom,
        "raster",
        rect,
        "frame 3",
        vertices,
        "mask",
        key,
        "confirmed only cut 4; note retired",
    )
    page.close()
    return key


with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
    try:
        assert inspect(browser, 1, 1, 400) == inspect(browser, 2, 2, 480)
    finally:
        browser.close()
