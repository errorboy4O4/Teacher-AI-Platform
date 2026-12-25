"""Exercise the production bundle in Chrome, without a model key or live requests."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def check_sample(page, index):
    page.locator(".sample-cards button").nth(index).click()
    panel = page.get_by_role("tabpanel")
    expect(panel).to_be_visible()
    for name in ["Lessons", "Activities", "Learning gaps", "Assessment", "Weak claims", "Run record"]:
        tab = page.get_by_role("tab", name=name, exact=True)
        tab.click()
        expect(panel).to_have_accessible_name(name)
        if name in ("Activities", "Learning gaps"):
            panel.locator("summary").first.click()
            expect(panel.locator("details[open] p").first).to_be_visible()
        if name == "Lessons":
            expect(panel.get_by_text("Homework", exact=True)).to_be_visible()
            select = panel.locator("select")
            select.select_option(index=1)
            expect(select).to_have_value("2")
            label = panel.locator(".field label")
            assert label.bounding_box()["height"] < 40, "the Period label wraps"
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
    page.keyboard.press("ArrowRight")
    expect(page.get_by_role("tab", name="Lesson plan")).to_be_focused()
    page.keyboard.press("End")
    expect(page.get_by_role("tab", name="Run record")).to_be_focused()
    page.keyboard.press("Home")
    expect(panel).to_have_accessible_name("Lesson plan")


def check_retry(page):
    chapter = {"name": "test.txt", "mimeType": "text/plain", "buffer": b"Lesson"}
    picker = page.locator("input[type=file]")
    page.route("**/api/demo/read", lambda route: route.fulfill(
        status=413, json={"error": "Payload Too Large"}))
    picker.set_input_files(chapter)
    expect(page.get_by_text("The host refused", exact=False)).to_be_visible()
    page.unroute("**/api/demo/read")
    page.route("**/api/demo/read", lambda route: route.fulfill(json={
        "document": {"filename": "test.txt", "words": 1, "sections": 1, "tables": 0},
        "steps": [{"id": "understand"}], "token": "checkpoint", "requests": 1,
    }))
    sent = []

    def step(route):
        sent.append(route.request.post_data_json["token"])
        if len(sent) == 1:
            route.fulfill(status=429, headers={"Retry-After": "2"}, json={
                "error": {"message": "Please wait", "retry": True, "code": "rate_limited"}})
        else:
            route.fulfill(status=504, json={"error": {"code": "timeout"}})

    page.route("**/api/demo/step", step)
    picker.set_input_files({**chapter, "name": "retry.txt"})
    page.get_by_role("button", name="Generate the package").click()
    expect(page.get_by_role("button", name="Retry in", exact=False)).to_be_disabled()
    page.get_by_role("button", name="Retry this step").click()
    expect(page.get_by_text("The host stopped", exact=False)).to_be_visible()
    assert sent == ["checkpoint", "checkpoint"]
    page.unroute("**/api/demo/step")
    page.route("**/api/demo/step", lambda route: route.fulfill(
        status=429, headers={"Retry-After": "61320"}, json={
            "error": {"message": "Quota used up", "retry": True, "code": "quota_exhausted"}}))
    page.get_by_role("button", name="Retry this step").click()
    expect(page.get_by_role("button", name="Retry in 17 h 2 min")).to_be_disabled()


with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory="dist")) as server:
    Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for width in (390, 1280):
            page = browser.new_page(viewport={"width": width, "height": 850}, reduced_motion="reduce")
            page.set_default_timeout(6000)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("**/api/health", lambda route: route.fulfill(json={
                "mode": "mock", "limits": {"formats": [".txt"], "words": 2000,
                "upload_mb": 2, "periods": 6, "runs_per_day": 1}}))
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.evaluate("document.fonts.ready")
            for index in range(2):
                check_sample(page, index)
            check_retry(page)
            assert not errors, errors
            page.close()
            print(f"Workbook passed at {width}px")
        browser.close()
    server.shutdown()
