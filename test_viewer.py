"""Optional actual-browser smoke. Chromium executable via CHROMIUM env."""
from pathlib import Path
import os,json,tempfile,re
from playwright.sync_api import sync_playwright,expect


def main():
    home=Path(__file__).resolve().parent
    before=home/"demo-before"/"CARDINAL-Coverage.html"
    after=home/"demo-after"/"coverage.json"
    assert before.is_file() and after.is_file(), "Generate demo fixtures/CLI outputs first; see README"
    out=home/"viewer-validation"
    out.mkdir(exist_ok=True)
    metrics=json.loads((home/"demo-before"/"coverage.json").read_text())["metrics"]
    errors=[];network=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.environ.get("CHROMIUM","/usr/bin/chromium"),headless=True,args=["--no-sandbox"])
        page=browser.new_page(viewport={"width":1280,"height":920},accept_downloads=True)
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("request",lambda req: network.append(req.url) if req.url.startswith(("http:","https:")) else None)
        page.goto(before.as_uri())
        expect(page.locator("#unknown")).to_have_text(re.compile(r"%"))
        assert "49,36" in page.locator("#unknown").inner_text()
        assert "50,64" in page.locator("#strong").inner_text()
        assert page.locator(".zone").count()>0
        assert page.locator("canvas").evaluate("(c)=>{let d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;return d.some((v,i)=>i%4===3&&v>0)}")
        btn=page.locator(".zone").first
        btn.click();assert btn.get_attribute("aria-pressed")=="true"
        page.locator("#reset").click();assert btn.get_attribute("aria-pressed")=="false"
        page.locator("#show-unknown").uncheck();assert not page.locator("#show-unknown").is_checked()
        page.locator("#show-unknown").check()
        page.locator("#canvas").focus();page.keyboard.press("ArrowRight");page.keyboard.press("+")
        page.locator("#reset").click()
        with page.expect_download() as dl:
            page.locator("#export").click()
        download=dl.value;download.save_as(out/"capture-plan.json")
        captured=json.loads((out/"capture-plan.json").read_text())
        assert len(captured["zones"])==page.locator(".zone").count()
        page.screenshot(path=out/"desktop.png",full_page=True)
        page.locator("#open-report").set_input_files(str(after))
        expect(page.locator("#strong")).to_have_text("100 %")
        assert page.locator(".zone").count()==0
        assert page.locator("#unknown").inner_text().strip()=="0 %"
        with tempfile.TemporaryDirectory() as td:
            bad=Path(td)/"test.json";bad.write_text('{"schema":"bad"}')
            page.locator("#open-report").set_input_files(str(bad))
            expect(page.locator("#error")).to_contain_text("Отчёт не открыт")
            assert page.locator("#strong").inner_text().strip()=="100 %"
        page.reload();expect(page.locator("#strong")).to_have_text(re.compile(r"%"))
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=out/"mobile.png",full_page=True)
        assert not errors,errors
        assert not network,network
        browser.close()
    print("PASS: file:// viewer; initial metrics, canvas draw, zone, reset, filters, keyboard, export, reimport before/after, reject invalid report, mobile overflow, zero HTTP requests and page errors.")

if __name__=="__main__":
    main()
