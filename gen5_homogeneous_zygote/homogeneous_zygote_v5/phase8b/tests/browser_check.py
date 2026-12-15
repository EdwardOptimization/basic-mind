"""Optional visual QA using an installed Playwright Chromium. Nothing is served."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

def check(temp):
    folder=Path(__file__).resolve().parents[3]/'results/homogeneous_zygote_v5/phase8b'
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=["--no-sandbox"])
        tab=browser.new_page(viewport={"width":1380,"height":920})
        failures=[]
        tab.on("pageerror",lambda e: failures.append(str(e)))
        tab.goto((folder/'evidence.html').as_uri())
        assert tab.locator('svg').count()==2
        assert "111,897" in tab.locator("body").inner_text()
        assert "@@" not in tab.content()
        assert tab.locator('#board tr').count()==7
        assert '108' in tab.locator('#board tr').first.inner_text()
        tab.locator('#domain').select_option('H2')
        tab.get_by_role('button',name='100%',exact=True).click()
        assert '218' in tab.locator('#board tr').first.inner_text()
        tab.locator('#domain').select_option('H3')
        tab.get_by_role('button',name='25%',exact=True).click()
        assert '20' in tab.locator('#board tr').first.inner_text()
        tab.locator('#hyp').select_option('late8_minus_early8')
        assert tab.locator('#tests tr').count()==3
        tab.locator('#hyp').select_option('breaks_saved')
        assert tab.locator('#tests tr').count()==18
        for i in range(2):
            tab.locator('svg').nth(i).screenshot(path=str(temp/f"figure{i}.png"))
        assert not failures,failures
        tab.set_viewport_size(dict(width=390,height=844))
        print("document",tab.evaluate("document.documentElement.scrollWidth"),"errors",failures)
        assert tab.evaluate("document.documentElement.scrollWidth")<=390
        browser.close()

if __name__=='__main__':
    check(Path(sys.argv[1]))
