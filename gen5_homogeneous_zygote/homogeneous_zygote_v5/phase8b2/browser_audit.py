"""Local browser checks only. No resource is fetched from the network."""
from playwright.sync_api import sync_playwright
from protocol import *
def check(out=None):
    with sync_playwright() as pw:
        b=pw.chromium.launch(args=['--disable-dev-shm-usage'])
        page=b.new_page(viewport=dict(width=1420,height=1040))
        page.set_default_timeout(12000)
        errors=[];urls=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:urls.append(r.url))
        page.goto((OUT/'MICROSCOPE.html').as_uri())
        page.wait_for_selector('body[data-loaded=yes]')
        if out: page.screenshot(path=str(out/'lens.png'))
        tape=np.fromfile(OUT/'frames.bin',MICRO).reshape(-1,T)
        rows=json.loads((OUT/'primary.json').read_text())['picks']
        assert page.locator("#choice option").count()==len(rows)
        for j,(name,idx) in enumerate(sorted(rows.items(),key=lambda x:x[1])):
            page.select_option('#choice',label=name)
            page.evaluate('() => {document.querySelector("#time").value=767;draw()}')
            assert page.locator('#stats strong').nth(0).inner_text().replace(',','')==str(tape[j,-1]['e'])
        page.click('#random')
        assert page.locator('#choice').input_value()=='solo/Random-DNA'
        assert int(page.locator('#stats strong').nth(1).inner_text())>=2
        page.click('#play')
        page.wait_for_function('playing===true')
        page.click('#play')
        for i in range(1,4):
            page.locator('nav button').nth(i).click()
            if i==1:
                page.select_option('#morph',label='pvp / Random-DNA')
                if out:page.screenshot(path=str(out/'evidence.png'))
            if i==2:
                assert page.locator('#tests tbody tr').count()==29
                page.click('#filter')
                assert page.locator('#tests tbody tr').count()==16
            if i==3:assert page.locator('#color tbody tr').count()==6
        page.set_viewport_size(dict(width=390,height=850))
        widths=[]
        for i in range(4):
            page.locator('nav button').nth(i).click()
            widths.append(page.evaluate('document.documentElement.scrollWidth'))
        b.close()
        assert not errors and all(u.startswith('file:') for u in urls),[errors,urls]
        print('browser',len(rows),'frames checked. mobile widths',widths)
        assert max(widths)<=390,widths
if __name__=='__main__':check(Path(sys.argv[1]) if len(sys.argv)>1 else None)
