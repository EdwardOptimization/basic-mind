"""Read browser text and compare the viewer with the raw after-receipt bytes."""

from playwright.sync_api import sync_playwright
from lab import *
import base64, struct, zlib, tempfile


def extract(path):
    html = path.read_text()
    return json.loads(html.split("const SHOW=", 1)[1].split(", F=", 1)[0])["items"]


def test(path, out):
    demo = extract(path)
    with sync_playwright() as screen:
        browser = screen.chromium.launch(headless=True)
        for w, h in [(1300, 1050), (390, 844), (320, 800)]:
            page = browser.new_page(viewport={"width": w, "height": h})
            issues = []
            page.on("pageerror", lambda exc: issues.append(str(exc)))
            page.on("request", lambda req: issues.append(req.url) if req.url.startswith("http") else None)
            page.goto(path.as_uri())
            page.wait_for_selector("#actions tr", timeout=6000)
            count = 0
            for j in range(len(demo) if w == 1300 else min(3, len(demo))):
                b = zlib.decompress(base64.b64decode(demo[j]["z"]))
                assert hashlib.sha256(b).hexdigest() == demo[j]["sha"]
                if j:
                    page.select_option("#sample", str(j))
                    page.wait_for_function(
                        'expected=>document.getElementById("source").textContent===expected',
                        arg=demo[j]["note"],
                    )
                    page.wait_for_function(
                        'async digest=>{let hex=[...new Uint8Array(await crypto.subtle.digest("SHA-256",d.buffer))].map(i=>i.toString(16).padStart(2,"0")).join("");return hex===digest}',
                        arg=demo[j]["sha"],
                    )
                a = np.frombuffer(b, dtype="u1").reshape(-1, 2296)
                f = a[:, :256].copy().view("i4")
                s = a[:, 256:]
                assert len(f) == page.evaluate("n")
                if j == 0:
                    page.screenshot(path=str(out / f"micro{w}.png"), full_page=True)
                    page.select_option("#event", "分裂")
                    if page.locator("#jump").is_enabled():
                        page.click("#jump")
                    page.click("#first")
                    assert page.locator(".live").count() == 1
                    page.click("#next")
                    assert page.evaluate("t") == 1
                    page.click("#prev")
                    page.click("#finish")
                    assert page.evaluate("t") == np.count_nonzero(f[:, 0]) - 1
                for i in set(
                    [
                        0,
                        1,
                        len(f) // 3,
                        len(f) - 1,
                        int(np.argmax(s[:, 16])),
                        int(np.argmax(f[:, J["reads"]])),
                    ]
                ):
                    displayed = page.evaluate(
                        """idx=>{selected=0;go(idx);return [document.querySelectorAll('.live').length,
                       document.querySelector('#stats strong').innerText,document.querySelector('#title').innerText,
                       [...document.querySelectorAll('tbody tr')].map(row=>[...row.querySelectorAll('td')].map(x=>x.innerText)),
                       document.body.scrollWidth>window.innerWidth,document.querySelector('#error').hidden]}""",
                        i,
                    )
                    cc, energy, cell, rows, scroll, ok = displayed
                    assert (
                        cc == int(s[i, 16])
                        and abs(float(energy.replace(",", "")) - struct.unpack_from("<i", s[i])[0] / 60)
                        < 0.0051
                    )
                    ident = int(f[i, J["active"]]) or int(s[i, 17])
                    z = s[i, 280 + (ident - 1) * 40 : 280 + ident * 40]
                    assert cell == f"细胞 #{ident} · 触面 {z[30]}"
                    for b0, row in enumerate(rows):
                        assert int(row[0].split()[0]) == b0
                        assert int(row[1]) == z.view("i1")[b0]
                        assert int(row[2]) == z[b0 + 6]
                        assert row[3] == (str(z[b0 + 12]) if z[b0 + 18] else "—")
                        assert int(row[4]) == z[b0 + 18] and int(row[5]) == z[b0 + 24]
                    assert not scroll and ok, (i, w)
                    count += 1
            with tempfile.TemporaryDirectory() as name:
                good = Path(name) / "offline.bin"
                bad = Path(name) / "bad.bin"
                good.write_bytes(b)
                bad.write_bytes(b[:53])
                page.locator("#file").set_input_files(str(good))
                page.wait_for_function('document.querySelector("#source").innerText==="offline.bin"')
                page.locator("#file").set_input_files(str(bad))
                page.wait_for_selector("#error:not([hidden])")
            assert not issues, issues
            print("width", w, "frames checked", count, "failures", len(issues))
            page.close()
        browser.close()


if __name__ == "__main__":
    test(*map(Path, sys.argv[1:]))
