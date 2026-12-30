"""Browser tests served under the actual project prefix with network disabled after installation."""
import threading, tempfile, shutil
from functools import partial
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from playwright.sync_api import sync_playwright

with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
    shutil.copytree('docs',Path(folder)/'zero')
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=folder))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    root=f'http://127.0.0.1:{server.server_port}/zero/'
    browser=p.chromium.launch(executable_path=shutil.which('google-chrome'))
    page=browser.new_page()
    page.set_default_timeout(12000)
    errors=[]
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('request',lambda req: errors.append(req.url) if not req.url.startswith(root) else None)
    page.goto(root)
    page.wait_for_function("document.querySelector('#status').textContent.includes('Offline library ready')")
    page.context.set_offline(True)
    page.reload()
    page.locator('#prompt').fill('Tell me about the letter')
    page.locator('#send').click()
    assert 'I wrote to Maud' in page.locator('#messages').inner_text()
    page.reload()
    page.get_by_text('Tell me about the letter',exact=True).wait_for()
    page.locator('[data-mode=compose]').click()
    page.locator('#tips button').first.click()
    assert len(page.locator('article').last.inner_text().splitlines())>=3
    page.locator('#branch').select_option(index=1)
    page.locator('[data-mode=books]').click()
    assert 'Life is a dream' in page.locator('#messages').inner_text()
    page.set_viewport_size(dict(width=375,height=812))
    page.locator('#ages button').nth(2).click()
    assert page.locator('#people button').count()==4
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.locator('footer a').click()
    page.wait_for_function("document.querySelector('#statusText').textContent.includes('awake')")
    assert not errors,errors
    print('Offline chat, history, verse, switching, mobile and classic WASM passed')
    browser.close()
    server.shutdown()
