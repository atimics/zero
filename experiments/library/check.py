"""Browser tests served under the actual project prefix with network disabled after installation."""
import subprocess, json
import threading, tempfile, shutil
from functools import partial
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from playwright.sync_api import sync_playwright, expect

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
    expect(page.locator('#status')).to_contain_text('Offline library ready',timeout=12000)
    page.context.set_offline(True)
    page.reload()
    page.locator('#prompt').fill('Tell me about the letter')
    page.locator('#send').click()
    assert 'I wrote to Maud' in page.locator('#messages').inner_text()
    page.reload()
    page.get_by_text('Tell me about the letter',exact=True).wait_for()
    page.on("dialog",lambda dialog: dialog.accept())
    cases=json.loads(Path('experiments/interior/first107.json').read_text())
    assert cases==json.loads(subprocess.check_output(['node','experiments/interior/first.mjs']))
    for case in cases:
        page.locator('#branch').select_option(index=case['branch'])
        page.locator('#listener').select_option(value=case['listener'])
        if case['branch']==0 and case['listener']=='visitor':
            page.locator('#clear').click()
        expect(page.locator('article.mine')).to_have_count(0)
        for turn in case['turns']:
            page.locator('#prompt').fill(turn['prompt'])
            page.locator('#send').click()
            expect(page.locator('article').last).to_contain_text(turn['text'] or '[Silence]')
    page.locator('article').last.locator('summary').click()
    expect(page.locator('article').last.locator('.months i')).to_have_count(240)
    page.locator('article').last.locator('input[type=range]').press('Home')
    expect(page.locator('article').last.locator('input')).to_have_attribute('aria-valuetext','Year 76 · Month 1')
    page.locator('#prompt').fill('The letter')
    page.locator('#send').click()
    page.locator('article').last.locator('summary').click()
    expect(page.locator('article').last.locator('blockquote')).to_be_visible()
    page.locator('#listener').select_option(value='visitor')
    expect(page.locator('article.mine')).to_have_count(7)
    page.locator('#branch').select_option(index=0)
    page.locator('#prompt').fill('interstellar quasar')
    page.locator('#send').click()
    expect(page.locator('article').last).to_contain_text('[Silence]')
    pages=json.loads(subprocess.check_output(['node','experiments/page/first.mjs']))
    assert pages==json.loads(Path("experiments/page/first108.json").read_text())
    page.locator('[data-mode=page]').click()
    for case in pages:
        page.locator('#branch').select_option(index=case['branch'])
        assert page.locator('#messages p').all_text_contents()==case['text'].split('\n\n')
        page.locator('#messages summary').first.click()
        expect(page.locator('#messages .months i')).to_have_count(240)
    page.set_viewport_size(dict(width=375,height=812))
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.set_viewport_size(dict(width=1280,height=720))
    page.locator('#branch').select_option(index=0)
    readings=json.loads(subprocess.check_output(['node','experiments/attention/first.mjs']))
    assert readings==json.loads(Path("experiments/attention/first109.json").read_text())
    page.locator('[data-mode=notice]').click()
    for case in readings:
        page.locator('#branch').select_option(index=case['branch'])
        assert page.locator('#messages p').all_text_contents()==case['text'].split('\n\n')
        page.locator('#messages summary').click()
        expect(page.locator('#messages details')).to_contain_text(case['object'])
        page.locator('#messages select').select_option(value='0')
        expect(page.locator('#messages')).to_contain_text('[Silence]')
    page.set_viewport_size(dict(width=375,height=812))
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.set_viewport_size(dict(width=1280,height=720))
    page.locator('#branch').select_option(index=0)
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
    expect(page.locator('#statusText')).to_contain_text('awake',timeout=12000)
    assert not errors,errors
    print('Offline chat, history, verse, switching, mobile and classic WASM passed')
    browser.close()
    server.shutdown()
