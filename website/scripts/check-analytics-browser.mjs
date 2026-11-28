// Run against the built artifact. Every HTTP(S) request is intercepted locally.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const dist = fileURLToPath(new URL('../dist/', import.meta.url));
const site = 'https://uncscode.github.io';
const base = '/particula/';
const study = 'studies/tutorials/first_cpu_workflow/';
const mime = { '.js': 'text/javascript', '.css': 'text/css', '.html': 'text/html',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.wasm': 'application/wasm' };
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE || undefined,
  args: ['--disable-background-networking'],
});
try {
  const context = await browser.newContext({ serviceWorkers: 'block' });
  const page = await context.newPage();
  const tags = [];
  const hits = [];
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await context.route('**/*', async route => {
    const url = new URL(route.request().url());
    if (url.host === 'www.googletagmanager.com' && url.pathname === '/gtag/js') {
      tags.push(url.searchParams.get('id'));
      return route.fulfill({ contentType: 'text/javascript', body: process.env.GA4_TAG_FILE
        ? await readFile(process.env.GA4_TAG_FILE) : '/* intercepted */' });
    }
    if (url.pathname.endsWith('/collect')) {
      const batch = (route.request().postData() || '').split('\n');
      for (const item of batch) {
        const fields = new URLSearchParams(url.search);
        for (const [k, v] of new URLSearchParams(item)) fields.set(k, v);
        hits.push(fields);
      }
      return route.fulfill({ status: 204 });
    }
    if (['uncscode.github.io', 'preview.test'].includes(url.host) && url.pathname.startsWith(base)) {
      const rel = decodeURIComponent(url.pathname.slice(base.length));
      const path = resolve(dist, rel + (url.pathname.endsWith('/') ? 'index.html' : ''));
      assert.ok(path.startsWith(resolve(dist) + sep));
      try {
        return await route.fulfill({ body: await readFile(path),
          contentType: mime[extname(path)] || 'application/octet-stream' });
      } catch { return route.fulfill({ status: 404 }); }
    }
    return route.abort();
  });
  await context.addInitScript(() => {
    Object.defineProperty(navigator, 'share', { configurable: true, writable: true, value: undefined });
    Object.defineProperty(navigator, 'clipboard', { configurable: true,
      value: { writeText: async url => { window.copiedURL = url; } } });
  });
  if (process.argv.includes('--disabled')) {
    await context.addInitScript(() => { localStorage.setItem('particula.analytics.consent', 'allow'); });
    await page.goto(site + base + study);
    await page.getByRole('button', { name: 'Share this page' }).click();
    assert.equal(await page.locator('#analytics-settings').count(), 0);
    assert.equal(tags.length, 0);
    assert.deepEqual(hits, []);
    console.log('Disabled build shared a link and made zero analytics requests.');
  } else {
    await verifyConfigured();
  }

  async function verifyConfigured() {
    const share = page.getByRole('button', { name: 'Share this page' });
    const choice = page.getByRole('region', { name: 'Analytics preferences' });
    const actions = () => page.evaluate(() => (document.querySelector('iframe[hidden]')?.contentWindow.dataLayer || [])
      .filter(item => item[0] === 'event').map(item => [item[1], item[2]]));
    await page.goto('https://preview.test' + base);
    await share.waitFor();
    assert.equal(await choice.isVisible(), false);
    assert.equal(tags.length, 0);
    await page.goto(site + base + study + '?q=PRIVATE#python-source');
    await choice.waitFor();
    assert.equal(tags.length, 0);
    await page.getByRole('button', { name: 'Decline', exact: true }).click();
    await share.click();
    assert.equal(await page.evaluate(() => window.copiedURL), site + base + study + '#python-source');
    assert.deepEqual(await actions(), []);
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    await page.getByRole('button', { name: 'Analytics preferences' }).click();
    await page.getByRole('button', { name: 'Allow analytics' }).click();
    await page.waitForFunction(() => document.querySelector('iframe[hidden]')?.contentWindow.dataLayer?.some(v => v[0] === 'config'));
    await share.click();
    await page.evaluate(() => { navigator.share = async () => {}; });
    await share.click();
    await page.evaluate(() => { navigator.share = async () => { throw new DOMException('', 'AbortError'); }; });
    await share.click();
    await page.evaluate(() => {
      navigator.share = undefined;
      navigator.clipboard.writeText = async () => { throw new DOMException('', 'NotAllowedError'); };
    });
    await share.click();
    await page.locator('a[download][data-example-format="py"]').first().focus();
    await page.keyboard.press('Enter');
    const events = await actions();
    assert.deepEqual(events.map(([name]) => name), ['share', 'share', 'example_download']);
    assert.deepEqual(events.slice(0, 2).map(([, data]) => data.method), ['copy_link', 'native_share']);
    assert.equal(events[2][1].file_name, 'first-cpu-workflow.py');
    const config = await page.evaluate(() => document.querySelector('iframe[hidden]').contentWindow.dataLayer.find(v => v[0] === 'config')[2]);
    assert.equal(config.page_location, site + base + study);
    async function waitForHit(name, path) {
      const until = Date.now() + 15000;
      while (Date.now() < until) {
        const hit = hits.find(hit => hit.get('en') === name && hit.get('dl') === site + base + path);
        if (hit) return hit;
        await new Promise(resolve => setTimeout(resolve, 100));
      }
      throw new Error('Missing intercepted ' + name + ' on ' + path);
    }
    const bundle = 'studies/literature/evaporation-and-uptake/pendant-drop/pendant_drop_evaporation/';
    if (process.env.GA4_TAG_FILE) {
      await waitForHit('example_download', study);
      assert.equal(hits.filter(h => h.get('en') === 'page_view').length, 1);
      assert.equal(hits.filter(h => h.get('en') === 'share').length, 2);
    }
    await page.goto(site + base + bundle, { referer: site + base + study + '?q=PRIVATE' });
    await page.locator('a[download][data-example-format="zip"]').first().click();
    assert.equal((await actions()).at(-1)[1].file_extension, 'zip');
    if (process.env.GA4_TAG_FILE) {
      const first = await waitForHit('page_view', study);
      const next = await waitForHit('example_download', bundle);
      assert.equal(next.get('dr'), site + base + study);
      for (const key of ['cid', 'sid', 'tid']) {
        assert.ok(first.get(key));
        assert.equal(next.get(key), first.get(key), key + ' continuity');
      }
      assert.ok(hits.every(h => [...h.values()].every(v => !v.includes('PRIVATE'))));
    }
    // Typing a catalog query updates the top-level URL without a navigation.
    // Flush a subsequent share so the check observes the tag's actual output.
    const catalog = 'studies/scripts/';
    await page.goto(site + base + catalog);
    await page.getByRole('searchbox', { name: 'Find a script' }).fill('PRIVATE_CATALOG');
    await page.waitForFunction(() => new URL(location.href).searchParams.get('q') === 'PRIVATE_CATALOG');
    await share.click();
    assert.equal(await page.evaluate(() => window.copiedURL), site + base + catalog);
    if (process.env.GA4_TAG_FILE) {
      await waitForHit('share', catalog);
      assert.equal(hits.filter(h => h.get('en') === 'page_view' &&
        h.get('dl') === site + base + catalog).length, 1);
      assert.ok(hits.every(h => [...h.values()].every(v => !v.includes('PRIVATE'))));
    }
    for (const width of [360, 1280]) {
      await page.setViewportSize({ width, height: 800 });
      for (const path of ['', 'guide/getting-started/first-simulation/', study, 'api/']) {
        const before = tags.length;
        await page.goto(site + base + path);
        await share.waitFor();
        const rect = await share.boundingBox();
        assert.ok(rect && rect.x >= 0 && rect.x + rect.width <= width);
        assert.equal(await page.evaluate(() => document.querySelector('iframe[hidden]').contentWindow.dataLayer.filter(x => x[0] === 'config').length), 1);
        assert.equal(tags.length, before + 1);
      }
    }
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    await page.getByRole('button', { name: 'Analytics preferences' }).click();
    await page.getByRole('button', { name: 'Decline', exact: true }).click();
    const beforeReload = tags.length;
    assert.equal(await page.locator('iframe[title="Documentation analytics"]').count(), 0);
    await page.reload();
    await share.click();
    assert.deepEqual(await actions(), []);
    assert.equal(tags.length, beforeReload);
    assert.deepEqual(errors, []);
    console.log('Verified desktop/mobile layouts, opt-in, shares, downloads and one tag per page.');
    if (process.env.GA4_TAG_FILE) console.log('Verified Google tag payloads with all collection requests intercepted.');
  }
} finally {
  await browser.close();
}
