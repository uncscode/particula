// Run against the built artifact. Every HTTP(S) request is intercepted locally.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const dist = fileURLToPath(new URL('../dist/', import.meta.url));
const site = 'https://particula.science';
const base = '/';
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
    if ([site, 'https://preview.test'].includes(url.origin) && url.pathname.startsWith(base)) {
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
    // Native downloads can bypass request routing. Keep clicks observable by
    // analytics and check their destinations against the local build below.
    document.addEventListener('click', event => {
      if (event.target.closest?.('a[download]')) event.preventDefault();
    }, true);
    Object.defineProperty(navigator, 'share', { configurable: true, writable: true, value: undefined });
    Object.defineProperty(navigator, 'clipboard', { configurable: true,
      value: { writeText: async url => { window.copiedURL = url; } } });
  });
  const share = page.getByRole('button', { name: 'Share this page' });
  async function shareBothWays() {
    await page.evaluate(() => { navigator.share = undefined; });
    await share.click();
    const copied = await page.evaluate(() => window.copiedURL);
    await page.evaluate(() => { navigator.share = async ({ url }) => { window.sharedURL = url; }; });
    await share.click();
    assert.equal(await page.evaluate(() => window.sharedURL), copied);
    return copied;
  }
  const actions = () => page.evaluate(() => (document.querySelector('iframe[hidden]')?.contentWindow.dataLayer || [])
    .filter(item => item[0] === 'event').map(item => [item[1], item[2]]));

  if (process.argv.includes('--catalog')) {
    await verifyCatalogSharing('https://preview.test');
    assert.deepEqual(errors, []);
    assert.deepEqual(tags, []);
    assert.deepEqual(hits, []);
    console.log('Verified catalog filters, sharing and manual copy in Chromium.');
  } else if (process.argv.includes('--disabled')) {
    await context.addInitScript(() => { localStorage.setItem('particula.analytics.consent', 'allow'); });
    await page.goto(site + base + study);
    await page.getByRole('button', { name: 'Share this page' }).click();
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    const toggle = page.getByRole('switch', { name: 'Visit analytics' });
    assert.ok(await toggle.isVisible());
    assert.ok(await toggle.isDisabled());
    assert.equal(await page.locator('#analytics-settings label').getAttribute('title'), 'Visit analytics is off on this site.');
    assert.equal(await toggle.isChecked(), false);
    assert.equal(tags.length, 0);
    assert.deepEqual(hits, []);
    console.log('Disabled build shared a link and made zero analytics requests.');
  } else {
    await verifyConfigured();
  }

  async function verifyCatalogSharing(origin) {
    // Share the current public selections, even when the address contains private data.
    const catalogURL = origin + base + 'studies/scripts/';
    const filters = { device: 'cuda', category: 'examples', topic: 'gpu-prepared' };
    const field = name => page.locator(`study-catalog select[name="${name}"]`);
    await page.goto(catalogURL + '?utm_source=PRIVATE&q=PRIVATE_CATALOG');
    for (const [name, value] of Object.entries(filters)) await field(name).selectOption(value);
    const copied = await shareBothWays();
    assert.deepEqual([...new URL(copied).searchParams].sort(), Object.entries(filters).sort());
    // Denials offer the same sanitized link for manual copying. Cancellation stays silent.
    const prompts = [];
    const dismiss = dialog => {
      prompts.push([dialog.type(), dialog.defaultValue()]);
      return dialog.dismiss();
    };
    page.on('dialog', dismiss);
    await page.evaluate(() => {
      navigator.share = navigator.clipboard.writeText = async () => { throw new DOMException('', 'NotAllowedError'); };
    });
    await share.click();
    await page.evaluate(() => { navigator.share = undefined; });
    await share.click();
    assert.deepEqual(prompts, [['prompt', copied], ['prompt', copied]]);
    await page.evaluate(() => { navigator.share = async () => { throw new DOMException('', 'AbortError'); }; });
    await share.click();
    const shares = await actions();
    page.off('dialog', dismiss);
    assert.equal(prompts.length, 2);
    assert.equal(shares.length, origin === site ? 2 : 0);
    for (const [name, data] of shares) {
      assert.equal(name, 'share');
      assert.equal(data.page_location, catalogURL);
      assert.equal(data.item_id, '/studies/scripts/');
    }
    await page.goto(copied);
    await page.locator('study-catalog form').waitFor();
    for (const [name, value] of Object.entries(filters)) assert.equal(await field(name).inputValue(), value);
    assert.equal(await page.getByRole('searchbox', { name: 'Find a script' }).inputValue(), '');
    assert.ok(await page.locator('[data-execution="gpu-prepared-lifecycle"]').isVisible());
    assert.ok(await page.locator('study-catalog li[data-device="cpu"]').first().evaluate(row => row.hidden));
    await page.getByRole('button', { name: 'Clear filters' }).click();
    assert.equal(await shareBothWays(), catalogURL);
    await page.goto(catalogURL + '?device=cpu&device=PRIVATE&category=PRIVATE&topic=PRIVATE&q=PRIVATE&utm_source=PRIVATE');
    assert.equal(await shareBothWays(), catalogURL + '?device=cpu');
    await page.goto(catalogURL + '?device=PRIVATE&topic=gpu-prepared');
    assert.equal(await shareBothWays(), catalogURL + '?topic=gpu-prepared');
  }

  async function verifyConfigured() {
    const toggle = page.getByRole('switch', { name: 'Visit analytics' });
    const frame = page.locator('iframe[title="Documentation analytics"]');
    await page.goto('https://preview.test' + base);
    await share.waitFor();
    assert.equal(await frame.count(), 0);
    assert.equal(await toggle.isVisible(), false);
    assert.equal(tags.length, 0);
    await page.goto(site + base + study + '?device=cuda&q=PRIVATE#python-source');
    assert.equal(await page.getByRole('region', { name: 'Analytics preferences' }).count(), 0);
    assert.equal(await toggle.isVisible(), false);
    await page.waitForFunction(() => document.querySelector('iframe[hidden]')?.contentWindow.dataLayer?.some(v => v[0] === 'config'));
    // Jumping to #python-source can hide the header on downward scroll.
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
    assert.equal(await shareBothWays(), site + base + study + '#python-source');
    await page.evaluate(() => { navigator.share = async () => { throw new DOMException('', 'AbortError'); }; });
    await share.click();
    await page.evaluate(() => {
      navigator.share = undefined;
      navigator.clipboard.writeText = async () => { throw new DOMException('', 'NotAllowedError'); };
    });
    await share.click();
    assert.equal(await page.locator('.share-page [role="status"]').textContent(), 'Use the address bar to copy this link.');
    const python = page.locator('a[download][data-example-format="py"]').first();
    assert.equal(await python.getAttribute('href'), '/downloads/first-cpu-workflow.py');
    await python.focus();
    await page.keyboard.press('Enter');
    const events = await actions();
    assert.deepEqual(events.map(([name]) => name), ['share', 'share', 'example_download']);
    assert.deepEqual(events.slice(0, 2).map(([, data]) => data.method), ['copy_link', 'native_share']);
    assert.equal(events[2][1].file_name, 'first-cpu-workflow.py');
    const config = await page.evaluate(() => document.querySelector('iframe[hidden]').contentWindow.dataLayer.find(v => v[0] === 'config')[2]);
    assert.equal(config.page_location, site + base + study);
    assert.equal(config.cookie_path, '/');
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
    const zip = page.locator('a[download][data-example-format="zip"]').first();
    assert.equal(await zip.getAttribute('href'), '/downloads/pendant-drop-evaporation.zip');
    await zip.click();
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
    await verifyCatalogSharing(site);
    // The explorer swaps topic content in the same document, including on Back/Forward.
    const topics = site + base + 'guide/topics/';
    await page.goto(topics + '?q=PRIVATE#topic');
    const branch = page.locator('topic-explorer a.topic-card').first();
    const destination = new URL(await branch.getAttribute('href'), topics).href;
    const topicTags = tags.length;
    const previous = [topics, destination, topics];
    const destinations = [destination, topics, destination];
    for (const [index, navigate] of [() => branch.click(), () => page.goBack(), () => page.goForward()].entries()) {
      await navigate();
      const url = destinations[index];
      await page.waitForFunction(expected => {
        const frame = document.querySelector('iframe[title="Documentation analytics"]')?.contentWindow;
        return frame?.location.href === expected && frame.document.title === document.title;
      }, url);
      // Topic navigation scrolls the new heading into view.
      await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
      await share.click();
      const events = await actions();
      const views = events.filter(([name]) => name === 'page_view');
      assert.equal(views.length, index + 1);
      assert.equal(views.at(-1)[1].page_referrer, previous[index]);
      const [name, data] = events.at(-1);
      assert.equal(name, 'share');
      assert.equal(data.page_location, url);
      assert.equal(data.page_title, await page.title());
      assert.equal(data.item_id, new URL(url).pathname);
    }
    assert.equal(tags.length, topicTags);
    if (process.env.GA4_TAG_FILE) {
      const topicHits = name => hits.filter(hit => hit.get('en') === name &&
        [topics, destination].includes(hit.get('dl')));
      const until = Date.now() + 15000;
      while (topicHits('share').length < 3 && Date.now() < until) {
        await new Promise(resolve => setTimeout(resolve, 100));
      }
      assert.deepEqual(topicHits('page_view').map(hit => hit.get('dl')), [topics, ...destinations]);
      assert.deepEqual(topicHits('share').map(hit => hit.get('dl')), destinations);
      assert.deepEqual(topicHits('share').map(hit => hit.get('dr')), previous);
      assert.ok(hits.every(hit => [...hit.values()].every(value => !value.includes('PRIVATE'))));
    }
    for (const width of [360, 1280]) {
      await page.setViewportSize({ width, height: 800 });
      for (const path of ['', 'guide/getting-started/first-simulation/', study, 'api/']) {
        const before = tags.length;
        await page.goto(site + base + path);
        await share.waitFor();
        assert.ok(await share.locator('svg[aria-hidden="true"]').isVisible());
        assert.equal((await share.innerText()).trim(), '');
        const rect = await share.boundingBox();
        assert.ok(rect && rect.x >= 0 && rect.x + rect.width <= width);
        assert.equal(await page.evaluate(() => document.querySelector('iframe[hidden]').contentWindow.dataLayer.filter(x => x[0] === 'config').length), 1);
        assert.equal(tags.length, before + 1);
      }
    }
    // Opting out in one tab also stops collection in other open tabs.
    const other = await context.newPage();
    await other.goto(site + base + study);
    await other.waitForFunction(() => document.querySelector('iframe[hidden]')?.contentWindow.dataLayer);
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    assert.equal(await toggle.isChecked(), true);
    const settings = page.locator('#analytics-settings');
    assert.equal((await settings.innerText()).trim(), 'Visit analytics');
    const description = await settings.locator('label').getAttribute('title');
    assert.match(description, /Google Analytics.*visits, shares and example downloads/);
    assert.equal(await toggle.getAttribute('aria-describedby'), 'analytics-description');
    assert.equal(await settings.locator('#analytics-description').textContent(), description);
    const toggleBox = await toggle.boundingBox();
    assert.ok(toggleBox && toggleBox.y >= 0 && toggleBox.y + toggleBox.height <= 800);
    assert.equal(await page.locator('.sidebar-content > :visible').last().getAttribute('id'), 'analytics-settings');
    await toggle.focus();
    await page.keyboard.press('Space');
    assert.equal(await toggle.isChecked(), false);
    await frame.waitFor({ state: 'detached' });
    await other.locator('iframe[title="Documentation analytics"]').waitFor({ state: 'detached' });
    await other.close();
    const beforeReload = tags.length;
    await page.reload();
    await page.locator('.drawer-close').click();
    await share.click();
    assert.deepEqual(await actions(), []);
    assert.equal(tags.length, beforeReload);
    await page.setViewportSize({ width: 360, height: 800 });
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    assert.equal(await toggle.isChecked(), false);
    await toggle.check();
    await page.waitForFunction(() => document.querySelector('iframe[hidden]')?.contentWindow.dataLayer);
    await page.reload();
    await page.waitForFunction(() => document.querySelector('iframe[hidden]')?.contentWindow.dataLayer);
    assert.equal(tags.length, beforeReload + 2);
    assert.deepEqual(errors, []);
    console.log('Verified default-on collection, menu switch, persistent opt-out, cross-tab updates, sharing and download clicks.');
    if (process.env.GA4_TAG_FILE) console.log('Verified Google tag payloads with all collection requests intercepted.');
  }
} finally {
  await browser.close();
}
