// Exercise the built 404 at a nested URL without contacting the published site.
import assert from 'node:assert/strict';
import { access } from 'node:fs/promises';
import { resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const dist = fileURLToPath(new URL('../dist/', import.meta.url));
const origin = 'https://preview.test';
const missing = '/old/guide/missing/';
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE });

// Native dialog focus restoration can precede the component's close handler.
async function dismissSearch(page, key) {
  const dialog = page.locator('particula-search dialog');
  await dialog.locator('#documentation-query:focus').waitFor();
  await dialog.evaluate(element => {
    element.removeAttribute('data-closed');
    element.addEventListener('close', () => element.setAttribute('data-closed', ''), { once: true });
  });
  await page.keyboard.press(key);
  await page.locator('particula-search dialog[data-closed]').waitFor({ state: 'attached' });
}

async function checkSearchFocus(page) {
  await page.goto(origin + '/studies/scripts/');
  const catalog = page.getByRole('searchbox', { name: 'Find a script' });
  const trigger = page.locator('.search-trigger');
  for (const shortcut of ['Control+k', 'Meta+k']) {
    for (const key of ['Escape', shortcut]) {
      await catalog.fill('clou');
      await page.keyboard.press(shortcut);
      await dismissSearch(page, key);
      await page.keyboard.press('d');
      assert.equal(await catalog.inputValue(), 'cloud', shortcut + ' then ' + key);
    }
  }

  // Queue both close events before the browser can deliver the first one.
  await catalog.fill('clou');
  await page.locator('particula-search dialog').evaluate(dialog => {
    let closes = 0;
    dialog.addEventListener('close', () => { dialog.dataset.closes = String(++closes); });
    for (let i = 0; i < 4; i++) {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true }));
    }
  });
  await page.locator('particula-search dialog[data-closes="2"]').waitFor({ state: 'attached' });
  await page.keyboard.press('d');
  assert.equal(await catalog.inputValue(), 'cloud', 'two queued close events');

  await trigger.click();
  await dismissSearch(page, 'Escape');
  assert.ok(await trigger.evaluate(button => button.matches(':focus')));

  await catalog.focus();
  await page.keyboard.press('Control+k');
  await page.locator('study-catalog input[name="q"]').evaluate(input => input.remove());
  await dismissSearch(page, 'Escape');
  assert.ok(await trigger.evaluate(button => button.matches(':focus')));
}

try {
  for (const [width, javaScriptEnabled] of [[1280, true], [393, true], [320, false]]) {
    const mobile = width < 768;
    const context = await browser.newContext({
      viewport: { width, height: 840 }, javaScriptEnabled, serviceWorkers: 'block',
      colorScheme: width === 393 ? 'dark' : 'light',
    });
    await context.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      if (url.pathname === missing) return route.fulfill({ status: 404, path: dist + '404.html' });
      const path = resolve(dist, '.' + url.pathname, url.pathname.endsWith('/') ? 'index.html' : '');
      assert.ok(path.startsWith(resolve(dist) + sep));
      return route.fulfill({ path });
    });
    const page = await context.newPage();
    // A cached error page can outlive the deployment's hashed CSS files.
    if (mobile) await page.route('**/*.css', route => route.abort());
    const response = await page.goto(origin + missing);
    assert.equal(response.status(), 404);
    assert.equal(await page.title(), '404 | Particula');
    assert.equal(await page.locator('main h1').innerText(), 'Page not found');
    assert.equal(await page.locator('main particle-cloud, main .agent-links').count(), 0);
    assert.equal(await page.locator('header .site-title img:visible').count(), 1);
    assert.equal(await page.locator('main nav').evaluate(nav => getComputedStyle(nav).display), 'grid');
    const boxes = await page.locator('main nav a').evaluateAll(nodes =>
      nodes.map(a => a.getBoundingClientRect().toJSON()));
    assert.ok(boxes.every(box => box.height >= 44));
    if (mobile) assert.ok(boxes.slice(1).every((box, i) => box.top >= boxes[i].bottom));
    else assert.equal(boxes[0].top, boxes[1].top);
    await page.unroute('**/*.css');
    const links = await page.locator('main nav a').evaluateAll(nodes => nodes.map(a => a.pathname));
    assert.deepEqual(links, [
      '/guide/getting-started/installation/', '/guide/', '/studies/', '/theory/', '/api/', '/contribute/',
    ]);
    for (const path of links) await access(dist + path + 'index.html');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));

    if (!javaScriptEnabled) {
      assert.ok(await page.locator('main form').isHidden());
      await page.locator('main nav a[href="/guide/"]').click();
      assert.equal(page.url(), origin + '/guide/');
      await context.close();
      continue;
    }
    const query = page.getByRole('searchbox');
    await query.fill('viscosity');
    if (mobile) await page.locator('main form button').click();
    else await query.press('Enter');
    const dialog = page.getByRole('dialog');
    await dialog.waitFor();
    assert.equal(await dialog.getByRole('searchbox').inputValue(), 'viscosity');
    await dialog.locator('.topic-matches a').first().waitFor();
    await dialog.locator('.search-results a').first().waitFor();
    assert.equal(page.url(), origin + missing);
    await dismissSearch(page, 'Escape');
    assert.ok(await query.evaluate(input => input.matches(':focus')));
    await checkSearchFocus(page);

    await page.goto(origin + '/');
    assert.equal(await page.locator('main particle-cloud').count(), 1);
    assert.equal(await page.locator('#missing-page-search').count(), 0);
    await page.keyboard.press('Control+k');
    await dismissSearch(page, 'Escape');
    assert.ok(await page.locator('.search-trigger:focus').count());
    await context.close();
  }
  console.log('Verified 404 navigation, search focus and homepage at desktop and mobile widths.');
} finally {
  await browser.close();
}
