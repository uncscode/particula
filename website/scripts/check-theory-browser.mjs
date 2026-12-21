// Run after the production build. Read only local artifacts, even for fonts.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const dist = fileURLToPath(new URL('../dist/', import.meta.url));
const source = new URL('../../docs/contribute/templates/theory-section.md', import.meta.url);
const origin = 'https://preview.test';
const showcase = '/contribute/templates/theory-section/';
const report = JSON.parse(await readFile(new URL('../.cache/verification.json', import.meta.url)));
const routes = Object.values(report.theory_sections);
assert.ok(routes.includes(showcase) && routes.length > 1, 'Build the Theory pages first');
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE });

try {
  for (const width of [360, 1280]) {
    const page = await browser.newPage({ viewport: { width, height: 840 }, serviceWorkers: 'block' });
    page.setDefaultTimeout(5000);
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      const path = resolve(dist, '.' + url.pathname, url.pathname.endsWith('/') ? 'index.html' : '');
      assert.ok(path.startsWith(resolve(dist) + sep));
      return route.fulfill({ path });
    });

    for (const path of routes) {
      await page.goto(origin + path);
      const article = page.locator('.theory-section');
      const steps = await article.locator('details.theory-proof [id*="-eq"]').evaluateAll(
        nodes => nodes.map(node => node.id));
      assert.ok(steps.length, path);
      // Load a deep link from a different document, then test each remaining hash.
      await page.goto('about:blank');
      for (const id of steps) {
        await page.goto(origin + path + '#' + id);
        await page.waitForFunction(target => document.activeElement.id === target, id);
        assert.equal(await article.locator('details.theory-proof[open]').count(), 1);
        if (id !== steps.at(-1)) await article.locator('details.theory-proof[open] summary').click();
      }
      assert.equal(await page.locator('[aria-label="Authoring tools"]').count(), Number(path === showcase));
      if (path === showcase) {
        const download = page.locator('a[download="theory-section.md"]');
        const path = await download.getAttribute('href');
        assert.equal(path, '/downloads/theory-section.md');
        assert.deepEqual(await readFile(resolve(dist, '.' + path)), await readFile(source));
      }

      const links = article.locator('.theory-citation');
      assert.ok(await links.count());
      const link = article.locator('.theory-citation:visible').first();
      await link.scrollIntoViewIfNeeded();
      await link.focus();
      const note = page.getByRole('tooltip');
      await note.waitFor({ state: 'visible' });
      assert.equal(await note.getAttribute('id'), await link.getAttribute('aria-describedby'));
      await page.keyboard.press('Escape');
      assert.equal(await note.count(), 0);
      await page.keyboard.press('Enter');
      assert.equal(new URL(page.url()).hash, await link.getAttribute('href'));

      const images = article.locator('img');
      for (const theme of ['light', 'dark']) {
        await page.evaluate(value => document.documentElement.dataset.theme = value, theme);
        assert.ok(await images.evaluateAll((items, opacity) => items.length >= 3 && items.every(
          img => img.naturalWidth && getComputedStyle(img).opacity === opacity
        ), theme === 'dark' ? '0.8' : '1'));
      }
      assert.equal(await images.first().evaluate(img => getComputedStyle(img.parentElement).float),
        width === 360 ? 'none' : 'right');
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      const centers = await article.locator('mjx-container[display="true"] > svg').evaluateAll(items =>
        items.filter(svg => svg.clientWidth && !svg.querySelector('[data-mml-node="mtable"]')).map(svg => {
          const rect = svg.getBoundingClientRect();
          const parent = svg.parentElement.getBoundingClientRect();
          return Math.abs(rect.left + rect.right - parent.left - parent.right) / 2;
        }));
      assert.ok(centers.length && centers.every(error => error < 1), JSON.stringify(centers));

      await page.emulateMedia({ media: 'print' });
      assert.equal(await images.first().evaluate(img => getComputedStyle(img).opacity), '1');
      await page.evaluate(() => window.dispatchEvent(new Event('beforeprint')));
      assert.equal(await article.locator('details.theory-proof:not([open])').count(), 0);
      await page.evaluate(() => window.dispatchEvent(new Event('afterprint')));
      assert.equal(await article.locator('details.theory-proof[open]').count(), 1);
      await page.emulateMedia({ media: 'screen' });
      console.log(width, path, 'passed');
    }
    await page.goto(origin + '/theory/');
    assert.equal(await page.locator('.theory-section, .theory-note').count(), 0);
    await page.close();
  }
} finally {
  await browser.close();
}
