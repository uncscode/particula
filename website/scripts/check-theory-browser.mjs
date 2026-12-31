// Run after the production build. Read only local artifacts, even for fonts.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { coverDirectory, downloadGroups, downloads, numberingNote } from '../src/components/handbook-downloads.mjs';
import { comparison, navigationPage, selectTheoryRoutes, showcase } from './theory-routes.mjs';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const dist = fileURLToPath(new URL('../dist/', import.meta.url));
const source = new URL('../../docs/contribute/templates/theory-section.md', import.meta.url);
const origin = 'https://preview.test';
const report = JSON.parse(await readFile(new URL('../.cache/verification.json', import.meta.url)));
const all = Object.values(report.theory_sections);
assert.ok(all.includes(showcase) && all.length > 1, 'Build the Theory pages first');
const { routes, reason } = selectTheoryRoutes(
  all, report.theory_inputs, comparison(process.env.THEORY_BASE_SHA),
);
console.log(`Checking ${routes.length}/${all.length} Theory pages at both widths (${reason})`);
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE });

async function checkDrawerFocus(page) {
  const menu = page.locator('.navigation-toggle');
  const drawer = page.locator('.navigation-drawer');
  const pdf = page.locator('main #downloads a[href$=".pdf"]').first();
  const press = key => page.keyboard.press(key);
  async function checkFocus(target = page.locator(':focus')) {
    const { visible, label } = await target.evaluate(el => {
      const rect = el.getBoundingClientRect();
      const hit = document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2);
      return {
        visible: el.matches(':focus-visible') && el.contains(hit),
        label: el.getAttribute('aria-label') || el.innerText.slice(0, 60),
      };
    });
    assert.ok(visible, `Expected unobscured keyboard focus on ${label}`);
  }
  async function open() {
    await menu.focus();
    await press('Space');
    await page.locator('.navigation-toggle[aria-expanded="true"]').waitFor();
    await press('Tab');
    await checkFocus(drawer.locator('.drawer-close'));
  }

  await page.goto(origin + '/theory/');
  await open();
  // Follow the real tab order, including the scrollable links and header controls.
  for (let i = 0; i < 100; i++) {
    await press('Tab');
    await checkFocus();
    if (await pdf.evaluate(el => el.matches(':focus'))) break;
  }
  await checkFocus(pdf);
  assert.ok(await drawer.isHidden());
  await press('Shift+Tab');
  await checkFocus();

  await open();
  await press('Shift+Tab');
  await checkFocus(menu);
  await press('Shift+Tab');
  await checkFocus();
  assert.ok(await drawer.isHidden());
  for (const key of ['Escape', 'Enter']) {
    await open();
    await press(key);
    await checkFocus(menu);
    assert.ok(await drawer.isHidden());
  }

  await page.setViewportSize({ width: 1280, height: 840 });
  await open();
  await pdf.focus();
  await checkFocus(pdf);
  assert.ok(await drawer.isVisible(), 'Wide navigation sits beside the article');
  await page.setViewportSize({ width: 1024, height: 840 });
  await page.locator('.navigation-toggle[aria-expanded="false"]').waitFor();
  assert.ok(await drawer.isHidden());
  await checkFocus(pdf);
  assert.equal(await page.evaluate(() => localStorage.getItem('particula:sidebar-collapsed')), 'false');
  await page.setViewportSize({ width: 360, height: 840 });
  await checkFocus(pdf);
}

async function checkDisplayInk(page) {
  // A font-independent descender paints just past the SVG's fractional edge.
  // Exercise the built styles without depending on any particular formula.
  await page.evaluate(async () => {
    const fixture = document.createElement('div');
    fixture.id = 'display-ink';
    fixture.className = 'sl-markdown-content';
    fixture.style.cssText =
      'position:fixed;inset:0 auto auto 0;width:240px;background:white;color:black;z-index:9999';
    const display = `<mjx-container jax="SVG" display="true">
      <svg width="40" height="24.25"><path d="M10 10h4v13h8v2H10Z"/></svg>
    </mjx-container>`;
    fixture.innerHTML = `${display}<p>After</p>${display}<ul><li>List</li></ul>${display}<hr>
      <div class="theory-section">
        <div class="theory-equation">${display}<a>(1)</a></div>
        <details class="theory-proof" open><summary>Proof</summary>
          <div class="theory-equation">${display}<a>(2)</a></div>
        </details>
      </div>`;
    document.body.append(fixture);
    await document.fonts.ready;
  });
  const fixture = page.locator('#display-ink');
  const displays = fixture.locator('mjx-container');
  // The gap after a standalone display is shared with the following block.
  const gaps = await fixture.locator(':scope > mjx-container').evaluateAll(items =>
    items.map(item => item.nextElementSibling.getBoundingClientRect().top -
      item.querySelector('svg').getBoundingClientRect().bottom));
  const rem = await page.evaluate(() =>
    parseFloat(getComputedStyle(document.documentElement).fontSize));
  assert.deepEqual(gaps, [rem, rem, rem], 'Preserve the gap before paragraphs, lists and rules');
  const geometry = () => fixture.locator('mjx-container, svg, p, ul, hr, a').evaluateAll(
    nodes => nodes.map(node => node.getBoundingClientRect().toJSON()));
  const before = await geometry();
  assert.ok(before.every(rect => rect.width && rect.height), 'Hidden display fixture');
  const actual = await fixture.screenshot();
  await displays.evaluateAll(items => items.forEach(item => item.style.overflow = 'visible'));
  assert.deepEqual(await geometry(), before, 'Unclipped control changed the layout');
  const control = await fixture.screenshot();
  assert.ok(actual.equals(control), 'Display math clips the bottom of the SVG ink');
  // Prove the comparison sees the foot even if the surrounding styles change.
  await fixture.locator('svg').evaluateAll(items =>
    items.forEach(svg => svg.style.overflow = 'hidden'));
  assert.ok(!control.equals(await fixture.screenshot()), 'Fixture did not expose clipped ink');

  // A genuinely over-wide formula must still scroll inside the display.
  for (const display of await displays.all()) {
    assert.ok(await display.evaluate(math => {
      math.style.overflow = '';
      math.querySelector('svg').style.cssText = 'width:500px;max-width:none';
      math.scrollLeft = 100;
      return getComputedStyle(math).overflowX === 'auto' && math.scrollLeft === 100;
    }), 'Long math should scroll horizontally');
  }
  await fixture.evaluate(node => node.remove());
}

async function checkLayout(article) {
  const errors = await article.evaluate(async root => {
    await document.fonts.ready;
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const errors = [];
    const bounds = element => element.getBoundingClientRect();
    const center = rect => (rect.left + rect.right) / 2;
    // The build checks that the second image is the overview, independently
    // of its filename. Later figures can also be called map.svg.
    const [, overview, ...figures] = root.querySelectorAll('img');
    if (matchMedia('print').matches) {
      const { width, height } = bounds(overview);
      const fullHeight = width * overview.naturalHeight / overview.naturalWidth;
      const style = getComputedStyle(overview);
      if (!width || !height || style.clipPath !== 'none' ||
          !overview.checkVisibility({ opacityProperty: true, visibilityProperty: true }))
        errors.push('Hidden or clipped printed overview ' + overview.src);
      if (height > innerHeight || height < Math.min(fullHeight, innerHeight) * .95 - 1 ||
          style.objectFit !== 'contain' || style.breakInside !== 'avoid')
        errors.push('Check printed overview size and proportions ' + overview.src);
      if (figures.some(image => getComputedStyle(image).maxHeight !== 'none'))
        errors.push('Print height limit on a non-overview figure');
    } else if (getComputedStyle(overview).maxHeight !== 'none') {
      errors.push('Print height limit on the screen overview');
    }
    // Full-width art can hide a missing auto margin. Exercise an explicit
    // width on a copy of each body image, leaving the opening float alone.
    for (const image of [overview, ...figures]) {
      if (!image.clientWidth) continue;
      const column = center(bounds(image.parentElement));
      if (Math.abs(center(bounds(image)) - column) > 1)
        errors.push('Off-center figure ' + image.src);
      const narrow = image.cloneNode();
      narrow.width = 144;
      image.before(narrow);
      if (narrow.clientWidth !== 144 || Math.abs(center(bounds(narrow)) - column) > 1)
        errors.push('Off-center or stretched narrow figure ' + image.src);
      narrow.remove();
    }
    for (const table of root.querySelectorAll('table')) {
      if (table.clientWidth && Math.abs(center(bounds(table)) - center(bounds(table.parentElement))) > 1)
        errors.push('Table is off center');
    }
    // The SVG width attribute is the intrinsic size, before any CSS limit.
    for (const svg of root.querySelectorAll('table mjx-container:not([display="true"]) > svg')) {
      const rendered = bounds(svg).width, intrinsic = svg.width.baseVal.value;
      if (rendered && Math.abs(rendered - intrinsic) > 1)
        errors.push('Resized table math ' + rendered.toFixed(1) + ' of ' + intrinsic.toFixed(1) + 'px');
    }
    const displays = [...root.querySelectorAll('mjx-container[display="true"]')]
      .filter(math => math.clientWidth);
    if (!displays.length) errors.push('No visible displays');
    for (const math of displays) {
      const row = math.parentElement;
      const tag = row.querySelector(':scope > a');
      const section = document.querySelector('main h1').textContent.trim().split(' ')[0];
      const number = row.id.replace(/^theory-\d+\.\d+/, section).replace('-eq', '.');
      if (!tag || tag.hash !== '#' + row.id || tag.textContent !== '(' + number + ')' ||
          tag.getAttribute('aria-label') !== 'Equation ' + number) {
        errors.push('Missing linked equation number ' + number);
        continue;
      }
      const box = bounds(row), label = bounds(tag), svg = bounds(math.querySelector('svg'));
      const inline = Math.abs(label.top + label.height / 2 - svg.top - svg.height / 2) < 1;
      const gap = label.left - svg.right;
      if (Math.abs(box.right - label.right) > 1 ||
          (inline ? gap < 0 : label.top < svg.bottom || gap >= 13))
        errors.push('Misplaced number ' + number);
      const lines = math.querySelectorAll('[data-mml-node="mtr"]');
      const signs = [...math.querySelectorAll('[data-mml-node="mtr"] [data-c="3D"]')];
      const aligned = lines.length > 1 && signs.length === lines.length &&
        signs.every(s => Math.abs(center(bounds(s)) - center(box)) < 1);
      if (!aligned && Math.abs(center(svg) - center(box)) >= 1 && svg.width <= box.width)
        errors.push('Off-center equation ' + number);
      if (lines.length > 1 && signs.length === lines.length &&
          signs.every(s => Math.abs(center(bounds(s)) - center(bounds(signs[0]))) < 1) &&
          svg.width + label.width + 12 < box.width / 2 && !aligned)
        errors.push('Expected a centered equals column for ' + number);
    }
    return errors;
  });
  assert.deepEqual(errors, []);
}

async function checkContrast(article) {
  const errors = await article.evaluate(root => {
    const context = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
    // Identical foreground and background stacks give the same pixel. Keep
    // the cache local to this print check so every element is still measured.
    const luminances = new Map();
    const paint = colors => {
      const key = JSON.stringify(colors);
      if (luminances.has(key)) return luminances.get(key);
      context.fillStyle = 'white';
      context.fillRect(0, 0, 1, 1);
      for (const color of colors) {
        context.fillStyle = color;
        context.fillRect(0, 0, 1, 1);
      }
      const [r, g, b] = [...context.getImageData(0, 0, 1, 1).data].slice(0, 3)
        .map(v => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4);
      const luminance = .2126 * r + .7152 * g + .0722 * b;
      luminances.set(key, luminance);
      return luminance;
    };
    const items = new Set(root.querySelectorAll('mjx-container > svg > g'));
    const text = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (text.nextNode()) {
      const element = text.currentNode.parentElement;
      if (text.currentNode.data.trim() && !element.closest('svg, script, style')) items.add(element);
    }
    const errors = new Set();
    for (const item of items) {
      if (!item.getClientRects().length || !item.checkVisibility({ visibilityProperty: true })) continue;
      const backgrounds = [];
      for (let node = item; node; node = node.parentElement)
        backgrounds.unshift(getComputedStyle(node).backgroundColor);
      const style = getComputedStyle(item);
      const color = item.matches('svg *') ? style.fill : style.color;
      // A reader can disable background graphics. Require readable ink on
      // bare paper too, without relying on a browser to darken pale text.
      for (const stack of [backgrounds, []]) {
        const [low, high] = [paint(stack), paint([...stack, color])].sort((a, b) => a - b);
        const ratio = (high + .05) / (low + .05);
        if (ratio < 4.5) {
          const surface = stack.length ? 'with backgrounds' : 'on white';
          errors.add(`${document.documentElement.dataset.theme} print contrast ` +
            `${ratio.toFixed(2)} ${surface} in ${item.localName} ${color}`);
        }
      }
    }
    return [...errors];
  });
  assert.ok(!errors.length, `${article.page().url()}\n${errors.join('\n')}`);
}

async function checkPrintThemes(page) {
  const appearance = () => page.evaluate(() => ({
    theme: document.documentElement.dataset.theme,
    preference: localStorage.getItem('starlight-theme'),
    scheme: getComputedStyle(document.documentElement).colorScheme,
    color: getComputedStyle(document.body).color,
    background: getComputedStyle(document.body).backgroundColor,
  }));
  // Saved-result notices can switch between note and caution after a rerun.
  // Check the actual notice text and caption regardless of that status.
  const tutorial = ['.starlight-aside__content', '.scientific-figure figcaption'];
  for (const [path, selectors] of [
    ['/guide/getting-started/first-simulation/', ['.expressive-code .ec-line span']],
    ['/studies/tutorials/first_cpu_workflow/', tutorial],
    ['/studies/tutorials/figure_styles/', tutorial],
    ['/API/particula/util/convert_units/', ['.pyd-tok', '.pyd-aside-title']],
    ['/theory/properties/size-distributions/', ['.theory-equation > a', '.theory-equation > p']],
  ]) {
    await page.goto(origin + path);
    const main = page.locator('main');
    for (const theme of ['dark', 'light']) {
      await page.locator('.header-tools starlight-theme-select select').selectOption(theme);
      const before = await appearance();
      assert.equal(before.theme, theme);
      assert.equal(before.preference, theme);
      assert.equal(before.scheme, theme);
      await page.emulateMedia({ media: 'print' });
      await page.evaluate(() => window.dispatchEvent(new Event('beforeprint')));
      for (const selector of selectors)
        assert.ok(await main.locator(selector).first().isVisible(), path + ' missing ' + selector);
      await checkContrast(main);
      const print = await appearance();
      assert.equal(print.scheme, 'light', path);
      assert.equal(print.background, 'rgb(255, 255, 255)', path);
      await page.evaluate(() => window.dispatchEvent(new Event('afterprint')));
      await page.emulateMedia({ media: 'screen' });
      assert.deepEqual(await appearance(), before, path + ' should restore ' + theme);
    }
  }
  // Leave the next navigation with the fresh context's default preference.
  await page.evaluate(() => localStorage.removeItem('starlight-theme'));
}

try {
  // Each viewport owns an isolated context. Keep interactions within a page
  // sequential and bound concurrency to the two existing viewports.
  const shifted = await Promise.all([360, 1280].map(async width => {
    let exercisedShift = false;
    const page = await browser.newPage({ viewport: { width, height: 840 }, serviceWorkers: 'block' });
    page.setDefaultTimeout(5000);
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      const path = resolve(dist, '.' + url.pathname, url.pathname.endsWith('/') ? 'index.html' : '');
      assert.ok(path.startsWith(resolve(dist) + sep));
      return route.fulfill({ path });
    });

    if (width === 360) await checkDrawerFocus(page);
    // The theme picker is visible in the desktop header.
    if (width === 1280) await checkPrintThemes(page);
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
        const first = article.locator('.theory-equation').first();
        assert.ok(await first.evaluate(row => {
          const lead = row.previousElementSibling;
          return lead.matches('p') && ['start', 'left'].includes(getComputedStyle(lead).textAlign)
            && !row.querySelector(':scope > p');
        }), 'Keep the sentence lead-in in the preceding paragraph');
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
      const href = await link.getAttribute('href');
      assert.match(href, /^#.+/);
      await page.keyboard.press('Enter');
      // Keyboard dispatch can finish before the browser commits the fragment.
      await page.waitForURL(url => url.href === origin + path + href);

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
      await checkLayout(article);

      // A PDF can snapshot a different page width before ResizeObserver runs.
      // Expand all proofs so that even normally hidden formulas have a layout.
      const shifts = await article.evaluate(async root => {
        const settle = () => new Promise(resolve =>
          requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const offsets = () => [...root.querySelectorAll('.theory-equation mjx-container > svg')]
          .map(svg => parseFloat(svg.style.translate) || 0);
        const closed = root.querySelectorAll('details.theory-proof:not([open])');
        closed.forEach(proof => proof.open = true);
        await settle();
        const before = offsets();
        window.dispatchEvent(new Event('beforeprint'));
        const during = offsets();
        window.dispatchEvent(new Event('afterprint'));
        await settle();
        const after = offsets();
        closed.forEach(proof => proof.open = false);
        return { before, during, after };
      });
      exercisedShift ||= shifts.before.some(shift => Math.abs(shift) > 1);
      assert.ok(shifts.during.every(shift => shift === 0), 'Stale screen offset in print');
      // Recomputing bounding boxes can change the last fractional CSS pixels.
      assert.ok(shifts.before.every((shift, i) => Math.abs(shift - shifts.after[i]) < 0.01),
        'Restore screen alignment after print');
      await checkLayout(article);

      await page.emulateMedia({ media: 'print' });
      assert.equal(await images.first().evaluate(img => getComputedStyle(img).opacity), '1');
      await page.evaluate(() => window.dispatchEvent(new Event('beforeprint')));
      assert.equal(await article.locator('details.theory-proof:not([open])').count(), 0);
      await checkLayout(article);
      // The dark theme is still active here.
      await checkContrast(article);
      await page.evaluate(() => window.dispatchEvent(new Event('afterprint')));
      assert.equal(await article.locator('details.theory-proof[open]').count(), 1);
      await page.emulateMedia({ media: 'screen' });
      console.log(width, path, 'passed');
    }
    // Check the chapter sequence and the usable scrolling area on a deep arrival.
    await page.goto(origin + navigationPage);
    await checkDisplayInk(page);
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    const drawer = page.locator('.navigation-drawer');
    const current = drawer.locator('a[aria-current="page"]');
    await current.waitFor({ state: 'visible' });
    const chapterCounts = { I: 6, II: 4, III: 3, IV: 3, V: 6, VI: 4, VII: 4 };
    for (const [roman, count] of Object.entries(chapterCounts)) {
      const part = drawer.locator('details').filter({
        has: page.locator(':scope > summary', { hasText: `Part ${roman} ·` }),
      });
      const chapters = await part.locator(':scope > ul > li > details > summary').allTextContents();
      const expected = Array.from({ length: count }, (_, i) => `${roman}.${i + 1}`);
      if (['I', 'II', 'IV', 'V'].includes(roman)) expected.push('Related reading');
      assert.deepEqual(chapters.map(label => label.trim().split(' · ')[0]), expected);
    }
    assert.match(await current.textContent(), /II\.2\.2 /);
    const pane = await drawer.locator('.navigation-links').boundingBox();
    const settings = await drawer.locator('#analytics-settings').boundingBox();
    assert.ok(pane && settings && pane.y + pane.height <= settings.y + 1);
    assert.ok(settings.y + settings.height <= page.viewportSize().height + 1);
    await current.scrollIntoViewIfNeeded();
    const box = await current.boundingBox();
    assert.ok(box && box.y >= pane.y && box.y + box.height <= settings.y + 1);
    await drawer.getByRole('button', { name: 'Close navigation menu' }).click();
    await page.goto(origin + '/');
    const handbook = page.getByRole('navigation', { name: 'Handbook', exact: true });
    const cards = handbook.getByRole('link', { name: /^(Complete Handbook|Part [IV]+ · .+)/ });
    assert.equal(await cards.count(), 8);
    const homeLinks = await cards.evaluateAll(links => links.map(link => ({
      path: link.pathname, cover: link.querySelector('img')?.src,
    })));
    assert.equal(homeLinks[0].path, '/theory/');
    assert.ok(await cards.evaluateAll(links => links.every(link => link.scrollWidth <= link.clientWidth)));
    const columns = await cards.evaluateAll(links =>
      links.filter(link => link.offsetTop === links[0].offsetTop).length);
    assert.equal(columns, width === 360 ? 1 : 2);
    const skip = handbook.getByRole('link', { name: 'Skip to Work with Particula' });
    await skip.press('Enter');
    await page.waitForURL(origin + '/#work-with-particula');
    assert.ok(await page.locator('main #work-with-particula:target').isVisible());
    await handbook.getByRole('link', { name: 'Chapters and downloads', exact: true }).click();
    await page.waitForURL(origin + '/theory/#downloads');
    await page.goto(origin + '/theory/');
    const panel = page.locator('main #downloads');
    const covers = page.locator('main img[data-handbook-cover]');
    assert.equal(await covers.count(), coverDirectory() ? downloads().length / 2 : 0);
    if (coverDirectory()) {
      await page.evaluate(() => document.documentElement.dataset.theme = 'dark');
      assert.ok(await covers.evaluateAll(images => images.every(img => getComputedStyle(img).opacity === '1')));
      const outline = page.locator('main a img[data-handbook-cover="outline"]');
      assert.equal(await outline.count(), 7);
      // Part numbers and historical route names differ. Match the published outline in order.
      assert.deepEqual(homeLinks.slice(1), await outline.evaluateAll(images => images.map(img => ({
        path: img.closest('a').pathname, cover: img.src,
      }))));
      if (width === 360) {
        const credit = await panel.locator('small').boundingBox();
        assert.ok(credit.width >= (await panel.boundingBox()).width - 1, 'Cover credit must span the mobile panel');
      }
    }
    if (downloads().length > 2) {
      await panel.locator('summary').click();
      assert.ok(await panel.locator('details a').first().isVisible());
    }
    assert.ok(await panel.evaluate(el => el.scrollWidth <= el.clientWidth), 'Downloads must fit the page');
    const editions = await panel.locator('a').evaluateAll(links =>
      links.map(link => ({
        format: link.textContent.trim(), label: link.getAttribute('aria-label'), url: link.href,
      })));
    assert.deepEqual(editions, downloads(), 'Handbook links must match the verified edition');
    const note = page.locator('main #downloads #edition-numbering');
    assert.equal(await note.count(), numberingNote() ? 1 : 0);
    if (numberingNote()) {
      assert.ok(await note.isVisible());
      assert.equal(await note.innerText(), numberingNote());
      assert.equal(await page.locator('main #downloads a[aria-describedby="edition-numbering"]').count(), 2);
    }
    assert.equal(await page.locator('.theory-section, .theory-note').count(), 0);
    for (const [index, part] of downloadGroups().slice(1).entries()) {
      await page.goto(origin + homeLinks[index + 1].path);
      const bar = page.locator('main nav#downloads');
      const back = bar.getByRole('link', { name: 'Handbook', exact: true });
      assert.equal(await back.getAttribute('href'), '/theory/');
      const files = await bar.locator('a[aria-label]').evaluateAll(links =>
        links.map(link => ({
          format: link.textContent.trim(), label: link.getAttribute('aria-label'), url: link.href,
        })));
      assert.deepEqual(files, part.files);
      assert.ok(await bar.evaluate(el => el.scrollWidth <= el.clientWidth));
    }
    const activation = '/theory/clouds/kohler-activation/';
    await page.goto(origin + activation);
    const heading = await page.locator('main h1').innerText();
    await page.goto(origin + '/guide/topics/activity-kappa/');
    const resource = page.locator(`.topic-resources a[href="${activation}"]`);
    assert.equal(await resource.innerText(), heading, 'Topic title must match the Handbook heading');
    // The observations application shares its aliases with measurement.
    // Follow the alias locally, then cross to the original subject URL.
    const observations = origin + '/theory/parts/observations-remote-sensing/subject-index/';
    await page.goto(observations);
    await page.locator('main #hygroscopic-growth + a').click();
    await page.waitForURL(observations + '#growth-factor');
    await page.locator('main #growth-factor').locator('..')
      .getByRole('link', { name: 'Hygroscopicity in Part III' }).click();
    await page.waitForURL(origin + '/theory/parts/part-ii/subject-index/#hygroscopicity');
    assert.equal(await page.locator('main #hygroscopicity:target').count(), 1);
    await page.close();
    return exercisedShift;
  }));
  assert.ok(shifted.some(Boolean), 'Expected a screen offset to exercise print realignment');
} finally {
  await browser.close();
}
