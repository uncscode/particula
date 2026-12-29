// Check the final HTML with the browser's tree construction rules. Template
// contents live in a separate fragment and cannot supply a document target.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { parse } from 'parse5';

const website = new URL('../', import.meta.url);
const attr = (node, name) => node.attrs?.find(a => a.name === name)?.value;
const text = node => node.value ?? (node.childNodes ?? []).map(text).join('');
const origin = 'https://particula.science';

export function inspect(html) {
  const headings = [], ids = new Map(), entries = new Map();
  const inMain = new Set(), articleLinks = [];
  function walk(node, main, item, body) {
    if (node.tagName === 'main') main = true;
    if (main && attr(node, 'class')?.split(/\s+/).includes('sl-markdown-content')) body = true;
    if (node.tagName === 'li') item = [];
    const id = attr(node, 'id');
    if (id) {
      ids.set(id, (ids.get(id) ?? 0) + 1);
      if (main) inMain.add(id);
      if (main && item) entries.set(id, item);
    }
    if (main && node.tagName === 'h1') headings.push(text(node).trim());
    if (main && node.tagName === 'a' && attr(node, 'href') && text(node).trim()) {
      if (item) item.push(attr(node, 'href'));
      if (body) articleLinks.push(attr(node, 'href'));
    }
    for (const child of node.childNodes ?? []) walk(child, main, item, body);
  }
  walk(parse(html), false, null);
  return { headings, ids, entries, inMain, articleLinks };
}

function unique(page, route, id) {
  assert.ok(page.inMain.has(id), `Expected one active target in main at /${route}/#${id}`);
  assert.equal(page.ids.get(id) ?? 0, 1, `Expected one active target at /${route}/#${id}`);
}

export function checkArticle(page, route, { title, ids, next }) {
  assert.deepEqual(page.headings, [title], `Handbook title mismatch at /${route}/`);
  for (const id of ids) unique(page, route, id);
  if (next) {
    const links = page.articleLinks.map(href => new URL(href, `${origin}/${route}/`));
    assert.ok(links.some(url => url.origin === origin && url.pathname === `/${next}/`),
      `Missing onward link from ${route} to ${next}`);
  }
}

export function checkIndexes(pages, indexes) {
  for (const [route, terms] of Object.entries(indexes)) {
    const page = pages.get(route);
    const base = `${origin}/${route}/`;
    for (const [id, expected] of Object.entries(terms)) {
      unique(page, route, id);
      const actual = page.entries.get(id)?.map(href => new URL(href, base).href);
      for (const link of expected) {
        const target = new URL(link.replace(/\.md#/, '/#'), link.startsWith('#') ? base : base.slice(0, -1));
        assert.ok(actual?.includes(target.href), `Missing link at ${route}#${id} to ${target.href}`);
        const dest = target.pathname.slice(1, -1);
        if (pages.has(dest)) unique(pages.get(dest), dest, target.hash.slice(1));
      }
    }
  }
}

// These headings had public fragments before the series title and part
// numbers changed. A new slug must not replace an old bookmark.
const bookmarks = {
  theory: 'the-particula-handbook-of-aerosol-science',
  'theory/parts/part-ii': 'part-ii--aerosol-measurement-and-characterization',
  'theory/parts/part-ii/subject-index': 'part-ii--subject-index',
  'theory/parts/part-iii': 'iii--aerosols-in-natural-systems',
  'theory/parts/part-iii/subject-index': 'part-iii--subject-index',
  'theory/parts/part-iv': 'iv--aerosols-and-human-activity',
  'theory/parts/part-iv/subject-index': 'index-for-part-iv--aerosols-and-human-activity',
  'theory/parts/part-v': 'v--planetary-aerosols-and-cosmic-dust',
  'theory/parts/part-v/subject-index': 'part-v-subject-index',
};

async function verify() {
  const { articles, indexes } = JSON.parse(execFileSync(process.execPath,
    ['scripts/python.mjs', 'handbook/part_indexes.py', '--targets'], { cwd: website }));
  const read = async route => inspect(await readFile(new URL(`dist/${route}/index.html`, website), 'utf8'));
  let count = 0;
  for (const [route, article] of Object.entries(articles)) {
    checkArticle(await read(route), route, article);
    count += article.ids.length;
  }
  const pages = new Map();
  for (const route of Object.keys(indexes)) pages.set(route, await read(route));
  checkIndexes(pages, indexes);
  for (const [route, id] of Object.entries(bookmarks)) {
    unique(pages.get(route) ?? await read(route), route, id);
  }
  console.log(`Verified ${Object.keys(articles).length} titles, ${count} targets and ${pages.size} part indexes.`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await verify();
