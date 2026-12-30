import assert from 'node:assert/strict';
import test from 'node:test';
import { checkArticle, checkIndexes, inspect } from './check-handbook.mjs';

const route = 'theory/clouds/kohler-activation';
const article = { title: 'II.1.1 Köhler theory and cloud activation', ids: ['theory-6.1'] };
const anchor = '<a id="theory-6.1"></a>';
const page = content => inspect(`<main><h1>${article.title}</h1>${content}</main>`);

test('require the exact Astro title and one live target per route', () => {
  checkArticle(page(anchor), route, article);
  assert.throws(() => checkArticle(page(anchor), route, { ...article, title: 'Wrong' }), /title mismatch/);
  for (const html of ['', anchor + anchor, `<!--${anchor}-->`, `<template>${anchor}</template>`,
    `<textarea>${anchor}</textarea>`, `<noscript>${anchor}</noscript>`]) {
    assert.throws(() => checkArticle(page(html), route, article), /one active target/);
  }
});

test('a cross-part reference must link from the right entry to a live fragment', () => {
  const source = 'theory/parts/observations-remote-sensing/subject-index';
  const dest = 'theory/parts/part-ii/subject-index';
  const targets = { [source]: { growth: ['../part-ii/subject-index.md#hygroscopicity'] } };
  const link = `<a href="/${dest}/#hygroscopicity">Hygroscopicity in Part III</a>`;
  const render = content => page(`<ul><li><a id="growth"></a>${content}</li></ul>`);
  const pages = new Map([[source, render(link)], [dest, page('<a id="hygroscopicity"></a>')]]);
  checkIndexes(pages, targets);
  for (const content of ['Hygroscopicity', link.replace('part-ii', 'part-i'), `</li><li>${link}`]) {
    pages.set(source, render(content));
    assert.throws(() => checkIndexes(pages, targets), /Missing link/);
  }
  pages.set(source, render(link));
  pages.set(dest, page(''));
  assert.throws(() => checkIndexes(pages, targets), /one active target/);
});

test('a menu item cannot replace the onward question in the article', () => {
  const next = 'theory/dynamics/balanced-flow';
  const onward = `<a href="/${next}/#theory-7.1">Which wind?</a>`;
  assert.throws(() => checkArticle(page(anchor + onward), route, { ...article, next }), /onward link/);
  const body = `<div class="sl-markdown-content">${anchor}${onward}</div>`;
  checkArticle(page(body), route, { ...article, next });
});
