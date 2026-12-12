import test from 'node:test';
import assert from 'node:assert/strict';
import { matchesSite, safeReferrer, startAnalytics } from '../src/components/analytics.mjs';

const site = 'https://particula.science';
const base = '/';
const location = new URL(site + base + 'studies/?query=private#method');
test('only a matching production origin and GA4 ID enable collection', () => {
  assert.ok(matchesSite('G-TEST123', site, base, location));
  for (const id of [undefined, '', 'GTM-CONTAINER']) {
    assert.equal(matchesSite(id, site, base, location), false);
  }
  for (const url of ['http://localhost:4321/', 'https://uncscode.github.io/particula/', 'https://www.particula.science/']) {
    assert.equal(matchesSite('G-TEST123', site, base, new URL(url)), false);
  }
});

test('referrers contain only the external origin or internal documentation path', () => {
  assert.equal(safeReferrer('https://example.org/path?person=x', location, base), 'https://example.org');
  assert.equal(safeReferrer('https://uncscode.github.io/particula/private', location, base), 'https://uncscode.github.io');
  assert.equal(safeReferrer(location.href, location, base), site + base + 'studies/');
  for (const value of ['', 'bad url', 'file:///home/user/document']) {
    assert.equal(safeReferrer(value, location, base), '');
  }
});

test('one config view, successful shares and marked downloads only', () => {
  const listeners = new Map();
  const tags = [];
  const child = { history: { replaceState() {} }, document: {
    createElement: () => ({}), head: { append: tag => tags.push(tag) },
  } };
  const frame = { contentWindow: child, addEventListener(_, ready) { this.ready = ready; }, remove() {} };
  const document = {
    body: { append: f => f.ready() },
    referrer: location.href, createElement: () => frame,
    addEventListener: (name, listener) => listeners.set(name, listener),
  };
  const win = { document, location };
  startAnalytics(win, 'G-TEST123', base);
  assert.equal(tags.length, 1);
  assert.equal(tags[0].referrerPolicy, 'no-referrer');
  const config = child.dataLayer[1][2];
  assert.equal(config.page_location, site + location.pathname);
  assert.equal(config.page_referrer, config.page_location);
  assert.equal(config.cookie_path, base);
  for (const detail of ['native_share', 'copy_link', 'cancel']) {
    listeners.get('particula:share')({ detail });
  }
  for (const format of ['py', 'zip']) {
    listeners.get('click')({ target: { closest: () => ({
      dataset: { exampleKey: 'demo', exampleFormat: format }, download: 'demo.' + format,
    }) } });
  }
  listeners.get('click')({ target: { closest: () => null } });
  assert.deepEqual(child.dataLayer.slice(3).map(args => args[1]),
    ['share', 'share', 'example_download', 'example_download']);
  assert.equal(child.dataLayer[3][2].item_id, location.pathname);
  assert.equal(child.dataLayer[6][2].file_name, 'demo.zip');
});

test('topic changes and shares retain their page context while the tag is loading', () => {
  const listeners = new Map();
  const location = new URL(site + base + 'guide/topics/?q=private');
  const original = site + location.pathname;
  const child = { history: { replaceState() {} }, document: {
    createElement: () => ({}), head: { append() {} },
  } };
  const frame = { contentWindow: child, addEventListener(_, ready) { this.ready = ready; } };
  const document = {
    title: 'Aerosols', referrer: '', createElement: () => frame,
    body: { append() {} }, addEventListener: (name, listener) => listeners.set(name, listener),
  };
  startAnalytics({ document, location }, 'G-TEST123', base);
  location.pathname += 'chemistry/';
  document.title = 'Chemistry';
  const next = site + location.pathname;
  listeners.get('particula:topic-navigation')();
  listeners.get('particula:topic-navigation')();
  listeners.get('particula:share')({ detail: 'copy_link' });
  frame.ready();

  assert.equal(child.dataLayer.find(args => args[0] === 'config')[2].page_location, original);
  const events = child.dataLayer.filter(args => args[0] === 'event');
  assert.deepEqual(events.map(args => args[1]), ['page_view', 'share']);
  for (const [, , data] of events) {
    assert.equal(data.page_location, next);
    assert.equal(data.page_referrer, original);
    assert.equal(data.page_title, 'Chemistry');
  }
});
