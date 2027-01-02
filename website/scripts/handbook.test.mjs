import test from 'node:test';
import assert from 'node:assert/strict';
import { access } from 'node:fs/promises';
import { coverDirectory, partCoverDirectory, downloadGroups, downloads, numberingNote } from '../src/components/handbook-downloads.mjs';
import accessibleMath from './accessible-math.mjs';
import { partDownloads } from './handbook-covers.mjs';

test('each part introduction offers its own published pair, never the full book', () => {
  const slugs = ['part-i', 'weather-climate', 'part-ii', 'observations-remote-sensing',
    'part-iii', 'part-iv', 'part-v'];
  const groups = downloadGroups();
  for (const [index, slug] of slugs.entries()) {
    const route = `/theory/parts/${slug}/`;
    assert.deepEqual(partDownloads(route), groups[index + 1]);
    assert.equal(partDownloads(route, 'v0.1.1'), undefined);
    assert.equal(partDownloads(route + 'subject-index/'), undefined);
  }
  assert.equal(partDownloads('/theory/'), undefined);
  assert.equal(partDownloads('/theory/clouds/kohler-activation/'), undefined);
});

test('show covers only for editions with verified artwork', async () => {
  for (const edition of ['', 'v0.1.1', 'v1.0.0']) assert.equal(coverDirectory(edition), null);
  assert.equal(coverDirectory(), '/handbook/v0.2.2');
  for (const edition of ['v0.2.0', 'v0.2.1', 'v0.2.2']) {
    assert.equal(coverDirectory(edition), `/handbook/${edition}`);
    assert.equal(partCoverDirectory(edition), '/handbook/v0.2.0');
    await access(new URL(`../public${coverDirectory(edition)}/cover.webp`, import.meta.url));
  }
  assert.equal(partCoverDirectory('v1.0.0'), null);
  for (let i = 1; i <= 7; i++) {
    await access(new URL(`../public${partCoverDirectory()}/part-${i}.webp`, import.meta.url));
  }
});

test('only advertise a published Handbook edition', () => {
  assert.deepEqual(downloads(''), []);
  assert.deepEqual(downloadGroups(''), []);
  for (const invalid of ['2027.01.1', 'v01.0.0', 'v1', '1.0.0', 'v0.1.0-rc1']) {
    assert.throws(() => downloads(invalid));
  }
  assert.equal(downloads('v1.0.0').length, 2);
  assert.throws(() => downloads('../latest'));
  const base = 'https://github.com/uncscode/particula/releases/download/handbook-v0.1.1/';
  assert.deepEqual(downloads('v0.1.1').map(file => file.url),
    [base + 'particula-handbook.pdf', base + 'particula-handbook.epub']);
});

test('v0.2.2 offers both formats for the complete Handbook and each named part', () => {
  assert.deepEqual(downloads(), downloads('v0.2.2'));
  for (const edition of ['v0.2.0', 'v0.2.1']) {
    assert.deepEqual(downloads(edition).map(file => file.url),
      downloads().map(file => file.url.replace('v0.2.2', edition)));
  }
  const base = 'https://github.com/uncscode/particula/releases/download/handbook-v0.2.2/particula-handbook';
  const suffixes = ['', '-part-i', '-part-ii', '-part-iii', '-part-iv', '-part-v', '-part-vi', '-part-vii'];
  assert.deepEqual(downloads().map(file => file.url),
    suffixes.flatMap(suffix => [base + suffix + '.pdf', base + suffix + '.epub']));
  // Match the issued titles even when the online outline changes.
  assert.deepEqual(downloadGroups().map(group => group.title), [
    'Complete Handbook',
    'Part I · Foundations of Aerosol Science',
    'Part II · Aerosols, Weather and Climate',
    'Part III · Aerosol Measurement and Characterization',
    'Part IV · Aerosol Observations and Remote Sensing',
    'Part V · Aerosols in Natural Systems',
    'Part VI · Aerosols and Human Activity',
    'Part VII · Planetary Aerosols and Cosmic Dust',
  ]);
  assert.equal(new Set(downloads().map(file => file.label)).size, 16);
});

test('only the five-part v0.1.1 downloads need the numbering note', () => {
  assert.match(numberingNote('v0.1.1'), /five parts.*seven.*article title.*Köhler/);
  assert.equal(numberingNote(), '');
  for (const edition of ['', 'v0.1.0', 'v0.1.10', 'v0.2.0', 'v1.0.0']) {
    assert.equal(numberingNote(edition), '');
  }
  assert.deepEqual(downloads('v0.1.1').map(file => file.label),
    ['Download PDF · v0.1.1', 'Download EPUB · v0.1.1']);
});

test('each generated inline and display SVG keeps its own TeX', () => {
  const code = value => ({ type: 'element', tagName: 'code',
    properties: { className: ['language-math'] }, children: [{ type: 'text', value }] });
  const tree = { type: 'root', children: [code('x'), {
    type: 'element', tagName: 'pre', properties: {}, children: [code('y^2')],
  }] };
  accessibleMath()(tree, {});
  assert.deepEqual(tree.children.slice(0, 2).map(node => node.children[0].properties.ariaLabel),
    ['x', 'y^2']);
});
