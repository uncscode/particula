import test from 'node:test';
import assert from 'node:assert/strict';
import { downloads, numberingNote } from '../src/components/handbook-downloads.mjs';
import accessibleMath from './accessible-math.mjs';

test('only advertise a published Handbook edition', () => {
  assert.deepEqual(downloads(''), []);
  assert.deepEqual(downloads(), downloads('v0.1.1'));
  for (const invalid of ['2027.01.1', 'v01.0.0', 'v1', '1.0.0', 'v0.1.0-rc1']) {
    assert.throws(() => downloads(invalid));
  }
  assert.equal(downloads('v1.0.0').length, 2);
  assert.throws(() => downloads('../latest'));
  const base = 'https://github.com/uncscode/particula/releases/download/handbook-v0.1.1/';
  assert.deepEqual(downloads('v0.1.1').map(file => file.url),
    [base + 'particula-handbook.pdf', base + 'particula-handbook.epub']);
});

test('only the five-part v0.1.1 downloads need the numbering note', () => {
  assert.match(numberingNote('v0.1.1'), /five parts.*seven.*permanent key.*6\.1/);
  assert.equal(numberingNote(), numberingNote('v0.1.1'));
  for (const edition of ['', 'v0.1.0', 'v0.1.10', 'v0.2.0', 'v1.0.0']) {
    assert.equal(numberingNote(edition), '');
  }
  assert.deepEqual(downloads().map(file => file.label),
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
