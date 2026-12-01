import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

test('the CSS and JSON palettes expose the same names and colors', () => {
  const brand = new URL('../../brand/', import.meta.url);
  const css = readFileSync(new URL('design-tokens.css', brand), 'utf8');
  const palette = JSON.parse(readFileSync(new URL('colors.json', brand), 'utf8'));
  const declarations = [...css.matchAll(/--particula-([\w-]+):\s*(#[a-fA-F0-9]{6});/g)];
  assert.deepEqual(Object.fromEntries(declarations.map(([, name, color]) => [name, color])), palette);
});
