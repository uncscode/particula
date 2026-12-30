import assert from 'node:assert/strict';
import test from 'node:test';
import { createMarkdownProcessor } from '@astrojs/markdown-remark';
import remarkHandbook from './remark-handbook.mjs';

async function render(md, path = 'theory/clouds/kohler-activation.md') {
  const processor = await createMarkdownProcessor({
    remarkPlugins: [[remarkHandbook, {
      '6.1': 'II.1.1', '6.5': 'I.6.1', '10.1': 'III.1.1', '10.10': 'III.1.6',
    }]],
  });
  return (await processor.render(md, {
    fileURL: new URL('file:///site/src/content/docs/' + path),
  })).code;
}

test('use the edition number in labels but preserve permanent and historical fragments', async () => {
  const html = await render(`<a id="theory-6.1"></a>

<a id="theory-6.1.1"></a>
## 6.1.1 Water activity and curvature

[Equation 6.1.1.3](#theory-6.1.1-eq3) and [6.1.1.4](#theory-6.1.1-eq4).
**Figure 6.1.1.1.** See §6.5 and Sections 10.1 and 10.10.

[**Figure 6.1.3.**](#theory-6.1-fig3)

<details><summary>Equations 6.1.1.3–6.1.1.4</summary></details>`);
  assert.ok(html.includes('id="611-water-activity-and-curvature">II.1.1.1 Water activity'));
  assert.ok(html.includes('id="theory-6.1.1"'));
  assert.ok(html.includes('href="#theory-6.1.1-eq3">Equation II.1.1.1.3'));
  assert.ok(html.includes('href="#theory-6.1.1-eq4">II.1.1.1.4'));
  assert.ok(html.includes('Figure II.1.1.1.1.'));
  assert.ok(html.includes('href="#theory-6.1-fig3"><strong>Figure II.1.1.3.</strong>'));
  assert.ok(html.includes('§I.6.1 and Sections III.1.1 and III.1.6'));
  assert.ok(html.includes('Equations II.1.1.1.3–II.1.1.1.4'));
});

test('keep values, code, published locators and already numbered labels intact', async () => {
  const html = await render(`<a id="theory-6.1"></a>

6.1 nm, Figure 6.5, Eq. 6.5.37, Eq. 6.1.37, Figure 6.1.2, §II.1.1 and \`Section 6.1\`. [§6.1](https://example.org "Section 6.1")

## Sources

Paper, §6.1, Figure 6.1.1.1. [Section 6.5](/theory/clouds/dry-deposition/#theory-6.5)

Return to [6.1 ¶3](#theory-6.1-p3) and [6.1 nm](#theory-6.1.1-p4).`);
  assert.ok(html.includes('href="#theory-6.1-p3">II.1.1 ¶3</a>'));
  assert.ok(html.includes('>6.1 nm</a>'));
  assert.ok(html.includes('6.1 nm, Figure 6.5, Eq. 6.5.37, Eq. 6.1.37, Figure 6.1.2, §II.1.1 and <code>Section 6.1</code>'));
  assert.ok(html.includes('title="Section 6.1">§6.1</a>'));
  assert.ok(html.includes('Paper, §6.1, Figure 6.1.1.1.'));
  assert.ok(html.includes('>Section I.6.1</a>'));
  const guide = await render('§6.1 [§6.1](/theory/clouds/kohler-activation/)', 'guide/index.md');
  assert.ok(guide.startsWith('<p>§6.1 '));
  assert.ok(guide.includes('>§II.1.1</a>'));
});
