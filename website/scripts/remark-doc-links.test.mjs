import test from 'node:test';
import assert from 'node:assert/strict';
import { createMarkdownProcessor } from '@astrojs/markdown-remark';
import { unified } from 'unified';
import remarkDirective from 'remark-directive';
import remarkMdx from 'remark-mdx';
import remarkParse from 'remark-parse';
import remarkDocLinks from './remark-doc-links.mjs';

test('renders the full clock times in a linked chart description', async () => {
  const description = 'Station reading at 12:10 and upwind change at 12:20';
  const url = '/images/chart.svg?start=12:10#station';
  const processor = await createMarkdownProcessor({
    remarkPlugins: [remarkDocLinks, remarkDirective],
  });
  const { code } = await processor.render(
    `[![${description}](https://particula.science${url} "Readings")](../study.md)`,
    { fileURL: new URL('file:///site/src/content/docs/guide/test.md') },
  );
  assert.equal(code.match(/<img [^>]*alt="([^"]*)"/)?.[1], description);
  assert.ok(code.includes(`src="${url}"`));
  assert.ok(code.includes('title="Readings"'));
  assert.ok(code.includes('href="/study/"'));
});

test('keeps directives intact around a reference image with formatted times', () => {
  const processor = unified().use(remarkParse).use(remarkDocLinks).use(remarkDirective);
  const source = ':::note[Timing]\n![H:C at **05:09** and 05:30][chart]\n\n:badge[UTC]\n:::\n\n[chart]: /chart.svg';
  const [aside, definition] = processor.parse(source).children;
  assert.equal(aside.type, 'containerDirective');
  assert.equal(aside.name, 'note');
  const image = aside.children[1].children[0];
  assert.equal(image.type, 'imageReference');
  assert.equal(image.alt, 'H:C at 05:09 and 05:30');
  assert.equal(image.identifier, definition.identifier);
  const badge = aside.children[2].children[0];
  assert.equal(badge.type, 'textDirective');
  assert.equal(badge.name, 'badge');
  assert.deepEqual(badge.children.map(node => node.value), ['UTC']);
});

test('retains brackets and braces next to clock times without losing label text', async () => {
  const processor = await createMarkdownProcessor({
    remarkPlugins: [remarkDocLinks, remarkDirective],
  });
  const { code } = await processor.render(
    '![At 12:10[UTC] and 12:20[**UTC**]{.local}](/chart.svg)',
  );
  assert.ok(code.includes('alt="At 12:10[UTC] and 12:20[UTC]{.local}"'));
});

test('uses Markdown link, emphasis and entity rules after a clock time', async () => {
  const processor = await createMarkdownProcessor({
    remarkPlugins: [remarkDocLinks, remarkDirective],
  });
  const source = [
    '![At 12:10[UTC](https://example.com/utc) and 12:20{tz="**UTC** &amp; GMT"}](/chart.svg)',
    '> ![At 12:10[UTC][zone]\n> and 12:20](/second.svg)',
    '![At 12:10{tz="12:20[**UTC**]"}](/third.svg)',
    '![Outer ![inner 12:10[UTC](https://example.org/utc)](/inner.svg)](/outer.svg)',
    '![At _12:10_-UTC and __12:20__-UTC](/emphasis.svg)',
    '[zone]: /utc',
  ].join('\n\n');
  const plain = await createMarkdownProcessor();
  assert.equal((await processor.render(source)).code, (await plain.render(source)).code);
});

test('resolves image definitions immediately inside a Starlight note', () => {
  const processor = unified().use(remarkParse).use(remarkDocLinks).use(remarkDirective);
  const source = ':::note[Timing]\n[plot]: /chart.svg\n\n![At 12:10 and 12:20][plot]\n:::';
  const [note] = processor.parse(source).children;
  assert.equal(note.children.at(-1).children[0].alt, 'At 12:10 and 12:20');
});

test('preserves MDX components, expressions and inline elements in image labels', () => {
  const processor = unified().use(remarkParse).use(remarkMdx).use(remarkDocLinks).use(remarkDirective);
  const source = '<Box>\n![At 12:10 and 12:20 <b>UTC</b>](/chart.svg)\n</Box>\n\n![Chart at {timezone}](https://example.org/chart.svg)';
  const [box, paragraph] = processor.parse(source).children;
  assert.equal(box.children[0].children[0].alt, 'At 12:10 and 12:20 UTC');
  assert.equal(paragraph.children[0].alt, 'Chart at timezone');
});

test('a directive with non-JSX attributes cannot change other MDX chart labels', () => {
  const processor = unified().use(remarkParse).use(remarkMdx).use(remarkDocLinks).use(remarkDirective);
  const source = [
    'Label:station{.local}.',
    '![At 12:10[**UTC**](https://example.org/utc) and 12:20](/chart.svg)',
    '![At 12:10{.local} and 12:20](/other.svg)',
  ].join('\n\n');
  const [, chart, other] = processor.parse(source).children;
  assert.equal(chart.children[0].alt, 'At 12:10UTC and 12:20');
  assert.equal(other.children[0].alt, 'At 12:10{.local} and 12:20');
});

test('keeps published-site links in the local preview without changing literals', () => {
  const value = '[API][reference]\n\n[reference]: https://uncscode.github.io/particula/API/particula/aerosol/?view=all#Aerosol\n\n```text\nhttps://uncscode.github.io/particula/API/\n```\n\n[Elsewhere](https://uncscode.github.io/another-project/)';
  const processor = unified().use(remarkParse).use(remarkDocLinks);
  const tree = processor.runSync(processor.parse(value), { path: '/site/src/content/docs/examples/test.md' });
  assert.equal(tree.children[1].url, '/API/particula/aerosol/?view=all#Aerosol');
  assert.equal(tree.children[2].value, 'https://uncscode.github.io/particula/API/');
  assert.equal(tree.children[3].children[0].url, 'https://uncscode.github.io/another-project/');
});

test('uses root paths for the custom domain and relative homepage links', () => {
  const value = '[Guide](https://particula.science/guide/?a=b#setup)\n\n[Home](../index.md)';
  const processor = unified().use(remarkParse).use(remarkDocLinks);
  const tree = processor.runSync(processor.parse(value), { path: '/site/src/content/docs/guide/test.md' });
  assert.equal(tree.children[0].children[0].url, '/guide/?a=b#setup');
  assert.equal(tree.children[1].children[0].url, '/');
});

test('gives registered TOCs their print size and leaves report plots at native size', () => {
  const processor = unified().use(remarkParse).use(remarkDocLinks);
  const source = '![TOC](/images/dunne-cloud/formation-toc.svg)\n\n![Data](/images/dunne-cloud/warm-ensemble.png)';
  const tree = processor.runSync(processor.parse(source), { path: '/site/src/content/docs/studies/test.md' });
  assert.deepEqual(tree.children[0].children[0].data.hProperties, { width: 288, height: 288 });
  assert.equal(tree.children[1].children[0].data, undefined);
});

test('groups the registered study image with its abstract, preserving footnotes and links', () => {
  const processor = unified().use(remarkParse).use(remarkDocLinks);
  const value = '![Droplets](/images/pi-chamber-lidar/graphical-abstract.svg)[^emblem]\n\nRead the [measured gain](#gain).\n\n## Next\n\n[^emblem]: Attribution';
  const tree = processor.parse(value);
  const [figure, abstract, heading] = tree.children;
  processor.runSync(tree, { path: '/site/src/content/docs/studies/literature/pi-chamber-lidar/index.md' });
  assert.equal(tree.children[0].data.hName, 'section');
  assert.deepEqual(tree.children[0].children, [figure, abstract]);
  assert.equal(tree.children[1], heading);
});

test('pairs a Python study after its execution banner, only on its own page', () => {
  const processor = unified().use(remarkParse).use(remarkDocLinks);
  const value = 'Archived run.\n\n## Comparison\n\n![Growth](/images/glyoxal-chamber/graphical-abstract.svg)\n\nMeasured growth.\n\nSecond paragraph.';
  const study = 'studies/literature/evaporation-and-uptake/glyoxal_chamber.md';
  const render = (source, page) => processor.runSync(processor.parse(source), { path: '/site/src/content/docs/' + page });
  assert.deepEqual(render(value, study).children.map(n => n.type), ['paragraph', 'heading', 'studyIntro', 'paragraph']);
  assert.ok(render(value, 'studies/literature/index.md').children.every(n => n.type !== 'studyIntro'));
  assert.ok(render(value.replace('Measured growth.', '## Heading'), study).children.every(n => n.type !== 'studyIntro'));
});

test('Handbook covers follow part routes, including the renumbered measurement volume', async () => {
  const processor = await createMarkdownProcessor({ remarkPlugins: [remarkDocLinks] });
  const render = async (path, md) => (await processor.render(md, {
    fileURL: new URL('file:///site/src/content/docs/theory/' + path),
  })).code;
  const route = 'parts/part-ii/';
  const subtitle = '*[Making the Invisible Measurable](parts/part-ii/index.md)*';
  const outline = await render('index.md', subtitle + '\n\n### Part III\n\n' + subtitle);
  assert.equal(outline.match(/data-handbook-cover/g)?.length, 1);
  assert.ok(outline.includes('<a href="/theory/parts/part-ii/"><img src="/handbook/v0.2.0/part-3.webp" alt=""'));
  const intro = await render(route + 'index.md', '*Making the Invisible Measurable*');
  assert.match(intro, /part-3\.webp" alt="Part cover. Light scatters/);
  assert.doesNotMatch(await render(route + 'subject-index.md', 'Index'), /data-handbook-cover/);
});
