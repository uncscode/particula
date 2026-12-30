import { addHandbookCovers } from './handbook-covers.mjs';
import path from 'node:path';
import { fromMarkdown } from 'mdast-util-from-markdown';
import { directive } from 'micromark-extension-directive';
import { visit } from 'unist-util-visit';
import topics from '../topics.json' with { type: 'json' };

const studyFigures = new Map(topics.resources
  .filter((resource) => resource.tocFigure)
  .map(({ source, tocFigure }) => [
    source.replace(/^docs\//, '').replace(/\.py$/, '.md'),
    '/images/' + tocFigure,
  ]));
const tocImages = new Set(studyFigures.values());

// Python examples can have an execution banner before their authored opening.
function groupStudyIntro(tree, figureUrl) {
  if (!figureUrl) return;
  const index = tree.children.findIndex(node => node.type === 'paragraph'
    && node.children[0]?.type === 'image' && node.children[0].url === figureUrl);
  if (index < 0) return;
  const figure = tree.children[index];
  const abstract = tree.children[index + 1];
  if (abstract?.type !== 'paragraph' || abstract.children[0]?.type === 'image') return;
  tree.children.splice(index, 2, {
    type: 'studyIntro',
    data: { hName: 'section', hProperties: { className: ['study-intro'], ariaLabel: 'Study summary' } },
    // Place the float first so the paragraph can flow beneath it.
    children: [figure, abstract],
  });
}

// Resolve Markdown links (including multiline labels and reference definitions)
// against their generated source location. Code nodes are deliberately untouched.
export default function remarkDocLinks() {
  // remark-directive treats the minutes in 12:10 as a directive. By the
  // time Starlight restores ordinary text, image labels are already strings.
  // Supply the literal spelling while the parser still has the whole token.
  // Brackets, attributes and underscores can carry Markdown formatting.
  const complex = new WeakSet();
  const data = this.data();
  (data.fromMarkdownExtensions ??= []).push({
    enter: {
      directiveTextName(token) {
        // Nested images flatten into the outermost image's alt text.
        const image = this.stack.find(node => node.type === 'image');
        if (!image) return;
        const [text] = this.tokenStack.at(-1);
        const value = this.sliceSerialize(text);
        this.stack.at(-1).value = value;
        if (text.end.offset !== token.end.offset || value.includes('_')) {
          complex.add(image);
        }
      },
    },
  });

  const colon = ':'.charCodeAt(0);
  const inlineDirective = directive().text[colon];
  const parse = this.parser;
  this.parser = (source, file) => {
    const tree = parse(source, file);
    if (!source.includes('![')) return tree;
    const images = new Map();
    visit(tree, ['image', 'imageReference'], node => {
      if (complex.has(node)) images.set(node.position.start.offset, node);
    });
    if (!images.size) return tree;

    // Preserve block syntax, reference definitions and unrelated MDX
    // directives. Disable only the inline tokens in the selected labels.
    function recover(selected) {
      // Removing one directive can expose another inside its attributes.
      const inImage = new Uint8Array(source.length);
      for (const { position } of selected.values()) {
        inImage.fill(1, position.start.offset, position.end.offset);
      }
      const rule = {
        ...inlineDirective,
        previous(code) {
          return !inImage[this.now().offset] && inlineDirective.previous.call(this, code);
        },
      };
      const extensions = data.micromarkExtensions.map(extension =>
        extension.text?.[colon] === inlineDirective
          ? { ...extension, text: { ...extension.text, [colon]: rule } }
          : extension);
      let plain;
      try {
        plain = fromMarkdown(source, {
          ...data.settings, extensions, mdastExtensions: data.fromMarkdownExtensions,
        });
      } catch (error) {
        if (!error.source?.startsWith('micromark-extension-mdx')) throw error;
        // Invalid JSX such as {.local} needs the literal first-pass text.
        // Isolate that label so other images still get Markdown formatting.
        if (selected.size > 1) {
          const entries = [...selected];
          const middle = Math.floor(entries.length / 2);
          recover(new Map(entries.slice(0, middle)));
          recover(new Map(entries.slice(middle)));
        }
        return;
      }
      visit(plain, ['image', 'imageReference'], node => {
        const image = selected.get(node.position.start.offset);
        if (image?.position.end.offset === node.position.end.offset) {
          image.alt = node.alt;
        }
      });
    }
    recover(images);
    return tree;
  };

  return (tree, file) => {
    const filename = String(file.path ?? '').replaceAll('\\', '/');
    const marker = '/src/content/docs/';
    if (!filename.includes(marker)) return;
    const source = filename.split(marker)[1];
    function visit(node) {
      if (['link', 'image', 'definition'].includes(node.type) && node.url
        && /^https?:\/\//i.test(node.url)) {
        const target = new URL(node.url);
        if (target.host === 'particula.science') {
          node.url = target.pathname + target.search + target.hash;
        } else if (target.host === 'uncscode.github.io' && /^\/particula(?:\/|$)/.test(target.pathname)) {
          node.url = (target.pathname.slice('/particula'.length) || '/') + target.search + target.hash;
        }
      }
      if (['link', 'image', 'definition'].includes(node.type) && node.url
        && !/^(?:[a-z]+:|\/|#)/i.test(node.url)) {
        const match = node.url.match(/^([^?#]+)(.*)$/);
        if (match && /\.(?:md|mdx|ipynb)$/.test(match[1])) {
          let target = path.posix.normalize(path.posix.join(path.posix.dirname(source), decodeURI(match[1])));
          target = target.replace(/(?:^|\/)index\.(?:md|mdx)$/, '').replace(/\.(?:md|mdx|ipynb)$/, '');
          target = target.replace(/^\/+|\/+$/g, '');
          node.url = '/' + (target ? target + '/' : '') + match[2];
        }
      }
      // Display a 300 dpi PNG at the same three-inch width as a vector TOC.
      if (node.type === 'image' && tocImages.has(node.url)) {
        node.data ??= {};
        node.data.hProperties ??= {};
        Object.assign(node.data.hProperties, { width: 288, height: 288 });
      }
      node.children?.forEach(visit);
    }
    visit(tree);
    addHandbookCovers(tree, source);
    groupStudyIntro(tree, studyFigures.get(source));
    // MkDocs stripped emoji spacing and collapsed punctuation separators in
    // these published headings; retain their existing relocation destinations.
    const legacy = new Set([
      'initial-and-final-sizes-what-to-look-for',
      'time-evolution-what-to-look-for',
      'historical-terminology-unsupported-before-state',
    ]);
    const text = (node) => node.value ?? node.children?.map(text).join('') ?? '';
    function addAliases(parent) {
      if (!parent.children) return;
      parent.children = parent.children.flatMap((node) => {
      addAliases(node);
      if (node.type !== 'heading') return [node];
      const anchor = text(node).toLowerCase().replace(/[^\p{L}\p{N}_\s-]/gu, '')
        .trim().replace(/\s+/g, '-').replace(/-+/g, '-');
      return legacy.has(anchor)
        ? [{ type: 'html', value: `<a id="${anchor}"></a>` }, node]
        : [node];
      });
    }
    addAliases(tree);
  };
}
