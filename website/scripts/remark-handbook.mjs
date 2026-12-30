import { slug } from 'github-slugger';

// Keep addresses in the permanent namespace. Only labels in the reading
// text change. A section key is a string (10.1 and 10.10 are distinct).
export default function remarkHandbook(numbers) {
  const number = key => numbers[key] ?? key;

  function prose(value) {
    return value.replace(
      /(?:§+\s*|\b(?:sections?|equations?|figures?|tables?|eq\.)\s+)\d+\.\d+(?:\.\d+)*(?:(?:\s+(?:and|to|or)\s+|[–-])\d+\.\d+(?:\.\d+)*)*/gi,
      label => {
        // Short figure, table and equation numbers belong to cited works.
        if (!/^(§|section)/i.test(label) && !/\d+\.\d+\.\d+\.\d+/.test(label)) return label;
        return label.replace(/(?<![\d.])\d+\.\d+/g, number);
      },
    );
  }

  return (tree, file) => {
    const source = String(file.path ?? '').replaceAll('\\', '/');
    if (!source.includes('/src/content/docs/')) return;
    const key = source.includes('/src/content/docs/theory/') && String(file.value).match(/^<a id="theory-(\d+\.\d+)"><\/a>$/m)?.[1];
    let sources = false;

    function visit(node, internal = '') {
      if (node.type === 'link') {
        if (!node.url.startsWith('/theory/') && !node.url.startsWith('#theory-')) return;
        internal = node.url;
      }
      if (node.type === 'heading' && key) {
        const title = node.children[0]?.value;
        if (node.depth === 2 && title === 'Sources') sources = true;
        const display = title?.startsWith(key + '.') && node.depth === 2
          ? number(key) + title.slice(key.length) : title && prose(title);
        if (node.children.length === 1 && title && display !== title) {
          // Retain the original human-readable subsection bookmark as well
          // as the explicit theory-* anchor immediately before it.
          node.data ??= {};
          node.data.hProperties ??= {};
          node.data.hProperties.id ??= slug(title);
          node.children[0].value = display;
          return;
        }
      }
      if (node.type === 'text') {
        // A short caption is local only when its own figure link confirms it.
        const figure = internal.match(/#theory-(\d+\.\d+)-fig(\d+)$/);
        if (figure && node.value === `Figure ${figure[1]}.${figure[2]}.`) {
          node.value = `Figure ${number(figure[1])}.${figure[2]}.`;
        } else if (internal && /^\d+\.\d+(?:\.\d+)*(?: ¶\d+)?$/.test(node.value)) {
          node.value = node.value.replace(/^\d+\.\d+/, number);
        } else if (internal || (key && !sources)) {
          node.value = prose(node.value);
        }
      }
      if (key && !sources && node.type === 'html') {
        node.value = node.value.replace(/(<img\s[^>]*?\balt=")([^"]*)"/g,
          (_, start, text) => `${start}${prose(text)}"`);
        node.value = node.value.replace(/<summary>([^<]+)<\/summary>/g,
          (_, text) => `<summary>${prose(text)}</summary>`);
      }
      node.children?.forEach(child => visit(child, internal));
    }
    visit(tree);
  };
}
