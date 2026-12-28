import mathjax from 'rehype-mathjax';

// Keep the source available to assistive technology and offline readers.
// Match the order of the math nodes before MathJax replaces them with paths.
export default function accessibleMath() {
  const render = mathjax();
  return (tree, file) => {
    const formulas = [];
    function walk(node, visit) {
      if (visit(node)) return;
      for (const child of node.children ?? []) walk(child, visit);
    }
    walk(tree, node => {
      if (node.tagName !== 'code' || !node.properties.className?.includes('language-math')) return;
      formulas.push(node.children.map(child => child.value).join('').trim());
      return true;
    });
    render(tree, file);
    let index = 0;
    walk(tree, node => {
      if (node.tagName !== 'mjx-container') return;
      const svg = node.children.find(child => child.tagName === 'svg');
      if (svg && formulas[index]) svg.properties.ariaLabel = formulas[index];
      index++;
      return true;
    });
  };
}
