// Chromium renders the same SVG text, markers and paths used in print.
// Set the viewport explicitly even for figures with only a viewBox.
async ({source, formula}) => {
  const svg = new DOMParser().parseFromString(source, 'image/svg+xml').documentElement;
  if (svg.localName !== 'svg') throw new Error(svg.textContent.slice(0, 200));
  const {width, height, y} = svg.viewBox.baseVal;
  if (!(width > 0 && height > 0)) throw new Error('Missing SVG viewBox');
  const canvas = document.createElement('canvas');
  // MathJax uses 1000 units per em. Allow zoom without huge bitmaps.
  const scale = (formula ? Math.min(0.056, 4096 / Math.max(width, height))
                         : 1600 / Math.max(width, height));
  canvas.width = Math.ceil(width * scale);
  canvas.height = Math.ceil(height * scale);
  svg.setAttribute('width', canvas.width);
  svg.setAttribute('height', canvas.height);
  const blob = new Blob([new XMLSerializer().serializeToString(svg)], {type: 'image/svg+xml'});
  const image = new Image();
  image.src = URL.createObjectURL(blob);
  try {
    await image.decode();
    const ctx = canvas.getContext('2d');
    ctx.drawImage(image, 0, 0);
    return [canvas.toDataURL().split(',')[1], width / 1000, (y + height) / 1000];
  } finally {
    URL.revokeObjectURL(image.src);
  }
}
