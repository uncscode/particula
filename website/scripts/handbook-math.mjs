// Compile the same TeX input and package set as rehype-mathjax, stopping
// before SVG typesetting so readers can navigate native MathML.
import { SVG } from 'mathjax-full/js/output/svg.js';
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { SerializedMmlVisitor } from 'mathjax-full/js/core/MmlTree/SerializedMmlVisitor.js';
import { STATE } from 'mathjax-full/js/core/MathItem.js';
import { readFileSync } from 'node:fs';

RegisterHTMLHandler(liteAdaptor());
const doc = mathjax.document('', { OutputJax: new SVG(), InputJax: new TeX({ packages: AllPackages }) });
const visitor = new SerializedMmlVisitor();
const inputs = JSON.parse(readFileSync(0, 'utf8'));
for (const [tex, display] of inputs) {
  const root = doc.convert(tex, { display, end: STATE.COMPILED });
  const xml = visitor.visitTree(root);
  if (xml.includes('<merror')) throw new Error(tex);
  console.log(JSON.stringify(xml));
}
