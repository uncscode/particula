import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';

export const showcase = '/contribute/templates/theory-section/';
export const navigationPage = '/theory/dynamics/boundary-layer/';

const representatives = [
  showcase,                                    // Template download and authoring controls
  navigationPage,                              // Deep arrival and chapter navigation
  '/theory/clouds/kohler-activation/',           // Long derivations
  '/theory/dynamics/balanced-flow/',             // Wide tables
  '/theory/dynamics/general-dynamic-equation/',  // Multiple figures
  '/theory/marine/spray-drops/',                 // Dense citations
];

// These also match the general contributor and Python test rules below.
const bookFiles = new Set([
  'docs/contribute/theory-style.md',
  'scripts/tests/docs_theory_test.py',
  'scripts/tests/handbook_science_test.py',
]);

const independentFiles = new Set([
  '.github/workflows/pypi.yml',
  'scripts/ci_queue_replay.py',
  'docs/index.md',
  'readme.md',
]);

// Compare the complete checked-out merge result, including every queued PR.
// Treat renames as deletion + addition so neither side can escape selection.
export function comparison(base, cwd = new URL('../../', import.meta.url)) {
  if (!/^[a-f0-9]{40}$/.test(base)) return null;
  const git = (...args) => execFileSync('git', args, {
    cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'],
  });
  try {
    const tree = git('rev-parse', 'HEAD^{tree}').trim();
    const diff = git('diff', '--name-only', '--no-renames', '-z', base, tree, '--');
    return { tree, files: diff.split('\0').filter(Boolean) };
  } catch {
    return null;
  }
}

export function selectTheoryRoutes(all, inputs, change) {
  if (!change?.files.length || !inputs) return { routes: all, reason: 'full run or unavailable diff' };
  const { files, tree } = change;
  const selected = new Set(representatives);
  for (const path of selected) {
    if (!all.includes(path)) throw new Error('Update missing Theory representative: ' + path);
  }

  for (const file of files) {
    if (bookFiles.has(file)) return { routes: all, reason: 'Handbook or Theory change' };
    if (Object.hasOwn(inputs, file)) {
      // Registered studies are linked from articles. Chapters, figures and
      // any other direct book inputs require every page, even in mixed diffs.
      if (!file.startsWith('docs/studies/') && !file.startsWith('website/results/')) {
        return { routes: all, reason: 'Handbook or Theory change' };
      }
      for (const path of inputs[file]) {
        if (!all.includes(path)) throw new Error('Unknown verified Theory route: ' + path);
        selected.add(path);
      }
      continue;
    }
    // Only known independent changes get the shorter suite. Site tooling,
    // templates, versions and unfamiliar paths use every route.
    if (file !== 'particula/__init__.py' &&
        /^(particula|examples_tests|scripts\/tests)\/.+\.py$/.test(file)) continue;
    if (/^docs\/(guide|contribute|studies)\/.+\.md$/.test(file) &&
        !file.startsWith('docs/contribute/templates/')) continue;
    if (independentFiles.has(file)) continue;
    // The Python catalog, its audit records and top-level coverage reports
    // are separate from chapter references and Handbook credits.
    if (/^particula\/citations\/catalog\/[^/]+\/(methods|works\.csl)\.json$/.test(file) ||
        /^scripts\/citation_coverage\/[^/]+\.md$/.test(file) ||
        /^scripts\/citation_coverage\/records\/[^/]+\.json$/.test(file)) continue;
    if (/^studies\/[^/]+\/.+\.(py|md|csv|json)$/.test(file)) continue;
    if (/^plugins\/particula-helper\/(opencode\/payload\/)?(skills\/[^/]+\/SKILL|references\/repository-validation)\.md$/.test(file)) continue;
    if (!file.endsWith('/__init__.py') &&
        /^packages\/particula-aiomfac\/(src\/particula_aiomfac|tests)\/[^/]+\.py$/.test(file)) continue;
    return { routes: all, reason: 'shared or unclassified change' };
  }
  // Rank only the remaining pages. Identical Git trees reproduce the same
  // sample across retries and rebases, independent of manifest ordering.
  const rotating = all.filter(path => !selected.has(path))
    .map(path => ({ path, rank: createHash('sha256').update(tree + path).digest() }))
    .sort((a, b) => a.rank.compare(b.rank))
    .slice(0, 2)
    .map(item => item.path);
  for (const path of rotating) selected.add(path);
  return {
    routes: all.filter(path => selected.has(path)),
    reason: `representatives + affected pages, rotating ${rotating.join(', ') || 'none left'}`,
  };
}
