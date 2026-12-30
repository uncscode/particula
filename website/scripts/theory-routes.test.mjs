import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { comparison, selectTheoryRoutes } from './theory-routes.mjs';

const smoke = [
  '/contribute/templates/theory-section/',
  '/theory/clouds/kohler-activation/',
  '/theory/dynamics/balanced-flow/',
  '/theory/dynamics/boundary-layer/',
  '/theory/dynamics/general-dynamic-equation/',
  '/theory/marine/spray-drops/',
];
const optics = '/theory/optics/phase-functions/';
const climate = '/theory/climate/';
const all = [...smoke, optics, climate, '/theory/a/', '/theory/b/', '/theory/c/', '/theory/d/'];
const inputs = {
  'docs/theory/index.md': [],
  'docs/theory/optics/phase-functions.md': [optics],
  'docs/theory/climate/index.md': [climate],
  'docs/theory/dynamics/boundary-layer.md': [smoke[3]],
  'docs/images/shared.svg': [climate, optics],
};
const pick = (files, tree = 'a', pages = all) => selectTheoryRoutes(pages, inputs, { tree, files }).routes;

test('six fixed pages plus two distinct rotating pages per tree', () => {
  const files = ['particula/gas/model.py', 'docs/guide/start.md'];
  const chosen = pick(files);
  assert.deepEqual(chosen.slice(0, 6), smoke);
  assert.equal(new Set(chosen).size, 8);
  assert.deepEqual(pick(['docs/studies/report.md']), chosen);
  assert.deepEqual(pick(files, 'a', [...all].reverse()).reverse(), chosen);
  assert.notDeepEqual(pick(files, 'b'), chosen);
  assert.throws(() => pick(files, 'a', all.slice(1)), /missing Theory/);
});

test('book content and tooling always get the full suite, even in mixed diffs', () => {
  const chapter = 'docs/theory/optics/phase-functions.md';
  for (const file of [
    chapter, 'docs/theory/climate/index.md', 'docs/theory/index.md',
    'docs/images/shared.svg', 'docs/contribute/theory-style.md',
    'docs/contribute/templates/theory-section.md', 'scripts/tests/handbook_science_test.py',
    'scripts/tests/docs_theory_test.py', '.github/workflows/handbook.yml',
    'website/handbook/README.md', 'website/handbook/VERSION',
    'website/handbook/release.py', 'website/handbook/test_release.py',
    'website/handbook/fonts.sh', 'website/handbook/sources.csv',
    'website/src/components/handbook-downloads.mjs', 'website/scripts/handbook.test.mjs',
    'website/navigation.json', 'website/topics.json',
  ]) {
    assert.deepEqual(pick(['particula/gas/model.py', file]), all, file);
  }
  assert.deepEqual(pick([chapter, 'website/navigation.json', 'website/topics.json']), all);
});

test('independent citation reports, records and standalone studies can sample', () => {
  const records = [
    'particula/citations/catalog/optics/methods.json',
    'particula/citations/catalog/optics/works.csl.json',
    'scripts/citation_coverage/gpu.md',
    'scripts/citation_coverage/condensation.md',
    'scripts/citation_coverage/records/optics-angular.json',
  ];
  const studies = ['studies/sunlight/day.py', 'studies/sunlight/README.md',
    'studies/sunlight/case-v1.json', 'studies/cloud-1833/data/values.csv'];
  assert.deepEqual(pick([...records, ...studies]), pick(['readme.md']));
  for (const file of [
    'particula/citations/catalog/optics/schema.json', 'scripts/citation_coverage/summary.json',
    'scripts/citation_coverage/records/gpu.md', 'scripts/citation_coverage/report.md.bak',
    'scripts/citation_coverage/review.py', 'scripts/other/gpu.md',
    'studies/sunlight/page.astro', 'website/handbook/sources.csv', 'docs/theory/index.md',
  ]) {
    assert.deepEqual(pick([...records, file]), all, file);
  }
  // A registered book input wins over the independent path rules.
  for (const file of [...records, ...studies]) {
    const report = { ...inputs, [file]: [optics] };
    assert.deepEqual(selectTheoryRoutes(all, report, { files: [file], tree: 'a' }).routes, all);
  }
});

test('independent tooling keeps the sample', () => {
  const independent = [
    '.github/workflows/pypi.yml', 'scripts/ci_queue_replay.py',
    'plugins/particula-helper/skills/particula-aerosol-chemistry/SKILL.md',
    'plugins/particula-helper/opencode/payload/skills/particula-aerosol-chemistry/SKILL.md',
    'plugins/particula-helper/references/repository-validation.md',
    'plugins/particula-helper/opencode/payload/references/repository-validation.md',
    'packages/particula-aiomfac/src/particula_aiomfac/reservoirs.py',
    'packages/particula-aiomfac/tests/test_species_reservoirs.py',
  ];
  assert.deepEqual(pick(independent), pick(['readme.md']));
  for (const file of [
    '.github/workflows/documentation.yml', 'website/handbook/part_indexes.py',
    'website/handbook/sources.csv', 'plugins/particula-helper/plugin.json',
    'packages/particula-aiomfac/pyproject.toml',
    'packages/particula-aiomfac/src/particula_aiomfac/__init__.py',
    'website/src/components/TheorySection.astro', 'docs/images/untracked.svg',
  ]) {
    assert.deepEqual(pick([...independent, file]), all, file);
  }
});

test('full coverage for default runs, unknown paths and shared inputs', () => {
  assert.deepEqual(pick([]), all);
  assert.deepEqual(selectTheoryRoutes(all, inputs, null).routes, all);
  assert.deepEqual(selectTheoryRoutes(all, null, { files: ['readme.md'] }).routes, all);
  assert.deepEqual(pick(['website/navigation.json']), all);
  for (const file of [
    'website/src/styles/theory.css', 'website/src/components/TheorySection.astro',
    'website/scripts/theory-routes.mjs', 'website/package-lock.json',
    'docs/contribute/templates/theory-section.md', 'docs/images/plot.svg',
    'docs/theory/deleted.md', 'scripts/docs_site.py', 'particula/__init__.py',
    '.github/workflows/documentation.yml', 'other',
  ]) {
    assert.deepEqual(pick(['readme.md', file]), all, file);
  }
});

test('use the full commit range, both sides of renames and no working tree edits', t => {
  const cwd = mkdtempSync(join(tmpdir(), 'theory-routes-'));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const git = (...args) => execFileSync('git', args, { cwd, encoding: 'utf8' }).trim();
  function commit() {
    git('add', '-A');
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.org',
      'commit', '--no-gpg-sign', '-qm', 'test');
  }
  git('init', '-q');
  writeFileSync(join(cwd, 'old name.md'), 'page');
  commit();
  const base = git('rev-parse', 'HEAD');
  renameSync(join(cwd, 'old name.md'), join(cwd, 'readme.md'));
  commit();
  writeFileSync(join(cwd, 'another.md'), 'next change');
  commit();
  writeFileSync(join(cwd, 'uncommitted.md'), 'ignore');
  assert.deepEqual(comparison(base, cwd), {
    tree: git('rev-parse', 'HEAD^{tree}'),
    files: ['another.md', 'old name.md', 'readme.md'],
  });
  for (const invalid of [undefined, '', 'HEAD^', '0'.repeat(40)]) {
    assert.deepEqual(comparison(invalid, cwd), null);
  }
});

test('sample registered studies with all referring articles and two extra pages', () => {
  const study = 'docs/studies/validation/optics.py';
  const home = 'docs/studies/validation/optics/index.md';
  const linked = 'website/results/optics/figure-1-1.png';
  const embedded = 'website/results/optics/figure-2-1.png';
  const manifest = 'website/results/optics/manifest.json';
  const readers = [optics, climate];
  const report = {
    ...inputs, [study]: readers, [home]: readers,
    [linked]: readers, [manifest]: readers, [embedded]: all,
  };
  const sample = files => selectTheoryRoutes(all, report, { files, tree: 'a' }).routes;
  assert.deepEqual(sample([embedded]), all);
  for (const file of [study, home, linked, manifest]) {
    const chosen = sample([file, 'scripts/citation_coverage/records/optics-angular.json']);
    assert.deepEqual(chosen.slice(0, 8), [...smoke, optics, climate]);
    assert.equal(chosen.length, 10);
  }
  assert.deepEqual(selectTheoryRoutes(all.slice(0, 9), report, {
    files: [study], tree: 'a',
  }).routes, all.slice(0, 9));
  for (const unknown of ['website/results/optics/deleted.png', 'docs/studies/unknown.py',
    'website/examples.json', 'website/src/components/HandbookDownloads.astro']) {
    assert.deepEqual(sample([study, unknown]), all);
  }
});
