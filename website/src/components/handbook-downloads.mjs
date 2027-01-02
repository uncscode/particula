// Switch only after verifying the public files. Part titles belong to the
// released edition and must stay fixed if the online outline changes.
const publishedEdition = 'v0.2.2';
const sevenParts = [
  ['I', 'Foundations of Aerosol Science'],
  ['II', 'Aerosols, Weather and Climate'],
  ['III', 'Aerosol Measurement and Characterization'],
  ['IV', 'Aerosol Observations and Remote Sensing'],
  ['V', 'Aerosols in Natural Systems'],
  ['VI', 'Aerosols and Human Activity'],
  ['VII', 'Planetary Aerosols and Cosmic Dust'],
];
const parts = { 'v0.2.0': sevenParts, 'v0.2.1': sevenParts, 'v0.2.2': sevenParts };

// Only show artwork verified against the selected release.
export function coverDirectory(edition = publishedEdition) {
  return Object.hasOwn(parts, edition) ? `/handbook/${edition}` : null;
}

// The three v0.2 editions share the original undated part artwork.
export function partCoverDirectory(edition = publishedEdition) {
  return ['v0.2.1', 'v0.2.2'].includes(edition) ? coverDirectory('v0.2.0') : coverDirectory(edition);
}

export function numberingNote(edition = publishedEdition) {
  if (edition !== 'v0.1.1') return '';
  return 'The v0.1.1 downloads use five parts. The website uses seven, so section numbers can differ. ' +
    'Match passages by article title, such as “Köhler theory and cloud activation”.';
}

export function downloadGroups(edition = publishedEdition) {
  if (!edition) return [];
  if (!/^v(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}$/.test(edition)) throw new Error('Invalid Handbook edition');
  const base = `https://github.com/uncscode/particula/releases/download/handbook-${edition}/particula-handbook`;
  function group(title, suffix = '') {
    const files = ['PDF', 'EPUB'].map(format => ({
      format,
      label: suffix ? `Download ${format} · ${title} · ${edition}` : `Download ${format} · ${edition}`,
      url: `${base}${suffix}.${format.toLowerCase()}`,
    }));
    return { title, files, edition };
  }
  return [
    group('Complete Handbook'),
    ...(parts[edition] ?? []).map(([number, title]) =>
      group(`Part ${number} · ${title}`, `-part-${number.toLowerCase()}`)),
  ];
}

export function downloads(edition = publishedEdition) {
  return downloadGroups(edition).flatMap(group => group.files);
}
