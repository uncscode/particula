// Set only after checking both public assets. Keep the previous edition live
// during verification of a new release.
const publishedEdition = 'v0.1.1';

export function numberingNote(edition = publishedEdition) {
  if (edition !== 'v0.1.1') return '';
  return 'The v0.1.1 downloads use five parts. The website uses seven, so section numbers can differ. ' +
    'To match passages, use the permanent key in the heading, such as 6.1 for Köhler activation.';
}

export function downloads(edition = publishedEdition) {
  if (!edition) return [];
  if (!/^v(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}$/.test(edition)) throw new Error('Invalid Handbook edition');
  return ['pdf', 'epub'].map(format => ({
    label: `Download ${format.toUpperCase()} · ${edition}`,
    url: `https://github.com/uncscode/particula/releases/download/handbook-${edition}/particula-handbook.${format}`,
  }));
}
