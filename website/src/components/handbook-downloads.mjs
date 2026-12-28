// Set only after checking both public assets. Keep the previous edition live
// during verification of a new release.
export function downloads(edition = 'v0.1.1') {
  if (!edition) return [];
  if (!/^v(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}$/.test(edition)) throw new Error('Invalid Handbook edition');
  return ['pdf', 'epub'].map(format => ({
    label: `Download ${format.toUpperCase()} · ${edition}`,
    url: `https://github.com/uncscode/particula/releases/download/handbook-${edition}/particula-handbook.${format}`,
  }));
}
