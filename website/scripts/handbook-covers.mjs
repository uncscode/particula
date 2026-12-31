import { downloadGroups, partCoverDirectory } from '../src/components/handbook-downloads.mjs';

// Part routes predate the seven-volume edition. Match the existing links
// instead of inferring the volume number from the slug or heading order.
const covers = new Map([
  ['part-i', 'A droplet floats beside a salt crystal and airborne mineral grains.'],
  ['weather-climate', 'Sunlit clouds rise and rain falls over water.'],
  ['part-ii', 'Light scatters inside an optical instrument.'],
  ['observations-remote-sensing', 'A satellite orbits above haze and a faint mountain lidar beam.'],
  ['part-iii', 'Sea spray rises beside a wooded headland.'],
  ['part-iv', 'The scene shows industry, a city and a river at dusk.'],
  ['part-v', 'A ringed giant hangs above a dusty, rocky moon.'],
].map(([slug, scene], index) => [
  `/theory/parts/${slug}/`, { scene, file: `part-${index + 1}.webp`, part: index + 1 },
]));

export function partDownloads(route, edition) {
  const cover = covers.get(route);
  // The complete Handbook occupies slot zero, followed by Parts I–VII.
  return cover && downloadGroups(edition)[cover.part];
}

export function partCoverFile(route) {
  return covers.get(route)?.file;
}

function image(directory, { scene, file }, outline) {
  return {
    type: 'image', url: `${directory}/${file}`, alt: outline ? '' : `Part cover. ${scene}`,
    data: { hProperties: {
      width: 480, height: 600, loading: outline ? 'lazy' : 'eager',
      'data-handbook-cover': outline ? 'outline' : 'part',
    } },
  };
}

export function addHandbookCovers(tree, source) {
  const directory = partCoverDirectory();
  if (!directory) return;
  if (source === 'theory/index.md') {
    for (const [i, heading] of tree.children.entries()) {
      if (heading.type !== 'heading' || heading.depth !== 3) continue;
      const subtitle = tree.children[i + 1]?.children?.[0];
      const link = subtitle?.type === 'emphasis' && subtitle.children[0];
      const cover = covers.get(link?.url);
      if (cover) link.children.unshift(image(directory, cover, true));
    }
  } else if (source.endsWith('/index.md')) {
    const cover = covers.get('/' + source.slice(0, -'index.md'.length));
    if (!cover) return;
    const intro = tree.children.find(node => node.type === 'paragraph');
    if (!intro) throw new Error(`Missing Handbook introduction in ${source}`);
    intro.children.unshift(image(directory, cover, false));
  }
}
