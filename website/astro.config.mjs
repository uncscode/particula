import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { unified } from '@astrojs/markdown-remark';
import starlightPydocs, { pydocsSidebarGroup } from 'starlight-pydocs';
import { pluginCollapsibleSections } from '@expressive-code/plugin-collapsible-sections';
import remarkMath from 'remark-math';
import remarkHandbook from './scripts/remark-handbook.mjs';
import handbookNumbers from './.cache/handbook-numbers.json';
import remarkMkdocs from './scripts/remark-mkdocs.mjs';
import remarkDocLinks from './scripts/remark-doc-links.mjs';
import rehypeMathjax from './scripts/accessible-math.mjs';
import remarkMermaid from './scripts/remark-mermaid.mjs';
import watchSources from './scripts/watch-sources.mjs';
import navigation from './navigation.json';
import catalog from './.cache/studies.json';
function sidebarItem(entry) {
  return entry.items
    ? { label: entry.label, collapsed: true, items: entry.items.map(sidebarItem) }
    : { label: entry.label, slug: entry.slug };
}

export default defineConfig({
  site: 'https://particula.science',
  base: '/',
  trailingSlash: 'always',
  // Keep V8 from serializing the entire documentation store in one string (#2369).
  experimental: { collectionStorage: 'chunked' },
  vite: { plugins: [watchSources()] },
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath, remarkMkdocs, remarkDocLinks, [remarkHandbook, handbookNumbers], remarkMermaid],
      rehypePlugins: [rehypeMathjax],
    }),
  },
  integrations: [starlight({
    title: 'Particula',
    description: 'Aerosol science, from first principles to simulation.',
    logo: { light: '../brand/logos/horizontal-light.svg', dark: '../brand/logos/horizontal-dark.svg', replacesTitle: true },
    favicon: '/images/icon_dark.svg',
    social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/uncscode/particula' }],
    customCss: ['./src/styles/custom.css'],
    components: {
      Head: './src/components/Head.astro',
      MarkdownContent: './src/components/MarkdownContent.astro',
      Header: './src/components/Header.astro',
      Hero: './src/components/Hero.astro',
      Sidebar: './src/components/Sidebar.astro',
      PageFrame: './src/components/PageFrame.astro',
      TwoColumnContent: './src/components/TwoColumnContent.astro',
    },
    expressiveCode: { plugins: [pluginCollapsibleSections()], shiki: { langs: ['python', 'bash', 'json', 'text'] } },
    plugins: [starlightPydocs({
      packages: [{
        name: 'particula', base: 'API/particula', source: { file: '.cache/griffe.json' },
        docstringStyle: 'google',
        filters: { private: true, special: true },
        sourceLink: { host: 'github', repo: 'uncscode/particula', ref: 'main', root: '..' },
      }],
    })],
    sidebar: navigation.map((group) => group.label === 'API'
      ? { label: 'API', collapsed: true, items: [{ label: 'API overview', slug: 'api' }, pydocsSidebarGroup] }
      : group.label === 'Studies' ? sidebarItem({ label: 'Studies', items: catalog.navigation }) : group),
  })],
});
