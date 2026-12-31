import HandbookCards from '@components/HandbookCards.astro';
import StudyCarousel from '@components/StudyCarousel.astro';
import { CardGrid, LinkCard } from '@astrojs/starlight/components';

<a id="particula"></a>

## Featured literature studies

<StudyCarousel
  label="Featured literature studies"
  literatureLink
  featured={[
    "williams-flats-smoke",
    "pi-chamber-lidar",
    "angle-glycine",
    "cloud-1833",
    "wagner-cirrus",
    "jeju-chamber",
  ]}
/>

## The Particula Handbook

<HandbookCards />

## Work with Particula

<CardGrid>
  <LinkCard title="Build a simulation" description="Choose a particle population and combine processes on the CPU or GPU." href="/guide/" />
  <LinkCard title="Run a study" description="Start from a worked calculation, inspect its outputs, and adapt the Python script." href="/studies/" />
  <LinkCard title="Explore the theory" description="Trace condensation, collisions, and transport back to their governing equations." href="/theory/" />
  <LinkCard title="Look up an API" description="Find the inputs, units, and return values for a Particula function." href="/api/" />
  <LinkCard title="Use agent skills" description="Set up an assistant to design simulations and analyze results." href="/guide/agent-plugins/" />
  <LinkCard title="Contribute" description="Add a physical model, test a calculation, or share a worked example." href="/contribute/" />
</CardGrid>
