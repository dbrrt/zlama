import { defineConfig } from 'astro/config';

// SITE_URL is the public address. Without it the page has no canonical link.
// BASE_PATH is the folder the site is served from, such as /zlama.
export default defineConfig({
  site: process.env.SITE_URL || undefined,
  base: process.env.BASE_PATH || '/',
});
