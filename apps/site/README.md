# zlama site

The product page, a static [Astro](https://astro.build) site. The documentation is in `docs/`, built with [OpenMint](https://github.com/dbrrt/openmint) and published beside this page, at `/docs/`.

```bash
npm ci
npm run dev      # http://localhost:4321
npm run build    # writes dist/
npm run check    # types
```

Preview the documentation from the root of the repository with `omint dev docs`.

| Variable | What it sets |
| --- | --- |
| `SITE_URL` | The public address, for the canonical link |
| `BASE_PATH` | The folder the site is served from, such as `/zlama`. Without it, the root |
| `PUBLIC_DOCS_URL` | Where `docs/` is published. Without it, docs links go to the files on GitHub |

`.github/workflows/site.yml` publishes both to GitHub Pages when a push to `main` changes them. If the address changes, change it there and in `docs/docs.json`.

The benchmark numbers on the page are those of `docs/benchmarks.mdx`. Change both together.
