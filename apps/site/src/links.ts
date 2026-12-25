export const repo = 'https://github.com/dbrrt/zlama';

/** The address of the home page, with a slash at the end. */
export const home = import.meta.env.BASE_URL.replace(/\/?$/, '/');

const docsUrl = import.meta.env.PUBLIC_DOCS_URL?.replace(/\/$/, '');

/** A page of docs/. It is on the docs site when PUBLIC_DOCS_URL is set, and on GitHub otherwise. */
export function docs(page = 'index', anchor = '') {
  const hash = anchor && `#${anchor}`;
  if (!docsUrl) return `${repo}/blob/main/docs/${page}.mdx${hash}`;
  return page === 'index' ? `${docsUrl}/${hash}` : `${docsUrl}/${page}/${hash}`;
}
