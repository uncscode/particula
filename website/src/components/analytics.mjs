export function safeReferrer(referrer, location, base) {
  try {
    const url = new URL(referrer);
    if (!['http:', 'https:'].includes(url.protocol)) return '';
    return url.origin === location.origin && url.pathname.startsWith(base)
      ? url.origin + url.pathname : url.origin;
  } catch {
    return '';
  }
}

export function matchesSite(id, origin, base, location) {
  return /^G-[A-Z0-9]+$/.test(id) && location.origin === origin &&
    location.pathname.startsWith(base);
}

export function configureTag(win, id, base, context) {
  // Enhanced measurement can read its document URL independently of gtag fields.
  // Execute it on a same-origin document containing only the public page context.
  const replaceLocation = win.history.replaceState.bind(win.history);
  function updateFrame(page) {
    replaceLocation(null, '', page.page_location);
    win.document.title = page.page_title;
  }
  updateFrame(context);
  win.dataLayer = [];
  function gtag() { win.dataLayer.push(arguments); }
  gtag('set', context);
  gtag('config', id, {
    ...context, cookie_path: base, cookie_domain: 'none',
    allow_google_signals: false, allow_ad_personalization_signals: false,
  });
  gtag('js', new Date());
  const tag = win.document.createElement('script');
  tag.async = true;
  tag.referrerPolicy = 'no-referrer';
  tag.src = 'https://www.googletagmanager.com/gtag/js?id=' + id;
  win.document.head.append(tag);
  return (event, parameters) => {
    if (event === 'page_view') {
      updateFrame(parameters);
      gtag('set', parameters);
      context = parameters;
    }
    gtag('event', event, { ...context, ...parameters, send_to: id });
  };
}

export function startAnalytics(win, id, base) {
  const { document, location } = win;
  const frame = document.createElement('iframe');
  frame.hidden = true;
  frame.title = 'Documentation analytics';
  frame.referrerPolicy = 'no-referrer';
  frame.src = base + 'analytics-frame.html';
  const initial = {
    page_location: location.origin + location.pathname,
    page_referrer: safeReferrer(document.referrer, location, base),
    page_title: document.title,
  };
  let currentPage = initial.page_location;
  const pending = [];
  let send = (event, parameters) => pending.push([event, parameters]);
  frame.addEventListener('load', () => {
    send = configureTag(frame.contentWindow, id, base, initial);
    for (const [event, parameters] of pending) send(event, parameters);
    pending.length = 0;
  }, { once: true });
  const listeners = new AbortController();
  document.addEventListener('particula:topic-navigation', () => {
    const page = location.origin + location.pathname;
    if (page === currentPage) return;
    send('page_view', { page_location: page, page_referrer: currentPage, page_title: document.title });
    currentPage = page;
  }, { signal: listeners.signal });
  document.addEventListener('particula:share', ({ detail: method }) => {
    if (method === 'native_share' || method === 'copy_link') {
      send('share', { method, content_type: 'page', item_id: location.pathname });
    }
  }, { signal: listeners.signal });
  document.addEventListener('click', (event) => {
    const link = event.target.closest?.('a[download][data-example-key]');
    if (link) send('example_download', {
      example_key: link.dataset.exampleKey, file_extension: link.dataset.exampleFormat,
      file_name: link.download,
    });
  }, { signal: listeners.signal });
  document.body.append(frame);
  return () => {
    listeners.abort();
    if (frame.contentWindow) frame.contentWindow['ga-disable-' + id] = true;
    frame.remove();
  };
}
