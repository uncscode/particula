# Site analytics for Particula maintainers

Use the **Particula Documentation** GA4 web stream for
`https://particula.science/`. Its public measurement ID is
`G-L6FHQY4H4D` and its numeric stream ID is `16437100883`.
The site uses the Google tag directly. A Tag Manager container is unnecessary.

## Move reporting to particula.science

Before switching hosts, save a final report for the GitHub Pages site.
Keep the old Search Console property for historical comparisons. Record
the transition date and check the first complete day on the new host
before comparing traffic. The local report filters by hostname, so use
the new collection start date for `--activation`. Replay old snapshots
with `--replay`. Browser cookies and the Visit analytics preference are
origin-specific. Returning readers may appear as new users and may need
to set their preference again.

1. In GA4, open **Admin → Data streams → Particula Documentation** and
   [edit the stream URL](https://support.google.com/analytics/answer/9304776)
   to `https://particula.science/`. Keep the same stream, measurement ID
   and GitHub Actions variable. Check Realtime for events on the new host.
   Replace old hostname and path filters in dashboards and scheduled reports.
2. Verify the new URL-prefix property in Search Console. Check that the
   verification file in `website/public/` is served at the site root.
   Grant the reporting identity access and point the Search Console
   connector at the new property. Submit the sitemap index and inspect
   the homepage and a study. The previous property includes a path, so
   [Change of Address](https://support.google.com/webmasters/answer/9370220)
   is unavailable. Check redirects for old links and monitor indexing.
3. Check Google Ads final URLs, mobile URLs, sitelinks and tracking templates.
   Replace the old host and project prefix with the new root, preserving
   the rest of each path, query and fragment. Test the HTTPS destinations
   directly before sending traffic. Google Ads can reject
   [cross-domain redirects](https://support.google.com/adspolicy/answer/16428020).

## Read the GA4 dashboard

The dashboard is private. Contact the Particula developers to request access.

Open **Reports → Particula documentation → Website activity** in the
Particula GA4 property. **Visits and pages** shows sessions, page views,
traffic sources, landing pages and a country map. **Visitor locations**
shows sessions by region, country or city. **Shares by page** counts
successful Share actions and the readers who used the button on each page.
Google Cloud setup is only needed for the optional local reporting workflow below.

## Activate, verify or disable collection

1. In the GA4 web stream, turn off enhanced measurement for history changes,
   file downloads, outbound clicks, form interactions and site search. The
   initial Google tag configuration sends one page view per document. Moving
   between topics in the explorer also records a page view, including when
   readers use Back or Forward. The site
   supplies explicit share and example-download events. Register the
   event-scoped custom dimension **Share method** for the parameter `method`.
   Allow processing time for this dimension to appear in reporting metadata.
2. In the upstream GitHub repository, set the Actions **variable**
   `PUBLIC_GA4_MEASUREMENT_ID` to the public measurement ID above. After the
   implementation has landed, run the Documentation workflow on `main`.
   The deployment job publishes the previously built artifact. With the
   variable absent, sharing still works and the menu switch shows analytics
   as off and unavailable.
3. On the published site, leave visit analytics on and check Realtime for a page
   view, a share and an example download. If using the local report, compare
   the same date range and step conditions in GA4 after processing. Record the
   activation date and property reporting time zone.
4. To disable collection, remove the variable and rebuild/deploy on `main`.

On a configured production site, visit analytics starts on by default. The
**Visit analytics** switch at the bottom of the navigation menu turns it off or
back on. The browser remembers the choice, including a previous **Decline**,
and updates other open Particula tabs. A hidden same-origin
document gives it a canonical URL, the public page title and a sanitized
referrer. Search terms and fragments stay in the reader’s tab. Use explicit
events for engagement analysis; scrolling and time spent reading are outside
this integration’s measurement contract. The Share button and
download links also work with analytics disabled. The report covers measured
traffic and will undercount readers who decline or block collection.

## Run the optional local report

The reporting identity needs Viewer access to the GA4 property. Enable the
Analytics Data API in your Google Cloud quota project. Install the optional
reporting dependency in your local Python environment with
`python -m pip install 'google-auth[requests]'`. Authorize using Application
Default Credentials with the `analytics.readonly` scope. With a service account,
Google's documented impersonation flow avoids downloading a private key.
The optional Analytics MCP connector also requires the Admin API. Read-only
credentials stay on the reporting machine. [Google setup instructions](https://developers.google.com/analytics/devguides/MCP)

For an interactive login using a Google Cloud desktop OAuth client, set
`GA4_OAUTH_CLIENT_FILE` to the local client configuration and
`GOOGLE_CLOUD_PROJECT` to the quota project's ID. Run these on the reporting
machine and finish the sign-in in Google's browser window:

```bash
gcloud auth application-default login --client-id-file="$GA4_OAUTH_CLIENT_FILE" \
  --scopes=https://www.googleapis.com/auth/analytics.readonly,https://www.googleapis.com/auth/cloud-platform
gcloud auth application-default set-quota-project "$GOOGLE_CLOUD_PROJECT"
```

The reporting script requests Analytics read-only access. The Cloud scope
in Google's login instructions supports the quota project. The numeric
property ID appears under **Admin → Property details**. A `403` can indicate
a disabled Data API, missing property access, insufficient OAuth scopes, or
missing permission to use the quota project. Check the error in that order.
[Google's local credential setup](https://docs.cloud.google.com/docs/authentication/set-up-adc-local-dev-environment)

Supply the numeric property ID from **Admin → Property details**, the actual
property time zone, and the date when the tag first collected production traffic.
For example, with those three values set locally:

```bash
python scripts/docs_analytics.py --property "$GA4_PROPERTY_ID" \
  --stream 16437100883 --timezone "$GA4_TIME_ZONE" --activation "$GA4_START_DATE" \
  --snapshot /tmp/particula-analytics.json > /tmp/particula-analytics.md
python scripts/docs_analytics.py --replay /tmp/particula-analytics.json
```

The JSON contains aggregate results, query definitions, dates, and evidence
limits. Replay works offline using only the Python standard library.
`--end YYYY-MM-DD` fixes the last complete date. The default is yesterday
in the property time zone. The first period can be shorter after activation.
A preceding period is included once both full 28-day windows were collected.
Use `--study /studies/.../` to examine another worked study.
`--method-dimension` selects a compatible alternative share-method API name.

The report ranks pages by views, counts visits as site-wide sessions, and
compares page sharing with example download clicks. A native share handoff
or successful clipboard copy counts one share. Each funnel counts active users,
allows intervening events, and applies a maximum of 30 minutes per transition.
The report lists frequently followed internal links and a separate study-landing
cohort. Use GA4 Path exploration backward from a download to identify additional
journeys worth investigating. Check a large drop against the page content
and a comparable period before editing.

## Track discovery of Particula Helper

In Google Search Console, select the URL-prefix property
`https://particula.science/`. After deployment, use the Sitemaps
report to check the [sitemap index](https://particula.science/sitemap-index.xml).
In the Search results report, filter pages by URLs containing
`/guide/agent-plugins/`. Review the queries, impressions, and clicks
for the landing page and each host guide.

In GA4, filter sessions to Organic Search and inspect paths from the homepage
or a study to the plugin guide and then to a host setup page. Reaching a
setup guide measures interest. Installation takes place in the user's
assistant. [Google Search Console guide](https://developers.google.com/search/docs/monitor-debug/search-console-start)

## Verify locally

Run the website JavaScript tests and the Python documentation analytics,
site-generation and study-link tests. For a browser check, build once with a
test measurement ID and run the smoke test against the built artifact:

```bash
PUBLIC_GA4_MEASUREMENT_ID=G-LOCALCHECK npm --prefix website run build
node website/scripts/check-analytics-browser.mjs
```

The optional browser check uses Playwright and Chromium. It intercepts browser
requests, serves the local build on a simulated production origin, and blocks
remote collection. `PLAYWRIGHT_MODULE` can point to an existing Playwright
ES module and `CHROMIUM_EXECUTABLE` to an installed Chromium binary. To
inspect Google's actual event serialization, provide `GA4_TAG_FILE` pointing
to a local copy of the public gtag.js script for the ID used in the build.
Run the check with `--disabled` after building without a measurement ID to
verify analytics stays off even when the browser previously enabled visit analytics.
