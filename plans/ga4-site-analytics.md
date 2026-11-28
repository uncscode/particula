# GA4 analytics for the Particula documentation

**Selected approach.** Use standard Google Analytics 4 (GA4) to collect visits and a small set of reader actions on the published documentation. Start with the published Visits and pages, Visitor locations, and Shares by page reports in GA4. For later funnel analysis, the optional local reporter can use Viewer access to identify pages worth inspecting. See the [mock report with fictional data](ga4-site-analytics-mock.md).

## Starting point

Based on upstream `main` at `7bb3ad29b2`. The site lives at `https://uncscode.github.io/particula/`. The shared Starlight head and header serve the site, and the Documentation workflow builds the publishable artifact. That baseline had no GA4 tag or Share button. The implementation in this worktree now includes default-on collection with a menu switch, Share, generated download markers, browser verification and the local report. The [operations guide](../website/ANALYTICS.md) records the selected stream and activation procedure. Live Google receipt and production deployment are separate verification steps.

The clearest starting journey already exists in the [installation instructions](../docs/guide/getting-started/installation/index.md), the [first CPU simulation guide](../docs/guide/getting-started/first-simulation.md), and its [executable study](../docs/studies/tutorials/first_cpu_workflow.py). A study download click measures interest in obtaining the material. Execution on a reader’s computer is outside the site’s observation.

## Implementation status · 2026-11-28

The [local reporter](../scripts/docs_analytics.py) now implements the core and timed funnel queries. It also lists common internal page transitions and runs the study-download funnel for sessions landing on that study. The [browser check](../website/scripts/check-analytics-browser.mjs) can exercise the actual public Google tag with all collection endpoints intercepted. Using the supplied Particula stream, it verified one page view on the first study, two successful share actions, script and ZIP clicks, continuity of the Google session across pages, the source-page referrer, and exclusion of synthetic search text. A separate build with no ID shared the page without loading the tag. Both full builds passed the site verifier. The local checks passed 88 Python documentation tests, the website JavaScript suite and the rendered structure check. The 11 generated report request bodies matched Google’s published schemas, and an offline transport exercised the actual Google authorization client without an account login.

The tag's automatic search measurement read a synthetic query from its document even when canonical URLs were supplied in the configuration. The implemented collector gives the tag a separate same-origin document that contains only the canonical page path, title and sanitized referrer. Browser tests cover that regression independently of the stream's enhanced measurement settings. Realtime receipt, processed report comparisons and deployment require authorized Google and repository access.

## Measurement contract

| Question | Report definition |
| --- | --- |
| How often is the site visited? | Query site-wide `sessions` for the reporting period. One session can include several pages. Fetch the total independently of page rows. |
| Which pages get used? | Query `screenPageViews` by `pagePath`. Restrict the web stream, host and project path to the production site. Group query strings and anchors under one page. Repeated views count. |
| Which pages get shared? | Count `share` events by source page and method. Send one event after the native share promise resolves or a clipboard write succeeds. Use `native_share` or `copy_link` as the method. Cancellation and failure add zero. Native handoff and copying cannot confirm delivery. |
| Which studies lead to code reuse? | Fire `example_download` once for an activated generated Python-script or example-bundle link. Record the source page and file name. Use this event for all example types, including ZIPs that GA4 enhanced measurement may also classify as `file_download`. |
| Where do readers stop? | Query ordered funnel steps as counts of active users; show counts, change from the preceding step, and first-to-last completion. Use separate queries for site sessions, action counts and funnel users. |

## 1. Collect only on the published site

**Access needed now:** none. The collection and reporting code can be developed using local fixtures. At activation, a maintainer creates a standard GA4 property and web stream for the production documentation and records its time zone. Keep three identifiers distinct.

| Identifier | Use | Where it belongs |
| --- | --- | --- |
| Web measurement ID, `G-…` | Routes browser events to the web stream | Public Actions repository variable `PUBLIC_GA4_MEASUREMENT_ID`, passed at build time |
| Numeric property ID | Selects the report data | Local reporter setting |
| Numeric stream ID | Filters the report to the documentation stream | Local report definition |

The [Documentation workflow](../.github/workflows/documentation.yml) builds once and deploys the verified artifact later. Pass the measurement ID at **Build and verify the full site**, using the existing production condition: upstream `uncscode/particula`, `refs/heads/main`, and a push or manual dispatch. Setting it only in the deploy job is too late. A missing ID should build a working site with analytics disabled. Removing the variable and rebuilding upstream main is the rollback.

The implemented [Visit analytics switch](../website/src/components/AnalyticsPreferences.astro) lives in [PageFrame.astro](../website/src/components/PageFrame.astro), at the bottom of the navigation menu. [Head.astro](../website/src/components/Head.astro) retains Starlight’s default head. Load the tag only for an enabled production build, on the canonical HTTPS origin and within the configured Astro base path. This also excludes copies of the built artifact served elsewhere. For a dedicated Particula stream, configure analytics cookie scope for the published project path. Review the site’s disclosure and consent requirements with the owner before enabling the production variable. On the configured site, load the tag on first visit unless the reader has previously disabled analytics. Turning off the switch stops collection and persists the preference. Document that counts cover observed traffic and can miss visits from users who block or decline analytics. [Consent modes](https://developers.google.com/tag-platform/security/concepts/consent-mode)

Use one page-view mechanism. On this static site, configure the tag once per document with the sanitized absolute `page_location` and an explicitly sanitized `page_referrer` (external origin only, internal canonical path, empty when absent). Let the initial tag configuration emit the view. Disable enhanced history-change views and unneeded enhanced measurements such as site search and automatic file downloads in this stream. Keep query strings, fragments and search-box text out of analytics, including later automatic engagement events. A reader’s shared URL may retain its section anchor. Inspect actual outgoing payloads for both page views and actions. [Page-view behavior](https://developers.google.com/analytics/devguides/collection/ga4/views) · [GA4 configuration fields](https://developers.google.com/analytics/devguides/collection/ga4/reference/config)

## 2. Instrument two reader actions

| Action | Implementation point | Acceptance check |
| --- | --- | --- |
| Share this page | Add the control to [Header.astro](../website/src/components/Header.astro). The current [mobile header CSS](../website/src/styles/custom.css) hides the entire tools group below 50 rem. Place Share where it remains visible at narrow widths. Use a keyboard-operable button and announce clipboard success. | A resolved native handoff emits one `share` with `method=native_share`; a successful fallback copy emits one with `method=copy_link`. Include `content_type=page` and canonical path as `item_id`. Cancellation, denial and unsupported actions emit zero. The control works when analytics is blocked. |
| Download an example | [download_links](../scripts/docs_studies.py) owns the anchors for both standalone examples and companion calculations. [example_downloads](../scripts/docs_site.py) writes a Python script for each example and a ZIP when inputs are declared. Add a marker with the registered example key and format in the shared link generator; use one delegated activation listener. Preserve the native link and download attribute. | A script or ZIP activation emits one `example_download` with `file_name` and format, attributed to the **page containing the link**. This matters when one study offers several companion calculations. Keyboard activation counts once. Ordinary links emit zero. |

GA4’s automatic download list includes ZIP and omits Python. Query only `example_download` for this metric, including if the stream’s automatic download setting later changes. Register an event-scoped dimension for the share parameter `method` before collecting the baseline if a compatible standard dimension is unavailable. Check property metadata for its report name (normally `customEvent:method`) and allow 24–48 hours for reporting. Count all share events independently while the split is unavailable. [Enhanced measurement](https://support.google.com/analytics/answer/9216061) · [Share event](https://developers.google.com/analytics/devguides/collection/ga4/reference/events#share) · [Event-scoped definitions](https://support.google.com/analytics/answer/14239696)

## 3. Read aggregate reports locally

At the first live query, enable the Analytics Data API in a Google Cloud project and grant the authorized identity **Viewer** on the Particula GA4 property. Enable the Analytics Admin API as well for Google's agent connector and metadata discovery through it. For interactive use, authorize locally with Application Default Credentials and the Analytics read-only OAuth scope. Record the quota project. Keep the credential file out of Git, the website and GitHub Actions. The browser’s public measurement ID grants no reporting access. Check the property, stream and time zone against GA4 before taking a baseline. [Google’s connector setup and authorization](https://developers.google.com/analytics/devguides/MCP)

For a local Markdown report, use Data API **v1beta** `properties.runReport`. A read-only agent can call ordinary reports through Google’s connector as well. Run separate queries with an explicit inclusive date range. Scope queries to the web stream, `hostName=uncscode.github.io` and `pagePath` beginning with `/particula/`. Use a dedicated production stream. Check each metric/dimension combination against the property using `checkCompatibility`. Keep an unavailable measure visibly unavailable. [API dimensions and metrics](https://developers.google.com/analytics/devguides/reporting/data/v1/api-schema) · [Compatibility checks](https://developers.google.com/analytics/devguides/reporting/data/v1/rest/v1beta/properties/checkCompatibility)

| Output | Dimensions | Metric and additional filter |
| --- | --- | --- |
| Total visits | None | `sessions`, no action filter |
| Page leaderboard | `pagePath` | `screenPageViews`, `eventName=page_view` |
| Top-bar shares | `pagePath`, then a second query including the available method dimension | `eventCount`, `eventName=share` |
| Example download clicks | `pagePath` | `eventCount`, `eventName=example_download` |

Retain the unsplit share total and show unknown method values. Paginate all page rows with a stable sort and the response’s `rowCount` before calculating “all remaining pages.” Keep the site sessions query independent; a visitor who sees several pages contributes to just one session until it ends.

**Ordered funnels require a different call.** In the inspected connector revision, `run_funnel_report` constructs each step using only its name and filter. Passing a 30-minute time limit to that wrapper does not apply it. Use the Data API **v1alpha** `properties.runFunnelReport` directly with the same read-only identity for the planned funnels. Store the request definition and check its shape when upgrading the client. The example below is a REST step fragment for the final download; expand the other steps using their event names and paths. Put the steps inside `funnel.steps`, set `funnel.isOpenFunnel=false`, specify `dateRanges`, and scope the report to the production stream and host. Omit the duration on the first step. [Pinned connector implementation](https://github.com/googleanalytics/google-analytics-mcp/blob/58d2cc78791c5993be922c5d730f5ed80889f938/analytics_mcp/tools/reporting/funnel.py#L161-L170) · [Funnel request and response schema](https://developers.google.com/analytics/devguides/reporting/data/v1/rest/v1alpha/properties/runFunnelReport)

```json
{
  "name": "Download on the first CPU workflow study",
  "withinDurationFromPriorStep": "1800s",
  "isDirectlyFollowedBy": false,
  "filterExpression": {
    "andGroup": {
      "expressions": [
        {"funnelEventFilter": {"eventName": "example_download"}},
        {"funnelFieldFilter": {
          "fieldName": "pagePath",
          "stringFilter": {
            "matchType": "EXACT",
            "caseSensitive": true,
            "value": "/particula/studies/tutorials/first_cpu_workflow/"
          }
        }}
      ]
    }
  }
}
```

Use the response’s `funnelTable` and find `activeUsers` by its metric header. Save explicit dates, time zone, property/stream IDs, request filters, retrieval time, and warnings with the aggregate result. For ordinary reports inspect available metadata for thresholding, sampling and grouping into “(other)”; preserve any flags the funnel response actually returns. Distinguish a successful zero from suppressed, missing or failed data. For the previous-period comparison use two equal, completed 28-day periods with sufficient collection coverage. Label recently processed results provisional and rerun before recommending edits. [Core response metadata](https://developers.google.com/analytics/devguides/reporting/data/v1/rest/v1beta/ResponseMetaData) · [Data freshness](https://support.google.com/analytics/answer/11198161)

## 4. Verify and release

| When | Evidence that the change works |
| --- | --- |
| Local development, no account | Extend the [study link tests](../scripts/tests/docs_studies_test.py) and [site generation tests](../scripts/tests/docs_site_test.py). Exercise sharing and downloads with a stubbed collector; inspect a built home, guide, study and API page at desktop and mobile widths. Test the canonical URL with a query and fragment, single page views on full navigation, and zero outgoing collection for a preview, PR build, saved opt-out or absent ID. Run `npm --prefix website run test:js`, the focused Python tests, `npm --prefix website run build` and `python scripts/check_docs_structure.py --site-dir website/dist`. |
| Offline report tests | Feed saved synthetic API-shaped rows to the report renderer. Cover multi-page results, unknown share method, zero funnel entrants, a missing row, and a failed API response. Compare counts and rates with the [mock report](ga4-site-analytics-mock.md). Verify the serialized funnel uses a time limit on every step after the first. |
| First authorized Google test | Use an isolated test property or stream and a controlled build with host checks configured for that test alone. Inspect DebugView or Realtime for one page view, share and download. Compare processed API totals and an equivalent UI funnel for identical dates, step filters and elapsed-time limits. Try an intermediate navigation and an action outside the time window. An observed event can precede its appearance in standard reports. |
| Production | Set the Actions variable, deploy upstream main, and verify the published HTML and a real event on the production stream. Record activation date and any tracking or consent changes in the report history. If collection is wrong, remove the variable and redeploy. |

## Funnel definitions and editorial decisions

Use closed funnels for the specified starting audience. Allow intervening actions, require the order shown, and set a 30-minute maximum between consecutive steps. This is an elapsed-time window. It can span a session boundary. Count a user once per step in each funnel. Use `page_view` plus the page-path condition for page steps and the event name plus its source path for action steps.

| Reader task | Steps and scope | Decision it supports |
| --- | --- | --- |
| Run a first simulation | Installation overview → first-simulation guide → first CPU workflow study → example download on that study | Identify the handoff with the largest loss. Inspect the link wording, prerequisites and instructions there. |
| Find a worked study | Studies index or topic explorer → first CPU workflow study → download on that study | Compare discoverability through the catalog with interest after arrival. Repeat for each study with a runnable download. |
| Use a study after arriving on it | First CPU workflow study → download on that study, with no required starting index | Include readers arriving from search, shared links or other guides. For a direct-entry comparison, narrow to sessions landing on the study. |
| Share a page | Chosen guide or study → share from the same page | Compare sharing across pages with similar purposes, split by handoff versus copy. Use distinct users for funnel rates and event counts for total actions. |

For implementation, the page paths above are under `/particula/`: `guide/getting-started/installation/`, `guide/getting-started/first-simulation/`, `studies/tutorials/first_cpu_workflow/`, `studies/` and `guide/topics/`. Use exact page matches for these examples. Verify the rendered canonical URLs when extending to other studies.

To discover additional routes, work backward from a download or share in GA4 Path exploration. Inspect frequent predecessors and test the resulting ordered sequence as a named funnel through the API. Independent page totals alone cannot establish a journey. Rank candidate improvements by the number of readers affected, the intended next action and persistence across comparable periods. A reference page can answer a question in a single visit. After an edit, annotate its release date and compare the same funnel, allowing for changes in referral mix and traffic.
