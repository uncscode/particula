# Which Particula pages should we improve?

**Illustrative 28-day report. Every count is fictional.** The routes are real. This example shows the information a local agent could return after GA4 collection begins. Dates, property ID and retrieval time in a live report would establish the observation window. [Measurement definitions and development plan](ga4-site-analytics.md)

**First page to inspect in this example:** the installation overview. Of 300 readers who started there, 120 reached the first-simulation guide and 180 did not reach it within the step window. Check whether people following the pip, conda and uv branches can find their way back to the first example. That is a hypothesis we can test with navigation data and by reading the pages.

## Traffic and top-bar sharing

| Last 28 days | Count | How to read it |
| --- | ---: | --- |
| Total visits | 1,200 | Site-wide sessions |
| Page views | 2,700 | Includes repeat views |
| Top-bar share actions | 60 | 20 native handoffs and 40 successful link copies |
| Example download clicks | 150 | Python scripts and example bundles |

| Page | Views | Native shares | Link copies | Download clicks |
| --- | ---: | ---: | ---: | ---: |
| Home | 540 | 2 | 3 | — |
| Installation overview | 400 | 2 | 4 | — |
| First CPU simulation guide | 290 | 2 | 4 | — |
| First CPU workflow study | 270 | 4 | 11 | 84 |
| Studies index | 230 | 1 | 3 | — |
| Figure styles and paper layouts | 180 | 6 | 9 | 36 |
| All remaining pages | 790 | 3 | 6 | 30 |
| **Total** | **2,700** | **20** | **40** | **150** |

A dash marks a page without a generated example download. The first CPU workflow study and the figure-styles page each produced 15 share actions. With 180 views, the figure-styles page had 8.3 share actions per 100 views. Its code and figures deserve inspection as a possible model for similar pages. Repeat actions are possible.

## Where readers continued

**First simulation.** Closed, ordered funnel with up to 30 minutes between steps and intervening pages allowed. Counts are distinct users reaching each step during the period.

| Step | Users reaching step | Continued from previous step | Lost since previous step |
| --- | ---: | ---: | ---: |
| Installation overview | 300 | — | — |
| First CPU simulation guide | 120 | 40% | 180 |
| First CPU workflow study | 90 | 75% | 30 |
| Clicked an example download on that study | 36 | 40% | 54 |

End-to-end completion was **36 of 300 readers (12%)**. The first and last transitions both retained 40%, but the first affected 180 readers versus 54 at the last. The 84 download clicks in the page table include repeat actions and readers who arrived by other routes.

| Additional question | Mock funnel result | Interpretation |
| --- | --- | --- |
| Do catalog readers find this example? | 220 visited the Studies index or topic explorer → 44 reached the first CPU workflow study → 16 clicked its download. | 20% reached this particular study. Check which *other* studies readers selected before treating the remaining 176 as lost. |
| What happens when readers reach the study by any route? | 200 viewed the study → 70 clicked its download (35%). | Compare readers arriving directly with those coming from the first-simulation guide. The page may serve both readers who want the result and readers who want to run it. |
| How many study readers used Share? | 200 viewed the study → 13 used Share (6.5%). | Those readers produced 15 share actions. Handoffs and link copies do not establish onward delivery. |

The funnel populations overlap. Adding their counts would count some readers more than once. The mock has one period, so it cannot establish a trend. In a live review, check whether the installation drop repeats across another complete period, inspect the affected branch, then compare the same transition after any edit.
