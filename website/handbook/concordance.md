# Resolve a handbook citation

Use a string key and an exact page-local fragment for a durable citation.
Printed numbers require an edition. For example, II.1.1 means inlet sampling
in December (key 10.1) and Köhler activation in January (key 6.1). The names
`december` and `january` identify the five-part and seven-part arrangements.
They imply no release status.

From the repository root, run `python website/handbook/concordance.py` to
validate the tables and `python -m unittest discover -s website/handbook -p
test_concordance.py` for regression checks. Both use `markdown-it-py` from the
[website environment](../requirements.txt). For a standalone check, install
it with `python -m pip install -c website/requirements-lock.txt markdown-it-py`.
A script in this directory can translate a passage as follows.

```python
import concordance

book = concordance.load()
section = book.lookup("december", "II.4.2")
assert section.key == "10.24"
assert section.january == "IV.1.2"
assert section.chapter_key_december == "10d"
url = book.url("key", section.key, "theory-10.24.1")
assert book.lookup("route", section.route) == section
volume = book.volume_index("january", "IV")
assert volume["Cloud probes"]["aliases"] == ("Hydrometeor imaging",)
```

## Tracked inputs

Both CSV files use UTF-8, a header, comma separators and standard CSV quoting.
Read all columns as strings. A numeric conversion can collapse distinct keys.

- [sections.csv](sections.csv) lists 146 sections in January reading order.
  Each row gives the permanent key, historical chapter key, December and
  January numbers, title and route relative to the site root without edge
  slashes. The source is `docs/{route}.md` and the section ID is `theory-{key}`.
  Preserve the historical chapter key even where a chapter splits. Chapter 6
  contributes to both I.6 and II.1 in January.
  Section 9.8 (II.4.8) first appears in the January arrangement. Leave
  both December fields empty. No December number resolves to this article.
- [index.csv](index.csv) lists 595 source occurrences. Keep the preferred
  term, aliases, December part, permanent section key, fragment without
  `#`, raw entry type and related terms. Empty optional cells are empty
  strings. Both `aliases` and `related_terms` accept semicolons and pipes.
  Call `concordance.split_terms(row["aliases"])` or
  `concordance.split_terms(row["related_terms"])` to get a tuple of trimmed,
  nonempty terms. Commas inside terms stay intact. For example,
  `CO₂ tracer|CO2 tracer` yields two spellings, `CO₂ tracer` and `CO2 tracer`.
  Keep capitalization and example variants until the renderer groups terms
  and locations. Leave the December part empty for the eight occurrences
  in 9.8. December index queries omit these rows and return the original
  587 occurrences.
- [concordance.py](concordance.py) exposes both tables as `book.sections`
  and `book.entries`. Each joined index row retains the original fields
  and adds `december`, `january`, `january_part`, `url`, `selected_number`
  and `selected_part`. Group only locations by part. Resolve filenames
  from the destination route in the target volume and retain the fragment.

## Build an index from occurrences

The 595 rows count source occurrences before grouping. Several rows may
share a preferred term or destination. The count excludes renderer additions
such as extended reading. It does not predict the number of printed headings
or links. December II.4.2 is a printed label. The internal chapter key
`10d` and permanent section key `10.24` identify different levels and
neither supplies the printed chapter number.

Collect metadata across **all rows in the edition** before filtering
locations by part. An alias or related term may appear only on another
part’s main occurrence. Group by exact preferred term, including examples
and applications. The helper keeps first occurrence order and removes
exact duplicates.

```python
rows = list(book.index_rows("january"))
terms = concordance.term_metadata(rows)
assert terms["Activated fraction"]["related_terms"] == (
    "Cloud condensation nuclei", "Counted fraction"
)
local = [row for row in rows if row["selected_part"] == "II"]
assert terms["Activity, water"]["aliases"] == ("Water activity",)
```

For a standalone index, `book.volume_index(edition, part)` performs both
steps. Each preferred term has local `locations`, edition-wide `aliases`
and a `see_also` mapping from related terms to their destination parts.
Link to a local term only when the current part is among those destinations.
Otherwise name the destination part explicitly and use a cross-volume link
if available. For example, Part IV’s Growth factor points to Hygroscopicity
in Part III.

```python
volume = book.volume_index("january", "IV")
assert volume["Growth factor"]["see_also"] == {"Hygroscopicity": ("III",)}
```

“Raw” means the exact CSV registry spelling of `entry_type`, including
case and the distinction between `example` and `worked example`. Historical
printed indexes can use different wording. For consistent new
labels, call `concordance.display_type(row["entry_type"])` to trim and
case-fold the category and print both example variants as `worked example`.
The other labels are `main` and `application`.

## Maintaining compatibility

For a move, change the new edition label and reading order together.
Update the chapter sizes in `LAYOUTS` if chapter boundaries change. Preserve
the key, old number, route and passage IDs. The regression digest pins the
sorted December key, chapter key, number and route tuples, so a plausible
swap of two historical labels still fails. Compare historical citations
before considering any change to that baseline. Another digest preserves
the January labels and order of those same 145 articles. The index digest
pins the 587 historical records sorted by preferred term, permanent key,
anchor and original entry type. This catches both changes to a valid
neighboring passage and swaps between main and example labels.

Validation removes front matter and checks the single Markdown H1 against
the permanent key and title. It renders CommonMark and counts explicit IDs
on the selected page, including equation anchors with a tabindex. Each
target must occur once. Comments, code examples and template contents
cannot supply a target or title. With scripting enabled, markup inside
HTML text elements such as `iframe`, `noscript` and `textarea` is text.
The container's own ID still counts. Keep the opening tag, text and closing
tag together in a standalone raw HTML block. Put the opening tag on its
own line and avoid blank lines inside the element. Validation rejects
inline uses even with plain text, and elements that span Markdown blocks.
Astro can expose links or headings inside those forms after processing
emphasis, math or bare URLs.

The validator also rejects self-closing
text elements, `plaintext` and self-closing or unclosed templates.

This check does not run the Astro site pipeline or verify generated headings,
rendered links, pagination or surrounding prose. The registry covers numbered
articles. Keep supplementary pages, old part landing pages
and their indexes accessible separately. A former part can span several
new parts, so its old links cannot all redirect to one new part.

## Maintain the seven part indexes

From the repository root, run `python website/handbook/part_indexes.py`
after editing the registry. It replaces the alphabetical lists between the
letter navigation and the handbook index link. Keep introductions and symbol
links above that block. Each part lists local passages with the aliases
used across the edition. A link to a term in another part names the destination.
Use the subject directories in `part_indexes.py` to find the indexes. The
original measurement address now opens Part III.

Run `npm --prefix website run build` to check the actual Astro output.
The final step reads the registry through `part_indexes.py --targets`,
compares the article titles and fragment counts in the rendered HTML and
checks the part transitions and links in each index entry. It excludes
template content and markup inside HTML text elements. To repeat just that
check against an existing build, run `node website/scripts/check-handbook.mjs`
with `PARTICULA_DOCS_PYTHON` set to the site Python interpreter.
