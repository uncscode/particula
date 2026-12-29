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
rows = [r for r in book.index_rows("january") if r["selected_part"] == "IV"]
```

## Tracked inputs

Both CSV files use UTF-8, a header, comma separators and standard CSV quoting.
Read all columns as strings. A numeric conversion can collapse distinct keys.

- [sections.csv](sections.csv) lists 145 sections in January reading order.
  Each row gives the permanent key, historical chapter key, December and
  January numbers, title and route relative to the site root without edge
  slashes. The source is `docs/{route}.md` and the section ID is `theory-{key}`.
  Preserve the historical chapter key even where a chapter splits. Chapter 6
  contributes to both I.6 and II.1 in January.
- [index.csv](index.csv) lists 587 source occurrences. Keep the preferred
  term, aliases, December part, permanent section key, fragment without
  `#`, raw entry type and related terms. Empty optional cells are empty
  strings. Both `aliases` and `related_terms` accept semicolons and pipes.
  Call `concordance.split_terms(row["aliases"])` or
  `concordance.split_terms(row["related_terms"])` to get a tuple of trimmed,
  nonempty terms. Commas inside terms stay intact. For example,
  `CO₂ tracer|CO2 tracer` yields two spellings, `CO₂ tracer` and `CO2 tracer`.
  Keep capitalization and example variants until the renderer groups terms
  and locations.
- [concordance.py](concordance.py) exposes both tables as `book.sections`
  and `book.entries`. Each joined index row retains the original fields
  and adds `december`, `january`, `january_part`, `url`, `selected_number`
  and `selected_part`. Group by the selected part. Resolve offline filenames
  from the destination route in the target volume and retain the fragment.

## Build an index from occurrences

The 587 rows count source occurrences before grouping. Several rows may
share a preferred term or destination. The count excludes renderer additions
such as extended reading. It does not predict the number of printed headings
or links. December II.4.2 is a printed label. The internal chapter key
`10d` and permanent section key `10.24` identify different levels and
neither supplies the printed chapter number.

Select the edition and filter to the volume first. For a combined index,
use all rows. Collect metadata across **every** occurrence of the exact
preferred term, including applications and examples. The helper preserves
first occurrence order, removing exact duplicates only. Retain the rows
themselves for the location links.

```python
rows = list(book.index_rows("january"))
terms = concordance.term_metadata(rows)
assert terms["Activated fraction"]["related_terms"] == (
    "Cloud condensation nuclei", "Counted fraction"
)
```

The registry keeps the original `entry_type`, including case and the
distinction between `example` and `worked example`. This field is a source
category. Historical indexes can use different wording. For consistent new
labels, call `concordance.display_type(row["entry_type"])` to trim and
case-fold the category and print both example variants as `worked example`.
The other labels are `main` and `application`.

## Maintaining compatibility

For a move, change the new edition label and reading order together.
Update the chapter sizes in `LAYOUTS` if chapter boundaries change. Preserve
the key, old number, route and passage IDs. The regression digest pins the
sorted December key, chapter key, number and route tuples, so a plausible
swap of two historical labels still fails. Compare historical citations
before considering any change to that baseline. A separate digest pins all
587 sorted preferred term, permanent key and anchor triples. Changing a
target to a valid neighboring passage requires explicit review too.

Validation removes front matter and checks the single Markdown H1 against
the permanent key and title. It renders CommonMark and counts explicit IDs
on the selected page, including equation anchors with a tabindex. Each
target must occur once. Comments, code examples and template contents
cannot supply a target. This check does not run
the Astro site pipeline or verify generated headings, rendered links,
pagination or surrounding prose. The registry
covers numbered articles. Keep supplementary pages, old part landing pages
and their indexes accessible separately. A former part can span several
new parts, so its old links cannot all redirect to one new part.
