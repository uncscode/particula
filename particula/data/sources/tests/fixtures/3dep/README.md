The edge.json fixture retains selected fields from the USGS TNMAccess products
response for the one-arc-second current GeoTIFF collection on 2026-12-04.
Repeat the request with the edge box in the
[USGS walkthrough](../../../../../../docs/guide/data-sources/usgs-3dep.md).

The tiny.tif fixture is synthetic. It has three columns, two rows, a top-left
corner of (−113°, 34°) in NAD83, and one arc-second square cells. Its first
row contains 0, −12 and −999999 (nodata). Its second contains 10, 12 and 26.
