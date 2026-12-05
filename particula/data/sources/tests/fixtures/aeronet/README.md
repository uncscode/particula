# AERONET V3 original-response fixtures

Retrieved December 5, 2026, through the [NASA direct-sun web service](https://aeronet.gsfc.nasa.gov/print_web_data_help_v3.html). Each file retains the archive preamble, including the site principal investigators. Follow the [AERONET data-use policy](https://aeronet.gsfc.nasa.gov/new_web/data_usage.html).

| Fixture | Site, inclusive query dates | Service selection | Stored content |
| --- | --- | --- | --- |
| cart-aod.csv.gz | Cart_Site, June 1–14, 2000 | AOD20=1, AVG=10 | Entire original response, gzip compressed with mtime zero |
| cart-daily.csv | Same | AOD20=1, AVG=20 | First seven original lines, including the first data row |
| cart-sda.csv | Same | SDA20=1, AVG=10 | First seven original lines |
| cart-sda-daily.csv | Same | SDA20=1, AVG=20 | First seven original lines, including the provider’s trailing header delimiter |
| gsfc-lunar.csv | GSFC, January 1–31, 2023 | AOD15=1, AVG=10, lunar_merge=1 | First seven original lines |

All requests used if_no_html=1. To reproduce the complete Cart_Site response, follow the [guide](../../../../../docs/guide/data-sources/aeronet.md) and compare its uncompressed SHA-256. Change the site, dates, product, quality, illumination or averaging options as indicated to retrieve the other source files.
