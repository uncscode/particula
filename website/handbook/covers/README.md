# Standalone digital covers

The seven 1120 × 1400 PNGs are finished fronts in reading order, with
centered gold part labels and Liberation Serif and Sans lettering already
rendered. The C2 selection uses the larger satellite and softened lidar
beam for Part IV. Keep the entire 4:5 frame. From `website/handbook`,
run `sha256sum -c covers/SHA256SUMS` to check the selected files.

OpenAI image generation produced the seven original paintings from text
descriptions. No third-party reference images were used. For Part IV,
OpenAI image edits enlarged the satellite in the earlier generated painting
and then softened the lidar beam. A local blend with a feathered mask
applied the second edit only around the beam, preserving the satellite.

The scenes are illustrative. Their scales, locations, instruments and
orbits do not represent observations. The descriptions in `volumes.py`
supply the cover alternatives and credits.
These files do not establish print specifications or distribution rights.
The combined edition continues to use its own illustration.

## Website artwork

For v0.2.0, convert the released `cover.png` to `cover.webp` with
`magick cover.png -resize 420x -strip -quality 89 cover.webp`. Convert
each standalone PNG with `magick cover-N.png -resize 480x -strip -quality 88 part-N.webp`
for N from 1 through 7. Store the results under `website/public/handbook/v0.2.0/`.
Check the descriptions against `front.py` and `volumes.py` and the part routes
in `website/scripts/handbook-covers.mjs` before enabling the covers.
