# NDVI signature tree cover

[![tests](https://github.com/gurulingapppa/ndvi-signature-tree-cover/actions/workflows/tests.yml/badge.svg)](https://github.com/gurulingapppa/ndvi-signature-tree-cover/actions/workflows/tests.yml)

This repository maps tree cover per pixel by matching the shape of each pixel's annual NDVI curve to a library of reference signatures. It is Method 1. The data-driven alternative is Method 2, in the companion repo [sentinel2-tree-cover-mapping](https://github.com/gurulingapppa/sentinel2-tree-cover-mapping), which uses a Dynamic World hybrid.

**Background:** I designed this method for a state forestry programme and ran it in production across 33 districts, orchestrated with Airflow. That version used a commercial imagery archive. This repository rebuilds it on public data: Sentinel-2 through Google Earth Engine, and Landsat 8/9 through Microsoft Planetary Computer. The rebuild has been checked against an independent reference map.

## Method

A tree, a crop and a patch of bare ground each trace a different NDVI curve over the monitoring year (1 May to 30 April). Forest stays green with one gentle post-monsoon peak. Cropland has sharp Kharif and Rabi peaks with bare gaps between them. Bare ground stays low all year. The method compares curve shapes, not absolute values, so one library can be reused across scenes with different brightness.

```mermaid
flowchart LR
    A[AOI + year] --> B[36 Sentinel-2 NDVI composites<br/>May to Apr, SCL cloud mask<br/>or Landsat 16-day max NDVI]
    B --> C[Strong cloud fill<br/>linear interp, edge fill,<br/>Gaussian sigma 1]
    C --> D{Green-duration pre-filter<br/>NDVI > 0.20 in at least 20 of 36}
    D -- no --> X[not tree]
    D -- yes --> E[z-normalise each curve]
    subgraph S[Step 1: build signatures]
      S1[Sample 30k pixels] --> S2[k-means, 6 per reference class<br/>forest / agriculture / other]
      S2 --> S3[.npy signature library]
    end
    S3 --> F
    E --> F[Nearest signature, Euclidean,<br/>chunked 500k pixels]
    F --> G{Nearest class is<br/>forest or plantation?}
    G -- yes --> T[tree]
    G -- no --> X
```

| Step | Production version | This rebuild |
|---|---|---|
| NDVI stack | 36 composites per year, uint8 (NDVI×100+100), clouds = 50 | 36 Sentinel-2 median composites (SCL cloud mask), float NDVI |
| Cloud fill | interpolation + edge fill + Gaussian σ = 1 | same (`timeseries.fill_clouds`) |
| Pre-filter | stored NDVI > 120 in ≥ 20 of 36 steps; an earlier variant used median > 122 | NDVI > 0.20 in ≥ 20 of 36 steps; the median > 0.22 variant is kept as an option |
| Signatures | k-means (6 clusters, `random_state=44`) on pixels inside known forest, plantation and agriculture areas; library `1.Agri`, `2.Plantation`, `3.Forest` `.npy` | k-means (6 per class, `random_state=44`) inside ESA WorldCover classes; `1_agriculture`, `2_forest`, `3_other` `.npy` |
| Matching | z-norm, resample to common length, chunked `cdist`, nearest centroid | same (`classify.nearest_centroid`) |
| Output | plantation or forest → tree | same; any class name containing *forest*, *plantation* or *tree* |
| Landsat | Landsat 8, 16-day max NDVI, NDVI > 0.11 in ≥ 14 composites | same, plus surface-reflectance scaling and QA_PIXEL cloud bits |

Your own signature library works as-is: any folder of `.npy` files (1-D curve, 2-D stack, or object array of curves) is read in sorted order. Production-style names such as `3.Forest_profiles.npy` are recognised.

## Results

The four AOIs are about 11 × 11 km (0.1°) crops taken from the Method 2 AOIs, each chosen so its WorldCover tree share matches the full AOI. The year is 2025-26. The reference is ESA WorldCover 2021, tree class. All metrics are computed on **every pixel**, about 1.1 million per AOI. A 150 + 150 stratified sample was also computed, the protocol used in the Method 2 repo; it is in the CSV but is noisier.

**Cohen's kappa vs WorldCover tree (all pixels)**

| AOI | WorldCover tree | Method 1, production (agri + forest) | Method 1 + "other" class | Method 1 transferred | Method 2 (Dynamic World hybrid) |
|---|---|---|---|---|---|
| kodagu_east (moist forest, coffee, cropland) | 34.9% | 0.44 | 0.46 | −0.02 | **0.62** |
| bundi_forest (dry-deciduous forest, cropland) | 14.9% | 0.31 | **0.47** | 0.29 | 0.24 |
| hisar_mixed (irrigated cropland) | 5.7% | 0.20 | 0.25 | 0.07 | **0.42** |
| sirohi_mixed (arid scrub, cropland) | 4.6% | 0.03 | **0.16** | −0.02 | −0.01 |

Full table, including OA, IoU, precision, recall, the pre-filter ablation and the stratified sample: [`results/method_comparison_2025.csv`](results/method_comparison_2025.csv).

![kappa](docs/images/kappa_comparison.png)

![maps kodagu](docs/images/maps_kodagu_east.png)
![maps bundi](docs/images/maps_bundi_forest.png)
![maps hisar](docs/images/maps_hisar_mixed.png)
![maps sirohi](docs/images/maps_sirohi_mixed.png)
![signatures](docs/images/signatures_bundi_forest.png)

### What the numbers say

- **Method 2 is better where the landscape has crisp classes.** In the Western Ghats (kodagu_east) and irrigated Haryana (hisar_mixed), Method 2 scores 0.62 and 0.42 against 0.44 and 0.20 for Method 1. Method 1 over-predicts tree in both: it maps 47% tree in Kodagu against WorldCover's 35%, and 26% in Hisar against 6%. Orchards, coffee and canal-side tree rows share curve shapes with forest.
- **Method 1 is better in the dry Aravalli forest.** In bundi_forest it reaches 0.47 against Method 2's 0.24. Method 2 under-predicts deciduous forest there, mapping only 6% tree, because the canopy is leaf-off for half the year. The full NDVI curve shape captures exactly that phenology.
- **Both methods fail in the arid scrub of sirohi_mixed.** z-normalisation removes the level and amplitude of a curve. Low, flat, scrub-like curves then look like flat evergreen forest. In its strict two-class form, Method 1 maps 68% of the AOI as tree.
- **Adding an "other" signature class (shrub, grass, bare, built-up) is the single best change.** It improves kappa in all four AOIs, by up to +0.16, because those pixels are no longer forced to choose between forest and agriculture. Production avoided the problem by hand-curating its signatures and pre-filtering barren pixels. Here the generated library keeps the class by default.
- **The ranking depends on the metric.** On the 150 + 150 stratified sample, Method 2 also leads in bundi_forest, with kappa 0.42 against 0.32 for strict Method 1 and 0.44 with the "other" class. All-pixel metrics weight the large areas of each class correctly; the stratified sample is what the Method 2 repo published.
- **The pre-filter variants barely matter**, changing kappa by less than 0.03. The fixed curve-shape library does most of the work.

### Transferability

The test is leave-one-AOI-out: signatures pooled from the three other AOIs are applied to the held-out AOI. It works between similar landscapes. In bundi_forest, signatures from Hisar, Sirohi and Kodagu give kappa 0.29, against 0.31 with local signatures. It fails across climate zones: in Kodagu, signatures from semi-arid north-west India give kappa −0.02. **Signatures need to be built per agro-climatic zone**, which matches how the production system was run, with district-level libraries.

### Landsat back-cast

Bundi, 2017-18, was run through the Landsat 8 path on Planetary Computer with the 2025 Sentinel-2 signatures resampled from 36 to 22 steps. With the "other" class it scored OA 0.83 and kappa 0.27; strictly two-class, kappa was 0.14. The reference is WorldCover 2021, four years later, so this is a smoke test of the pipeline rather than an accuracy claim. Details: [`results/landsat_2017_bundi.json`](results/landsat_2017_bundi.json).

## Limitations

- **The reference is itself a map.** ESA WorldCover 2021 has about 77% overall accuracy globally, and it predates the 2025-26 imagery. Its errors penalise both methods.
- **Signatures are built using WorldCover labels.** Accuracy measured against WorldCover in the same AOI is therefore optimistic, apart from the transfer experiment, which avoids this.
- **Shape-only matching cannot separate flat low curves from flat high curves.** The green-duration pre-filter is the only safeguard against this.
- **The Method 2 maps come from the companion repo's outputs** for the full AOIs, resampled (nearest) onto this repo's 10 m UTM grid.
- **Only four AOIs, one year.**

## Quick start

```bash
pip install -r requirements.txt
export GEE_PROJECT=<your-earth-engine-project-id>      # earthengine authenticate, once

# build signatures in an AOI, then classify it (writes GeoTIFF + summary JSON)
python run.py --aoi aois/bundi_forest.geojson --year 2025

# reuse a library (yours or generated) on another AOI
python build_signatures.py --aoi aois/bundi_forest.geojson --year 2025 --out signatures/bundi
python run.py --aoi aois/sirohi_mixed.geojson --year 2025 --signatures signatures/bundi

# strict production two-class setup
python run.py --aoi aois/hisar_mixed.geojson --year 2025 --classes agriculture forest

# Landsat 8/9 via Planetary Computer (no account needed)
python run.py --aoi aois/bundi_forest.geojson --year 2017 --sensor landsat --signatures signatures/bundi

# reproduce the comparison and figures
python experiments/compare_methods.py --year 2025 --method2-dir <tree-cover-mapping outputs dir>
python experiments/make_figures.py
pytest -q
```

Parameters live in [`sigtree/config.py`](sigtree/config.py), laid out like the production payload: a `signatures` block and a `predict` block.

## Layout

```
sigtree/
  config.py       parameters (signature + predict payload), GEE_PROJECT from env
  grid.py         shared UTM pixel grid, tiled Earth Engine computePixels
  layers.py       Sentinel-2 NDVI composites, WorldCover, true colour
  landsat.py      Landsat 8/9 NDVI composites via Planetary Computer
  timeseries.py   cloud fill, z-normalisation, resampling, pre-filters
  signatures.py   k-means signature building, .npy library I/O
  classify.py     chunked nearest-signature classification
  validate.py     OA, kappa, IoU, precision, recall (stratified and all pixels)
  pipeline.py     load inputs -> build signatures -> predict -> GeoTIFF + JSON
build_signatures.py, run.py      CLIs
experiments/                     method comparison, transfer test, figures
tests/                           synthetic-data unit tests (no Earth Engine needed)
```

## License

MIT
