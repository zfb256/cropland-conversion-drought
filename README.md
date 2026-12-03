# Timing of mapped cropland conversion and soil-moisture drought on the Loess Plateau

Code and result tables for the article "Annual land-cover maps agree at 0.1° on where but not when cropland was converted, limiting
attribution of soil-moisture drought on the Loess Plateau". The scripts compare two annual 30 m land-cover products (CLCD and YRCC_LPLC),
calculate how much of a true effect a design could recover if one product were correct and the other were used, and estimate vegetation
and soil-moisture responses to mapped conversion in 102 catchments of the Yellow River Basin.

| Folder | Content |
|---|---|
| `scripts/` | download, preparation, analysis and figure scripts |
| `results/` | result tables (CSV) behind the figures and tables of the article, and the sampled points from Earth Engine |
| `figures/` | output folder of the figure script |

## Environment

Python 3.12; on Windows run the shell script in Git Bash.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux, macOS: .venv/bin/python
```

## Data

The input data are public and are not redistributed here. The download scripts write regional subsets to `data/`.
Put the catchment boundaries in place first; `download_clcd.py` needs them.

| Dataset | Script | Access |
|---|---|---|
| CLCD v1.0.5, 30 m land cover | `download_clcd.py` | Zenodo, open |
| YRCC_LPLC, 30 m land cover | `download_yrcc.py` | Zenodo, open |
| CMFD v2.0 forcing | `download_cmfd.py` | TPDC, credentials in `~/.tpdc_ftp` |
| SMCI1.0 soil moisture | `download_smci.py` | TPDC, credentials in `~/.tpdc_smci_ftp` |
| PML-V2.2a evapotranspiration | `download_pml.py` | FTP, credentials in `~/.tpdc_pml_ftp` |
| GLEAM v4.3a | `download_gleam.py`, `download_gleam_et.py E Et SMs S Ei` | GLEAM SFTP, credentials in `~/.gleam_sftp` |
| ESA CCI Soil Moisture v09.2 | `download_esacci_sm.py` | open |
| GOSIF v3, SSEBop | `download_gosif.py`, `download_ssebop.py` | open |
| GIMMS-3G+ NDVI, MODIS LST | `download_ndvi.py`, `download_modis_lst.py` | NASA Earthdata login in `~/.netrc` |
| MODIS NDVI, EVI, LAI, VCF; WorldCover; GLC_FCS30D | `gee_vegetation.py`, `pixel_validation.py`, `landcover_check.py` | Google Earth Engine, project in the variable `EE_PROJECT` |
| Catchment boundaries (HydroMLYR, part of CCAM) | by hand, to `data/hydromlyr/0_basin_boundary/*.shp` | https://doi.org/10.5281/zenodo.5729444 |

Credential files contain `key = value` lines (host, port, user, password as needed). No credentials are stored in this repository.

## Running

1. Download the data with the scripts above (run as `python scripts/<name>.py` from the project root).
2. Prepare the 0.1° grids: `aggregate_products.py cmfd`, `prepare_clcd.py`, `prepare_drought.py`, `prepare_ndvi.py`, `prepare_gosif.py`.
3. Export the Earth Engine data: `grid_panel.py --baseline fixed --tag fixed`, then `gee_vegetation.py vcf monthly`,
   `pixel_validation.py sample ndvi` and `landcover_check.py sample fetch ndvi`.
4. Run all analyses, in one process and one thread (about 90 minutes on a desktop computer):

```
bash scripts/run_all.sh
```

`bash scripts/run_all.sh <step>` resumes at a step. Random seeds are fixed. A repeated run reproduced all rewritten result tables exactly;
`compare_rerun.py <folder with an earlier copy of results>` makes this comparison. The analyses overwrite `results/`, so copy it first.

`make_supplement.py` writes the supplementary tables from `results/` alone, without any input data.

## Where results come from

| Article | Script | Result files |
|---|---|---|
| Agreement and stability of the products (Fig. 1, Table S1) | `clcd_persistent.py`, `yrcc_persistent.py`, `definitions_continuous.py`, `definition_differences.py`, `product_comparison.py`, `product_disagreement.py` | `definitions_continuous_reversal`, `definitions_continuous_reversal_pixels`, `definition_differences_stock`, `product_comparison_agreement`, `product_comparison_stability`, `product_comparison_timing`, `product_disagreement_pixels`, `product_disagreement_variants` |
| Share of an effect that can be recovered (Fig. 1e, Table S1) | `product_disagreement.py recovery` | `product_disagreement_recovery` |
| Independent evidence (Fig. 2, Tables S2, S3) | `landcover_check.py`, `definition_differences.py` | `landcover_check`, `landcover_timing`, `definition_differences_fcstiming`, `definition_differences_reversing` |
| Vegetation response (Fig. 3, Tables S4–S6) | `definitions_continuous.py`, `definitions_designs.py`, `definition_differences.py`, `product_comparison.py`, `product_disagreement.py` | `definitions_continuous_firststage`, `definitions_designs_vegtrends`, `definition_differences_diffveg`, `product_comparison_veg`, `product_comparison_trends`, `product_disagreement_vcf` |
| Binary designs (Fig. 4, Table S7) | `definitions_designs.py`, `smoothing_recovery.py` | `definitions_designs_spec`, `definitions_designs_recovery`, `smoothing_recovery` |
| Continuous design for soil moisture (Fig. 5, Tables S6, S8) | `definitions_continuous.py`, `definitions_designs.py`, `definition_differences.py`, `product_comparison.py` | `definitions_continuous_main`, `definitions_designs_moving`, `definitions_designs_trends`, `definition_differences_diffsoil`, `product_comparison_soil`, `product_comparison_trends` |
| Standard deviations behind one standardised unit (Section 3.4) | `physical_scales.py` | `physical_scales` |
| Outcomes that conversion should not change (Table S9) | `definitions_designs.py`, `product_disagreement.py` | `definitions_designs_placebo`, `product_disagreement_placebo`, `product_disagreement_cci_adjusted` |

Result files carry the name of the script that writes them (`landcover_*`: `landcover_check.py`; `pixel_*`: `pixel_validation.py`).
`estimators.py`, `bootstrap_att.py`, `robustness.py`, `grid_did.py` and `fig1_design.py` provide functions to the other scripts. Some tables in `results/` are checks that are not shown in the article.

## Terms in the result tables

| Term | Meaning |
|---|---|
| `orig` | cropland in 1990 and forest, shrub or grassland in the given year, judged year by year |
| `persist` | cropland in at least two of 1990–1992, then vegetation for at least 5 years until the end of the record |
| `filtered` | as `persist`, after a centred 5-year majority filter |
| `single` | as `persist`, with cropland in every year before onset |
| `persist_forest` | the part of `persist` that is mainly forest after onset |
| `acute`, `chronic` | drought-month minus background-month anomaly; background-month anomaly |
| `year` | year effects |
| `region`, `region2` | 2° region-by-year effects |
| `all`, `notyet` | never-converted and not-yet-converted controls; not-yet-converted controls only |
| `fixed`, `moving` | anomalies from the non-drought months of 2000–2004; of the preceding five years |
| `lead3` | change in converted share over the next three years |

Estimates of the continuous design are per 10 percentage points of converted share, except recoveries. Intervals are 95% t intervals from a jackknife over 1° blocks.

## Licence

Code: MIT (see `LICENSE`). The input data remain under the licences of their providers.

