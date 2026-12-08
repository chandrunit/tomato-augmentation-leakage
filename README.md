# Augmentation leakage in tomato leaf disease benchmarks: code, splits and predictions

Companion material for: *Augmentation Leakage Inflates Accuracy and Hides Model Differences in Tomato Leaf Disease Benchmarks* (Chandira Prakash N et al., submitted to AgriEngineering).

No images are redistributed. Download each dataset from its original source; the split files refer to images by their path inside the original archive.

| Dataset | Source |
|---|---|
| Taiwan tomato leaves | Huang & Chang, Mendeley Data, doi:10.17632/ngdgg79rzb.1 |
| New Plant Diseases | Kaggle, vipoooool/new-plant-diseases-dataset |
| Tomato-Village (Variant-a) | github.com/mamta-joshi-gehlot/Tomato-Village (commit dfc2460) |
| PlantDoc | Singh et al., 2020 |

## Contents
- `code/`
  - `phase1_data_audit.py`: grouping by MD5, a dihedral-invariant pHash (Hamming distance ≤ 3, four 16-bit LSH bands) and file-name rules, closed with union-find; reports leak rates
  - `make_split.py`, `make_leaky_split.py`, `make_cv_split.py`: Taiwan group split, leaky image-level 5-fold and clean photo-level 5-fold
  - `make_ext_split.py`: New Plant Diseases and Tomato-Village, leaky (`off`) and clean group (`grp`) splits
  - `train_tomswinnet.py`: training and evaluation for all models
  - `cv_aggregate.py`, `ext_aggregate.py`, `taiwan_seed_aggregate.py`: pooling, Wilson CIs, exact McNemar with Holm correction
  - `dupval_make.py`, `dupval_score.py`: tools for a blind human check of the grouping (not used for any result in the paper)
  - `make_fig1_v2.py`: Figure 1
  - `gen_nb_*.py`: generators for the Kaggle notebooks
- `splits/`: `taiwan_group_split.csv`, `taiwan_leaky.csv` (columns `leak0..4`, `pub`), `npd_splits.csv.gz` (gzip; pandas reads it directly) and `tv_splits.csv` (columns `off`, `grp`, `original_id`). The Taiwan clean folds `cv0..4` are rebuilt with `python code/make_cv_split.py splits/taiwan_leaky.csv taiwan_all.csv` (fixed random_state 42).
- `predictions/`: per-image test predictions (`.npz` with `y`, `prob`, `classes`, `ids`, `paths`) for every run reported in the paper, stored with `numpy.savez_compressed`. Taiwan: `taiwan_leaky_seed42/` and `taiwan_clean_seed42/` (nine models, seed 42; model codes `cnn` = ResNet152, `effnet` = EfficientNet-B4, `tsn_gated`/`tsn_attn`/`sequential` = TomSwinNet fusion variants) and `taiwan_seeds43_44/` (four core models). New Plant Diseases: `npd/`; Tomato-Village: `tomato_village/` (`off` = official/leaky split, `grp` = clean group split; seeds 42–44)
- `audit/`: duplicate groups and official-split audit tables (PlantDoc, Tomato-Village)
- `notebooks/`: the exact Kaggle notebooks used (GPU T4 x2)

## Reproduce the main numbers
```
python code/cv_aggregate.py predictions/taiwan_clean_seed42 --ref tomswinnet
python code/taiwan_seed_aggregate.py predictions/taiwan_leaky_seed42 predictions/taiwan_clean_seed42 predictions/taiwan_seeds43_44
python code/ext_aggregate.py predictions/npd splits/npd_splits.csv.gz NPD
python code/ext_aggregate.py predictions/tomato_village splits/tv_splits.csv TV
```

## Requirements
Python 3.10+, see `requirements.txt`. Training used two NVIDIA T4 GPUs on Kaggle; the aggregation scripts need only NumPy, SciPy, pandas and scikit-learn.

## Citation
See `CITATION.cff`. The archived release is on Zenodo (DOI added after the first release).

## Licence
The code is released under the MIT licence (see LICENSE). Split files and predictions are released under CC BY 4.0. Dataset images remain under the terms of their original publishers.
