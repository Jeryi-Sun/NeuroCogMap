# Pathology detection

The hallucination, social bias, jailbreak and sycophancy launchers all use
[train_cv.py](train_cv.py). The detector selects parcels, capabilities and
connections separately for each training fold.

## Running one dataset

From this directory, supply two JSONL files and a fixed capability-to-parcel
mapping. Each record needs a `token_parcel_acts` array with one row per token
and one column per parcel. Keep the record order fixed when comparing reruns.

```bash
python3 train_cv.py \
  --correct /path/to/correct/token_parcels.jsonl \
  --incorrect /path/to/incorrect/token_parcels.jsonl \
  --mapping_json /path/to/final_capability_parcel_all.json \
  --out_dir /path/to/new_output_directory \
  --folds 5 --random_state 42
```

## What each fold uses

1. The script computes activation means and connectivity matrices for each
   response independently, using the fixed mapping. It then creates five
   stratified folds by default.
2. For each split, [config_builder.py](config_builder.py) compares the two
   groups **within the training set**. Full-dataset descriptive analyses
   run separately. The detector reads no feature lists from those analyses.
3. The training samples determine the indicator lists and both class
   prototypes. [feature_extractor.py](feature_extractor.py) applies the same
   lists and prototypes to the training and held-out responses to construct
   12 features per response.
4. The script fits the scaler and classifier and chooses the F1 threshold on
   the training set. After stratification, held-out labels are used only to
   score predictions. Each reported mean averages the held-out fold scores.

The selector ranks activations by absolute mean difference (incorrect minus
correct). It considers the first 20 and any others with Welch's two-sided
test p < 0.05, keeping up to 10 in each direction. For connectivity it ranks
off-diagonal pairs with a two-sided, equal-variance t-test p < 0.05 and keeps
up to 25 per direction. These cutoffs apply only to feature selection
within the training set.

## Checking a run

- `cv_metrics.json` stores the seed, fold count, model settings and mean
  metrics. Each entry in `fold_metrics` includes the train and test sizes,
  selected lists under `indicator`, threshold, accuracy, precision, recall,
  F1, AUROC and AUPRC.
- After saving the cross-validation scores, the script independently refits
  on all responses and saves `hallucination_detector.joblib` for inference.
  Its indicators, prototypes, scaler and classifier do not enter the scores.
- A launcher that passes `--output_suffix updated` adds `_updated` to both
  filenames. Use a fresh directory for different inputs. With
  `--skip_existing`, older outputs without fold-specific selection metadata
  cannot be reused.

## Batch runs

Use the launcher in the relevant task's `code/detection` directory. Set
`BASE_DIR` to the local data root and check the paths for the extracted
activations and mapping in that launcher. Edit `MODEL_DATA_LIST` to choose
datasets. The `_8b` and `_9b` launchers use the corresponding model mappings.

```bash
export BASE_DIR=/path/to/project_root
bash run_detection_overall.sh check
bash run_detection_overall.sh
```

The default classifier is L2 logistic regression. Set `MODEL_TYPE` to
`lr`, `ridge`, `svm` or `rf`. For logistic regression, the defaults are
`LR_PENALTY=l2`, `LR_SOLVER=lbfgs`, `LR_C=1.0`, `CLASS_WEIGHT=balanced` and
`TUNE_HYPERPARAMS=false`. The training script requires NumPy, SciPy,
scikit-learn and joblib.

## Changes from the earlier release

At [85bb3d7](https://github.com/Jeryi-Sun/NeuroCogMap/tree/85bb3d741e9548097a0833126a2503dfaf3973b6/src/pathology/hallucination/code/detection),
the public launcher passed one analysis directory to all folds. For the
study, we manually specified each fold's training-derived feature lists
and kept the corresponding held-out scores. The updated script automates
these steps. This release does not include a rerun of the preprint results.

We removed `significance_test.py`, a standalone script that used simulated
inputs to debug statistical formulas. We did not use this script or its
outputs for any calculation reported in the paper.
