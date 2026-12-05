# DevCond-ASD

Code and data for **DevCond-ASD: An Autism Severity Grading Method Based on Children's Drawings**.

DevCond-ASD grades autism severity (Mild, Moderate, Severe) from phone photographs of the colouring, drawing and handwriting sheets that children complete.

1. **Sheet normalisation.** Each photograph is converted into a clean canvas of the child's strokes, with paper tone, lighting and perspective removed.
2. **Features.** The canvas is encoded with frozen DINOv2 features.
3. **Grading head.** A small head grades the features. It is conditioned on the child's age, the task and the diagnostic group, and trained with a rank-consistent ordinal (CORN) loss and a view-consistency term.
4. **Child-level grade.** Sheet predictions are averaged into one grade per child.

## Repository layout

```
notebooks/
  01_data_audit_and_khair_reproduction.ipynb   dataset inventory, cleaning, duplicate audit,
                                               splits, and the reproduction of Khair et al. (2026)
  02_devcond_asd_method_and_results.ipynb      DevCond-ASD: normalisation, features, training,
                                               baselines, sheet-level and child-level results
data/
  day1_audit/
    dataset_master.csv      one row per image: labels, file name, checksum, size, hashes, folds
    exact_duplicates.csv    byte-identical files and whether their labels conflict
    neardup_pairs.csv       near-duplicate image pairs (perceptual hash and DINOv2 similarity)
  results/
    results_SEV.csv                       sheet-level severity results, all models and protocols
    results_DX.csv                        sheet-level diagnosis results
    results_child.csv                     child-level results of the learned attention grader and child baselines
    results_child_latefusion_LOAO.csv     child-level results, sheet predictions averaged per child (LOAO)
    results_child_latefusion_IMG5.csv     the same under the grouped 5-fold protocol
```

Both notebooks are stored with the outputs of the run reported in the paper.

## Dataset

The images are not included because of their size (about 4.5 GB). Download the Kaggle dataset **Autism Spectrum Disorder in Children (HandGestures)**:
https://www.kaggle.com/datasets/imranliaqat32/autism-spectrum-disorder-in-childrenhandgestures

Labels are read from the folder hierarchy: diagnosis (ASD, ASD with CD, Non-ASD) / severity (Mild, Moderate, Severe; Normal for Non-ASD) / age group (3-6, 6-9, 9-12 years) / task (Coloring, Drawing, Handwriting). Spelling variants of these folder names are handled.

## Requirements

- Google Colab with a GPU.
- Python packages used: `torch`, `transformers` (DINOv2 model `facebook/dinov2-base`), `tensorflow` / `keras` (Khair-style CNN features), `scikit-learn`, `scipy`, `opencv-python`, `Pillow`, `imagehash`, `numpy`, `pandas`, `matplotlib`. All except `imagehash` are preinstalled on Colab; notebook 1 installs `imagehash` itself.

## Setup

1. Create a folder on your Google Drive for the project.
2. Put the extracted Kaggle dataset anywhere inside that folder. Notebook 1 finds it automatically: it looks for a folder that has Non-ASD and ASD subfolders. Alternatively, set `DATA_ROOT` in the first cell.
3. In the first cell of both notebooks, replace `USE_YOUR_PATH` with the folder's path, for example `/content/gdrive/MyDrive/my_project`.
4. Run notebook 1, then notebook 2, each with **Runtime > Run all**.

Everything is written under `USE_YOUR_PATH/DevCond_ASD_work/runs/<run id>/`. Notebook 2 reads the most recent run of notebook 1 unless `RUN_ID` is set.

Both notebooks are resumable. Every unit of work (image chunk, feature shard, trained fold) is written atomically and validated when it is loaded. Folders are keyed by a signature of the settings and code that produced them. After a disconnect, choose Runtime > Run all again, and finished work is loaded instead of recomputed. Run the last cell before closing a session so that Google Drive receives every file.

## Notebook 1: data audit and Khair et al. reproduction

| Cell | What it does |
|---|---|
| 0 | Configuration: project path, seed (42), number of folds (5), cache size, duplicate thresholds, Khair backbones (VGG16, ResNet50, EfficientNetB0), seeds and SVM settings. |
| 1 | Mounts Google Drive, installs `imagehash`, imports libraries and sets the run folders. |
| 2 | Checkpoint helpers: atomic writes, validated loading, retries for Drive errors and a session log. |
| 3 | Stage 1: finds the dataset folder, lists every image and parses its four labels from the folder names. The cell stops if a path cannot be parsed. |
| 4 | Stage 2: one parallel pass over every image: SHA-256 checksum, EXIF orientation fix, a 512-pixel cached copy, and perceptual hashes (pHash and dHash). |
| 5 | Stage 3: exact duplicates. Copies with the same label are reduced to one file; files whose copies carry different labels are excluded and listed. |
| 6 | Stage 4: proxy session identifiers from the date in each file name, and coverage diagnostics for the grouped splits. |
| 7 | Stage 5: DINOv2 embeddings of every image (square-padded, saved in shards). |
| 8 | Stage 6: near-duplicate audit with perceptual hashes and DINOv2 similarity, conservative merging of near-duplicates into groups, grouped 5-fold splits and leakage diagnostics. |
| 9 | Stage 7: Khair et al. features. Each image is converted to greyscale, histogram-equalised and resized to 224 x 224, then passed through a frozen ImageNet CNN, and the feature map is flattened. |
| 10 | Stage 8: Khair et al. SVM classifiers (four classes: Non-ASD, Mild, Moderate, Severe; one SVM per task) under three protocols: their random 70/20/10 split, an image-level 5-fold split and the grouped 5-fold split. |
| 11 | Summary tables comparing the three protocols. |
| 12 | Status: run folder, split folder and file counts. |
| 13 | Flushes and unmounts Google Drive. |

Outputs: `manifest/manifest.csv` (the inventory, saved here as `data/day1_audit/dataset_master.csv`), the duplicate tables, image cache, embeddings, folds and the Khair results.

## Notebook 2: DevCond-ASD method and results

| Cell | Step | What it does |
|---|---|---|
| 0 | Configuration | Canvas size (448), raw-photo size (224), 3 augmented views, 5 grouped folds, training seeds 0, 1 and 2, 1000 bootstrap resamples, switches for the Khair baseline and the sheet-level result tables. |
| 1 | Environment | Mounts Google Drive, loads the Day-1 run, defines atomic save and validated load helpers, and the signatures that key every result folder to its settings and code. |
| 2 | Step 1: cleaning | Relabels 31 colouring sheets that were filed under Drawing, removes 38 same-label duplicate copies and 4 files whose duplicates have conflicting labels, and builds the label columns. |
| 3 | Step 2: child reconstruction | In each severity x age cell, the photographs are ordered and split into repeating task triplets (colouring, drawing, handwriting). A cell is accepted when at least 90% of its images fall into complete triplets. Each triplet becomes one child. |
| 4 | Step 3: sheet normalisation | For every original photograph: finds the paper and rectifies it when the outline is reliable, removes uneven lighting with a polynomial surface fitted to paper pixels, detects ink by a global rule (dark or saturated marks) and a local rule (faint pencil lines), removes border artefacts, then crops, rescales and pads the strokes to a 448 x 448 canvas. Saves quality-control montages. |
| 5 | Step 4: features | DINOv2 (`facebook/dinov2-base`) class token and mean patch token (1536 values) for the clean canvas and three augmented views (small rotation, scaling and shifts, thinner or thicker strokes, ink contrast, blur, JPEG re-compression). Also extracts features of the raw photograph and of a greyscale canvas for the comparisons. |
| 6 | Step 5: duplicate photos | Finds sheets that were photographed twice, once by each phone, by aligning their ink masks. Removes one copy of each and defines the evaluation set (1,695 images). |
| 7 | Step 6: phone probe | Within each cell x task with at least eight photographs from each phone, a linear probe tries to identify the phone from raw-photo features and from canvas features. Also checks that the task can still be recognised from canvas features. |
| 8 | Step 7: protocols | Builds the folds: LOAO (leave one age group out), IMG5 (5-fold grouped by reconstructed child, or blocks of six photographs where children could not be reconstructed) and RAND5 (image-level random 5-fold). |
| 9 | Step 8: model | Defines the conditioned head (layer norm, two linear layers with GELU and dropout, FiLM conditioning on age, task and diagnostic group after each layer), the CORN ordinal loss and probabilities, the Jensen-Shannon view-consistency term, training with AdamW, epoch selection by cross-fitting inside the training data, temperature scaling for softmax variants, and test-time averaging over views and seeds. |
| 10 | Step 8: training | Trains DevCond-ASD and every ablation (raw photo, no FiLM, no age conditioning, softmax instead of CORN, no consistency term, no augmentation, greyscale canvas) for severity and diagnosis, for every protocol, fold and seed. Each fold is saved as soon as it finishes. |
| 11 | Step 8: baselines | Logistic-regression probes on DINOv2 features of the raw photograph and the canvas, the Khair-style EfficientNet-B0 + SVM pipeline, and random-forest baselines on photo metadata (capture time, phone, image size, camera settings, file size), all on the same rows and folds. |
| 12 | Step 9: sheet-level results | Quadratic weighted kappa, accuracy, macro-F1 and MAE with cluster-bootstrap 95% confidence intervals (cells under LOAO, children under IMG5), paired differences against DevCond-ASD, per-task and per-age breakdowns and the confusion matrix. Writes `results_SEV.csv` and `results_DX.csv`. |
| 13 | Step 10: child table | Builds the table of reconstructed ASD children (193 children, 65 Mild, 65 Moderate, 63 Severe) with their sheets and folds. |
| 14 | Step 10: child grader | Trains the learned attention-pooling child grader (shared FiLM trunk per sheet, attention pooling, CORN head, auxiliary per-sheet loss) and its ablations, plus child-level baselines. |
| 15 | Step 10: child results | Child-level metrics with bootstrap confidence intervals, confusion matrix, attention weights per task and per-age results. Writes `results_child.csv`. |
| 16 | Step 10b: late fusion | Averages the saved sheet-level predictions of every model over each child's sheets (no training) and reports child-level results, per-age QWK and the confusion matrix. Writes `results_child_latefusion_LOAO.csv` and `results_child_latefusion_IMG5.csv`. |
| 17 | Flush | Flushes and unmounts Google Drive. |

Result folders: `day2/results_v4/<signature>/` (sheet level) and `day2/results_child/<signature>/` (child level), inside the Day-1 run folder.

Notes on the stored run:

- The run reported in the paper was completed over several sessions, with the same code and cached results. The outputs of cell 12 (Step 9) come from the session in which the sheet-level tables were computed; in the final session that cell was switched off with `RUN_SHEET_RESULTS = False` because its results were already saved. The stored notebook has the switch set to `True`, so a fresh run computes everything.
- `REUSE_V41_RESULTS` lets the notebook pick up folds finished by an earlier version of the code. It has no effect on a fresh run.

## Licence

The code is released under the MIT licence (see `LICENSE`).

The files in `data/` are derived from the Kaggle dataset above and contain its file names and labels. Use them under the terms of that dataset's licence, and cite the dataset (see `CITATION.md`).
