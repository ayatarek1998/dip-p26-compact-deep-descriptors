# Compact Deep Feature Descriptors vs. Classical SIFT/ORB

**CSE 681 – Digital Image Processing, Ain Shams University, Fall 2026**
**Team project, catalog Project 26**

Can a small learned descriptor match images better than the classical SIFT and ORB descriptors, and what does it cost in time and memory? We train a compact CNN descriptor and compare it with SIFT, RootSIFT and ORB on the HPatches benchmark. Only the descriptor changes: our network describes the same keypoints as SIFT, and the matching and RANSAC steps stay fixed. ORB uses its own keypoints.

## Status

| Milestone | Content | Status | Report |
|---|---|---|---|
| M1 | Proposal and SIFT/ORB baseline | Done | [PDF](reports/m1_proposal/m1_proposal.pdf) |
| M2 | Progress report and first trained descriptor | Done | [PDF](reports/m2_progress/m2_progress.pdf) |
| M3 | Final model, final comparison and final report | Done | [PDF](reports/m3_final/m3_final.pdf) |

## Headline results

HPatches test split: 88 sequences, 440 image pairs, never used for design choices.

| Method | Bytes | MMA@3 | H-acc@3 | CPU ms/image |
|---|---:|---:|---:|---:|
| SIFT | 512 | 0.509 | 0.732 | 410 |
| RootSIFT | 512 | 0.520 | 0.745 | 507 |
| ORB | 32 | 0.482 | 0.584 | 23 |
| **Ours** | 512 | **0.585** | **0.780** | 2225 (GPU: 499) |
| **Ours-bin** | 16 | 0.533 | 0.745 | 2225 |

Our descriptor has a higher MMA@3 than SIFT on 421 of the 440 pairs (Wilcoxon p ≈ 3e-72), but it is about five times slower than SIFT on one CPU thread. The 16-byte binary version beats ORB on both accuracy measures and equals RootSIFT on H-acc@3.

MMA@3 is the share of matches within 3 px of the true position. H-acc@3 is the share of pairs whose estimated homography has a mean corner error of at most 3 px. Time covers detection and description; Ours-bin uses the same network as Ours and was not timed separately. Source files: [headline](results/m3/m3_C_headline.txt), [accuracy](results/m3/m3_C_final_test.csv), [timing](results/m3/m3_C_timing.csv), [statistics](results/m3/m3_C_statistics.csv).

![Accuracy against speed on the test split](results/m3/figures/m3_C_accuracy_vs_speed.png)

## Method in brief

- **Keypoints:** SIFT (OpenCV), up to 2000 per image.
- **Patches:** 32×32 pixels, covering 10× the keypoint size and rotated by the keypoint angle.
- **Network:** a small L2-Net/HardNet-style CNN with width 16, a 128-d output and 595,856 parameters (512 bytes per descriptor). The binary version keeps only the sign of each value: 128 bits = 16 bytes.
- **Training:** PhotoTour Liberty with the HardNet triplet loss; validation on Notre Dame (FPR95).
- **Matching:** mutual nearest neighbour, then a RANSAC homography (3 px, 5000 iterations, 0.999 confidence, seed 42).

## Repository layout

```text
├── notebooks/          one self-contained Colab notebook per student and milestone, with outputs
├── results/
│   ├── m1/             M1 baseline tables, figures and protocol
│   ├── m2/             M2 CSV/JSON results, with figures/ and tables/
│   └── m3/             M3 CSV/JSON results, with figures/, tables/ and m3_B_runs/ (one log per ablation run)
├── checkpoints/
│   ├── m2_w16_d64.pt   M2 model (width 16, 64-d, epoch 16)
│   └── m3_final.pt     final model (width 16, 128-d, patch window 10×, epoch 16)
├── reports/            m1_proposal/, m2_progress/ and m3_final/ (LaTeX source, figures and PDF)
└── requirements.txt    pinned package versions
```

The notebooks do not share a Python library: each one contains all the code it needs.

## How to reproduce

1. Get `hpatches-sequences-release.zip` (see the [HPatches repository](https://github.com/hpatches/hpatches-dataset)) and put it in `MyDrive/DIP_P26/data/` on Google Drive. The notebooks do not download HPatches. They unzip it to the Colab disk.
2. To skip the M2 training, copy `checkpoints/m2_w16_d64.pt` to `MyDrive/DIP_P26/checkpoints/`. M3_B needs this file.
3. Open each notebook in Google Colab, choose the runtime below and run all cells. PhotoTour downloads automatically from the [HardNet authors' mirror](https://cmp.felk.cvut.cz/~mishkdmy/datasets/BrownPhotoTour/).

Outputs are written to `results/`, `tables/`, `figures/` and `checkpoints/` in `MyDrive/DIP_P26/`.

**Final results (M3), in this order:**

| Notebook | Runtime | Time | Notes |
|---|---|---|---|
| [M3_A](notebooks/M3_A_rootsift_and_reproduction.ipynb) | CPU | ~20 min | RootSIFT and the check against published numbers |
| [M3_B](notebooks/M3_B_ablation_and_final_model.ipynb) | T4 GPU | ~2 h | Writes `checkpoints/m3_final.pt` and `results/m3_hpatches_split.json` |
| [M3_C](notebooks/M3_C_final_comparison.ipynb) | T4 GPU | ~25 min | Final comparison; needs `m3_final.pt` from M3_B or from this repository |

**Earlier milestones (project history):**

- **M1:** [M1_A](notebooks/M1_A_data_and_SIFT_ORB_baseline.ipynb), [M1_B](notebooks/M1_B_descriptor_design.ipynb), [M1_C](notebooks/M1_C_evaluation_protocol.ipynb). M1_A uses an older Drive folder, `MyDrive/DIP Project/Compact_Feature_Matching/`; change `PROJECT` in its first code cell to use `DIP_P26`.
- **M2:** [M2_A](notebooks/M2_A_full_baseline_table.ipynb), [M2_B](notebooks/M2_B_train_descriptor.ipynb), then [M2_C](notebooks/M2_C_preliminary_comparison.ipynb), which needs the checkpoint from M2_B.

Package versions are in [requirements.txt](requirements.txt).

## Evaluation protocol

| Parameter | Configuration |
|---|---|
| Dataset | HPatches sequences, D2-Net subset, full resolution |
| Size | 108 sequences (52 illumination, 56 viewpoint), 540 image pairs |
| Validation split (M3) | 20 sequences (10 illumination, 10 viewpoint), used only for design choices |
| Test split (M3) | 88 sequences, 440 pairs, used for all final numbers |
| Keypoints | Up to 2000 per image |
| Matching | Mutual nearest neighbour (L2 for float descriptors, Hamming for binary) |
| Matching metric | MMA at 1–10 px |
| Geometric metrics | Homography accuracy at 1, 3 and 5 px; median corner error |
| RANSAC | 3 px threshold, 5000 iterations, 0.999 confidence |
| Patch-level metric | FPR95 on PhotoTour Notre Dame |
| Timing | One CPU thread, median of 10 runs after 2 warm-up runs, on 10 fixed images |
| Memory | Bytes per descriptor |
| Random seed | 42 |

The split is stored in [m3_hpatches_split.json](results/m3/m3_hpatches_split.json). M1 and M2 report on all 108 sequences.

**Check against published numbers.** M3_A also runs SIFT and ORB with the settings of DeTone et al. (SuperPoint, 2018): 116 sequences, 480×640 images and 1000 keypoints. Our values are higher than the published ones (for example, SIFT homography accuracy at 3 px is 0.838 against 0.676). See the [full comparison](results/m3/m3_A_reproduction_vs_published.csv). These numbers are kept separate from the main results.

## Team

| Student | Name | Role | Responsibilities |
|---|---|---|---|
| A | Aya Sami Ahmed Salem | Data & Baseline | HPatches data and protocol; SIFT/ORB baseline; Harris+SIFT and ratio test; RootSIFT; reproduction against published numbers; repository |
| B | Aya Tarek Mohamed Ali | Model | Descriptor design; PhotoTour training; patch-size and width/size ablations; final model |
| C | Laila Yehia Mohamed Abdelrehim Elgindi | Evaluation | Metric definitions and tests; method comparisons; significance tests; timing; qualitative and registration figures |

## Datasets and licensing

The datasets are not stored in this repository.

- **[HPatches](https://github.com/hpatches/hpatches-dataset)** (Balntas et al., CVPR 2017), MIT license. Used for evaluation only, never for training.
- **PhotoTour** (Brown, Hua & Winder, TPAMI 2011). Used for training (Liberty) and validation (Notre Dame).
- **COCO val2017.** Fallback training source only; never used for the reported results.
