# Project Inventory
Generated: 2026-08-06

---

## 1. LaTeX Files

**Status: NONE FOUND.**

The project currently contains no `.tex`, `.bib`, or `.cls` files.
All paper work is in Word/Markdown format.

| File | Type | Location |
|---|---|---|
| applsci-template.docx | Word template (MDPI Applied Sciences) | root/ |
| BATNet_paper_ApplSci_v4.docx | Current working draft (Word) | root/ |
| paper_draft.md | Draft (Chinese, ~345 lines) | root/ |
| paper_draft_en.md | Draft (English, ~300+ lines) | root/ |

**Action required before writing begins:**
A LaTeX template must be set up. Options:
- MDPI Applied Sciences official LaTeX template (from mdpi.com/authors/latex)
- Generic IEEE/ACM double-column template if journal is flexible

---

## 2. Document Class / Template

- Current format: **MDPI Applied Sciences Word template** (`applsci-template.docx`)
- LaTeX class to use: `mdpi` (from official MDPI LaTeX template), or `IEEEtran` as fallback
- Column layout: **double-column**
- Target length: **~4 pages**

---

## 3. Current Section Structure (from paper_draft.md and paper_draft_en.md)

| # | Section | Status | Notes |
|---|---|---|---|
| — | Abstract | Draft exists | Uses old dataset metrics (1309 images); needs update |
| 1 | Introduction | Draft exists | Complete; contains BATNet contributions list |
| 2 | Related Work / Background | Draft exists | Covers: object detection, YOLOv5, BiFPN, SE/CBAM, OTA, EIoU |
| 3 | Proposed Method (BATNet) | Draft exists | Covers: CAM, OTA+EIoU, temporal alert; **ECA-P4 section missing** |
| 4 | Experiments | Partial | Dataset, setup complete; comparison table uses old data; temporal alert validation is `[TODO]` |
| 5 | Conclusion | Draft exists | References old metrics; needs update |
| — | References | Partial | 9 references in draft; BibTeX file does not exist |

**Key structural gap:** Section 3 has no subsection for ECA-P4 (the new BATNet_v2 contribution).

---

## 4. Figures

### paper_figures/ (created 2026-07-14, based on old small-dataset results)

| File | Content | Usable? |
|---|---|---|
| architecture.png | BATNet architecture diagram | Needs update (no ECA-P4 shown) |
| cam_module.png | CAM module diagram | Usable |
| ablation_bar.png | Ablation bar chart | Based on old data; may need replacement |
| comparison_bar.png | Model comparison bar chart | Based on old data; needs update |
| per_class_comparison.png | Per-class AP comparison | Based on old data; needs update |
| training_curves.png | Training curves | Based on old data |
| plot_data.json | Source data for above figures | Old dataset; see section 6 |

### paper_figures_v5/ (created 2026-07-26)

| File | Content | Usable? |
|---|---|---|
| figure1_workflow.png | System workflow | Likely usable; verify consistency |
| figure2_dataset_composition.png | Dataset breakdown chart | Check numbers against current dataset |
| figure3_development_tradeoff.png | Params vs accuracy tradeoff | Check against current model metrics |

**Figures to create (new):**
- BATNet_v2 architecture diagram showing both CAM-P5 and ECA-P4
- Updated comparison table/chart with BATNet_v2 column
- Ablation chart with ECA-P4 row

---

## 5. Tables

No standalone table files exist. Tables are embedded in paper_draft.md.

| Table | Content | Data Source | Status |
|---|---|---|---|
| Complexity comparison | YOLOv5n / BATNet / YOLOv5s params & GFLOPs | Verified | Needs BATNet_v2 row |
| Main comparison (Table 1) | P/R/mAP50/mAP50:95 across models | Old data (plot_data.json) | **Needs full replacement** |
| Ablation (Table 2) | Component contributions | runs/ablation/ | **Needs BATNet_v2 row** |
| Per-class results | Per-class P/R/mAP for best epoch | Old data | Needs update |
| Temporal alert config | AlertConfig parameters | paper_draft.md | Complete; verify code matches |

---

## 6. Experimental Results

### NEW results (runs/train_v2/, 2026-08-05 to 08-06)
Dataset: **drowning.yaml** (2943 train / 164 val / 197 test)
Starting weights: **weights/BATNet.pt** for both models
Training: GPU RTX 4060, epochs=150, batch=32, cos-lr, label-smoothing=0.1, --loss ota

| Model | Seed | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| BATNet (CAM-P5) | 0 | 0.7837 | 0.5372 | 0.6350 | 0.3155 |
| BATNet (CAM-P5) | 1 | 0.6454 | 0.6042 | 0.6059 | 0.2907 |
| BATNet (CAM-P5) | 2 | 0.7039 | 0.6219 | 0.6468 | 0.3180 |
| **BATNet (mean ± std)** | | 0.7110 | 0.5877 | **0.6292 ± 0.0172** | 0.3081 |
| BATNet_v2 (CAM-P5+ECA-P4) | 0 | 0.7022 | 0.6231 | 0.6549 | 0.2787 |
| BATNet_v2 (CAM-P5+ECA-P4) | 1 | 0.7585 | 0.5586 | 0.6400 | 0.3071 |
| BATNet_v2 (CAM-P5+ECA-P4) | 2 | 0.7440 | 0.5831 | 0.6536 | 0.3058 |
| **BATNet_v2 (mean ± std)** | | 0.7349 | 0.5883 | **0.6495 ± 0.0067** | 0.2972 |

### OLD results (runs/train_clean/ + runs/ablation/, 2026-07)
Dataset: **drowning_clean** (small dataset, ~960 train after filtering)
These are the results currently quoted in paper_draft.md.

**Ablation (seed=0, drowning_clean):**

| Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| YOLOv5n (baseline) | 0.3236 | 0.1609 |
| +BiFPN (no CAM) | 0.3377 | 0.1416 |
| +CAM (BATNet, no BiFPN) | 0.3771 | 0.1754 |
| +BiFPN+CAM | 0.2726 | 0.1215 |

**Note:** Old ablation does NOT include an ECA-P4 row. A new ablation run (BATNet → +ECA → +OTA+EIoU) on drowning.yaml is needed, OR the new main-comparison results can serve as partial ablation evidence.

---

## 7. Missing Materials

| Item | Priority | Notes |
|---|---|---|
| LaTeX template files (.tex, .cls, .bib) | **Critical** | Must be set up before any LaTeX writing |
| BATNet_v2 architecture figure | High | Old architecture.png does not show ECA-P4 |
| Updated main comparison table data | High | Use new runs/train_v2 results |
| YOLOv5n/YOLOv5s baselines (new setup) | Medium | Old results from different training setup; comparability unclear |
| Ablation: isolated ECA-P4 contribution | Medium | Run needed: BATNet (CAM+OTA) vs BATNet_v2 (CAM+ECA+OTA) same seed |
| Per-class breakdown for BATNet_v2 | Medium | Not yet extracted from new runs |
| Inference speed (ms/frame) on GPU | Medium | Not measured for new runs |
| Temporal alert system quantitative results | Low | Section 4.7 is [TODO] in current draft |
| BibTeX bibliography file | High | 9 references in draft need to be formatted |

---

## 8. Possible Compilation / Consistency Problems

1. **Dataset mismatch:** paper_draft.md cites 1309-image dataset; new experiments used 2943-image dataset. The paper must use one consistent dataset per table.
2. **Metric mismatch:** Old mAP50 values (~0.33) vs new values (~0.63) come from different datasets. They cannot appear in the same table without explanation.
3. **Model name consistency:** "BATNet" and "BATNet_v2" must be used consistently everywhere. Current draft only mentions "BATNet".
4. **Architecture figure:** The CAM module is currently drawn acting on "P5 backbone feature." BATNet_v2 adds ECA on "P4 FPN output" — different layer, different position in the figure.
5. **ECA description:** ECA-Net (Wang et al., CVPR 2020) must be cited; no citation currently in draft.
6. **BiFPN:** Draft mentions BiFPN ablation, but final BATNet_v2 does not use BiFPN. This must be clearly explained so readers don't confuse the two.

---

## 9. Can Writing Begin?

**No, not yet.** The following must be resolved first:

- [ ] Set up LaTeX template (create paper.tex, references.bib, figures/ dir)
- [ ] Decide: use old (drowning_clean, 1309 imgs) or new (drowning.yaml, 2943 imgs) as the main dataset for the paper tables
- [ ] Regenerate or update figures to reflect BATNet_v2 and new metrics
- [ ] Confirm whether a separate ablation run (isolated ECA contribution) will be run

**Ready to proceed once:**
- LaTeX template exists
- Dataset decision is confirmed
- Architecture figure updated

---

## 10. File Locations Summary

```
drowning-detection/
├── notes/
│   └── 00_project_inventory.md      ← this file
├── paper_draft.md                    ← Chinese draft (outdated metrics)
├── paper_draft_en.md                 ← English draft (outdated metrics)
├── applsci-template.docx             ← MDPI Word template
├── BATNet_paper_ApplSci_v4.docx      ← Current working doc (Word)
├── paper_figures/                    ← Figures based on old data
│   ├── architecture.png              ← Needs ECA-P4 update
│   ├── cam_module.png
│   ├── ablation_bar.png
│   ├── comparison_bar.png
│   ├── per_class_comparison.png
│   ├── training_curves.png
│   └── plot_data.json               ← Old result source data
├── paper_figures_v5/                 ← Newer figures (Jul 26)
│   ├── figure1_workflow.png
│   ├── figure2_dataset_composition.png
│   └── figure3_development_tradeoff.png
├── models/
│   ├── BATNet.yaml                   ← Original BATNet architecture
│   └── BATNet_v2.yaml                ← New BATNet_v2 architecture (CAM-P5+ECA-P4)
├── runs/
│   ├── train_v2/                     ← NEW experiments (Aug 2026)
│   │   ├── batnet_orig_from_BATNet_seed{0,1,2}/
│   │   └── batnet_v2_from_BATNet_seed{0,1,2}/
│   ├── train_clean/                  ← OLD experiments (Jul 2026)
│   │   └── experiment_summary.json
│   └── ablation/                     ← OLD ablation (Jul 2026)
│       └── experiment_summary.json
└── PROJECT_MEMORY.md                 ← Project state log
```
