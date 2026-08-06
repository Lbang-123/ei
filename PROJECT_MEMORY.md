# Project Working Memory

## Fixed authorization rule

- Do not write, rewrite, format, finalize, or generate any paper/manuscript file unless the user gives an explicit command to start writing the paper.
- Reaching the dataset or performance target does not itself authorize paper work.
- Until that explicit command is received, allowed work is limited to data improvement, training, validation, result analysis, and supporting experiment artifacts.
- Work order after explicit authorization: data quality and coverage -> training -> locked validation -> paper writing.
- Dataset growth must use real, traceable source images; do not fabricate data, labels, metrics, or sources.
- Prioritize passive-drowning coverage, source/video diversity, label quality, and leakage-free splits over raw duplicated image count.

## Mandatory confirmation before every new task

- After completing any task or phase, stop. Do not automatically begin the next task or phase.
- Before taking action on a new task, ask the user what should be done and what the target outcome is.
- Restate the understood requirements and intent, resolve any ambiguity, and wait for the user's explicit approval to begin.
- Do not edit files, download data, run training, launch background work, or otherwise act until the user confirms that the understanding is correct and authorizes the start.
- Prior approvals do not automatically authorize a later task or phase; obtain confirmation again after each completed task.

Recorded at the user's request on 2026-07-26.

## Autonomous execution override

- On 2026-08-03 the user explicitly authorized autonomous completion and stated that no manual participation or repeated prompting is required.
- This later instruction supersedes the repeated-confirmation rule above for safe, in-scope data acquisition, data auditing, dataset-view construction, training, and validation work.
- Continue to preserve the separate prohibition on paper/manuscript writing: autonomous authorization does **not** authorize writing the paper.
- Continue to stop for genuinely risky external side effects, missing identity/credentials, or a material scope change that cannot be resolved from project evidence.

## Dataset freeze completed on 2026-07-27

- Freeze ID: `v7_trainable_candidates_frozen_v1`.
- Location: `datasets/_staging/v7_trainable_candidates_frozen_v1`.
- Frozen candidates: 277 images and 277 labels; passive drowning 253, swimming/hard-negative 24.
- Coverage: 19 production groups; passive drowning 8 production groups, swimming 13 production groups.
- Second-pass visual QA is complete. Four frames showing the entering rescuer rather than the victim were removed, ambiguous one-off stills were excluded, and sequence boxes were tightened where needed.
- Final gate checked all 10,395 v6 images plus 129 locked-confirmatory images: exact/strict-near reference collisions 0, within-freeze exact duplicates 0, locked source overlap 0, label/hash/bijection errors 0.
- Status: `DATA_GATE_PASS_FROZEN_NOT_MERGED_NOT_TRAINED`.
- Do not merge into v6 or run training without a new explicit user authorization. Do not write the paper without a separate explicit user authorization.

## V8 semantic-quality work on 2026-08-03

- The Figshare Underwater Drowning v2 archive was independently verified, but its publisher `Drowning` class is visually active/ambiguous and must not be mapped automatically to project class `passive_drowning`. The source also contains severe adjacent-frame redundancy and publisher train/val leakage.
- A semantic-clean view excluding all 4,488 old Figshare frames and reintroducing only 99 sparse safe representatives was built. Its short diagnostic and both conservative A/B variants failed the fixed-val gate, so test, external, and locked splits were not accessed.
- Conservative A fixed-val passive TP by epoch: 23, 21, 22, 21. Conservative B: 23, 21, 22, 22. The fixed target remains passive TP >= 26/53, mAP@0.5 >= 0.524, and total FP <= 102.
- Seven previously reviewed public passive stills across five independent scene groups were used in the V7-distribution-preserving x8 minimal-additive diagnostic. Epoch 1 reached passive TP 26 and FP 91, but mAP@0.5 fell to 0.470, so it failed and no protected evaluation split was accessed.
- A bounded five-point interpolation screen (target alpha 0.05, 0.10, 0.15, 0.20, 0.25) between the V7 checkpoint and the x8 epoch-1 checkpoint was predeclared before evaluation. Only frozen development val may be used for this screen.
- A third public-still acquisition round downloaded five license-verified original files. Two independent reviews accepted only `WMC_121112-M-JR941-004` as class 1 `passive_drowning`; four ambiguous images are quarantined. The new box passed overlay QA. Reliable staged passive stills now total eight images across six scene groups; the newest image is not part of the already completed x8 run.
- One mistakenly launched run used the repository's BATNet default and transferred only 52/385 weights. It was stopped before completing an epoch and is invalid. The corrected x8 run explicitly used `models/yolov5s.yaml` and transferred 348/349 items.
- A later x16 round-3 run was stopped before completing an epoch because YOLOv5's cache validator re-encoded a missing-EOI JPEG through a hardlink. The official original was recovered byte-for-byte (SHA-256 `3610CAB9...`), affected artifacts were invalidated, and reviewed pack v2 now keeps the raw original separate from a no-reencode training copy made only by appending `FF D9`.
- Fixed-val target-level analysis showed x8 retained all 24 V7 passive TPs and added two, but one new TP was only 0.258 confidence, 22/24 retained TP confidences fell, passive AP50 dropped from 0.428 to 0.304, and 26/27 remaining misses came from one indoor-pool source. Do not keep increasing replay of the same eight stills; prioritize independent medium-scale overhead/crowded passive-vs-swimming paired scenes.
- The predeclared V7/x8 interpolation screen also failed the passive gate. At alphas 0.05, 0.10, 0.15, 0.20, and 0.25, fixed-val mAP@0.5 was 0.536, 0.536, 0.534, 0.532, and 0.529, but passive TP stayed at 24 for every point (FP stayed 90). Do not continue finer validation-driven blend tuning.
- The conservative semantic-clean physical pool contains 4,785 images before the round-3 still and 4,786 after admitting its one reviewed image. This is the honest quality-controlled count; the V7 raw physical inventory remains 10,672 across train/val/test/external, but raw count must not be presented as equivalent to independent, semantically clean training data.
- MOBDrone's official 5,455,391,169-byte archive and official person COCO annotation JSON were checksum-verified. It contains 66 FullHD clips, 126,170 annotated image records, and 113,408 generic `person` boxes, but only two recording sessions (`DJI_0804` and `DJI_0915`). Generic person annotations must not be mapped automatically to drowning-state classes, and adjacent frames must not be counted as independent scenes.
- A first MOBDrone visual-domain audit extracted 36 sparse unlabeled frames from six clips spanning both sessions and 10--60 m. Contact sheets show useful overhead/open-water domain coverage but many empty or extremely small targets. The next admissible step is annotation-guided person crop plus short temporal review, prioritizing medium-scale targets and multiple-person interactions; do not bulk-import full frames.
- Three new, event-independent DVIDS water-survival videos (`DOD_105241449`, `DOD_105990766`, and `DOD_111035750`) were downloaded from official Public Domain pages, checksum-verified, and checked against all existing source manifests. Sparse review produced 98 candidate frames. No frame had adequate evidence for a passive-drowning positive label.
- V7 inference on those 98 new frames exposed a useful error mode: 21 passive predictions total, including 12 at confidence >=0.25 and eight at >=0.50, even though temporal review showed intentional swimming/water-survival behavior. The strongest normal-activity passive prediction was 0.858 confidence.
- Eight visually and temporally reviewed swimming hard-negative frames (23 class-2 instances) across those three independent DVIDS events are staged in `datasets/_staging/v8_public_swimming_hard_negatives_reviewed_v1`. They are exact-duplicate-free against the conservative train pool and have overlay QA, but are not merged. Including the round-3 positive still and this pack, the honest semantic-clean physical candidate count is now 4,794; the remaining gap to 10,000 is 5,206.
- Do not launch a diagnostic using only the eight new hard negatives. They address false passive alarms but are not balanced by new passive positives, so a one-sided update could further suppress passive recall.
- A corrected scale audit of the 4,785-image conservative physical train pool read the semantically materialized labels (not raw publisher label IDs). It found 679 passive instances: 10 at 0.5--2% image area, 98 at 2--8%, 102 at 8--20%, and 469 at >=20%. Only 14.4% are medium-scale.
- All 98 medium-scale passive instances come from `legacy_base`. The 253 frozen V7 passive images and the seven earlier reviewed public/manual passive stills contribute zero 2--8% instances; they are overwhelmingly >=20% image area. This quantitatively explains why replaying newly reviewed large-subject stills did not fix the fixed-val medium-target misses.
- The first scale-audit artifact (`drowning_v8_conservative_passive_scale_audit_v1`) is explicitly invalidated because it read raw source labels before semantic remapping. Use only `reports/drowning_v8_conservative_passive_scale_audit_v2`.
- A canonical-frame semantic review was completed for all 98 medium-scale passive instances in the conservative pool. The 98 physical instances collapse to 82 canonical frames after removing augmentation suffixes. Conservative decisions are: retain 32 canonical frames, exclude 26 visibly non-passive frames, and quarantine 24 ambiguous single frames. Because some canonical frames have augmented variants, these decisions represent 47 retained, 27 excluded, and 24 quarantined physical instances.
- Only 39.0% of the canonical medium-scale pool is high-confidence passive under visual review. The 32 retained canonical frames come from only 12 heuristic event groups, with 22/32 concentrated in two sources (`IMG_3607.MOV` and YouTube `raNzNRYKers`). Treat the old medium-passive pool as substantially contaminated and source-concentrated; do not use its nominal count of 98 as a clean coverage claim.
- The semantic-review decisions are recorded in `reports/drowning_v8_medium_passive_semantic_review_v1/reviewed_manifest.csv` and `reviewed_summary.json`. They are audit recommendations only: no source labels or training view have been changed, and no protected split was accessed.
- The canonical decisions were expanded exactly to the 98 physical training images in `reports/drowning_v8_medium_passive_physical_cleanup_audit_v1`. The safe image-level action is retain 47, exclude 27 visibly non-passive images, and quarantine 24 ambiguous images. All 98 images have one class-1 box; 20 also have class-2 boxes. There are no duplicate/decision conflicts or malformed boxes. Do not merely delete the suspect passive box or guess a replacement class, because that would leave an unlabeled water person or create a new speculative label; remove/quarantine the full 51 images in the next clean view.
- SeaDronesSee Object Detection v2 was verified from the official public CC0 entry: 14,227 images total and 10,477 publicly labeled train/val images. Its labels cover swimmer, boat, jetski, life-saving appliance, and buoy only; it contains no passive/drowning class. It may support aerial/open-water pretraining or hard-negative mining but must not be counted as passive-drowning data.
- The full official MOBDrone annotation audit found that every person box is below 0.81% image area (zero instances in the project's 2--8% medium bin). MOBDrone therefore cannot directly fill the medium-passive scale gap and should remain auxiliary small-object/open-water material, not a source of passive labels.
- A non-DVIDS institutional search retained one new source: City of Vancouver Archives `CVAN_MI-364`, a 1989 Canadian Coast Guard/Transport Canada near-drowning training video licensed CC BY 3.0. The 558,198,142-byte original MP4 was downloaded without login and verified against repository MD5/SHA-1 metadata; local SHA-256 is `803FA67914848059F579BC8FBF5B1A322115D01C0EE66886B721219DF345DA5E`.
- Continuous temporal review of `CVAN_MI-364` confirmed a motionless victim followed by rescue approach and tow. Only three sparse original-quality frames were accepted in `datasets/_staging/v8_cvan_mi364_reviewed_v1`: three manual passive boxes (two at 2--8% area and one at 8--20%) plus two manual class-2 rescuer boxes. All three frames are one event, have zero exact collision with the 4,785-image conservative train pool, and passed overlay QA. The 104-second frame was rejected because victim/rescuer overlap was too heavy for clean cross-class boxes.
- A further targeted DVIDS search excluded 93 existing DOD strings/64 existing video IDs and downloaded four new official Public Domain videos. Temporal review yielded zero defensible new medium-scale passive positives; all four remain quarantined and unlabeled. Do not claim them as positive data.
- The previous 4,794 honest-candidate count is superseded by the image-level semantic cleanup. Starting from 4,785 conservative images, remove/quarantine 51, then add the one reviewed round-3 still, eight reviewed DVIDS swimming hard negatives, and three reviewed `CVAN_MI-364` frames. The current strict quality-controlled staged count is therefore **4,746 physical images**. The raw V7 inventory remains 10,672 but is not semantically equivalent. The clean-data gap to 10,000 is **5,254 images**.
- Continue data/training/validation only. This section does not authorize paper writing.

## BATNet_v2 实验结果（2026-08-06 完成）

### 实验设置
- 数据集: drowning.yaml（2943 train / 164 val，3类）
- 起始权重: weights/BATNet.pt（所有对比实验一致）
- 训练配置: epochs=150, batch=32, imgsz=640, cos-lr, label-smoothing=0.1, --loss ota, GPU RTX 4060
- 目录: runs/train_v2/

### 最终结果（3 seeds，公平对比）

| 模型 | mAP@0.5 均值±标准差 | Recall 均值 | 参数量 |
|---|---|---|---|
| BATNet (CAM-P5+OTA) | 0.6292 ± 0.0172 | 0.5877 | 2.261M |
| **BATNet_v2 (CAM-P5+ECA-P4+OTA)** | **0.6495 ± 0.0067** | **0.5883** | **2.261M** |

- mAP@0.5 提升: **+0.0203 (+3.2%)**
- 方差下降: BATNet_v2 std=0.0067 vs BATNet std=0.0172，训练稳定性提升2.6×
- 参数量几乎不变（ECA仅3个参数）

### 关键对比文件
- batnet_orig_from_BATNet_seed{0,1,2}
- batnet_v2_from_BATNet_seed{0,1,2}

### 核心架构改动
- 新增：models/BATNet_v2.yaml（ECA模块加在P4，即head第21层）
- 新增：models/common.py → ECA 类
- 新增：models/yolo.py → parse_model 支持 ECA
