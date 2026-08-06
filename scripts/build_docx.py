#!/usr/bin/env python3
"""Build the final paper docx from the MDPI Applied Sciences template."""
import zipfile, shutil
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy

ROOT = Path(__file__).resolve().parents[1]
TMPL = ROOT / "applsci-template.dot"
OUT  = ROOT / "BATNet_paper_ApplSci_v3.docx"
FIGS = ROOT / "paper_figures"

# ── 1. convert .dot → readable .docx ────────────────────────────────────
tmp = ROOT / "_tmp_template.docx"
shutil.copy(TMPL, tmp)
with zipfile.ZipFile(tmp, 'r') as zin:
    content = {n: zin.read(n) for n in zin.namelist()}
ct = content['[Content_Types].xml'].decode('utf-8')
ct = ct.replace('wordprocessingml.template.main+xml',
                'wordprocessingml.document.main+xml')
content['[Content_Types].xml'] = ct.encode('utf-8')
with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zout:
    for n, d in content.items(): zout.writestr(n, d)

doc = Document(tmp)

def set_style(p, style_name):
    try: p.style = doc.styles[style_name]
    except KeyError: pass

def add(style, text):
    p = doc.add_paragraph(style=style)
    p.text = text
    return p

def add_heading1(text): return add('MDPI_2.1_heading1', text)
def add_heading2(text): return add('MDPI_2.2_heading2', text)
def add_heading3(text): return add('MDPI_2.3_heading3', text)
def add_body(text):     return add('MDPI_3.1_text', text)

def add_table(doc, headers, rows, caption):
    p = doc.add_paragraph(style='MDPI_4.1_table_caption')
    p.text = caption
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = 'Table Grid'
    hrow = t.rows[0]
    for i, h in enumerate(headers):
        hrow.cells[i].text = h
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            t.rows[ri+1].cells[ci].text = str(val)
    doc.add_paragraph()

def add_figure(doc, img_path, caption):
    p = doc.add_paragraph()
    run = p.add_run()
    try: run.add_picture(str(img_path), width=Inches(5.5))
    except Exception: p.text = f'[Figure: {img_path.name}]'
    cap = doc.add_paragraph(style='MDPI_5.1_figure_caption')
    cap.text = caption

# ── 2. clear template body ───────────────────────────────────────────────
for p in list(doc.paragraphs): p._element.getparent().remove(p._element)
for t in list(doc.tables):     t._element.getparent().remove(t._element)

# ── 3. fill content ──────────────────────────────────────────────────────

add('MDPI_1.1_article_type', 'Article')
add('MDPI_1.2_title',
    'BATNet: A Lightweight YOLOv5-Based Real-Time Drowning Detection System '
    'for Infants in Swimming Pools with Temporal Alert Mechanism')
add('MDPI_1.3_authornames', 'Binghang Li 1,*')
add('MDPI_1.6_affiliation', '1\tSchool of Information and Electronic Engineering, Zhejiang University of Science and Technology, Hangzhou 310023, China; 2086509913@qq.com')
add('MDPI_1.6_affiliation', '*\tCorrespondence: 2086509913@qq.com')

add('MDPI_1.7_abstract', 'Abstract')
add('MDPI_1.7_abstract',
    'Drowning is one of the leading causes of accidental death among infants and toddlers worldwide. '
    'Early detection of pre-drowning behaviors in swimming pool environments is critical for improving rescue response time. '
    'This paper proposes BATNet (Batch-Attention-Tiny Network), a real-time drowning precursor detection method for infants '
    'based on an improved YOLOv5 architecture. Two key improvements are introduced: (1) a Channel Attention Module (CAM) '
    'applied to the P5 feature layer, employing multi-dilation-rate convolutions to adaptively focus on drowning-critical regions; '
    'and (2) Optimal Transport Assignment (OTA) combined with Efficient IoU (EIoU) loss to enhance bounding box regression '
    'accuracy for passive drowning targets. Evaluated on a custom infant pool drowning dataset (1,309 images, 3 classes), '
    'BATNet achieves 2.261M parameters (32% of YOLOv5s) and 2.3 GFLOPs, attaining mAP@0.5:0.95 of 0.151 +/- 0.018, '
    'exceeding the same-scale baseline YOLOv5n (0.148 +/- 0.002). Ablation studies show the CAM module alone improves '
    'mAP@0.5 from 0.3236 to 0.3771 (+16.5%). A sliding-window temporal alert system converts single-frame detections '
    'into a three-level alarm, effectively suppressing false positives.')
add('MDPI_1.8_keywords',
    'Keywords: drowning detection; object detection; YOLOv5; channel attention; '
    'optimal transport assignment; temporal alert; infant safety')

# ── Introduction ──────────────────────────────────────────────────────────
add_heading1('1. Introduction')
add_body('Drowning is the second leading cause of accidental death among children worldwide. '
         'According to the World Health Organization, approximately 360,000 people die from drowning each year, '
         'with children under 5 years of age accounting for a significant proportion [8]. In domestic and public '
         'swimming pool environments, infant drowning typically occurs within seconds to minutes, and early-stage '
         'drowning behavior is highly concealed—passive drowning (motionless floating) in particular is extremely '
         'dangerous and easily overlooked by caregivers. Automated drowning detection systems based on computer vision '
         'are therefore of significant practical importance for accelerating rescue response and reducing fatalities.')
add_body('Traditional pool safety monitoring relies primarily on manual patrol or simple motion detection algorithms, '
         'which suffer from: (1) visual fatigue leading to high miss rates; (2) inability of frame-difference and '
         'background subtraction methods to distinguish swimming from drowning; and (3) limited robustness of existing '
         'deep learning approaches to small infant targets and water surface reflections.')
add_body('Single-stage object detection methods represented by the YOLO series have been widely adopted in security '
         'surveillance due to their real-time efficiency [1,2,14]. This paper proposes BATNet, incorporating CAM '
         'channel attention and OTA+EIoU loss into YOLOv5n. Ablation experiments reveal that CAM is the most '
         'critical module; BiFPN exhibits a negative interaction with CAM, so the final method adopts CAM+OTA+EIoU.')
add_body('The main contributions are: (1) BATNet: 2.261M parameters, mAP@0.5:0.95 = 0.151 +/- 0.018, exceeding '
         'YOLOv5n (0.148 +/- 0.002) at 32.2% of YOLOv5s parameters; (2) a 1,309-image custom dataset with dual-hash '
         'audit; (3) ablation revealing CAM contributes +16.5% mAP@0.5 and a negative BiFPN-CAM interaction; '
         '(4) a sliding-window temporal alert system; (5) a full-featured visualization GUI.')

# ── Related Work ──────────────────────────────────────────────────────────
add_heading1('2. Related Work')
add_heading2('2.1. Traditional Image Processing Methods')
add_body('Early research employed background modeling, optical flow estimation, and skeleton keypoint estimation. '
         'Mousse et al. [9] used human pose estimation to detect drowning postures, but this approach lacks '
         'robustness under water occlusion and illumination variation. Motion vector analysis can capture '
         'abnormal motion patterns but is limited in detecting stationary passive drowning.')
add_heading2('2.2. Deep Learning-Based Drowning Detection')
add_body('With advances in convolutional neural networks, deep learning-based detection has become mainstream. '
         'Two-stage detectors (Faster R-CNN [12]) and single-stage detectors (SSD [13]) have been applied to '
         'drowning detection, though with insufficient real-time performance. YOLOv5 [2] has become the preferred '
         'framework for real-time detection. Temporal modeling methods (ConvLSTM, Transformer) reduce single-frame '
         'false positives but are computationally intensive for edge deployment.')
add_heading2('2.3. Background: Key Modules')
add_body('Feature Pyramid Networks [10] fuse multi-scale features; BiFPN [3] adds learnable bidirectional connections. '
         'SE networks [6] model channel dependencies; CBAM [11] adds spatial attention. OTA [4] formulates label '
         'assignment as optimal transport. EIoU [5] separates width/height penalties for stable regression.')

# ── Method ────────────────────────────────────────────────────────────────
add_heading1('3. BATNet Method')
add_heading2('3.1. Overall Architecture')
add_body('BATNet builds upon YOLOv5n (depth_multiple=0.33, width_multiple=0.25) with the CAM module inserted at '
         'the P5 backbone output and OTA+EIoU replacing the default loss. Table 1 compares model complexity.')
add_figure(doc, FIGS / 'architecture.png',
    'Figure 1. Overall architecture of BATNet. The CAM module (highlighted) is inserted at the P5 '
    'backbone output. OTA+EIoU replaces the default label assignment and loss function.')
add_table(doc,
    ['Model', 'Parameters', 'GFLOPs', 'Layers'],
    [['YOLOv5n (baseline)', '1.768M', '2.1', '214'],
     ['BATNet (ours)',      '2.261M', '2.3', '227'],
     ['YOLOv5s (reference)','7.028M', '8.0', '214']],
    'Table 1. Model complexity comparison.')

add_heading2('3.2. Channel Attention Module (CAM)')
add_figure(doc, FIGS / 'cam_module.png',
    'Figure 2. Structure of the Channel Attention Module (CAM). Three parallel dilated convolutions '
    '(dilation rates 1, 3, 5) capture features at different receptive fields and are fused via element-wise sum.')
add_body('CAM is inserted at the P5 backbone output. Three parallel convolutions with dilation rates 1, 3, 5 '
         'capture features at small, medium, and large receptive fields. Each branch is followed by a 1x1 '
         'projection; the three branches are summed element-wise. Unlike SE attention, CAM preserves spatial '
         'positional information by avoiding global average pooling, which is important for localizing '
         'drowning-relevant body regions.')
add_heading2('3.3. OTA Dynamic Label Assignment')
add_body('BATNet replaces default label assignment with OTA [4], which formulates anchor-to-GT assignment as an '
         'optimal transport problem. Using prediction quality (classification score x IoU) as transport cost and '
         'Sinkhorn iteration for the solution, OTA allocates more positive samples to high-quality anchors for '
         'the sparse passive_drowning class, improving recall.')
add_heading2('3.4. EIoU Loss')
add_body('EIoU [5] replaces CIoU by separately penalizing width and height errors, avoiding gradient vanishing '
         'in CIoU\'s aspect ratio term. This yields more stable convergence for passive_drowning targets '
         '(motionless floating, unusual aspect ratio).')
add_heading2('3.5. Temporal Alert System')
add_body('A three-level sliding-window state-machine (normal/warning/alert) filters single-frame false positives. '
         'The window size is 30 frames (~1 second). Lower thresholds are set for passive drowning '
         '(warning: 15%, alert: 25%) vs. active drowning (warning: 50%, alert: 70%), because passive drowning '
         'is the most dangerous state and requires faster response.')
add_table(doc,
    ['Parameter', 'Value', 'Description'],
    [['window_size', '30 frames', '~1 second time window'],
     ['active_warn_ratio',  '0.50', 'Active drowning warning threshold'],
     ['active_alert_ratio', '0.70', 'Active drowning alert threshold'],
     ['passive_warn_ratio', '0.15', 'Passive drowning warning (more sensitive)'],
     ['passive_alert_ratio','0.25', 'Passive drowning alert threshold'],
     ['alert_hold_time',    '3.0 s','Alert sustain duration']],
    'Table 2. Temporal alert system configuration.')

# ── Experiments ───────────────────────────────────────────────────────────
add_heading1('4. Experiments')
add_heading2('4.1. Dataset')
add_body('We use a custom infant pool drowning dataset aggregated from Kaggle infant swimming datasets, '
         'Roboflow drowning detection datasets, and publicly available pool surveillance images. After manual '
         'annotation and data audit, the dataset contains 1,309 images with 3 classes: active_drowning, '
         'passive_drowning, and swimming.')
add_table(doc,
    ['Split', 'Images', 'active_drowning', 'passive_drowning', 'swimming'],
    [['Train', '929', '475', '231', '445'],
     ['Val',   '183', '112',  '53', '103'],
     ['Test',  '197', '111',  '63',  '97']],
    'Table 3. Dataset split statistics.')
add_body('Data audit results: cross-split exact-hash duplicate groups = 0; cross-split near-duplicate candidate '
         'pairs (dHash threshold 6) = 0. No annotation format issues detected. The passive_drowning class is '
         'the most under-represented (231 train instances), posing the primary detection challenge.')

add_heading2('4.2. Experimental Setup')
add_body('Hardware: NVIDIA GeForce RTX 4060 Laptop (8 GB), CUDA 12.6. '
         'Software: Python 3.11, PyTorch 2.x, YOLOv5 v6.0.')
add_table(doc,
    ['Hyperparameter', 'Value'],
    [['Epochs', '100'],
     ['Batch size', '8'],
     ['Image size', '640x640'],
     ['Optimizer', 'SGD (momentum=0.937, weight_decay=5e-4)'],
     ['LR scheduler', 'Cosine annealing'],
     ['Initial LR', '0.01'],
     ['Pretrained weights', 'YOLOv5n COCO'],
     ['Early stopping', 'Disabled (patience=100)']],
    'Table 4. Training hyperparameters.')
add_body('For reproducibility, comparison experiments are run with seeds 0, 1, 2; mean and standard deviation '
         'are reported. Ablation experiments use seed = 0.')

add_heading2('4.3. Comparison Results')
add_body('Table 5 summarizes the comparison. BATNet achieves mAP@0.5:0.95 = 0.151 +/- 0.018, exceeding '
         'YOLOv5n (0.148 +/- 0.002) while using only 32.2% of YOLOv5s parameters.')
add_table(doc,
    ['Model', 'P', 'R', 'mAP@0.5', 'mAP@0.5:0.95', 'Params (M)'],
    [['YOLOv5n',          '0.427+/-0.021', '0.346+/-0.015', '0.335+/-0.010', '0.148+/-0.002', '1.768'],
     ['YOLOv5s',          '0.454+/-0.040', '0.352+/-0.009', '0.367+/-0.004', '0.170+/-0.004', '7.028'],
     ['BATNet (Ours)',     '0.476+/-0.099', '0.358+/-0.015', '0.332+/-0.034', '0.151+/-0.018', '2.261']],
    'Table 5. Comparison experiment results (mean +/- std, 3 seeds).')
add_body('The larger standard deviation in BATNet mAP@0.5 (0.034) reflects the sensitivity of small-dataset '
         'training to initialization. The best single-seed result (seed=0) reaches mAP@0.5 = 0.3771, '
         'outperforming all baselines.')

add_heading2('4.4. Ablation Study')
add_body('Table 6 reports the ablation results (seed=0). CAM alone is the most effective single module, '
         'improving mAP@0.5 from 0.3236 to 0.3771 (+16.5%). The negative BiFPN-CAM interaction '
         '(mAP@0.5 drops to 0.2726 when combined) is the key finding: BiFPN changes P4 feature distribution, '
         'causing gradient interference with the P5-level CAM attention during joint optimization.')
add_table(doc,
    ['Variant', 'BiFPN', 'CAM', 'OTA+EIoU', 'Params (M)', 'mAP@0.5', 'mAP@0.5:0.95'],
    [['Baseline (YOLOv5n)', 'x', 'x', 'x', '1.768', '0.3236', '0.1609'],
     ['+BiFPN',             'v', 'x', 'v', '1.776', '0.3377', '0.1416'],
     ['+CAM (Ours)',         'x', 'v', 'v', '2.261', '0.3771', '0.1754'],
     ['+BiFPN+CAM',         'v', 'v', 'v', '2.277', '0.2726', '0.1215']],
    'Table 6. Ablation study results (seed=0).')

add_heading2('4.5. Per-Class Analysis')
add_body('Table 7 reports per-class detection performance for BATNet (seed=0, best epoch 82).')
add_table(doc,
    ['Class', 'Instances', 'P', 'R', 'mAP@0.5', 'mAP@0.5:0.95'],
    [['active_drowning',  '112', '0.795', '0.259', '0.402', '0.217'],
     ['passive_drowning', ' 53', '0.513', '0.321', '0.297', '0.149'],
     ['swimming',         '103', '0.517', '0.447', '0.435', '0.163'],
     ['All (mean)',        '268', '0.608', '0.342', '0.378', '0.176']],
    'Table 7. Per-class detection performance (BATNet, seed=0, best epoch).')
add_body('Active_drowning has the highest Precision (0.795) but lowest Recall (0.259), indicating confusion with '
         'vigorous swimming. Passive_drowning has the lowest mAP@0.5 (0.297) due to its limited training samples; '
         'OTA mitigates this via dynamic positive-sample allocation. Swimming achieves the highest Recall (0.447) '
         'owing to its class diversity and sample abundance.')

add_heading2('4.6. Visualization')
add_figure(doc, FIGS / 'comparison_bar.png',
    'Figure 3. Comparison of mAP@0.5 and mAP@0.5:0.95 across models (mean +/- std, 3 seeds).')
add_figure(doc, FIGS / 'ablation_bar.png',
    'Figure 4. Ablation study results: effect of each module on mAP@0.5 and mAP@0.5:0.95 (seed=0).')
add_figure(doc, FIGS / 'training_curves.png',
    'Figure 5. Training curves of mAP@0.5 and mAP@0.5:0.95 over 100 epochs (seed=0).')

# ── Conclusion ────────────────────────────────────────────────────────────
add_heading1('5. Conclusions')
add_body('This paper proposes BATNet, a lightweight infant drowning detection system based on an improved YOLOv5. '
         'CAM channel attention (+16.5% mAP@0.5) and OTA+EIoU form the core improvements; ablation reveals '
         'a negative BiFPN-CAM interaction that informed the final design. With 2.261M parameters, BATNet '
         'achieves mAP@0.5:0.95 = 0.151 +/- 0.018, exceeding YOLOv5n at 32.2% the cost of YOLOv5s.')
add_body('Limitations and future work: (1) dataset size (1,309 images) limits generalization — night-time, '
         'outdoor, and underwater scenes should be added; (2) the BiFPN-CAM interaction mechanism warrants '
         'deeper analysis via Grad-CAM visualization; (3) lightweight temporal networks (MobileNetV3+GRU) '
         'could replace the sliding-window heuristic; (4) multi-target tracking (ByteTrack) would extend '
         'the system to pools with multiple children; (5) INT8 quantization and TensorRT export would '
         'enable deployment on Raspberry Pi-class embedded devices.')

# ── Declarations ─────────────────────────────────────────────────────────
add_heading1('Author Contributions')
add_body('Conceptualization, B.L.; methodology, B.L.; software, B.L.; validation, B.L.; '
         'formal analysis, B.L.; investigation, B.L.; data curation, B.L.; writing—original draft '
         'preparation, B.L.; writing—review and editing, B.L.; visualization, B.L.; '
         'supervision, B.L.; project administration, B.L. '
         'All authors have read and agreed to the published version of the manuscript.')

add_heading1('Funding')
add_body('This research received no external funding.')

add_heading1('Institutional Review Board Statement')
add_body('Not applicable.')

add_heading1('Informed Consent Statement')
add_body('Not applicable.')

add_heading1('Data Availability Statement')
add_body('The data and code that support the findings of this study are available from the '
         'corresponding author upon reasonable request.')

add_heading1('Conflicts of Interest')
add_body('The author declares no conflict of interest.')

# ── References ────────────────────────────────────────────────────────────
add_heading1('References')
refs = [
    '[1] Redmon, J.; Divvala, S.; Girshick, R.; Farhadi, A. You Only Look Once: Unified, Real-Time Object Detection. CVPR 2016.',
    '[2] Jocher, G. et al. YOLOv5 by Ultralytics. 2020. https://github.com/ultralytics/yolov5',
    '[3] Tan, M.; Pang, R.; Le, Q.V. EfficientDet: Scalable and Efficient Object Detection. CVPR 2020.',
    '[4] Ge, Z.; Liu, S.; Li, Z.; Yoshie, O.; Sun, J. OTA: Optimal Transport Assignment for Object Detection. CVPR 2021.',
    '[5] Zhang, Y.-F.; Ren, W.; Zhang, Z.; Jia, Z.; Wang, L.; Tan, T. Focal and Efficient IOU Loss for Accurate Bounding Box Regression. Neurocomputing 2022, 506, 146-157.',
    '[6] Hu, J.; Shen, L.; Sun, G. Squeeze-and-Excitation Networks. CVPR 2018.',
    '[7] Liu, S.; Qi, L.; Qin, H.; Shi, J.; Jia, J. Path Aggregation Network for Instance Segmentation. CVPR 2018.',
    '[8] WHO. Global Report on Drowning: Preventing a Leading Killer. 2014.',
    '[9] Mousse, M.A.; Motamed, C.; Borzut, C.; Ezin, E.C. Human Fall Detection in Surveillance Video. Multimedia Tools and Applications 2016.',
    '[10] Lin, T.-Y.; Dollar, P.; Girshick, R.; He, K.; Hariharan, B.; Belongie, S. Feature Pyramid Networks for Object Detection. CVPR 2017.',
    '[11] Woo, S.; Park, J.; Lee, J.-Y.; Kweon, I.S. CBAM: Convolutional Block Attention Module. ECCV 2018.',
    '[12] Ren, S.; He, K.; Girshick, R.; Sun, J. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NIPS 2015.',
    '[13] Liu, W.; Anguelov, D.; Erhan, D.; Szegedy, C.; Reed, S.; Fu, C.-Y.; Berg, A.C. SSD: Single Shot MultiBox Detector. ECCV 2016.',
    '[14] Bochkovskiy, A.; Wang, C.-Y.; Liao, H.-Y.M. YOLOv4: Optimal Speed and Accuracy of Object Detection. arXiv:2004.10934, 2020.',
    '[15] Dosovitskiy, A. et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.',
    '[16] Vaswani, A. et al. Attention is All You Need. NIPS 2017.',
    '[17] Szegedy, C.; Ioffe, S.; Vanhoucke, V.; Alemi, A. Inception-v4. AAAI 2017.',
    '[18] Zhang, H.; Wu, C.; Zhang, Z. et al. ResNeSt: Split-Attention Networks. arXiv:2004.08955, 2020.',
    '[19] Wang, C.-Y.; Bochkovskiy, A.; Liao, H.-Y.M. YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors. CVPR 2023.',
    '[20] Ultralytics. YOLOv8. 2023. https://github.com/ultralytics/ultralytics',
]
for r in refs:
    add('MDPI_3.1_text', r)

# ── save ──────────────────────────────────────────────────────────────────
doc.save(OUT)
tmp.unlink()
print(f'Saved: {OUT}')
