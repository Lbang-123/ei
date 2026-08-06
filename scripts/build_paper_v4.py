from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(r"C:\Users\Lenovo\Desktop\drowning-detection")
SOURCE = ROOT / "BATNet_paper_ApplSci_v3.docx"
OUTPUT = ROOT / "BATNet_paper_ApplSci_v4.docx"
FIGURES = ROOT / "paper_figures"


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, bold: bool = False, align=WD_ALIGN_PARAGRAPH.CENTER) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    run = p.add_run(str(text))
    run.bold = bold
    run.font.size = Pt(8.5)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_cell_width(cell, width) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width.twips)))
    tc_w.set(qn("w:type"), "dxa")


def configure_paragraph(paragraph, keep_with_next: bool = False) -> None:
    paragraph.paragraph_format.keep_with_next = keep_with_next
    paragraph.paragraph_format.widow_control = True


doc = Document(SOURCE)
table_style = doc.tables[0].style.name if doc.tables else "Table Grid"


def find_style(name: str, fallback: str = "Normal") -> str:
    return name if name in {s.name for s in doc.styles} else fallback


STYLE_TITLE = find_style("MDPI_1.2_title")
STYLE_ABSTRACT = find_style("MDPI_1.7_abstract")
STYLE_KEYWORDS = find_style("MDPI_1.8_keywords")
STYLE_H1 = find_style("MDPI_2.1_heading1", "Heading 1")
STYLE_H2 = find_style("MDPI_2.2_heading2", "Heading 2")
STYLE_BODY = find_style("MDPI_3.1_text")
STYLE_TABLE_CAPTION = find_style("MDPI_4.1_table_caption", STYLE_BODY)
STYLE_FIGURE_CAPTION = find_style("MDPI_5.1_figure_caption", STYLE_BODY)


def replace_first(predicate, text: str) -> None:
    for paragraph in doc.paragraphs:
        if predicate(paragraph):
            paragraph.text = text
            return
    raise RuntimeError(f"Target paragraph not found for: {text[:40]}")


replace_first(
    lambda p: p.style.name == STYLE_TITLE,
    "BATNet-CAM: A Lightweight YOLOv5n-Based Framework for Exploratory Infant Pool Drowning-State Detection",
)

abstract = (
    "Drowning-state recognition in swimming pools is challenging because infant targets are small, water reflections are severe, "
    "and visually similar swimming behaviors create substantial ambiguity. This study presents BATNet-CAM, a lightweight "
    "YOLOv5n-based detector that inserts a multi-dilation Context Aggregation Module (CAM) on the P5 path while retaining the "
    "standard PANet neck, YOLOv5 target assignment, and CIoU-based box regression. The model was evaluated on a custom dataset "
    "of 1,309 images covering active drowning, passive drowning, and swimming. Across five fixed random seeds, BATNet-CAM obtained "
    "precision 0.4649 +/- 0.0423, recall 0.3543 +/- 0.0276, mAP@0.5 0.3289 +/- 0.0197, and mAP@0.5:0.95 0.1393 +/- 0.0110. "
    "Relative to YOLOv5n, the paired mean gains were 0.0085 in mAP@0.5 and 0.0034 in mAP@0.5:0.95; neither gain was statistically "
    "significant after Holm correction. BATNet-CAM uses 2.261 M parameters and 4.628 GFLOPs, with fused PyTorch FP32 forward latency "
    "of 4.8515 +/- 0.1570 ms on the evaluated device. Ablations show that dynamic-k assignment with Focal-EIoU is detrimental under "
    "the present data regime. A temporal alert state machine is provided as a deployment prototype but is not claimed as event-level "
    "validated. Because source metadata are incomplete and the test split was inspected during development, the reported results are "
    "exploratory and require confirmation on independently sourced, person-disjoint videos."
)
replace_first(lambda p: p.text.strip().startswith("Drowning is one of the leading"), abstract)
replace_first(
    lambda p: p.style.name == STYLE_KEYWORDS,
    "Keywords: drowning-state detection; object detection; YOLOv5; context aggregation; lightweight network; uncertainty analysis; pool safety",
)

# Remove the complete old manuscript body while preserving the MDPI front matter,
# section properties, headers, footers, and style definitions.
keywords_paragraph = next(p for p in doc.paragraphs if p.style.name == STYLE_KEYWORDS)
body = doc._body._element
children = list(body)
keyword_index = children.index(keywords_paragraph._p)
for element in children[keyword_index + 1 :]:
    if element.tag != qn("w:sectPr"):
        body.remove(element)


def add_p(text: str = "", style: str = STYLE_BODY, *, keep: bool = False, align=None):
    p = doc.add_paragraph(style=style)
    if text:
        p.add_run(text)
    if align is not None:
        p.alignment = align
    configure_paragraph(p, keep)
    return p


def add_h1(text: str):
    return add_p(text, STYLE_H1, keep=True)


def add_h2(text: str):
    return add_p(text, STYLE_H2, keep=True)


def add_figure(filename: str, caption: str):
    path = FIGURES / filename
    if not path.exists():
        raise FileNotFoundError(path)
    usable = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=min(usable, Inches(6.35)))
    cap = add_p(caption, STYLE_FIGURE_CAPTION, keep=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    cap.paragraph_format.space_after = Pt(6)


def add_table(caption: str, headers: list[str], rows: list[list[str]], widths: list[float] | None = None):
    cap = add_p(caption, STYLE_TABLE_CAPTION, keep=True)
    cap.paragraph_format.space_after = Pt(2)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = table_style
    table.autofit = False
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True)
        shade_cell(table.rows[0].cells[i], "D9EAF7")
    set_repeat_table_header(table.rows[0])
    for row_data in rows:
        row = table.add_row()
        prevent_row_split(row)
        for i, value in enumerate(row_data):
            align = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(row.cells[i], value, align=align)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                set_cell_width(row.cells[i], Inches(width))
    # Keep compact tables on one page; longer tables may break with a repeated header.
    if len(rows) <= 7:
        for row in table.rows[:-1]:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
    add_p("")
    return table


add_h1("1. Introduction")
add_p(
    "Drowning remains a major preventable cause of mortality. The World Health Organization estimates approximately 300,000 "
    "drowning deaths annually and reports that children younger than five years account for nearly one quarter of the global burden [1]. "
    "Pool surveillance is therefore a high-consequence visual monitoring problem: an alert must be timely, yet nuisance alarms can "
    "rapidly erode trust in an automated system. Infant-oriented scenes add small body scale, occlusion by water and caregivers, glare, "
    "refraction, splashing, and large appearance changes between active struggle, passive immersion, and ordinary swimming."
)
add_p(
    "Recent work has applied one-stage detectors, two-stage detectors, transfer learning, autoencoders, and underwater vision to "
    "drowning-related recognition [14-25]. These studies demonstrate feasibility, but cross-study comparisons remain difficult because "
    "datasets, class definitions, split protocols, inference pipelines, and reporting practices differ. Results from a single seed or an "
    "inspected test split can also overstate small improvements. A useful compact study should therefore align the architecture description "
    "with the implemented code, report uncertainty across repeated runs, separate final-method evidence from exploratory ablations, and "
    "state clearly which deployment claims remain unvalidated."
)
add_p(
    "This paper revises BATNet around those requirements. The final model, termed BATNet-CAM, augments YOLOv5n with a Context "
    "Aggregation Module on the deepest feature path. Contrary to an earlier interpretation, the module is not a channel-gating attention "
    "block: it aggregates three dilated convolution branches with dilation rates 1, 3, and 5. The final training configuration uses the "
    "standard YOLOv5 assignment and CIoU loss. Dynamic-k candidate assignment and Focal-EIoU are evaluated only as experimental variants."
)
add_p("The main contributions are as follows:")
add_p(
    "(1) A code-aligned lightweight architecture that expands P5 contextual receptive fields through three parallel dilated branches while "
    "preserving the standard YOLOv5n/PANet detection topology."
)
add_p(
    "(2) A reproducible five-seed evaluation over six configurations, accompanied by paired confidence intervals, paired t-tests, exact "
    "sign-flip tests, and Holm-adjusted p-values rather than claims based only on point estimates."
)
add_p(
    "(3) A transparent efficiency analysis that distinguishes multiply-accumulate operations from FLOPs and reports fused PyTorch forward "
    "latency separately from end-to-end alert latency."
)
add_p(
    "(4) A leakage and evidence audit that explicitly identifies incomplete source metadata, prior test-set inspection, and the absence of "
    "event-level temporal validation as limitations to be resolved before a safety-critical deployment claim."
)

add_h1("2. Related Work")
add_h2("2.1. Vision-Based Drowning Detection")
add_p(
    "He et al. compared YOLOv5 and Faster R-CNN for real-time infant drowning detection from surveillance video [14], while Yang et al. "
    "developed an improved YOLOv5 detector for indoor pools [15]. Shatnawi et al. studied deep-learning-based early drowning detection [16] "
    "and later reviewed advances and open challenges across automated prevention systems [17]. Transfer-learning and Internet-of-Things "
    "architectures have also been proposed for pool monitoring [18,19], and Hasan et al. released a water-behavior dataset intended to support "
    "image-based drowning solutions [20]."
)
add_p(
    "Other systems model temporal or underwater evidence. Convolutional autoencoders have been used to flag drowning-related video patterns "
    "[21], and underwater computer-vision devices have been designed to capture submerged behavior [22]. Handalage et al. presented a "
    "computer-vision-enabled detection system [23]. More recent detector variants include a lightweight multi-scale YOLO model [24] and an "
    "improved YOLO pool detector [25]. Collectively, this literature supports the relevance of computer vision, but performance estimates are "
    "strongly coupled to the collection site, labeling policy, and video split strategy."
)
add_h2("2.2. Lightweight Detection and Feature Aggregation")
add_p(
    "YOLO established a unified single-stage detection formulation [2], and YOLOv5 provides a practical family of scalable implementations "
    "[3]. YOLOv4 emphasized a systematic combination of training and architectural refinements [4], whereas Faster R-CNN [5] and SSD [6] "
    "represent influential two-stage and single-stage alternatives. Feature Pyramid Networks [7] and PANet [8] improve multi-scale feature "
    "flow. SE [9] and CBAM [10] recalibrate features through learned attention, while EfficientDet uses weighted bidirectional feature fusion "
    "[11]. BATNet-CAM differs from channel-attention modules: it sums projected multi-dilation branches to aggregate spatial context."
)
add_h2("2.3. Assignment, Regression, and Evaluation Uncertainty")
add_p(
    "Optimal Transport Assignment formulates label assignment through an optimal-transport perspective [12], and Focal-EIoU modifies box "
    "regression to emphasize selected examples [13]. However, an assignment/loss combination that is effective on a large benchmark need not "
    "transfer to a small, imbalanced pool dataset. We therefore treat dynamic-k/Focal-EIoU as an ablation rather than part of the final model. "
    "Repeated paired experiments are used to quantify whether observed differences are stable relative to seed-to-seed variation."
)

add_h1("3. Materials and Methods")
add_h2("3.1. BATNet-CAM Architecture")
add_p(
    "BATNet-CAM uses YOLOv5n as the baseline. The backbone produces hierarchical feature maps, the standard PANet neck combines top-down "
    "semantic information with bottom-up localization features, and three detection heads operate at P3, P4, and P5. The only structural "
    "modification in the final detector is a CAM block on the P5 path. This placement targets high-level context while limiting the parameter "
    "and compute increase. No BiFPN is used in the final architecture."
)
add_figure("architecture.png", "Figure 1. Architecture of BATNet-CAM. The final model preserves the YOLOv5n backbone, PANet neck, and P3-P5 detection heads, with a Context Aggregation Module inserted on the P5 path.")
add_h2("3.2. Context Aggregation Module")
add_p(
    "For an input feature map X, CAM applies three parallel 3 x 3 convolutions with dilation rates d in {1, 3, 5}. Each branch is projected "
    "by a 1 x 1 convolution, and the projected outputs are summed: Y = sum_d phi_d(Conv_3x3,d(X)). The branches expand the effective receptive "
    "field without downsampling and retain local, medium-range, and broader contextual evidence. In the implemented final configuration, the "
    "fusion weights are not input-dependent channel gates; consequently, 'Context Aggregation Module' is the technically accurate name."
)
add_figure("cam_module.png", "Figure 2. Context Aggregation Module. Three dilated 3 x 3 convolution branches (dilation 1, 3, and 5) are projected and summed.")
add_table(
    "Table 1. Model complexity under 640 x 640 input. FLOPs are reported as twice the measured MAC count.",
    ["Model", "Parameters", "GMAC", "GFLOPs"],
    [
        ["YOLOv5n", "1,767,976", "2.116", "4.233"],
        ["BATNet-CAM", "2,261,032", "2.314", "4.628"],
        ["YOLOv5s", "7,027,720", "7.981", "15.963"],
    ],
    [2.1, 1.45, 1.3, 1.3],
)
add_h2("3.3. Training Objective and Candidate Selection")
add_p(
    "The final BATNet-CAM configuration follows the standard YOLOv5 training objective: binary cross-entropy terms supervise objectness and "
    "class predictions, and Complete IoU (CIoU) supervises bounding-box regression. Standard YOLOv5 target assignment is retained. During "
    "development, dynamic-k candidate assignment combined with Focal-EIoU was tested as a distinct alternative. It is not described as "
    "Sinkhorn-based OTA because the implemented routine does not solve a Sinkhorn transport problem. Its lower five-seed performance (Section "
    "4.4) motivated its exclusion from the final method."
)
add_h2("3.4. Temporal Alert Prototype")
add_p(
    "A sliding-window state machine was implemented to translate per-frame labels into normal, warning, and alert states. Passive-drowning "
    "thresholds are intentionally lower than active-drowning thresholds because prolonged stillness may otherwise be missed. The state machine "
    "is a prototype interface layer rather than part of the detector metrics. It has not been evaluated with annotated start/end events, false "
    "alarms per hour, time-to-alert, multi-person tracking errors, or prospective lifeguard workflow tests; no claim of effective false-positive "
    "suppression is therefore made."
)
add_table(
    "Table 2. Temporal alert prototype settings used for software integration; these thresholds are not clinically or operationally validated.",
    ["Parameter", "Value", "Purpose"],
    [
        ["window_size", "30 frames", "Approximately 1 s at 30 FPS"],
        ["active_warn_ratio", "0.50", "Active-drowning warning threshold"],
        ["active_alert_ratio", "0.70", "Active-drowning alert threshold"],
        ["passive_warn_ratio", "0.15", "Sensitive passive-drowning warning"],
        ["passive_alert_ratio", "0.25", "Passive-drowning alert threshold"],
        ["alert_hold_time", "3.0 s", "Minimum alert persistence"],
    ],
    [2.0, 1.25, 3.1],
)

add_h1("4. Experiments and Results")
add_h2("4.1. Dataset and Evidence Audit")
add_p(
    "The dataset contains 1,309 labeled images and three mutually exclusive behavior classes: active_drowning, passive_drowning, and swimming. "
    "The fixed split contains 929 training, 183 validation, and 197 test images. Class-instance counts are shown in Table 3. The audit did not "
    "identify exact duplicate files across splits, but complete person-, scene-, and source-video-level independence cannot be demonstrated "
    "because source metadata fields remain unverified. The test split was inspected during model development, so it is a development test set, "
    "not an untouched confirmatory holdout."
)
add_table(
    "Table 3. Dataset split and labeled instance counts.",
    ["Split", "Images", "Active drowning", "Passive drowning", "Swimming"],
    [
        ["Train", "929", "475", "231", "445"],
        ["Validation", "183", "112", "53", "103"],
        ["Test", "197", "111", "63", "97"],
        ["Total", "1,309", "698", "347", "645"],
    ],
    [1.0, 0.75, 1.45, 1.55, 1.25],
)
add_h2("4.2. Experimental Protocol")
add_p(
    "Six configurations were trained for 100 epochs using seeds 0, 1, 2, 3, and 4, yielding 30 completed runs. All models used 640 x 640 "
    "inputs, batch size 16, SGD, and the corresponding official pretrained weights. Checkpoints were selected using 0.1 x validation "
    "mAP@0.5 + 0.9 x validation mAP@0.5:0.95. The same fixed data split and evaluation code were used for paired comparisons. Values are "
    "reported as mean +/- sample standard deviation over five seeds."
)
add_table(
    "Table 4. Shared training configuration.",
    ["Hyperparameter", "Value"],
    [
        ["Epochs", "100"],
        ["Random seeds", "0, 1, 2, 3, 4"],
        ["Batch size", "16"],
        ["Image size", "640 x 640"],
        ["Optimizer", "SGD (momentum 0.937; weight decay 5e-4)"],
        ["Initial learning rate", "0.01"],
        ["Schedule", "Cosine annealing"],
        ["Checkpoint score", "0.1 mAP@0.5 + 0.9 mAP@0.5:0.95"],
    ],
    [2.25, 4.1],
)
add_h2("4.3. Detector Comparison")
add_p(
    "Table 5 compares the final BATNet-CAM configuration with YOLOv5n and YOLOv5s. BATNet-CAM produced slightly higher mean precision, "
    "recall, mAP@0.5, and mAP@0.5:0.95 than YOLOv5n. However, the absolute differences are small relative to their across-seed dispersion. "
    "YOLOv5s achieved the highest mean accuracy but uses more than three times as many parameters as BATNet-CAM. These results support a "
    "compact accuracy-efficiency trade-off, not superiority established by confirmatory statistics."
)
add_table(
    "Table 5. Five-seed detector comparison (mean +/- sample SD).",
    ["Model", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95", "Params (M)"],
    [
        ["YOLOv5n", "0.4512 +/- 0.0803", "0.3474 +/- 0.0553", "0.3203 +/- 0.0295", "0.1360 +/- 0.0146", "1.768"],
        ["BATNet-CAM", "0.4649 +/- 0.0423", "0.3543 +/- 0.0276", "0.3289 +/- 0.0197", "0.1393 +/- 0.0110", "2.261"],
        ["YOLOv5s", "0.4896 +/- 0.0875", "0.3655 +/- 0.0352", "0.3665 +/- 0.0353", "0.1818 +/- 0.0199", "7.028"],
    ],
    [1.15, 1.05, 1.05, 1.05, 1.35, 0.80],
)
add_figure("comparison_bar.png", "Figure 3. Mean detector metrics over five seeds. Error bars denote sample standard deviations.")
add_h2("4.4. Assignment and Feature-Fusion Ablation")
add_p(
    "The ablation series separates the final CAM-only architecture from variants trained with dynamic-k/Focal-EIoU. Under the same five-seed "
    "protocol, every dynamic-k/Focal-EIoU variant underperformed standard YOLOv5n. Adding CAM to that alternative did not recover the loss, and "
    "adding BiFPN increased complexity without a consistent accuracy benefit. The result is important because it prevents a favorable single-run "
    "observation from being promoted into the final method."
)
add_table(
    "Table 6. Five-seed ablation study (mean +/- sample SD). Standard assignment/CIoU is used unless dynamic-k/Focal-EIoU is stated.",
    ["Variant", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"],
    [
        ["YOLOv5n", "0.4512 +/- 0.0803", "0.3474 +/- 0.0553", "0.3203 +/- 0.0295", "0.1360 +/- 0.0146"],
        ["BATNet-CAM", "0.4649 +/- 0.0423", "0.3543 +/- 0.0276", "0.3289 +/- 0.0197", "0.1393 +/- 0.0110"],
        ["YOLOv5n + dynamic-k/Focal-EIoU", "0.3584 +/- 0.0948", "0.3057 +/- 0.0522", "0.2308 +/- 0.0575", "0.0983 +/- 0.0230"],
        ["CAM + dynamic-k/Focal-EIoU", "0.3089 +/- 0.0598", "0.2786 +/- 0.0203", "0.2180 +/- 0.0464", "0.0895 +/- 0.0177"],
        ["BiFPN + CAM + dynamic-k/Focal-EIoU", "0.3733 +/- 0.1080", "0.2927 +/- 0.0230", "0.2531 +/- 0.0467", "0.1047 +/- 0.0133"],
    ],
    [2.10, 1.05, 1.05, 1.05, 1.20],
)
add_figure("ablation_bar.png", "Figure 4. Five-seed ablation results for the final and exploratory training configurations.")
add_h2("4.5. Paired Statistical Analysis")
add_p(
    "Because each architecture used the same five seeds, BATNet-CAM was compared with YOLOv5n using paired differences. Table 7 reports "
    "two-sided 95% t confidence intervals and paired t-test p-values. Exact paired sign-flip tests were also computed; their p-values ranged "
    "from 0.625 to 0.750. None of the four aggregate metrics was significant, and all Holm-adjusted paired t-test p-values were 1.000. With "
    "only five pairs, the intervals are wide; absence of significance should not be interpreted as proof of equivalence."
)
add_table(
    "Table 7. Paired BATNet-CAM minus YOLOv5n differences across five seeds.",
    ["Metric", "Mean difference", "95% CI", "Paired t p", "Holm p"],
    [
        ["Precision", "+0.0137", "[-0.0594, 0.0868]", "0.6295", "1.000"],
        ["Recall", "+0.0069", "[-0.0587, 0.0724]", "0.7855", "1.000"],
        ["mAP@0.5", "+0.0085", "[-0.0360, 0.0531]", "0.6221", "1.000"],
        ["mAP@0.5:0.95", "+0.0034", "[-0.0141, 0.0208]", "0.6188", "1.000"],
    ],
    [1.15, 1.15, 1.65, 1.05, 0.85],
)
add_h2("4.6. Per-Class Analysis")
add_p(
    "The class-level pattern is mixed. BATNet-CAM increased mean mAP@0.5:0.95 for passive drowning and swimming but decreased it for active "
    "drowning. The unadjusted paired t-test for active drowning was 0.0406, but the effect did not survive correction across the three classes "
    "(Holm p = 0.1217; exact sign-flip p = 0.0625). No per-class finding is therefore treated as statistically conclusive."
)
add_table(
    "Table 8. Five-seed per-class mAP@0.5:0.95 (mean +/- sample SD) and paired differences.",
    ["Class", "YOLOv5n", "BATNet-CAM", "Difference", "95% CI", "Holm p"],
    [
        ["Active drowning", "0.0564 +/- 0.0075", "0.0457 +/- 0.0027", "-0.0107", "[-0.0206, -0.0007]", "0.1217"],
        ["Passive drowning", "0.2422 +/- 0.0356", "0.2515 +/- 0.0396", "+0.0093", "[-0.0219, 0.0405]", "0.7587"],
        ["Swimming", "0.1093 +/- 0.0120", "0.1209 +/- 0.0242", "+0.0116", "[-0.0210, 0.0441]", "0.7587"],
    ],
    [1.10, 1.05, 1.10, 0.80, 1.45, 0.70],
)
add_figure("per_class_comparison.png", "Figure 5. Per-class mAP@0.5:0.95 over five seeds for YOLOv5n and BATNet-CAM.")
add_h2("4.7. Computational Efficiency")
add_p(
    "Latency was measured on an NVIDIA GeForce RTX 4060 Laptop GPU with batch size 1 and 640 x 640 input in three independent benchmark "
    "sessions. Each session used 50 warm-up iterations followed by three sets of 300 timed iterations. Table 9 reports the mean and "
    "between-session sample standard deviation of fused PyTorch forward latency, together with the mean session-level 95th percentile. The "
    "timings exclude image decoding, resizing, non-maximum suppression, tracking, temporal logic, display, communication, and alarm actuation; "
    "they must not be interpreted as end-to-end response time. FP16 was not consistently faster on this device, illustrating the need to "
    "benchmark the actual deployment stack."
)
add_table(
    "Table 9. Fused PyTorch forward latency over three benchmark sessions (milliseconds).",
    ["Model", "FP32 mean +/- SD", "FP32 p95", "FP16 mean +/- SD", "FP16 p95"],
    [
        ["YOLOv5n", "4.7380 +/- 0.1021", "6.4251", "4.6870 +/- 0.0774", "5.9619"],
        ["BATNet-CAM", "4.8515 +/- 0.1570", "6.1682", "5.1061 +/- 0.0709", "6.4466"],
        ["YOLOv5s", "4.4593 +/- 0.0985", "5.5732", "4.9833 +/- 0.2660", "6.2101"],
    ],
    [1.10, 1.50, 0.90, 1.50, 0.90],
)
add_h2("4.8. Training Behavior")
add_p(
    "The representative seed 0 validation trajectories provide a qualitative check on optimization behavior rather than an additional "
    "hypothesis test. All three standard-training models improve rapidly during early epochs and then fluctuate around a slower upward trend. "
    "The curves are illustrative only; across-seed uncertainty is quantified by the five-seed tables and paired analysis rather than inferred "
    "from this single-seed visualization."
)
add_figure("training_curves.png", "Figure 6. Representative seed 0 validation trajectories for the three standard-training models (illustrative only). Across-seed uncertainty is reported in Tables 5-8.")

add_h1("5. Discussion")
add_p(
    "The principal result is deliberately modest. CAM raised mean mAP@0.5:0.95 from 0.1360 to 0.1393 and mean mAP@0.5 from 0.3203 to "
    "0.3289, but the paired intervals include zero. BATNet-CAM has 27.9% more parameters than YOLOv5n, while retaining 67.8% fewer parameters "
    "and 71.0% fewer FLOPs than YOLOv5s. Thus, the current evidence supports CAM as a plausible compact design choice that warrants further "
    "testing, not as a statistically established accuracy improvement."
)
add_p(
    "The negative dynamic-k/Focal-EIoU result is also informative. Assignment and regression changes alter the balance of sparse positive "
    "examples, localization quality, and hard-example emphasis. On this dataset, that combination appears to increase optimization variance and "
    "reduce all aggregate metrics. Reporting this outcome clarifies why the final system returns to standard assignment and CIoU and prevents "
    "architectural and training effects from being conflated."
)
add_p(
    "Several limitations constrain external validity. First, 1,309 images are insufficient to cover pools, cameras, lighting, occlusions, "
    "clothing, body sizes, and cultural contexts. Second, incomplete source metadata prevent verification of person-, scene-, or source-video "
    "independence and currently preclude a strong redistribution statement. Third, the test split was inspected during development. Fourth, no "
    "annotated positive drowning events are available for event-level sensitivity, false alarms per hour, and time-to-alert analysis; the current "
    "video-candidate audit provides only provisional negative exposure. Fifth, latency covers model forward execution only. Finally, the study "
    "does not evaluate multi-person tracking, camera failure, underwater visibility, adversarial conditions, or human-factors integration."
)
add_p(
    "A confirmatory study should freeze the model and thresholds before collecting an independently sourced, person- and venue-disjoint video "
    "test set. Source licenses and consent/ethics status should be verified record by record. Event onset and offset should be annotated by at "
    "least two reviewers, followed by bootstrap confidence intervals for event sensitivity, false alarms per hour, and alert latency. Only after "
    "such validation should operational or safety claims be considered."
)

add_h1("6. Conclusions")
add_p(
    "BATNet-CAM is a lightweight YOLOv5n derivative that aggregates multi-scale spatial context on the P5 path. In a five-seed exploratory "
    "evaluation, it produced small mean gains over YOLOv5n while remaining much smaller than YOLOv5s. The gains were not statistically "
    "significant, and the active-drowning class did not improve after multiplicity correction. Dynamic-k/Focal-EIoU variants were consistently "
    "worse and were excluded from the final method. The revised evidence therefore positions BATNet-CAM as a reproducible research prototype, "
    "not a validated autonomous safety system. Independent video-level evaluation, verified data provenance, and end-to-end alert testing are "
    "the essential next steps."
)

add_p("Author Contributions: Conceptualization, B.L.; methodology, B.L.; software, B.L.; validation, B.L.; formal analysis, B.L.; investigation, B.L.; data curation, B.L.; writing-original draft preparation, B.L.; writing-review and editing, B.L.; visualization, B.L. The author has read and agreed to the published version of the manuscript.", STYLE_BODY)
add_p("Funding: This research received no external funding.", STYLE_BODY)
add_p("Institutional Review Board Statement: This study used previously collected, publicly accessible image data and did not prospectively recruit participants. Before submission, the license and ethics/consent status of every source record must be verified; therefore, no claim of unrestricted redistribution is made.", STYLE_BODY)
add_p("Informed Consent Statement: No new participants were recruited. Consent requirements for source datasets remain governed by the original providers and must be documented before submission.", STYLE_BODY)
add_p("Data Availability Statement: Derived annotations, experiment configurations, and aggregate results may be made available upon reasonable request. Source imagery remains subject to the licenses and access terms of the original providers.", STYLE_BODY)
add_p("Conflicts of Interest: The author declares no conflict of interest.", STYLE_BODY)

add_h1("References")
references = [
    "World Health Organization. Drowning. 1 May 2026. Available online: https://www.who.int/news-room/fact-sheets/detail/drowning (accessed on 23 July 2026).",
    "Redmon, J.; Divvala, S.; Girshick, R.; Farhadi, A. You Only Look Once: Unified, Real-Time Object Detection. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, Las Vegas, NV, USA, 27-30 June 2016; pp. 779-788.",
    "Jocher, G.; Stoken, A.; Borovec, J.; et al. Ultralytics YOLOv5. 2020. Available online: https://github.com/ultralytics/yolov5 (accessed on 23 July 2026).",
    "Bochkovskiy, A.; Wang, C.-Y.; Liao, H.-Y.M. YOLOv4: Optimal Speed and Accuracy of Object Detection. arXiv 2020, arXiv:2004.10934.",
    "Ren, S.; He, K.; Girshick, R.; Sun, J. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. In Advances in Neural Information Processing Systems 28; 2015; pp. 91-99.",
    "Liu, W.; Anguelov, D.; Erhan, D.; Szegedy, C.; Reed, S.; Fu, C.-Y.; Berg, A.C. SSD: Single Shot MultiBox Detector. In Computer Vision-ECCV 2016; Springer: Cham, Switzerland, 2016; pp. 21-37.",
    "Lin, T.-Y.; Dollar, P.; Girshick, R.; He, K.; Hariharan, B.; Belongie, S. Feature Pyramid Networks for Object Detection. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, Honolulu, HI, USA, 21-26 July 2017; pp. 2117-2125.",
    "Liu, S.; Qi, L.; Qin, H.; Shi, J.; Jia, J. Path Aggregation Network for Instance Segmentation. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, Salt Lake City, UT, USA, 18-23 June 2018; pp. 8759-8768.",
    "Hu, J.; Shen, L.; Sun, G. Squeeze-and-Excitation Networks. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, Salt Lake City, UT, USA, 18-23 June 2018; pp. 7132-7141.",
    "Woo, S.; Park, J.; Lee, J.-Y.; Kweon, I.S. CBAM: Convolutional Block Attention Module. In Computer Vision-ECCV 2018; Springer: Cham, Switzerland, 2018; pp. 3-19.",
    "Tan, M.; Pang, R.; Le, Q.V. EfficientDet: Scalable and Efficient Object Detection. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, Seattle, WA, USA, 13-19 June 2020; pp. 10781-10790.",
    "Ge, Z.; Liu, S.; Li, Z.; Yoshie, O.; Sun, J. OTA: Optimal Transport Assignment for Object Detection. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, Nashville, TN, USA, 20-25 June 2021; pp. 303-312.",
    "Zhang, Y.-F.; Ren, W.; Zhang, Z.; Jia, Z.; Wang, L.; Tan, T. Focal and Efficient IOU Loss for Accurate Bounding Box Regression. Neurocomputing 2022, 506, 146-157.",
    "He, Q.; Mei, Z.; Zhang, H.; Xu, X. Automatic Real-Time Detection of Infant Drowning Using YOLOv5 and Faster R-CNN Models Based on Video Surveillance. Journal of Social Computing 2023, 4, 62-73. https://doi.org/10.23919/JSC.2023.0006.",
    "Yang, R.; Wang, K.; Yang, L. An Improved YOLOv5 Algorithm for Drowning Detection in the Indoor Swimming Pool. Applied Sciences 2024, 14, 200. https://doi.org/10.3390/app14010200.",
    "Shatnawi, M.; Albreiki, F.; Alkhoori, A.; Alhebshi, M. Deep Learning and Vision-Based Early Drowning Detection. Information 2023, 14, 52. https://doi.org/10.3390/info14010052.",
    "Shatnawi, M.; Albreiki, F.; Alkhoori, A.; Alhebshi, M.; Shatnawi, A. Advances and Challenges in Automated Drowning Detection and Prevention Systems. Information 2024, 15, 721. https://doi.org/10.3390/info15110721.",
    "Alotaibi, A. Automated and Intelligent System for Monitoring Swimming Pool Safety Based on the IoT and Transfer Learning. Electronics 2020, 9, 2082. https://doi.org/10.3390/electronics9122082.",
    "Cepeda-Pacheco, J.C.; Domingo, M.C. Deep Learning and 5G and Beyond for Child Drowning Prevention in Swimming Pools. Sensors 2022, 22, 7684. https://doi.org/10.3390/s22197684.",
    "Hasan, S.; Joy, J.; Ahsan, F.; Khambaty, H.; Agarwal, M.; Mounsef, J. A Water Behavior Dataset for an Image-Based Drowning Solution. In Proceedings of the 2021 IEEE Green Energy and Smart Systems Conference, Long Beach, CA, USA, 1-2 November 2021; pp. 1-5. https://doi.org/10.1109/IGESSC53124.2021.9618700.",
    "He, X.; Yuan, F.; Liu, T.; Zhu, Y. A Video System Based on Convolutional Autoencoder for Drowning Detection. Neural Computing and Applications 2023, 35, 15791-15803. https://doi.org/10.1007/s00521-023-08526-9.",
    "Liu, T.; He, X.; He, L.; Yuan, F. A Video Drowning Detection Device Based on Underwater Computer Vision. IET Image Processing 2023, 17, 1905-1918. https://doi.org/10.1049/ipr2.12765.",
    "Handalage, U.; Nikapotha, N.; Subasinghe, C.; Prasanga, T.; Thilakarthna, T.; Kasthurirathna, D. Computer Vision Enabled Drowning Detection System. In Proceedings of the 2021 International Conference on Advancements in Computing, Colombo, Sri Lanka, 9-11 December 2021; pp. 240-245. https://doi.org/10.1109/ICAC54203.2021.9671126.",
    "Song, Q.; Yao, B.; Xue, Y.; Ji, S. MS-YOLO: A Lightweight and High-Precision YOLO Model for Drowning Detection. Sensors 2024, 24, 6955. https://doi.org/10.3390/s24216955.",
    "Zhang, W.; Chen, L.; Shi, J. A Pool Drowning Detection Model Based on Improved YOLO. Sensors 2025, 25, 5552. https://doi.org/10.3390/s25175552.",
]
for index, reference in enumerate(references, start=1):
    p = add_p(f"{index}. {reference}", STYLE_BODY)
    p.paragraph_format.first_line_indent = Inches(-0.18)
    p.paragraph_format.left_indent = Inches(0.18)
    p.paragraph_format.space_after = Pt(2)

# Keep heading/caption blocks stable and remove accidental blank trailing paragraphs.
for p in doc.paragraphs:
    if p.style.name in {STYLE_H1, STYLE_H2, STYLE_TABLE_CAPTION}:
        p.paragraph_format.keep_with_next = True
    p.paragraph_format.widow_control = True

doc.core_properties.title = "BATNet-CAM: A Lightweight YOLOv5n-Based Framework for Exploratory Infant Pool Drowning-State Detection"
doc.core_properties.subject = "Five-seed exploratory study of lightweight drowning-state detection"
doc.core_properties.keywords = "drowning-state detection; YOLOv5; context aggregation; lightweight detector; pool safety"
doc.core_properties.modified = datetime.now(timezone.utc)
doc.save(OUTPUT)
print(OUTPUT)
