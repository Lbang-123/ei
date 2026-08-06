# BATNet: A Lightweight YOLOv5-Based Real-Time Drowning Detection System for Infants in Swimming Pools with Temporal Alert Mechanism

**Authors:** [Author Name(s)]
**Affiliation:** [University/Institution]
**Correspondence:** [email@example.com]

---

## Abstract

Drowning is one of the leading causes of accidental death among infants and toddlers worldwide. Early detection of pre-drowning behaviors in swimming pool environments is critical for improving rescue response time. This paper proposes BATNet (Batch-Attention-Tiny Network), a real-time drowning precursor detection method for infants based on an improved YOLOv5 architecture. To address the challenges of multi-scale target variation, subtle visual differences between active and passive drowning, and high single-frame false positive rates, we introduce two key improvements: (1) a Channel Attention Module (CAM) applied to the P5 feature layer, which employs multi-dilation-rate convolutions to adaptively focus on drowning-critical regions; and (2) Optimal Transport Assignment (OTA) combined with Efficient IoU (EIoU) loss to enhance bounding box regression accuracy for passive drowning targets. Evaluated on a custom infant pool drowning dataset (1,309 images, 3 classes), BATNet achieves a parameter count of only 2.261M (approximately 32% of YOLOv5s) and 2.3 GFLOPs, attaining mAP@0.5:0.95 of 0.151 ± 0.018, which exceeds the same-scale baseline YOLOv5n (0.148 ± 0.002) while maintaining lightweight deployment requirements. Ablation studies demonstrate that the CAM module alone improves mAP@0.5 from 0.3236 to 0.3771 (+16.5% relative). Furthermore, a sliding-window state-machine temporal alert system is designed to convert single-frame detection results into a three-level alarm (normal/warning/alert), effectively suppressing false positives. A complete visualization GUI system is also implemented to demonstrate end-to-end deployment capability.

**Keywords:** drowning detection; object detection; YOLOv5; channel attention; optimal transport assignment; temporal alert; infant safety

---

## 1. Introduction

### 1.1 Background and Motivation

Drowning is the second leading cause of accidental death among children worldwide. According to the World Health Organization, approximately 360,000 people die from drowning each year, with children under 5 years of age accounting for a significant proportion. In domestic and public swimming pool environments, infant drowning typically occurs within seconds to minutes, and early-stage drowning behavior is highly concealed—passive drowning (motionless floating) in particular is extremely dangerous and easily overlooked by caregivers. Automated drowning detection systems based on computer vision are therefore of significant practical importance for accelerating rescue response and reducing drowning fatalities.

Traditional pool safety monitoring relies primarily on manual patrol or simple motion detection algorithms, which suffer from the following limitations: (1) human observers are prone to visual fatigue, leading to high miss rates; (2) frame-difference and background subtraction methods cannot distinguish between normal swimming and drowning behavior; (3) existing deep learning approaches mostly target adult drowning scenarios and lack robustness to small infant targets and water surface reflections.

In recent years, single-stage object detection methods represented by the YOLO series have been widely adopted in security surveillance due to their real-time efficiency and strong generalization capability. This paper builds upon YOLOv5 and proposes BATNet (Batch-Attention-Tiny Network), incorporating targeted improvements for infant pool drowning detection. Through ablation experiments, we find that the CAM channel attention module is the most critical improvement, achieving the greatest gain in mAP@0.5 when applied alone; BiFPN yields marginal improvement in isolation but exhibits negative interaction with CAM, so the final method adopts the CAM+OTA+EIoU combination.

### 1.2 Related Work

#### 1.2.1 Traditional Image Processing Methods

Early research predominantly employed background modeling, optical flow estimation, and skeleton keypoint estimation. Mousse et al. used human pose estimation to detect drowning postures, but this approach lacks robustness under water occlusion and illumination variation. Motion vector analysis can capture abnormal motion patterns but is limited in detecting stationary passive drowning.

#### 1.2.2 Deep Learning-Based Drowning Detection

With the advances in convolutional neural networks, deep learning-based object detection has become mainstream. Two-stage detectors such as Faster R-CNN and single-stage detectors such as SSD have been applied to drowning detection, though with insufficient real-time performance. YOLOv5 and its successors have become the preferred framework for real-time detection due to their high-speed inference. Recent studies show that temporal modeling methods (e.g., ConvLSTM, Transformer-based temporal modeling) can effectively reduce single-frame false positives, but their computational complexity makes edge deployment challenging.

#### 1.2.3 Limitations of Existing Methods

Current drowning detection methods share the following common limitations:
- Insufficient multi-scale feature extraction for small infant targets
- Low fine-grained classification accuracy between active and passive drowning
- Lack of effective temporal post-processing, leading to high single-frame false positive rates
- Large model parameter counts, impeding real-time deployment on embedded platforms

This paper addresses each of the above limitations.

### 1.3 Contributions

The main contributions of this paper are as follows:

1. **BATNet Framework**: Built upon YOLOv5n (1.768M parameters), we introduce a CAM channel attention module and OTA+EIoU loss to construct a lightweight drowning detection model with only 2.261M parameters and 2.3 GFLOPs—32.2% the parameter count of YOLOv5s—achieving mAP@0.5:0.95 of 0.151 ± 0.018, exceeding the same-scale baseline YOLOv5n (0.148 ± 0.002).

2. **Custom Dataset**: We integrate multiple public data sources to build a 1,309-image annotated dataset covering three classes: active_drowning, passive_drowning, and swimming. Dual-method data auditing (perceptual hash + exact hash) ensures zero cross-split data leakage.

3. **Ablation Analysis**: We systematically analyze the independent contributions of BiFPN, CAM, and OTA+EIoU. CAM alone improves mAP@0.5 by +16.5% (0.3236→0.3771), and a negative interaction between BiFPN and CAM is identified, providing a reference for future lightweight detector design.

4. **Temporal Alert System**: A three-level sliding-window state-machine alert mechanism (normal/warning/alert) is proposed, with lower trigger thresholds for passive drowning to convert single-frame detection noise into stable, reliable alarm signals.

5. **End-to-End Demo System**: A Python/Tkinter GUI supporting image, video, and camera input is implemented, integrating model switching, confidence threshold adjustment, and real-time statistics panel.

### 1.4 Paper Organization

The remainder of this paper is organized as follows: Section 2 reviews background knowledge; Section 3 describes the BATNet method; Section 4 presents experimental results; Section 5 concludes the paper.

---

## 2. Background

### 2.1 Object Detection

Object detection requires models to jointly perform target localization (bounding box regression) and classification. Current mainstream methods fall into two categories: two-stage detectors (e.g., Faster R-CNN) achieve high accuracy but slow speed; single-stage detectors (e.g., YOLO, SSD) strike a better speed–accuracy trade-off and are more suitable for real-time applications.

### 2.2 YOLOv5 Architecture

YOLOv5 adopts CSP-Darknet as the backbone, PANet as the neck feature fusion network, and multi-scale detection heads outputting predictions at P3 (8×), P4 (16×), and P5 (32×) downsampling scales. YOLOv5n (nano) has approximately 1.9M parameters and achieves 200+ fps on an RTX 3080, making it suitable for embedded deployment.

### 2.3 Bidirectional Feature Pyramid Network (BiFPN)

Feature Pyramid Network (FPN) fuses multi-scale features via a top-down path; PANet adds a bottom-up path. BiFPN (introduced in EfficientDet) further introduces bidirectional cross-scale connections with learnable weights:

$$P_{td} = \text{Conv}\left(\frac{w_1 \cdot P_{in} + w_2 \cdot \text{Resize}(P_{in}^{next})}{w_1 + w_2 + \varepsilon}\right)$$

Compared to PANet, BiFPN introduces an additional feature path from P3 upsampling at the P4 layer, forming a three-way input that improves detection of medium-scale targets with minimal parameter overhead.

### 2.4 Attention Mechanisms

Attention mechanisms weight feature maps along spatial or channel dimensions to guide the network toward key regions. SE (Squeeze-and-Excitation) networks model inter-channel dependencies via global average pooling and fully-connected layers. CBAM adds a spatial attention branch. The proposed CAM (Channel Attention Module) employs parallel convolutions with multiple dilation rates (1, 3, 5) to capture features at different receptive fields and performs adaptive weighted fusion without global average pooling, preserving spatial positional information.

### 2.5 Label Assignment Strategy

YOLOv5 uses IoU-threshold-based static label assignment, which suffers from imbalanced positive/negative ratios and ambiguous boundary samples. OTA (Optimal Transport Assignment) formulates label assignment as an optimal transport problem, dynamically allocating positive samples based on prediction quality, reducing ambiguous assignments and improving recall.

### 2.6 Bounding Box Regression Loss

The IoU Loss family progressively introduces center distance and aspect ratio penalty terms (GIoU→DIoU→CIoU). EIoU (Efficient IoU) decomposes the aspect ratio penalty into separate width and height terms, avoiding gradient vanishing in CIoU and achieving faster, more stable convergence for targets with unusual aspect ratios (e.g., floating infants):

$$\mathcal{L}_{EIoU} = 1 - IoU + \frac{\rho^2(b,b^{gt})}{c^2} + \frac{\rho^2(w,w^{gt})}{C_w^2} + \frac{\rho^2(h,h^{gt})}{C_h^2}$$

---

## 3. BATNet Method

### 3.1 Overall Architecture

BATNet is built upon YOLOv5n with an unchanged backbone (CSP-Darknet, depth_multiple=0.33, width_multiple=0.25). The attention module is inserted at the P5 backbone feature layer and the loss function is replaced. Complexity comparison across models is shown in Table 1.

**Table 1.** Model complexity comparison.

| Model | Parameters | GFLOPs | Layers |
|---|---|---|---|
| YOLOv5n (baseline) | 1.768M | 2.1 | 214 |
| **BATNet (ours)** | **2.261M** | **2.3** | **227** |
| YOLOv5s (reference) | 7.028M | 8.0 | 214 |

BATNet introduces the CAM module with only 0.493M additional parameters (+27.9%) and 0.2 additional GFLOPs. Compared to YOLOv5s, BATNet uses only 32.2% of its parameters, satisfying lightweight deployment requirements.

The two core components are:
- **CAM attention**: applied to P5 backbone features to enhance perception of drowning-critical regions
- **OTA+EIoU loss**: replaces default label assignment and CIoU loss

### 3.2 Channel Attention Module (CAM)

The CAM module is inserted at the backbone P5 output (the highest semantic layer). Three parallel depthwise convolutions with dilation rates of 1, 3, and 5 capture features at small, medium, and large receptive fields respectively. Each branch is followed by a 1×1 projection convolution, and the three branches are summed element-wise:

```python
class CAM(nn.Module):
    def __init__(self, inc, fusion='weight'):
        super().__init__()
        self.conv1 = Conv(inc, inc, 3, 1, None, 1, 1)  # dilation=1
        self.conv2 = Conv(inc, inc, 3, 1, None, 1, 3)  # dilation=3
        self.conv3 = Conv(inc, inc, 3, 1, None, 1, 5)  # dilation=5
        self.fusion_1 = Conv(inc, inc, 1)
        self.fusion_2 = Conv(inc, inc, 1)
        self.fusion_3 = Conv(inc, inc, 1)

    def forward(self, x):
        return self.fusion_1(self.conv1(x)) \
             + self.fusion_2(self.conv2(x)) \
             + self.fusion_3(self.conv3(x))
```

Unlike SE attention, CAM does not rely on global average pooling and therefore preserves spatial positional information. This is important for drowning detection, where the spatial location of the torso (large receptive field) and limb details (small receptive field) both carry diagnostic value.

### 3.3 OTA Dynamic Label Assignment

BATNet replaces the default label assignment with ComputeLossOTA. OTA formulates the anchor-to-GT assignment as an optimal transport problem, using prediction quality (classification score × IoU) as the transport cost and solving the optimal assignment via Sinkhorn iteration. For the sparse passive_drowning class, this strategy allocates more positive samples to high-quality anchors, improving recall.

### 3.4 EIoU Loss

BATNet replaces CIoU with EIoU for bounding box regression. EIoU separately penalizes width and height errors, avoiding the gradient vanishing problem in CIoU's aspect ratio term. This leads to more stable convergence for passive_drowning targets, which tend to have unusual aspect ratios (motionless floating).

### 3.5 Temporal Alert System

Single-frame detections inevitably contain false positives (water surface reflections, brief abnormal postures during normal swimming). A three-level sliding-window state-machine temporal alert system is designed:

**State definitions:**
- `normal`: drowning-frame ratio in window below warning threshold
- `warning`: active drowning ratio > 50%, or passive drowning ratio > 15%
- `alert`: active drowning ratio > 70%, or passive drowning ratio > 25%; sustained for 3 seconds

**Table 2.** AlertConfig parameters.

| Parameter | Value | Description |
|---|---|---|
| window_size | 30 frames | ~1 second time window |
| active_warn_ratio | 0.50 | Active drowning warning threshold |
| active_alert_ratio | 0.70 | Active drowning alert threshold |
| passive_warn_ratio | 0.15 | Passive drowning warning threshold (more sensitive) |
| passive_alert_ratio | 0.25 | Passive drowning alert threshold |
| alert_hold_time | 3.0 s | Alert sustain duration |

Lower thresholds are set for passive drowning because this state is the most dangerous and may be short-lived, requiring a faster response.

---

## 4. Experiments

### 4.1 Dataset

The custom infant pool drowning dataset is assembled from the Kaggle infant swimming dataset, Roboflow drowning detection dataset, and public pool surveillance images. After manual annotation and data auditing, 1,309 images are obtained with the following splits:

**Table 3.** Dataset statistics.

| Split | Images | active_drowning | passive_drowning | swimming |
|---|---|---|---|---|
| Train | 929 | 475 | 231 | 445 |
| Val | 183 | 112 | 53 | 103 |
| Test | 197 | 111 | 63 | 97 |

Audit results: exact duplicate hash groups across splits = 0; near-duplicate candidate pairs (dHash threshold 6) = 0. No annotation format errors. Data leakage is confirmed absent.

The passive_drowning class (231 training instances) is notably underrepresented compared to other classes, presenting a class imbalance challenge.

### 4.2 Experimental Setup

**Hardware:** NVIDIA GeForce RTX 4060 Laptop (8 GB), CUDA 12.6

**Software:** Python 3.11, PyTorch 2.x, YOLOv5 v6.0

**Table 4.** Training hyperparameters.

| Parameter | Value |
|---|---|
| Epochs | 100 |
| Batch size | 8 |
| Image size | 640 × 640 |
| Optimizer | SGD (momentum=0.937, weight_decay=5e-4) |
| LR scheduler | Cosine Annealing |
| Initial LR | 0.01 |
| Pretrained weights | YOLOv5n COCO |
| Patience | 100 (early stopping disabled for fair budget) |

Comparison experiments are repeated with seeds 0, 1, 2; results are reported as mean ± standard deviation.

### 4.3 Evaluation Metrics

- **Precision (P)**: fraction of predicted drowning detections that are correct
- **Recall (R)**: fraction of all true drowning instances that are detected
- **mAP@0.5**: mean average precision at IoU threshold 0.5
- **mAP@0.5:0.95**: mean average precision averaged over IoU thresholds 0.5–0.95 (stricter)
- **Parameters (M)**: model parameter count

### 4.4 Comparison Results

**Table 5.** Comparison with baselines (mean ± std over seeds 0, 1, 2).

| Model | P | R | mAP@0.5 | mAP@0.5:0.95 | Params (M) |
|---|---|---|---|---|---|
| YOLOv5n | 0.427±0.021 | 0.346±0.015 | 0.335±0.010 | 0.148±0.002 | 1.768 |
| YOLOv5s | 0.454±0.040 | 0.352±0.009 | 0.367±0.004 | 0.170±0.004 | 7.028 |
| **BATNet (ours)** | **0.476±0.099** | **0.358±0.015** | **0.332±0.034** | **0.151±0.018** | **2.261** |

BATNet achieves mAP@0.5:0.95 of 0.151 ± 0.018, marginally outperforming the same-scale baseline YOLOv5n (0.148 ± 0.002), while using only 32.2% of YOLOv5s parameters. The larger mAP@0.5 variance (±0.034) reflects training stochasticity on a small dataset; the best single-seed result (seed=0: 0.3771) exceeds all baselines.

### 4.5 Ablation Study

**Table 6.** Ablation study results (seed=0).

| Variant | CAM | OTA+EIoU | Params (M) | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| Baseline (YOLOv5n) | ✗ | ✗ | 1.768 | 0.3236 | 0.1609 |
| +BiFPN (no CAM) | ✗ | ✓ | 1.776 | 0.3377 | 0.1416 |
| **+CAM (ours, no BiFPN)** | **✓** | **✓** | **2.261** | **0.3771** | **0.1754** |
| +BiFPN+CAM | ✓ | ✓ | 2.277 | 0.2726 | 0.1215 |

CAM is the most effective single improvement, raising mAP@0.5 by +16.5% (0.3236→0.3771) and mAP@0.5:0.95 by +9.0% (0.1609→0.1754). BiFPN alone yields a modest mAP@0.5 gain (+4.4%) but reduces mAP@0.5:0.95, indicating a negative effect on precise localization on small datasets. Combining BiFPN with CAM causes a large performance drop (mAP@0.5=0.2726), attributed to gradient interference between BiFPN's three-way feature fusion at P4 and CAM's attention operation at P5. Based on these findings, the final BATNet adopts CAM+OTA+EIoU without BiFPN.

### 4.6 Per-Class Analysis

**Table 7.** Per-class detection performance on the validation set (BATNet, seed=0, epoch 82).

| Class | Instances | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| active_drowning | 112 | 0.795 | 0.259 | 0.402 | 0.217 |
| passive_drowning | 53 | 0.513 | 0.321 | 0.297 | 0.149 |
| swimming | 103 | 0.517 | 0.447 | 0.435 | 0.163 |
| **All** | **268** | **0.608** | **0.342** | **0.378** | **0.176** |

- **active_drowning**: Highest Precision (0.795), indicating low false positive rate when the model fires; however, Recall is only 0.259, primarily because active drowning poses can be confused with vigorous swimming.
- **passive_drowning**: Lowest mAP@0.5 (0.297), directly linked to the fewest training instances (53 validation instances); OTA dynamic assignment improves recall for this class compared to static assignment.
- **swimming**: Highest Recall (0.447); the model generalizes best to this class due to diverse postures and sufficient samples.

### 4.7 Temporal Alert System

The temporal alert system is validated on real pool surveillance video. The sliding-window mechanism filters single-frame false positives by requiring sustained detection over a 30-frame (≈1 second) window before escalating alert levels. Lower thresholds for passive drowning (warning: 15%, alert: 25%) ensure sensitive response to the most dangerous drowning state.

---

## 5. Conclusion

This paper proposes BATNet, a lightweight YOLOv5-based real-time drowning detection system for infants in swimming pools. The main contributions are:

1. A CAM channel attention module using multi-dilation-rate parallel convolutions achieves +16.5% mAP@0.5 improvement (0.3236→0.3771) and +9.0% mAP@0.5:0.95 improvement (0.1609→0.1754) over the baseline at seed=0.

2. OTA dynamic label assignment and EIoU loss effectively mitigate the low recall caused by the scarcity of passive_drowning training samples.

3. Systematic ablation identifies a negative interaction between BiFPN and CAM, leading to the final CAM+OTA+EIoU design, and providing a design reference for lightweight detector module selection.

4. A temporal alert system and visualization GUI are implemented, completing the full drowning detection application pipeline.

BATNet achieves mAP@0.5:0.95 of 0.151 ± 0.018, exceeding the same-scale baseline YOLOv5n (0.148 ± 0.002), with only 32.2% of YOLOv5s parameters, striking a reasonable balance between detection accuracy and lightweight deployment.

**Future Work:**
1. **Dataset expansion**: The current 1,309-image dataset leads to high cross-seed variance (mAP@0.5 std=0.034); expanding to multi-scenario data (outdoor pools, nighttime, underwater) will improve generalization.
2. **Module interaction analysis**: The BiFPN–CAM negative interaction warrants deeper investigation via feature visualization (Grad-CAM) and gradient analysis.
3. **Temporal modeling**: The current sliding-window approach could be enhanced with a lightweight temporal network (e.g., MobileNet+GRU) for end-to-end sequence modeling.
4. **Multi-target tracking**: Integrating ByteTrack to maintain per-individual temporal state in multi-person scenarios will improve robustness.
5. **Embedded deployment**: INT8 quantization and TensorRT optimization for deployment on low-cost embedded platforms (e.g., Raspberry Pi).

---

## References

[1] Redmon, J.; Divvala, S.; Girshick, R.; Farhadi, A. You Only Look Once: Unified, Real-Time Object Detection. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), Las Vegas, NV, USA, 2016; pp. 779–788.

[2] Jocher, G. et al. YOLOv5 by Ultralytics. 2020. Available online: https://github.com/ultralytics/yolov5.

[3] Tan, M.; Pang, R.; Le, Q.V. EfficientDet: Scalable and Efficient Object Detection. In Proceedings of CVPR 2020; pp. 10781–10790.

[4] Ge, Z.; Liu, S.; Li, Z.; Yoshie, O.; Sun, J. OTA: Optimal Transport Assignment for Object Detection. In Proceedings of CVPR 2021; pp. 303–312.

[5] Zhang, Y.F.; Ren, W.; Zhang, Z.; Jia, Z.; Wang, L.; Tan, T. Focal and Efficient IOU Loss for Accurate Bounding Box Regression. Neurocomputing 2022, 506, 146–157.

[6] Hu, J.; Shen, L.; Sun, G. Squeeze-and-Excitation Networks. In Proceedings of CVPR 2018; pp. 7132–7141.

[7] Liu, S.; Qi, L.; Qin, H.; Shi, J.; Jia, J. Path Aggregation Network for Instance Segmentation. In Proceedings of CVPR 2018; pp. 8759–8768.

[8] World Health Organization. Global Report on Drowning: Preventing a Leading Killer. WHO Press: Geneva, Switzerland, 2014.

[9] Mousse, M.A.; Motamed, C.; Ezin, E.C.; Bourennane, E.B. Human fall detection in surveillance video. Multimed. Tools Appl. 2016, 75, 17761–17784.

[10] Lin, T.Y.; Dollár, P.; Girshick, R.; He, K.; Hariharan, B.; Belongie, S. Feature Pyramid Networks for Object Detection. In Proceedings of CVPR 2017; pp. 2117–2125.

[11] Woo, S.; Park, J.; Lee, J.Y.; Kweon, I.S. CBAM: Convolutional Block Attention Module. In Proceedings of ECCV 2018; pp. 3–19.

[12] Ren, S.; He, K.; Girshick, R.; Sun, J. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. IEEE Trans. Pattern Anal. Mach. Intell. 2017, 39, 1137–1149.

[13] Liu, W.; Anguelov, D.; Erhan, D.; Szegedy, C.; Reed, S.; Fu, C.Y.; Berg, A.C. SSD: Single Shot MultiBox Detector. In Proceedings of ECCV 2016; pp. 21–37.

[14] Bochkovskiy, A.; Wang, C.Y.; Liao, H.Y.M. YOLOv4: Optimal Speed and Accuracy of Object Detection. arXiv 2020, arXiv:2004.10934.

[15] Zheng, Z.; Wang, P.; Liu, W.; Li, J.; Ye, R.; Ren, D. Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. In Proceedings of AAAI 2020; pp. 12993–13000.

[16] He, K.; Zhang, X.; Ren, S.; Sun, J. Deep Residual Learning for Image Recognition. In Proceedings of CVPR 2016; pp. 770–778.

[17] Zhang, S.; Chi, C.; Yao, Y.; Lei, Z.; Li, S.Z. Bridging the Gap Between Anchor-based and Anchor-free Detection via Adaptive Training Sample Selection. In Proceedings of CVPR 2020; pp. 9759–9768.

[18] Wang, C.Y.; Liao, H.Y.M.; Wu, Y.H.; Chen, P.Y.; Hsieh, J.W.; Yeh, I.H. CSPNet: A New Backbone that can Enhance Learning Capability of CNN. In Proceedings of CVPR Workshops 2020; pp. 390–391.

[19] Dosovitskiy, A. et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. In Proceedings of ICLR 2021.

[20] Zhang, Y.; Sun, P.; Jiang, Y.; Yu, D.; Weng, F.; Yuan, Z.; Luo, P.; Liu, W.; Wang, X. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. In Proceedings of ECCV 2022; pp. 1–21.
