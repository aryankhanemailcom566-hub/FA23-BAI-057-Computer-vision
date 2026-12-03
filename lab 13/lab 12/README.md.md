# CNN Feature Visualization, Parameter Audit & Critical Analysis

A Deep Learning and Computer Vision laboratory project exploring how Convolutional Neural Networks (CNNs) extract spatial features, the impact of non-linear activation and pooling operations, and architectural parameter efficiency.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Part I: Spatial Filter Pipeline & Visualization](#part-i-spatial-filter-pipeline--visualization)
- [Part II: Architectural Comparison & Parameter Audit](#part-ii-architectural-comparison--parameter-audit)
- [Part III: Key Analytical Findings](#part-iii-key-analytical-findings)
- [Getting Started (Google Colab / Local)](#getting-started-google-colab--local)

---

## 🔍 Overview
This project implements a visual and mathematical inspection pipeline to observe how raw image pixels transform into hierarchical feature maps:
1. **Custom $3\times3$ Convolution Kernels:** Applies 5 classic computer vision filters across 4 sequential processing stages (**Raw Conv $\rightarrow$ ReLU $\rightarrow$ Max Pooling $\rightarrow$ Average Pooling**).
2. **Parameter Audit:** Compares trainable parameter counts and receptive fields between standard ($3\times3$) and large-kernel ($5\times5$) CNN architectures.
3. **Critical Analysis:** Evaluates activation behavior, pooling information retention, operation commutativity, and filter redundancy debugging.

---

## 🎨 Part I: Spatial Filter Pipeline & Visualization
An input grayscale architectural image ($256\times256$) with sharp horizontal and vertical edges is passed through five $3\times3$ kernels:

1. **Horizontal Edge Detector (Sobel-Y)**
2. **Vertical Edge Detector (Sobel-X)**
3. **Sharpen Kernel**
4. **Box Blur Kernel**
5. **Emboss Kernel**

For each filter, intermediate tensors are visualized in a unified **$5\times4$ grid**:
* **Stage A:** Raw Convolution Output (linear feature map showing positive and negative responses)
* **Stage B:** Post-ReLU Activation ($\text{ReLU}(x) = \max(0, x)$)
* **Stage C:** Max Pooling ($2\times2$, stride 2)
* **Stage D:** Average Pooling ($2\times2$, stride 2)

---

## 📊 Part II: Architectural Comparison & Parameter Audit
Two lightweight CNN models processing $32\times32\times3$ RGB images (followed by Global Average Pooling and a 10-class Dense layer) were audited using:

$$\text{Trainable Parameters} = (K_h \times K_w \times C_{in} + 1) \times C_{out}$$

| Model Configuration | Conv Architecture | Kernel Size | Pooling Type | Total Parameters |
| :--- | :--- | :--- | :--- | :--- |
| **Model A (Standard)** | Conv1: 5, Conv2: 10 | $3\times3$ | Max Pooling ($2\times2$, stride 2) | **710** |
| **Model B (Large Kernel)** | Conv1: 5, Conv2: 10 | $5\times5$ | Avg Pooling ($2\times2$, stride 2) | **1,750** |

* **Parameter Increase (Model A $\rightarrow$ Model B):** $+146.48\%$ overall ($+173.33\%$ in convolutional layers alone).
* **Receptive Field Equivalence:** Two stacked $3\times3$ layers achieve the same $5\times5$ receptive field as one $5\times5$ layer while saving **$28\%$** of convolutional parameters ($18C^2$ vs. $25C^2$).

---

## 🧠 Part III: Key Analytical Findings
* **ReLU Blackout Effect:** Edge kernels produce negative values on transitions opposite to their gradient direction. ReLU clamps these negative values to $0$ (black), preserving only one edge polarity while creating sparse feature maps.
* **Max vs. Average Pooling:** Max Pooling preserves sharp, high-intensity edges on dark backgrounds, whereas Average Pooling washes out thin edges. Conversely, for dark ink text on white paper ($\approx 255$), Average Pooling preserves text strokes while Max Pooling erases them.
* **Operation Commutativity:** $\text{Conv} \rightarrow \text{ReLU} \rightarrow \text{MaxPool}$ and $\text{Conv} \rightarrow \text{MaxPool} \rightarrow \text{ReLU}$ yield identical numerical outputs, but pooling before ReLU reduces activation computations by $75\%$.
* **Preventing Filter Collapse:** Proper random weight initialization (e.g., He Normal) and controlled learning rates with Leaky ReLU / Batch Normalization prevent filters from collapsing into identical or dead feature maps.

---

## 🚀 Getting Started (Google Colab / Local)

### Prerequisites
```bash
pip install numpy matplotlib scipy tensorflow
```

### Usage
1. Open the Jupyter Notebook in **Google Colab** or your local environment.
2. Run **Cell 1** to generate/load the high-contrast test image.
3. Run **Cell 2** to execute the 5 filters across all 4 stages and save `CNN_5x4_Visualization_Grid.png`.
4. Run **Cell 3** to build **Model A** and **Model B** and print `model.summary()` to verify parameter counts.