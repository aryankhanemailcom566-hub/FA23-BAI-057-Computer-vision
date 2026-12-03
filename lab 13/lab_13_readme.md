# Lab 13: Vision Transformer (ViT) vs. CNN
**Inductive Bias, Patch Shuffling & Self-Attention Dynamics**

## Student & Personalization Details
* **Registration Number:** `FA23-BAI-057`
* **Extracted Digits:** $d_1 = 5$, $d_2 = 7$
* **Personal Random Seed:** $(d_1 \times 10) + d_2 = 57$

---

## Project Overview
This project implements and compares two distinct computer vision architectures—a **Standard 3-Layer Convolutional Neural Network (CNN)** and a **Mini-Vision Transformer (Mini-ViT)**—on a balanced 4-class subset of the CIFAR-10 dataset (`Airplane`, `Automobile`, `Bird`, `Cat`). The experiment evaluates both models on standard test images as well as spatially corrupted (patch-shuffled) test images to investigate the impact of spatial inductive biases, local texture representations, and global self-attention dynamics.

---

## Dataset Configuration
* **Source:** CIFAR-10 (`torchvision.datasets.CIFAR10`)
* **Selected Classes (4):** Airplane (`0`), Automobile (`1`), Bird (`2`), Cat (`3`)
* **Training Set:** 2,000 images (500 images per class, sampled deterministically with `seed = 57`)
* **Test Set 1 (Original):** 500 unshuffled test images (125 images per class)
* **Test Set 2 (Patch-Shuffled):** The same 500 test images partitioned into a $4 \times 4$ grid (16 spatial blocks of size $8 \times 8$) and randomly permuted.

---

## Model Architectures

### 1. Model A: Standard 3-Layer CNN
* **Feature Extractor:** 3 sequential convolutional blocks (`Conv2d` with $3 \times 3$ kernel and padding $1$ $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool2d` with $2 \times 2$ kernel) expanding channels from $3 \rightarrow 16 \rightarrow 32 \rightarrow 64$.
* **Classifier Head:** Flattened feature map ($64 \times 4 \times 4 = 1024$) fed into a linear classification layer (`nn.Linear(1024, 4)`).
* **Trainable Parameters:** `27,812`

### 2. Model B: Mini-ViT
* **Patch Embedding:** Non-overlapping $4 \times 4$ patches extracted from $32 \times 32$ images, yielding $8 \times 8 = 64$ patch tokens projected to embedding dimension $D = 32$.
* **Tokens & Positional Encoding:** Prepended learnable `[CLS]` token ($1 \times 32$) + learnable 1D positional embeddings ($65 \times 32$).
* **Transformer Encoder:** 2 Transformer Encoder layers, each with 2 Multi-Head Self-Attention heads, GELU activation, and feed-forward hidden dimension $128$.
* **Classifier Head:** Linear projection on the final `[CLS]` token representation (`nn.Linear(32, 4)`).
* **Trainable Parameters:** `29,124`

---

## Step-by-Step Execution Guide (Google Colab)
Run the notebook cells sequentially in Google Colab:
1. **Cell 1 — Setup & Seed:** Initializes PyTorch, detects GPU/CPU, and locks `RANDOM_SEED = 57`.
2. **Cell 2 — Dataset Preparation:** Downloads CIFAR-10 and constructs balanced 2,000-train and 500-test subsets.
3. **Cell 3 — Patch-Shuffling & Visualization:** Implements `shuffle_image_blocks()` ($4 \times 4$ grid permutation) and plots side-by-side comparisons of original vs. shuffled test images.
4. **Cell 4 — Model A (CNN):** Instantiates `StandardCNN` and verifies parameter count.
5. **Cell 5 — Model B (Mini-ViT):** Instantiates `MiniViT` and verifies parameter count.
6. **Cell 6 — Training Loop:** Trains both models for 10 epochs on the unshuffled training set using Adam and Cross-Entropy Loss.
7. **Cell 7 — Evaluation & Report Table:** Evaluates both models on Test Set 1 (Original) and Test Set 2 (Patch-Shuffled), printing the complete comparison table.

---

## Experimental Results Template
*(Fill in the exact accuracy and timing values printed by Cell 7 upon running in your Colab runtime)*

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
| :--- | :---: | :---: |
| **Total Trainable Parameters** | `27,812` | `29,124` |
| **Training Time (10 Epochs)** | *Run Cell 7* | *Run Cell 7* |
| **Accuracy on Original Test Set (%)** | *Run Cell 7* | *Run Cell 7* |
| **Accuracy on Patch-Shuffled Test Set (%)** | *Run Cell 7* | *Run Cell 7* |
| **Accuracy Drop ($\Delta\%$)** | *Run Cell 7* | *Run Cell 7* |

---

## Key Analytical Takeaways
1. **Inductive Bias & Patch Shuffling:** CNNs rely on local receptive fields ($3 \times 3$ filters) that capture local textures and edges, enabling them to retain higher accuracy even when global block positions are scrambled. Conversely, ViTs rely on global self-attention and learned positional embeddings, causing a sharper accuracy drop when spatial layout is disrupted.
2. **Small-Data Regime:** On small datasets (2,000 images), CNNs outperform ViTs because **translation equivariance** and **2D spatial locality** are hard-coded into convolution operations, whereas a ViT must learn spatial relationships from scratch.
3. **Positional Embedding Ablation ($E_{pos} = 0$):** Without positional embeddings, a ViT treats input patches as an unordered set, making the encoder **permutation-equivariant** and the `[CLS]` classification output **permutation-invariant**.
4. **Quadratic Attention Complexity:** Doubling image resolution from $32 \times 32$ to $64 \times 64$ with fixed $4 \times 4$ patches increases patch tokens from $64$ to $256$ ($4\times$), increasing the $QK^\top$ attention matrix size by a factor of $4^2 = 16\times$.