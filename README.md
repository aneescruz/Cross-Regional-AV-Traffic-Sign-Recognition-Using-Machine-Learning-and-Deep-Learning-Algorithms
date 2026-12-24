# Cross-Regional-AV-Traffic-Sign-Recognition-Using-Machine-Learning-and-Deep-Learning-Algorithms
Reproducible ML/DL benchmark comparing CNN, Linear SVM, GPU-accelerated XGBoost, Decision Tree, and KNN across 3 regional traffic sign datasets—China (TSRD), Germany (GTSRB), and India (ITSD) (65,213 images, 186 classes)—using automated kagglehub data ingestion and PCA preprocessing.
Developed as part of *BIC3233 Intelligent Systems* at **UCSI University** by **Syed Anis Abbas**.

## Overview
Autonomous Vehicles (AVs) require reliable Traffic Sign Recognition (TSR) across diverse road environments, lighting, motion blur, and regional sign standards. This project tests how traditional PCA-based models compare against a custom Convolutional Neural Network (CNN) under a unified preprocessing pipeline across three levels of visual complexity:

-------------------------------------------------------------------------------
| Dataset | Region | Visual Profile | Total Images | Classes | Split Strategy |
-------------------------------------------------------------------------------
| **TSRD** | China | Clean / tightly cropped daytime signs | 6,164 | 58 | Stratified 80% / 20% |
| **GTSRB** | Germany | Real-world (blur, glare, shadows, occlusion) | 51,839 | 43 | Predefined train / valid / test |
| **ITSD** | India | Noisy / unstructured multi-style backgrounds | 7,210 | 85 | Stratified 80% / 20% |

## Master Benchmark Results
![Cross-Regional Accuracy Comparison](results/master_3x5_accuracy_comparison.png)

-------------------------------------------------------------------------------------------------------------
| Algorithm | Dataset 1: China (TSRD) | Dataset 2: Germany (GTSRB) | Dataset 3: India (ITSD) | Overall Rank |
-------------------------------------------------------------------------------------------------------------
| **CNN** | **99.7%** | **95.2%** | **82.5%** | 1st |
| **Linear SVM** | 99.4% | 77.0% | 71.7% | 2nd |
| **XGBoost (CUDA)** | 98.7% | 68.5% | 77.0% | 3rd |
| **Decision Tree** | 92.0% | 37.7% | 58.5% | 4th/5th |
| **KNN** | 89.0% | 37.8% | 59.4% | 4th/5th |

## Key Findings
* **Cross-Regional CNN Consistency:** The custom lightweight CNN outperformed every classical baseline across all three regions, leading the runner-up by **18.2 percentage points** on real-world German signs (GTSRB: 95.2% vs. 77.0% SVM) and **5.5 percentage points** on noisy Indian signs (ITSD: 82.5% vs. 77.0% XGBoost).
* **Traditional ML Fragility:** PCA-based models performed competitively on clean, tightly cropped Chinese signs (89.0%–99.4%) but degraded sharply under real-world motion blur and glare in GTSRB (Decision Tree: 37.7%, KNN: 37.8%).
* **Non-Linear Advantage:** GPU-accelerated XGBoost outperformed Linear SVM on the complex 85-class Indian dataset (77.0% vs. 71.7%).

## Preprocessing Pipeline
1. **Automated Data Ingestion:** All three datasets are fetched automatically via `kagglehub`—no manual uploads required.
2. **ROI Cropping & Cleaning:** Bounding-box cropping for TSRD, filtering unreadable/corrupted files, removing classes with fewer than 2 samples in ITSD, and contiguous integer label encoding.
3. **Standardization:** BGR-to-RGB conversion, resizing to `32 × 32 × 3`, and pixel normalization to `[0.0, 1.0]`.
4. **PCA (Traditional ML Only):** Flattened `3,072` pixel features compressed to `100` principal components (`random_state=42`), fit strictly on the training set.

## How to Run
1. Open `traffic_sign_benchmark.ipynb` in **Google Colab** (recommended: set runtime to **T4 GPU**).
2. Click **Connect** and then click **Run All**.
