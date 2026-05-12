# Pakistani Politician Image Classification Using CNNs

**ANN Semester Project 2 | Multi-Class Facial Recognition | ResNet50 + EfficientNet-B0**

---

## Overview

A deep learning system that classifies 16 Pakistani public figures (politicians and a military spokesperson) from facial images using pretrained Convolutional Neural Networks. The dataset was manually collected and the models were fine-tuned using transfer learning from ImageNet weights.

**Best Model: ResNet50 | Test Accuracy: 96.48%**

---

## Classes (16 Total)

| # | Name | # | Name |
|---|------|---|------|
| 1 | Asad Umar | 9 | Pervez Musharraf |
| 2 | Benazir Bhutto | 10 | Pervaiz Elahi |
| 3 | Bilawal Bhutto | 11 | Shah Mahmood Qureshi |
| 4 | Imran Khan | 12 | Shehbaz Sharif |
| 5 | Khawaja Asif | 13 | Sheikh Rasheed Ahmed |
| 6 | Mohsin Naqvi | 14 | Shireen Mazari |
| 7 | Maryam Nawaz | 15 | Siraj ul Haq |
| 8 | Nawaz Sharif | 16 | Asif Zardari |

---

## Dataset

| Property | Detail |
|----------|--------|
| Images per class | Minimum 80 |
| Total classes | 16 |
| Train split | 75% |
| Validation split | 15% |
| Test split | 10% |
| Image size | 224 x 224 px |
| Sources | Google Images, Wikipedia, News websites, Government pages |

### Dataset Structure

```
dataset/
├── train/
│   ├── imran_khan/
│   ├── nawaz_sharif/
│   └── ...
├── val/
│   ├── imran_khan/
│   └── ...
└── test/
    ├── imran_khan/
    └── ...
```

Dataset path in Colab: `/content/drive/MyDrive/archive/Dataset`  
Split saved at: `/content/drive/MyDrive/archive/dataset_split`

---

## Models

### ResNet50
- 50-layer deep residual network with skip connections
- Pretrained on ImageNet
- Final FC layer replaced with Linear(2048, 16)
- **Test Accuracy: 96.48%**

### EfficientNet-B0
- Compound scaling of depth, width, and resolution
- Loaded via `timm` library with ImageNet weights
- Classification head replaced with Linear output for 16 classes
- **Test Accuracy: 83.92%**

---

## Results

|      Model       | Accuracy | Macro F1 | Macro Precision |
|------------------|----------|----------|-----------------|
| ResNet50         | 6.48%    | 96.31%   | 96.44% |
| EfficientNet-B0  | 83.92%   | 83.15%   | 83.67% |

ResNet50 exceeds the required 90% accuracy threshold.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| LR Scheduler | StepLR (step=7, gamma=0.1) |
| Loss Function | CrossEntropyLoss |
| Epochs | 20 |
| Batch Size | 32 |
| Hardware | Google Colab T4 GPU |

### Data Augmentation (Training only)

- Random resized crop (scale 0.8 to 1.0)
- Random horizontal flip
- Random rotation (up to 20 degrees)
- Random brightness adjustment (factor 0.3)
- Normalized with ImageNet mean and std

---

## Project Structure

```
├── Project2_PoliticianCNN.ipynb       # Main Colab notebook
├── README.md
└── report/
    └── Project2_Report.docx           # IEEE format report
```

---

## Setup and Run

### Requirements

```bash
pip install torch torchvision timm matplotlib seaborn scikit-learn
```

### Run in Google Colab

1. Upload `Project2_PoliticianCNN.ipynb` to Google Colab
2. Enable GPU: Runtime > Change runtime type > T4 GPU
3. Mount Google Drive when prompted
4. Ensure dataset is at `/content/drive/MyDrive/archive/Dataset`
5. Run all cells top to bottom

### Saved Files (Google Drive)

```
/content/drive/MyDrive/archive/
├── dataset_split/
│   ├── train/
│   ├── val/
│   └── test/
└── models/
    ├── resnet50_best.pth
    └── efficientnet_b0_best.pth
```

---

## Key Findings

- ResNet50 residual connections preserve fine-grained facial features better than EfficientNet compound scaling on small datasets
- Data augmentation significantly reduced the train-validation accuracy gap for both models
- Misclassifications in ResNet50 were mostly between visually similar individuals sharing similar age and formal attire
- Historical figures (Benazir Bhutto, Pervez Musharraf) were harder to classify due to archival image quality variation

---

## Contributors

| Name | GitHub |
|------|--------|
| Sir Asif Ameer (Instructor) | [@asif370](https://github.com/asif370) |
| Omer Farooq Khan (TA) | [@omerrfarooqq](https://github.com/omerrfarooqq) |
| Aun Ali (TA) | [@Aun-Dev146](https://github.com/Aun-Dev146) |
| Ahsan Butt (TA) | [@ahsan608](https://github.com/ahsan608) |
| Muhammad Yasir Ali | [@yasir-ali12] (https://github.com/yasir-ali12) |
| Rana Zain | [@f230026-source] |

---

## Commit Guidelines

- Every team member must commit separately
- Commits must reflect actual work: data collection, model training, evaluation
- No last-minute bulk commits
- Commit history must show continuous progress

---

## References

1. He et al., Deep Residual Learning for Image Recognition, CVPR 2016
2. Tan & Le, EfficientNet: Rethinking Model Scaling for CNNs, ICML 2019
3. Paszke et al., PyTorch: An Imperative Style Deep Learning Library, NeurIPS 2019
4. Wightman, PyTorch Image Models (timm), GitHub 2019
5. Deng et al., ImageNet: A Large-Scale Hierarchical Image Database, CVPR 2009

---

## License

Academic use only. ANN Semester Project. 
