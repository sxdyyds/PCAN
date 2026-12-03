# PCAN: A Partial Cross-Aggregation Network for Lightweight Image Super-Resolution
## Abstract

Although vision transformers (ViTs) have been widely adopted for lightweight image super-resolution due to their ability to capture long-range dependencies, two common issues still persist: 1) ViT-based methods typically focus on sophisticated designs for self-attention but lack local feature extraction capabilities akin to convolutions, often neglecting high-frequency details crucial for enhancing image sharpness and quality; 2) The lightweight design of ViT blocks has not been fully explored, leaving computational resources constrained by complex architectures. To address these issues, we propose a novel cross-symmetric aggregation (CSA) module, which is placed before ViT blocks as a pre enhancement component. CSAutilizes symmetric depthwise convolutions (DWConv) to capture local features, while cross-attention fusion enhances high-frequency information, improving the decoding capabilities of the ViT block from the input side. Additionally, we design lightweight ViT blocks, including a partial multi-head cross attention (PMCA) module and a partial orthogonal feedforward network (POFN), which reduce computational overhead by removing redundant features through partial channel selection. We formulate the proposed CSA, PMCA, and POFN into a network named Partial Cross-Aggregation Network (PCAN). Extensive experiments demonstrate the effectiveness of our PCAN. Compared with state-of-the-art methods, our PCAN achieves optimal performance and visual quality with the lowest complexity.![Figure_1](./figs/Figure_1.png)

# Motivation

Recently, frequency-inspired optimization for ViT-based SR has attracted increasing attention. However, in-branch enhancement can only partially supplement lost information, and the fundamental problem of ViT blocks attenuating high-frequency components in input features remains unsolved. We identify that a simple design could circumvent this issue. The core problem lies in the direct input of shallow features, which are not enhanced, into the ViT block after feature extraction. This severely limits the ViT’s ability to represent and understand content, resulting in significant loss of local features during the trans mission process. The left section of Fig illustrates the feature spectral flow of common ViT-based methods, where high-frequency information is lost after passing through the ViT block without enhancement of the shallow features.

![Figure_2](./figs/Figure_2.jpg)

## Network architecture

PCAN and Its Core Components:

![Figure_3](./figs/Figure_3.jpg)

## Installation

```python
git clone https://github.com/sxdyyds/PCAN.git
cd PCAN
conda create --name SeeAll python=3.8
conda activate PCAN
pip install -r requirements.txt

# Install BasicSR
python setup.py develop
```

You can also refer to this [INSTALL.md](https://github.com/XPixelGroup/BasicSR/blob/master/docs/INSTALL.md) for installation

## Data Preparation

Please refer to: [BasicSR/docs/DatasetPreparation.md at master · XPixelGroup/BasicSR](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md).

## Training

- Run the following commands for training:

```python
# PCAN-S
python basicsr/train.py -opt options/train/PCAN50_DF2K_d36n8_x4.yml

# PCAN-B
python basicsr/train.py -opt options/train/PCAN50_DF2K_d48n12_x4.yml

# PCAN-L
python basicsr/train.py -opt options/train/PCAN50_DF2K_d52n16_x4.yml
```

## Testing

- Download the pretrained models.
- Download the testing dataset.
- Run the following commands:

```python
python basicsr/test.py -opt options/test/PCAN50_DF2K_d36n8_x4.yml
python basicsr/test.py -opt options/test/PCAN50_DF2K_d48n12_x4.yml
python basicsr/test.py -opt options/test/PCAN50_DF2K_d52n16_x4.yml
```

- The test results will be in './results'.

## Visulization and Pretrained Models

https://drive.google.com/drive/folders/1weZgNT9Hn-Drvvs_Hcck8c0fhP5bdo4t?usp=sharing

## Results

### Quantitative Comparisons

![Table1](./figs/Table1.png)

### Qualitative Comparisons

![Q1](./figs/Figure_4.jpg)

### LAM

![Q2](./figs/Figure_5.jpg)

## Citation

If you find this repository helpful, you may cite:

```tex
@article{CONG2026109991,
title = {PCAN: A Partial Cross-Aggregation Network for Lightweight Image Super-Resolution},
journal = {Neural Networks},
pages = {109991},
year = {2026},
issn = {0893-6080},
doi = {https://doi.org/10.1016/j.neunet.2026.109991},
url = {https://www.sciencedirect.com/science/article/pii/S0893608026014437},
author = {Yizhi Cong and Ying Zhao and Haoran Zhu and Hairui Ren},
keywords = {Lightweight image super-resolution, High-frequency feature enhancement, CNN and ViT hybrid model},
abstract = {Although vision transformers (ViTs) have been widely adopted for lightweight image super-resolution due to their ability to capture long-range dependencies, two common issues still persist: 1) ViT-based methods typically focus on sophisticated designs for self-attention but lack local feature extraction capabilities akin to convolutions, often neglecting high-frequency details crucial for enhancing image sharpness and quality; 2) The lightweight design of ViT blocks has not been fully explored, leaving computational resources constrained by complex architectures. To address these issues, we propose a novel cross-symmetric aggregation (CSA) module, which is placed before ViT blocks as a pre-enhancement component. CSA utilizes symmetric depthwise convolutions (DWConv) to capture local features, while cross-attention fusion enhances high-frequency information, improving the decoding capabilities of the ViT block from the input side. Additionally, we design lightweight ViT blocks, including a partial multi-head cross attention (PMCA) module and a partial orthogonal feedforward network (POFN), which reduce computational overhead by removing redundant features through partial channel selection. We formulate the proposed CSA, PMCA, and POFN into a network named Partial Cross-Aggregation Network (PCAN). Extensive experiments demonstrate the effectiveness of our PCAN. Compared with state-of-the-art methods, our PCAN achieves optimal performance and visual quality with the lowest complexity. The code is available at https://github.com/sxdyyds/PCAN.}
}
```

**Acknowledgment:** This code is based on the [BasicSR](https://github.com/xinntao/BasicSR) toolbox.
