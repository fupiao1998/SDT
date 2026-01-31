# Learning Spatial Decay for Vision Transformers (AAAI 2026)

This repository provides the official implementation of **Learning Spatial Decay for Vision Transformers**, accepted by **AAAI 2026**.

## Introduction

We propose a learnable **spatial decay mechanism** for Vision Transformers to better capture spatial inductive bias while maintaining modeling flexibility and efficiency.

## Code Structure

Our implementation is **based on the RMT framework**:

- RMT repository: https://github.com/qhfan/RMT/tree/main

Rather than modifying the full training pipeline, our method can be used by **replacing specific operators/modules** in the original RMT repository. After replacement, the original RMT scripts can be directly used for training and testing.

## Usage

1. Clone the RMT repository:
   ```bash
   git clone https://github.com/qhfan/RMT.git
   ```
2. Replace the corresponding operators in RMT with the implementations provided in this repository.

3. Run training and evaluation following the original RMT instructions.

No further changes to the training or evaluation code are required.

Citation
If you use this code or find our work helpful, please cite:
```
@inproceedings{mao2026learning,
  title     = {Learning Spatial Decay for Vision Transformers},
  author    = {Mao, Yuxin and Qin, Zhen and Zhou, Jinxing and Fan, Bin and Zhang, Jing and Zhong, Yiran and Dai, Yuchao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2026}
}
```
