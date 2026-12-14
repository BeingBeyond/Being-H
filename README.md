# Being-H

<div align="center">

[![Website](https://img.shields.io/badge/Website-BeingBeyond-green)](https://beingbeyond.com/research/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-BeingBeyond-yellow)](https://huggingface.co/BeingBeyond)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

</div>

Being-H is BeingBeyond's family of human-centric embodied foundation models.
Across the family, **Being-H0.8** is our flagship **tactile WAM** model, **Being-H0.7** (**NeurIPS 2026**) is our **latent WAM** model, and **Being-H0.5** (**CoRL 2026 Oral**) is our flagship **VLA** model.

## Model Family

| Project&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Positioning&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Summary | Links&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; |
|---------|-------------|---------|-------|
| **Being-H0.8** | Flagship Tactile WAM | A latent tactile world-action model pretrained on 500,000+ hours of egocentric human video for contact-rich manipulation. | [Blog](https://beingbeyond.com/research/being-h08/) |
| [Being-H0.7](Being-H07/) | Latent WAM (NeurIPS 2026) | A latent world-action model from egocentric videos with future-aware latent reasoning. | [Blog](https://beingbeyond.com/research/being-h07/) / [Paper](https://arxiv.org/abs/2605.00078) |
| [Being-H0.5](Being-H05/) | Flagship VLA (CoRL 2026 Oral) | A human-centric VLA model for cross-embodiment generalization with a unified action space. | [Blog](https://beingbeyond.com/research/being-h05/) / [Paper](https://arxiv.org/abs/2601.12993) / [Models](https://huggingface.co/collections/BeingBeyond/being-h05) |
| [Being-H0](https://github.com/BeingBeyond/Being-H/tree/being-h0) | Previous VLA (ICML 2026) | The first Being-H release for human-video VLA pretraining. | [Blog](https://beingbeyond.com/research/being-h0/) / [Paper](https://arxiv.org/abs/2507.15597) / [Models](https://huggingface.co/collections/BeingBeyond/being-h0) |

## News

- **[2026-11-30]**: Intel XPU inference support is added for **Being-H0.5** ([#74](https://github.com/BeingBeyond/Being-H/pull/74)). Thanks to [@clee30](https://github.com/clee30) for the contribution!
- **[2026-09-30]**: **Being-H0.5** is selected for an **Oral presentation** at **CoRL 2026**! 🎉🔥
- **[2026-09-24]**: **Being-H0.7** is accepted by **NeurIPS 2026**! 🔥🔥
- **[2026-09-05]**: **Being-H0.5** is accepted by **CoRL 2026**! 🔥🔥
- **[2026-07-28]**: We publish **Being-H0.8**, our flagship latent tactile world-action model pretrained on 500,000+ hours of egocentric human video. See the [blog](https://beingbeyond.com/research/being-h08/). Paper and code are coming soon!
- **[2026-06-09]**: We add [Being-H-EDU](tutorials/Being-H-EDU/), an educational tutorial workspace for post-training and deployment examples.
- **[2026-05-01]**: **Being-H0** is accepted by **ICML 2026**! Welcome to connect with the BeingBeyond Team at the venue then! 🔥🔥
- **[2026-04-14]**: We publish **Being-H0.7**, our latent WAM model. See the [blog](https://beingbeyond.com/research/being-h07/) and [paper](https://arxiv.org/abs/2605.00078). Code and checkpoints are coming soon!
- **[2026-03-20]**: We release the [UniHand_Preview](https://huggingface.co/datasets/BeingBeyond/UniHand_Preview) dataset, a subset of the Being-H0.5 pre-training mixture.
- **[2026-01-24]**: We update the H0.5 training, inference, and data preparation docs, and open-source post-training data for PND Adam-U through our [Hugging Face dataset collection](https://huggingface.co/collections/BeingBeyond/pnd-adam-u-data).
- **[2026-01-20]**: We publish **Being-H0.5**, our flagship VLA model for cross-embodiment generalization.
- **[2025-08-02]**: We release the **Being-H0** codebase and pretrained models through the [BeingBeyond Hugging Face collections](https://huggingface.co/collections/BeingBeyond/being-h0).
- **[2025-07-21]**: We publish **Being-H0**, our first human-video VLA release. Read the [paper](https://arxiv.org/abs/2507.15597).

## Projects Based on Being-H

We are seeing a growing set of excellent projects built on top of the Being-H family:

- **XPolicyLab**: Unified manipulation policy benchmark and deployment platform integrating Being-H0.5. **IROS 2026 ScaleInfra Workshop (Best Tool Paper)** | [Website](https://xpolicylab.github.io) | [GitHub](https://github.com/XPolicyLab/XPolicyLab)
- **TTP**: Human-Centric Transferable Tactile Pre-Training for Dexterous Robotic Manipulation. [arXiv 26'07](https://arxiv.org/abs/2607.01067) | [Website](https://beingbeyond.com/research/ttp/) | [GitHub](https://github.com/BeingBeyond/TTP)
- **BeTTER**: Unmasking the Illusion of Embodied Reasoning in Vision-Language-Action Models. **ECCV 2026** | [arXiv 26'04](https://arxiv.org/abs/2604.18000) | [Website](https://beingbeyond.com/research/better/) | [GitHub](https://github.com/BeingBeyond/BeTTER)
- **PTR**: Conservative Offline Robot Policy Learning via Posterior-Transition Reweighting. [arXiv 26'03](https://arxiv.org/abs/2603.16542) | [Website](https://beingbeyond.com/research/ptr/) | [GitHub](https://github.com/BeingBeyond/PTR)
- **DexHiL**: A Human-in-the-Loop Framework for Vision-Language-Action Model Post-Training in Dexterous Manipulation. **IROS 2026** | [arXiv 26'03](https://arxiv.org/abs/2603.09121) | [Website](https://chenzhongxi-sjtu.github.io/dexhil/) | [GitHub](https://github.com/DexHiL/DexHiL-code)
- **JALA**: Joint-Aligned Latent Action: Towards Scalable VLA Pretraining in the Wild. **CVPR 2026** | [arXiv 26'02](https://arxiv.org/abs/2602.21736) | [Website](https://beingbeyond.com/research/jala/) | [GitHub](https://github.com/BeingBeyond/JALA)
- **Rethink_VLA**: Rethinking Visual-Language-Action Model Scaling: Alignment, Mixture, and Regularization. [arXiv 26'02](https://arxiv.org/abs/2602.09722) | [Website](https://beingbeyond.com/research/rethink-vla/) | [GitHub](https://github.com/BeingBeyond/Rethink_VLA)
- **VIPA-VLA**: Spatial-Aware VLA Pretraining through Visual-Physical Alignment from Human Videos. **CVPR 2026** | [arXiv 25'12](https://arxiv.org/abs/2512.13080) | [Website](https://beingbeyond.com/research/vipa-vla/) | [GitHub](https://github.com/BeingBeyond/VIPA-VLA)
- **DiG**: Transport Discrepancy as a Reliability Signal for Vision-Language-Action Models. **ECCV 2026** | [arXiv 25'12](https://arxiv.org/abs/2512.01715) | [Website](https://beingbeyond.com/research/dig/) | [GitHub](https://github.com/BeingBeyond/DiG)

Feel free to open a pull request if you want to share work built on Being-H.

## Tutorials

- [Tutorials](tutorials/) collect practical examples for adapting, post-training, evaluating, and deploying Being-H models on educational robots and community benchmarks.
- [Being-H-EDU](tutorials/Being-H-EDU/): an educational tutorial workspace for data processing, post-training, and local robot deployment with Being-H0.5. The current public example supports SO101.

## Citation

If you find the Being-H family useful, please consider citing the relevant release:

**Being-H0.8**

```bibtex
@misc{beingbeyond2026beingh08,
  title={{Being-H0.8}: A Latent Tactile World-Action Model at Scale},
  author={{BeingBeyond Team}},
  year={2026},
  howpublished={BeingBeyond Technical Report},
  url={https://beingbeyond.com/research/being-h08/}
}
```

**Being-H0.7**

```bibtex
@inproceedings{beingbeyond2026beingh07,
  title={{Being-H0.7}: A Latent World-Action Model from Egocentric Videos},
  author={Luo, Hao and Zhang, Wanpeng and Feng, Yicheng and Zheng, Sipeng and Xu, Haiweng and Xu, Chaoyi and Xi, Ziheng and Fu, Yuhui and Lu, Zongqing},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

**Being-H0.5**

```bibtex
@inproceedings{beingbeyond2026beingh05,
  title={{Being-H0.5}: Scaling Human-Centric Robot Learning for Cross-Embodiment Generalization},
  author={Luo, Hao and Wang, Ye and Zhang, Wanpeng and Zheng, Sipeng and Xi, Ziheng and Xu, Chaoyi and Xu, Haiweng and Yuan, Haoqi and Zhang, Chi and Wang, Yiqing and Feng, Yicheng and Lu, Zongqing},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2026}
}
```

**Being-H0**

```bibtex
@inproceedings{beingbeyond2025beingh0,
  title={{Being-H0}: Vision-Language-Action Pretraining from Large-Scale Human Videos},
  author={Luo, Hao and Feng, Yicheng and Zhang, Wanpeng and Zheng, Sipeng and Wang, Ye and Yuan, Haoqi and Liu, Jiazheng and Xu, Chaoyi and Jin, Qin and Lu, Zongqing},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2026},
  organization={PMLR}
}
```

## License

This repository is released under Apache-2.0. See [LICENSE](LICENSE).
