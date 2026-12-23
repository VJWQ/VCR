# Learning Predictive Visuomotor Coordination

Official code for **Learning Predictive Visuomotor Coordination** (CVPR 2026 Findings).

Wenqi Jia, Bolin Lai, Xu Cao, Miao Liu, Danfei Xu, James M. Rehg

[Project page](https://vjwq.github.io/VCR/) | [Paper](https://openaccess.thecvf.com/content/CVPR2026F/html/Jia_Learning_Predictive_Visuomotor_Coordination_CVPRF_2026_paper.html) | [arXiv](https://arxiv.org/abs/2503.23300)

Given past head pose, 3D gaze endpoints, upper-body joints and egocentric frames, the model forecasts how
head, gaze and upper body move next. This repository contains the model, training and evaluation code,
the EgoExo4D preprocessing scripts and the train/test splits.

## Installation

```bash
conda create -n vcr python=3.11 -y
conda activate vcr
pip install -r requirements.txt
```

## Data

We do not redistribute EgoExo4D. Request access and download it from the
[official site](https://ego-exo4d-data.org/). The scripts expect this layout:

```
<egoexo_root>/
  takes.json
  annotations/ego_pose/{train,val}/body/{automatic,annotation}/<take_uid>.json
  annotations/ego_pose/{train,val}/camera_pose/<take_uid>.json
  takes/<take_name>/aria*_noimagestreams.vrs
  takes/<take_name>/eye_gaze/general_eye_gaze.csv
  takes/<take_name>/frame_aligned_videos/downscaled/448/aria*_214-1.mp4
```

Then run:

```bash
# 1. read poses, gaze and frames, and recover missing joints from temporally adjacent frames
python scripts/extract_takes.py --egoexo_root <egoexo_root>
# 2. cut the listed 20-step windows and canonicalize them to the last observed head pose
python scripts/make_samples.py
```

`data/splits/{train,val}.txt` list the 23,372 training and 5,126 testing samples as
`<take_uid>_<first frame>_<last frame>`. Each sample has 20 steps at 10 fps: 10 observed and 10 to predict.
The splits already exclude windows with unreliable skeletons or almost no motion.

## Evaluation

Download the [pretrained weights](https://huggingface.co/vixj/VCR) and evaluate:

```bash
pip install -U huggingface_hub
hf download vixj/VCR vcr.pth --local-dir checkpoints
python evaluate.py --checkpoint checkpoints/vcr.pth
```

| | PA-MPJPE (mm) | Head Pos. (mm) | Gaze Pos. (mm) | Hand Pos. (mm) | Head Rot. (deg) |
|---|---|---|---|---|---|
| VCR | 59 | 106 | 124 | 188 | 13.2 |

Sampling is stochastic, so results vary slightly with the seed.

## Training

```bash
python train.py --config configs/vcr.json --out outputs/vcr
```

The default configuration follows the paper: AdamW, learning rate 5e-4, batch size 384, 400 epochs, one GPU.

## Citation

```bibtex
@InProceedings{Jia_2026_CVPR,
    author    = {Jia, Wenqi and Lai, Bolin and Cao, Xu and Liu, Miao and Xu, Danfei and Rehg, James M.},
    title     = {Learning Predictive Visuomotor Coordination},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
    month     = {June},
    year      = {2026},
    pages     = {3609-3619}
}
```

## Acknowledgements

The denoiser is adapted from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy);
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The data comes from
[EgoExo4D](https://ego-exo4d-data.org/).

## License

The code is released under the [MIT License](LICENSE). EgoExo4D is subject to its own license.
