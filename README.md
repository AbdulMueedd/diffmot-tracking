# DiffMOT From Scratch: Diffusion-Based Motion Prediction for Multi-Object Tracking

A from-scratch PyTorch reimplementation of [DiffMOT](https://openaccess.thecvf.com/content/CVPR2024/papers/Lv_DiffMOT_A_Real-time_Diffusion-based_Multiple_Object_Tracker_with_Non-linear_Prediction_CVPR_2024_paper.pdf) (CVPR 2024), which replaces the Kalman filter in a tracking-by-detection pipeline with **D²MP**, a diffusion model that predicts each object's next-frame motion in a single denoising step.

The question: **does a learned, nonlinear motion model keep identities better than a constant-velocity Kalman filter when people turn, stop and occlude each other?** To answer it, every run shares the same detections and the same tracker, and only the motion model changes:

1. **Baselines:** no motion model (hold the last box) and a from-scratch constant-velocity Kalman filter.
2. **D²MP:** the decoupled diffusion process, the HMINet conditioning network, one-step sampling and training, all written from scratch.
3. **Ablations:** six runs that each remove or change one component, plus the same comparison on MOT17 and an extrapolation test that measures the motion models with detection and matching taken out.

The notebook is fully executed, so every result, plot and table below can be inspected without rerunning it.

## Results at a glance

### DanceTrack validation (25 videos, 25,508 frames)

| Run | Motion model | HOTA | DetA | AssA | IDF1 | MOTA | ID switches | Tracker FPS |
|---|---|---|---|---|---|---|---|---|
| B1 | None (hold last box) | 42.2 | 69.6 | 25.7 | 43.2 | 79.3 | 2,323 | 5,718 |
| B2 | Kalman filter | 44.5 | 69.8 | 28.5 | 44.5 | 79.2 | 2,381 | 837 |
| Full | **D²MP** | **44.6** | **69.9** | **28.6** | **45.9** | **79.4** | **2,213** | 84 |

D²MP ties the Kalman filter on HOTA but keeps identities better: IDF1 rises 1.4 points and identity switches fall by 7%. DetA barely moves across the three runs, which confirms that the shared detections hold detection fixed and the differences come from association. D²MP is ten times slower than the Kalman filter, but at 84 FPS for the tracker alone it still runs four times faster than the 20 FPS video.

![HOTA, AssA and IDF1 per motion model](assets/main_results.png)

### Ablations (DanceTrack validation)

| Run | Change from the full model | HOTA | AssA | IDF1 | ID switches | Δ HOTA |
|---|---|---|---|---|---|---|
| A1 | Box-only condition | 42.7 | 26.1 | 43.5 | 2,339 | −2.0 |
| A2 | Motion-only condition | 42.4 | 25.8 | 42.5 | 2,283 | −2.3 |
| A3 | MLP instead of self-attention | 42.7 | 26.1 | 43.5 | 2,267 | −1.9 |
| A4 | No second association stage | 42.1 | 26.2 | 43.4 | 2,300 | −2.6 |
| A5 | History of 1 frame instead of 5 | 42.8 | 26.4 | 43.5 | 2,302 | −1.8 |
| A6 | History of 10 frames instead of 5 | **44.8** | **28.9** | **46.2** | **2,155** | +0.2 |

Every change except a longer history costs about 2 HOTA points, enough to drop below the Kalman baseline. Removing the low-score second association stage hurts most: partly hidden people get low detection scores, so without that stage their tracks break and fragmentations nearly double (4,614 to 8,395). The condition needs both the box and its motion, in the same order the paper found.

![Change in HOTA and IDF1 for each ablation](assets/ablations.png)

### Extrapolation during simulated occlusion

Each motion model watches 10 frames of a ground-truth track, then predicts up to 15 frames with no observations. The score is the mean IoU with the true box over 3,000 segments.

| Frames without observation | 1 | 5 | 10 | 15 |
|---|---|---|---|---|
| Hold last box | 0.921 | **0.757** | **0.657** | **0.593** |
| Kalman filter | 0.900 | 0.722 | 0.581 | 0.478 |
| D²MP | **0.932** | 0.755 | 0.626 | 0.540 |

D²MP is the best one-frame predictor and beats the Kalman filter at every horizon, but after about five frames simply holding the last box beats both. Dancers move back and forth around a spot, so a constant velocity overshoots during a gap. This is also why the no-motion tracker makes fewer identity switches than the Kalman tracker.

![Extrapolation accuracy during simulated occlusion](assets/extrapolation.png)

### MOT17 (half split, 2,659 frames)

| Run | Motion model | HOTA | DetA | AssA | IDF1 | ID switches |
|---|---|---|---|---|---|---|
| M1 | Kalman filter | 43.5 | 36.9 | 51.6 | 49.6 | 196 |
| M2 | D²MP | 43.6 | 37.0 | 51.7 | 49.4 | 206 |

On pedestrians who mostly walk in straight lines, the learned model buys nothing. Absolute scores are low because the COCO-pretrained detector struggles with MOT17's small, crowded pedestrians; both runs share it.

### Comparison with the paper (DanceTrack validation)

| Tracker | HOTA | DetA | AssA | IDF1 |
|---|---|---|---|---|
| Kalman filter (paper) | 46.8 | 70.2 | 31.3 | 52.1 |
| D²MP (paper) | 55.7 | 78.9 | 39.5 | 55.2 |
| Kalman filter (this repo) | 44.5 | 69.8 | 28.5 | 44.5 |
| D²MP (this repo) | 44.6 | 69.9 | 28.6 | 45.9 |

The Kalman baseline lands close to the paper's with almost the same DetA, but D²MP gains 0.1 HOTA here against 8.9 in the paper. The most likely reason is training length: 40 epochs instead of the paper's 800, with the loss still falling when training stopped. Across runs, lower training loss went with better tracking, and the paper's own weaker one-step variant scores 44.5 HOTA, right where this model landed.

![Training loss of the seven D²MP models](assets/training_loss.png)

### Qualitative example

![Kalman filter (top) and D²MP (bottom) on frames 100, 120 and 140 of a DanceTrack validation video](assets/qualitative.png)

Both trackers change the middle dancer's identity between frames 100 and 120 (an association error). At frame 140 the detector finds only one of the three dancers on the floor, so both trackers lose the other two (a detection error no motion model can fix).

## Approach

### Tracker

ByteTrack-style association, identical in every run:

1. Split detections into high score (≥ 0.6) and low score (0.4 to 0.6).
2. Predict every track's next box with the motion model. **This is the only step that changes between runs.**
3. Stage 1: match tracked and lost tracks to high-score boxes with the Hungarian algorithm on `1 − IoU`.
4. Stage 2: match the remaining tracks to low-score boxes (removed in A4).
5. Stage 3: confirm new tracks; start tracks from leftover boxes with score ≥ 0.7; drop tracks lost for more than 30 frames.

### Kalman filter baseline

State `[cx, cy, w, h, vx, vy, vw, vh]` with a constant-velocity transition, and process and measurement noise that scale with box size, as in SORT-family trackers.

### D²MP: one-step decoupled diffusion

* **Input:** the track's last 5 frames, each as its normalized box and its change from the previous frame (5 × 8 numbers). **Output:** the box's change in the next frame (4 numbers).
* **Forward process:** `x_t = x0 + c·t + sqrt(t)·ε` with `c = −x0`, for `t` in (0, 1]. The motion fades to zero along a straight path while Gaussian noise grows, so at `t = 1` only noise is left.
* **Training:** the network predicts `c` from `(x_t, t, history)` with a smooth L1 loss. Because the fade path is known exactly, `c` is the only quantity it needs.
* **Sampling:** draw `x1 ~ N(0, I)`, run the network once at `t = 1`, and the motion is `−ĉ`. All tracks in a frame share one batched forward pass. A lost track's prediction is added to its history, so it extrapolates through occlusion one frame at a time.

### HMINet

```mermaid
flowchart LR
    H["Track history<br/>last 5 frames, 5 × 8"] --> E["Encoder<br/>class token + 6 self-attention layers"]
    E --> C["Condition c<br/>class token + time embedding"]
    N["Noise x1<br/>4 values"] --> F["3 motion fusion layers<br/>scale and shift from c"]
    C --> F
    F --> O["MLP → ĉ<br/>motion = −ĉ"]
    O --> B["Next box<br/>last box + motion"]
```

The encoder is 512 wide with 8 heads; each motion fusion layer normalizes the motion feature, multiplies it by `(1 + scale)`, adds a shift (both computed from the condition by small MLPs) and adds a feed-forward residual. The full model has 29.2M parameters.

### Training and evaluation

* **Training data:** 347,008 samples cut from DanceTrack training ground truth (57,896 from the first half of MOT17). Only annotation files are downloaded for training, which skips about 7 GB of images.
* **Training:** Adam, learning rate 1e-4, batch 2048, 40 epochs with mixed precision, the same schedule for all seven models (about 2 hours in total on one GPU).
* **Detector:** COCO-pretrained YOLO11x restricted to the person class, run once and cached so every run sees identical boxes. A DanceTrack-trained YOLOX-X can be swapped in.
* **Metrics:** HOTA, DetA, AssA, IDF1, MOTA and ID switches from the official [TrackEval](https://github.com/JonathonLuiten/TrackEval) toolkit, plus tracker-only FPS.

**What is written from scratch:** IoU and gated matching, the Kalman filter, the three-stage tracker, the D²MP training-sample builder, diffusion process, loss and sampler, HMINet, the experiment runner and every figure. Libraries provide only building blocks: SciPy's Hungarian solver, PyTorch layers and Adam, TrackEval and the detector.

## Repository structure

```
.
├── diffmot_tracking.ipynb   # full pipeline: data, detections, models, training, tracking, evaluation, figures
├── assets/                  # figures used in this README
├── requirements.txt
└── README.md
```

## Running it

A GPU is strongly recommended. The full pipeline takes about 3 to 4 hours on an NVIDIA T4 and runs as is on Kaggle or Google Colab.

```bash
pip install -r requirements.txt
jupyter notebook diffmot_tracking.ipynb
```

Then run all cells. DanceTrack is downloaded from its [Hugging Face mirror](https://huggingface.co/datasets/noahcao/dancetrack) and MOT17 from [MOTChallenge](https://motchallenge.net/data/MOT17/) on first run.

* **Quick check:** set `SMOKE_TEST = True` in the configuration cell to run every stage on a small synthetic dataset with curved motion, occlusion and noisy detections. It finishes in a few minutes on a laptop CPU.
* **Configuration:** every threshold, model size and training setting is in one `CONFIG` dictionary, saved to `config.json` with each run.
* **Caching:** detections, checkpoints, tracker outputs and metrics are saved as they are produced, so a disconnected session resumes where it stopped. On Colab, set `USE_DRIVE = True` to keep them on Google Drive.

## Limitations and next steps

* **Training length:** 40 epochs is 5% of the paper's schedule and the loss was still falling. Training the full model for several hundred epochs is the first experiment to run.
* **Long occlusions:** holding the last box beat both predictors after about five frames, so switching to it after a few lost frames is a cheap fix to test.
* **Appearance:** the paper also uses ReID features in the first association stage. They were left out here so every comparison isolates the motion model; adding them would show how many identity switches motion alone cannot fix.
* **Single seed:** each configuration was run once, so differences under about half a point (Full vs. B2, A6 vs. Full, M2 vs. M1) should be read as ties.

## References

* W. Lv, Y. Huang, N. Zhang, R.-S. Lin, M. Han and D. Zeng, *DiffMOT: A Real-time Diffusion-based Multiple Object Tracker with Non-linear Prediction*, CVPR 2024.
* P. Sun et al., *DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion*, CVPR 2022.
* A. Milan et al., *MOT16: A Benchmark for Multi-Object Tracking*, arXiv:1603.00831, 2016.
* Y. Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
* J. Luiten et al., *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking*, IJCV 2021.
* Y. Huang et al., *Simultaneous Image-to-Zero and Zero-to-Noise: Diffusion Models with Analytical Image Attenuation*, arXiv:2306.13720, 2023.

## Tech stack

Python · PyTorch · NumPy · SciPy · OpenCV · Ultralytics YOLO11 · TrackEval · Matplotlib
