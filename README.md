# HoOPOE

<p>
  <a href="https://dl.acm.org/doi/10.1145/3829340.3842313"><img src=".github/assets/paper.svg" alt="Paper" height="40"></a>
  <a href="https://dl.acm.org/doi/suppl/10.1145/3829340.3842313/suppl_file/supplementary.pdf"><img src=".github/assets/supplementary.svg" alt="Supplementary" height="40"></a>
</p>

HoOPOE is a tuneable domain-specific perceptual loss function.
HoOPOE's weights are tuned to maximize the visual quality of applications that generate image/video data using an objective function.
More information on the architecture of HoOPOE can be found in our paper and supplementary material (above).

## Installation

HoOPOE needs Python 3.12 or later.
Clone the repository, then install it with uv or pip:

```bash
uv sync
pip install -e . # if you're lame
```

## Citation

If you find HoOPOE helpful, we would appreciate a citation!

```bibtex
@inproceedings{chen2026hoopoe,
  title     = {HoOPOE: A Holography-Optimized Perceptual ObjectivE function},
  author    = {Chen, Ethan and Peng, Xi and Chapiro, Alexandre and Seyb, Dario and Grundmann, Michael and
               Marshall, Carl and Kondguli, Sushant and Chakravarthula, Praneeth and Zhu, Yuhao},
  booktitle = {SIGGRAPH Asia 2026 Conference Papers},
  series    = {SA Conference Papers '26},
  location  = {Kuala Lumpur, Malaysia},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  year      = {2026},
  isbn      = {979-8-4007-2842-6},
  doi       = {10.1145/3829340.3842313},
  url       = {https://doi.org/10.1145/3829340.3842313},
  keywords  = {Computer-Generated Holography, Perceptual Loss Functions, Image Quality Metrics, Augmented Reality}
}
```

## Overview

I recommend you skim the paper before reading this README.md.
HoOPOE is (theoretically) applicable to any rendering application that fulfils the following criteria:
1. The problem definition is difficult, in that perfect renders are impossible to obtain, and tradeoffs must be made during rendering.
2. Renders are produced by iteratively optimizing an underlying representation (e.g. 3D Gaussians, NeRF, SLM patterns), against a loss computed between the current renders and reference images/videos.
3. The final renders are viewed by humans. The perceived quality (in the eyes of users) of the renders is what ultimately matters.

There's three steps for using HoOPOE:
1. Define the structure of the HoOPOE loss function (input color space, number of spatial decompositions, temporal decompositions).
2. Tune the loss's weights for your specific pipeline, and save the corresponding configuration file.
3. Load the tuned configuration file when using HoOPOE for the specific pipeline in the future.

Steps 1-2 can be done offline.

## Quick start

The example below runs all three steps.
`load_targets` and `run_pipeline` stand in for your own data and training code.

```python
import torch
from hoopoe import FloatRange, Hoopoe, HoopoeConfig, SpatialLevel, tune

targets = load_targets()  # Your reference images, (B, 3, H, W) in sRGB.

# Step 1: sRGB inputs, compared in CIELab, with four spatial bands whose weights are not yet known.
template = HoopoeConfig(spatial=(SpatialLevel(),) * 4)


# Step 2: the objective runs your whole pipeline with a candidate loss and returns its renders with their references.
def objective(
    config: HoopoeConfig, extra: dict[str, float], device: torch.device | None
) -> tuple[torch.Tensor, torch.Tensor]:
    loss_fn = Hoopoe(config, layout="BCHW")
    renders = run_pipeline(loss_fn, targets.to(device), lr=extra["lr"])  # Your training loop.
    return renders, targets.to(device)


tune(objective, template, n_trials=200, directory="study", layout="BCHW",
     extra={"lr": FloatRange(low=1e-3, high=1e-1, log=True)})

# Step 3: the tuned loss is an ordinary nn.Module.
loss_fn = Hoopoe.load("study/best.json", layout="BCHW")
```

## HoOPOE Configuration

A `HoopoeConfig` describes a HoOPOE loss.
The input space is the color space of the tensors you pass to the loss.
Use `SRGB()` for display-encoded images, `LinearRGB.srgb()` for linear light in the sRGB primaries, or `LinearRGB.from_wavelengths(...)` for a display with laser primaries.
The available color spaces can be found in `hoopoe/color.py`.
The perceptual space is where the loss compares renders, and we recommend `CIELab()` or `OKLab()`.

Each `SpatialLevel` is one band of a Laplacian pyramid, listed finest first.
The paper uses four spatial levels.
The number of levels stays fixed while tuning, so choose it before you start.
A level's `scale` sets how much smaller the next level is, and the default of 0.5 halves it as is typical.

```python
from hoopoe import HoopoeConfig, LinearRGB, OKLab, SpatialLevel

template = HoopoeConfig(
    input_space=LinearRGB.srgb(),
    perceptual_space=OKLab(),
    spatial=(SpatialLevel(), SpatialLevel(scale=0.7), SpatialLevel(), SpatialLevel()),
)
```

The same class also holds tuned weights, and `best.json` is a `HoopoeConfig` with every weight filled in.
If your template already has weights, tuning evaluates them first and searches from there.
Leave `temporal` empty while you tune the spatial weights, since temporal levels are added afterwards (see [Tuning temporal weights](#tuning-temporal-weights)).

## Tuning for your pipeline

The weights of HoOPOE are designed to be tuned for a specific domain.
To tune them, write an objective that runs your whole pipeline with a candidate configuration and returns the renders it produced, along with their references.
Each trial is therefore one full run of your pipeline.
The objective must have this signature:

```python
def objective(
    config: HoopoeConfig,  # The candidate configuration; build the loss with Hoopoe(config, layout=...).
    extra: dict[str, float],  # This trial's values of your extra hyperparameters, by name.
    device: torch.device | None,  # The device to run on, or None when tune runs without devices.
) -> tuple[torch.Tensor, torch.Tensor]:  # (renders, references)
    ...
```

HoOPOE uses zeroth order optimization techniques for parameter search, so preserving a gradient is not necessary.
Both tensors must follow the axis order you pass to `tune` as `layout`, such as `"BCHW"`.
Their values must be in the template's input space (e.g. SRGB).

The references your objective returns should remain constant across calls.
These references can be thought of as the tuning process's training dataset.
You should choose a diverse and representative set of references that represent what your pipeline will actually render in production.
Otherwise, the tuned weights might overfit the statistics of the tuning content.

`tune` searches over the chromatic spatial weights for a given configuration.
The input and output color spaces are fixed.
Each trial, it runs your objective function with a candidate weight configuration for HoOPOE, and scores the returned renders against their reference with CVVDP.
New HoOPOE weight configurations are tested based on CVVDP score history.

We strongly recommend tuning your pipeline's other hyperparameters (e.g. learning rate, step decay) in the same optimization loop as HoOPOE weights.
List them in `extra` with a `FloatRange` object, which allows you to define the extra hyperparameter's search space.
To run trials in parallel, you can pass multiple GPUs in list form to `devices`.
Each device will run one job (we're implicitly assuming that your workload runs on a single GPU here, sorry if this doesn't quite work for your pipeline!).

After every trial, the tuner saves its state in `directory`, along with the best configuration so far in `best.json`.
Calling `tune` again on the same directory resumes the study.
The best values of your extra hyperparameters are saved in the configuration's metadata.

```python
from hoopoe import HoopoeConfig

best = HoopoeConfig.load("study/best.json")
lr = best.metadata["extra"]["lr"]
```

### CVVDP display setup

The tuner scores renders with [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP).
ColorVideoVDP predicts the quality of a render as it would be perceived on a specific display, from a particular viewing distance, under specified ambient lighting conditions.
The tuned weights are therefore specific to that display, so define the display your renders will be shown on.
The `standard_fhd` preset is a reasonable starting point.
`standard_fhd` assumes a 24-inch 1920 × 1080 monitor, viewed from 60 cm, with a peak luminance of 200 cd/m².
For video, also pass the frame rate as `fps`.

```python
from hoopoe import CVVDP, tune

metric = CVVDP(display="standard_fhd", fps=240)
tune(objective, template, n_trials=200, directory="study", metric=metric)
```

ColorVideoVDP ships with [other presets](https://github.com/gfxdisp/ColorVideoVDP/blob/main/pycvvdp/vvdp_data/display_models.json).
To describe your own display, write a JSON file whose name starts with `display_models` and pass it through `config_paths`.

```json
{
  "lab_monitor": {
    "name": "27-inch 4K monitor in a dim lab",
    "resolution": [3840, 2160],
    "diagonal_size_inches": 27,
    "viewing_distance_meters": 0.7,
    "max_luminance": 300,
    "contrast": 1000,
    "E_ambient": 50,
    "k_refl": 0.005
  }
}
```

```python
metric = CVVDP(display="lab_monitor", config_paths=("display_models_lab.json",))
```

| Field | Meaning |
|---|---|
| `name` | A description of the display. Cosmetic. |
| `resolution` | Width and height in pixels. |
| `diagonal_size_inches` | Size of the screen (diagonal). |
| `viewing_distance_meters` | Distance from the eye to the screen. |
| `max_luminance` | Luminance of the display's white, in units of cd/m². |
| `contrast` | Ratio of white to black luminance. Give `min_luminance` in cd/m² instead to set the black level directly. |
| `E_ambient` | Light falling on the screen, in lux. |
| `k_refl` | Fraction of ambient light the screen reflects. |

### Tuning temporal weights

HoOPOE is tuned for video in two stages.
First, we tune the spatial weights on still images as above.
Then, we choose temporal weights through tournament selection via a 2-IFC desktop app.
We will add this app in another repository soon and provide a link here.
For now, `write_temporal_candidates` writes one folder per candidate weighting, each holding a `hoopoe.json`.
Note that this step is 100% optional if you aren't working with video data!

```python
from hoopoe import Hoopoe, HoopoeConfig, write_temporal_candidates

tuned = HoopoeConfig.load("study/best.json")  # the tuned spatial weights
folders = write_temporal_candidates("candidates", tuned, n=50, levels=3)
for folder in folders:
    loss_fn = Hoopoe.load(folder / "hoopoe.json", layout="BTCHW")
    # Train with loss_fn and save the video into folder.
```

### Tuning tips

Some advice for the tuning process:
* I recommend spatially decomposing 4-6 times.
  We used 4 in the paper, but have seen benefits up to 6.
  Your mileage may vary depending on how many pixels per degree your setup has.
* I recommend OKLab or CIELAB as the perceptual space of choice.
* Expect to need a minimum of 200 trials to get a good fit.
  The greater the number of spatial layers you add, the more trials you'll need to get a good HoOPOE weight configuration.

## Using the tuned loss

`Hoopoe` is an ordinary `torch.nn.Module`, so you can use it like any other PyTorch loss.
Load it from the configuration that tuning produced.

```python
import torch
from hoopoe import Hoopoe

loss_fn = Hoopoe.load("study/best.json", layout="BCHW")

target = torch.rand(4, 3, 128, 128)
image = torch.full_like(target, 0.5, requires_grad=True)
optimizer = torch.optim.Adam([image], lr=1e-2)
for step in range(200):
    optimizer.zero_grad()
    loss_fn(image, target).backward()
    optimizer.step()
```

### Input layout

The `layout` string names the axes of your tensors, one letter per axis.
`C` (color channel), `H` (pixel height), and `W` (pixel width) are required.
`T` (time) marks frame number for video data, and is omitted for images.
Any other letter is a batch axis, and a leading `...` stands for any number of batch axes.
The `reduction` argument works similarly to `nn.MSELoss`.

The reference may have size 1 along any axis, and it then broadcasts.
A still image can therefore serve as the reference for every frame of a video.

```python
loss_fn = Hoopoe.load("candidates/c000/hoopoe.json", layout="BTHWC", reduction="none")
video = torch.rand(2, 8, 64, 64, 3)
still = torch.rand(2, 1, 64, 64, 3)
print(loss_fn(video, still))
```

## Writing video data

`write_video` saves frames as lossless 8-bit H.264.
If this codec is too clunky, feel free to bring your own video writer.

```python
import torch
from hoopoe import LinearRGB, write_video

frames = torch.rand(8, 3, 128, 128)  # (T, C, H, W), linear light
write_video(frames, "clip.mp4", fps=240, color_space=LinearRGB.srgb())
```
