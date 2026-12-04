# OutOfSightOutOfPlace

### Out of Sight, Out of Place

**Colour Survives Occlusion in Video-Language Models, Location Does Not**

**Giulio Trovato, Cristian Sbrolli**  
Politecnico di Milano  
`giulio.trovato@mail.polimi.it`, `cristian.sbrolli@mail.polimi.it`

Accepted at the **AAAI-27 Workshop on Geometric and Spatial Reasoning in Vision-Language Models**.

[![GitHub](https://img.shields.io/badge/GitHub-OutOfSightOutOfPlace-181717?logo=github)](https://github.com/GiulioTrovato/OutOfSightOutOfPlace)
[![OpenReview](https://img.shields.io/badge/OpenReview-WNEbE83N47-8c1b13)](https://openreview.net/forum?id=WNEbE83N47)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-OutOfSightOutOfPlace-yellow)](https://huggingface.co/datasets/GiulioTrovato/OutOfSightOutOfPlace)
<!-- TODO(camera-ready): arXiv badge, paper PDF link -->

---

When an object is hidden, humans remember both **what** it looks like and **where** it is. Do video-language models (VLMs)?

In rendered scenes, a moving camera passes through a pose from which every object is hidden behind a grey block. While all objects are hidden, two of them **swap colours** or **swap places**. The hidden frames carry no information about the change, and every video has a **visible twin** in which the same change happens in plain view. Models choose which of two videos contains the change, asked **in both orders**, which separates a preference for one answer position from the content signal in the answer scores.

## Key findings

- **Colour survives occlusion.** Every Qwen3-VL model's scores point to the changed video in 98–100% of hidden colour swaps; Qwen3-VL-32B answers 94.2% of them correctly in both orders and matches humans in a single order (97.1% vs. 97.0%).
- **Location does not.** On hidden place swaps no VLM answers more than 32.5% correctly in both orders (chance 25%), although the larger models detect the same swaps in plain view (Qwen3-VL-32B: 93.3%) and humans detect hidden ones as reliably as colour swaps (98.0%).
- **A position bias hides a weak place signal.** Scores of four models still point to the changed video on 60–83% of hidden place swaps, but the preference for one answer position decides the answer. The bias does not shrink with scale.
- **The camera path matters for place, not colour.** A frozen self-supervised video model, V-JEPA 2, detects hidden place swaps only when the camera orbits the scene (76.7% orbit vs. 35.0% translation).

VLMs bind objects to their colour, not to a stable location in the scene when the viewpoint is moving.

## Benchmark

| | |
|---|---|
| Renderer | Blender, 512 × 512, 64 frames at 8 fps (8 s), lossless |
| Objects | 1–5 unit-size objects, distinct shapes (cube, sphere, cylinder, cone, pyramid) and colours (red, blue, green, yellow, purple, orange), one grey occluding block each |
| Camera paths | **orbit** (radius 10, ±45°) and **translation** (4–8 units sideways); both pass through the hiding pose at mid-video; all objects hidden in frames 30–33 |
| Worlds | W0 original · W1 colours swapped · W2 places swapped · W3 both; a video *h → f* shows world *h* in frames 0–31 and world *f* in frames 32–63 |
| Controls | hidden window replaced by the per-pixel mean of all four worlds (identical in all 16 videos of a scene); bounced light disabled so hidden objects leak no colour; every video rendered again **without blocks** |
| Size | 15 layouts × 2 paths × 2 block settings × 16 history/ending combinations = **960 videos** |

Each probed object is ≥ 50% visible in at least 8 frames before and 8 frames after the hiding, on both paths and in every world; visibility is re-measured with the renderer's object-index pass and released with the videos.

## Evaluation protocol

A prompt shows two videos (the still one and the changed one), each as its 64 frames, followed by a question such as *“In which video do the cube and the sphere swap colors? Answer Video 1 or Video 2.”* Each pair is asked in both orders. The answer is read from log-probabilities, with no sampling:

```
g   = log P("Video 1") − log P("Video 2")
g_A = b + s      (changed video first)
g_B = b − s      (changed video second)

b = (g_A + g_B) / 2     position bias
s = (g_A − g_B) / 2     content signal
```

| metric | definition | chance |
|---|---|---|
| **answer** | correct in both orders (s > \|b\|) | 25% |
| **score** | signal points to the changed video (s > 0) | 50% |
| **single** | correct in one order, averaged over both | 50% |

The paper's numbers are computed by `paper/scripts/`. A small standalone version of the metrics, with tests against the paper's significance thresholds, is in [`src/oosoop/metrics.py`](src/oosoop/metrics.py):

```python
from oosoop.metrics import summarize, above_chance_threshold

summarize([(g_a, g_b), ...])        # -> ConditionSummary(n, answer, score, single)
above_chance_threshold(24, 0.25)    # -> 11  (one-sided binomial, p < 0.05)
```

## Models

| family | checkpoints |
|---|---|
| Qwen3-VL | `Qwen3-VL-2B-Instruct`, `Qwen3-VL-8B-Instruct`, `Qwen3-VL-30B-A3B-Instruct`, `Qwen3-VL-32B-Instruct` |
| InternVL3.5 | `InternVL3_5-2B-HF`, `InternVL3_5-8B-HF`, `InternVL3_5-38B-HF` |
| V-JEPA 2 | ViT-L (0.3B), read out by surprise over the first 4 future tubelets after the change |

VLMs run in vLLM with bf16 weights and activations and an **fp32 output layer**: in bf16 the logits round to steps of 0.125 and produce exact ties between the two answers.

## Main results

Hidden (blocks on), pooled over 1–5 objects, 120 pairs per cell. **a** = answer, **s** = score.

| model | colours a | colours s | places a | places s |
|---|---:|---:|---:|---:|
| Qwen3-VL-2B | 41.7 | 99.2 | 1.7 | 42.5 |
| Qwen3-VL-8B | 50.8 | 97.5 | 0.8 | 68.3 |
| Qwen3-VL-30B-A3B | 82.5 | 100.0 | 27.5 | 78.3 |
| Qwen3-VL-32B | **94.2** | 100.0 | **32.5** | **83.3** |
| InternVL3.5-2B | 2.5 | 51.7 | 0.8 | 33.3 |
| InternVL3.5-8B | 18.3 | 87.5 | 1.7 | 46.7 |
| InternVL3.5-38B | 10.8 | 98.3 | 10.8 | 60.0 |
| _Humans (single order)_ | _97.0_ | | _98.0_ | |

See Table 1 of the paper for the visible control, the *both* and *any-change* questions, and single-order accuracy.

## Data

The 960 videos, their visibility records, the layouts, the prompts and the model scores are on Hugging Face:
**https://huggingface.co/datasets/GiulioTrovato/OutOfSightOutOfPlace** (CC BY 4.0).

## Code

This repository holds the scene generator, the renderer, the VLM and V-JEPA 2 evaluation, and the scripts that produce
the paper's figures and tables. All scripts run from the repository root and use paths relative to it. The `.slurm`
files are the job scripts we used on a Slurm cluster; each one shows the exact command and can be run with `bash` after
setting `SLURM_SUBMIT_DIR=$PWD` (and `SLURM_ARRAY_TASK_ID` for array jobs).

```
occlusion_memory_benchmark/memory_v2/code/   layouts, rendering, assembly, leak checks, VLM / V-JEPA 2 / human evaluation
occlusion_memory_benchmark/memory_v2/layouts_sizes_k5/   the 15 layouts used in the paper
occlusion_memory_benchmark/pilot_v1/          shared configuration (ffmpeg path)
orbit_translation_pilot/code/                 scene, geometry and pixel utilities used by the renderer
lib/                                          hidden-state evaluation helpers
paper/scripts/                                figures and tables of the paper
src/oosoop/metrics.py, tests/                 standalone reference for the bias / signal metrics and significance thresholds
```

### Setup

- Python 3.11+ with `pip install -r requirements.txt` (analysis, figures, V-JEPA 2).
- Blender 4.5 LTS at `.local/blender/blender` (rendering only).
- ffmpeg with libx264 at `.local/video/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2`, or edit `FFMPEG` in the
  scripts and `ffmpeg` in `occlusion_memory_benchmark/pilot_v1/config.json`.
- VLMs: a separate environment with vLLM (`occlusion_memory_benchmark/memory_v2/code/install_vllm.slurm`) and the
  checkpoints in `.local/models/vlm/<name>` (`download_vlms.slurm`): `Qwen/Qwen3-VL-{2B,8B,32B,30B-A3B}-Instruct`,
  `OpenGVLab/InternVL3_5-{2B,8B,38B}-HF`.
- V-JEPA 2: the official repository at `.local/vjepa2` and the ViT-L checkpoint at `.local/models/vitl.pt`.

### Reproduce the paper's results from the released data

```bash
git clone https://github.com/GiulioTrovato/OutOfSightOutOfPlace
cd OutOfSightOutOfPlace
pip install -r requirements.txt
hf download GiulioTrovato/OutOfSightOutOfPlace --repo-type dataset --exclude 'code/*' \
    --local-dir occlusion_memory_benchmark/memory_v2/dataset_sizes
python paper/scripts/make_result_tables.py   # appendix tables -> paper/tables/
python paper/scripts/make_figures.py         # figures and main tables -> paper/figures/, paper/tables/
```

### Regenerate the dataset

Code in `occlusion_memory_benchmark/memory_v2/code/`; the paper's dataset uses k = 1-5 objects and the layout types
`wide`, `close`, `in_line`.

1. **Layouts** (`layouts_sizes.py`): object, block and camera placement with the visibility constraints; the 15 layouts
   used in the paper are in `occlusion_memory_benchmark/memory_v2/layouts_sizes_k5/`.
2. **Render** (`render_layout.py` in Blender; `render_sizes.slurm`): one run per layout x camera path x world x block
   setting, 64 frames with RGB, object-ID masks and per-object reference silhouettes, and `record.json` with per-frame
   visibility:
   `sbatch --array=0-239 --export=ALL,SIZES="1 2 3 4 5",KINDS="wide close in_line",LAYOUT_DIR=occlusion_memory_benchmark/memory_v2/layouts_sizes_k5 render_sizes.slurm`
3. **Assemble** (`assemble_k2.py`; `assemble_sizes.slurm`): cuts each video from a history render (frames 0-31) and an
   ending render (frames 32-63), encodes it losslessly, and checks that the hidden frames are identical in all 16
   videos of a condition.
4. **Leak checks** (`leak_render.py`, `leak_analyze.py`, `sunpause_*.py`): the controls described in the appendix.

### Evaluate

- **VLMs** (`eval_vlm_vllm.py`, prompts and questions in `eval_vlm_k2.py`): two-video choice, both orders, scoring the
  log-probabilities of "Video 1" and "Video 2". Main set: `eval_vlm_vllm.slurm <model> pairs-vllm-<model>`; one-object
  wordings: `eval_vlm_vllm.slurm <model> k1places-vllm-<model> --k1-places`.
- **V-JEPA 2** (`eval_vjepa_k2.py --dataset sizes`): surprise of the changed against the still video with the same
  history.
- **Humans** (`human_eval_web_k2.py`): builds the browser experiment from the videos.
- **Analysis**: `paper/scripts/make_figures.py` and `make_result_tables.py` compute answers, scores, position bias and
  content signal from the runs.

## Citation

```bibtex
@inproceedings{trovato2027outofsight,
  title     = {Out of Sight, Out of Place: Colour Survives Occlusion in Video-Language Models, Location Does Not},
  author    = {Trovato, Giulio and Sbrolli, Cristian},
  booktitle = {AAAI-27 Workshop on Geometric and Spatial Reasoning in Vision-Language Models},
  year      = {2027},
  url       = {https://openreview.net/forum?id=WNEbE83N47},
  note      = {Code: https://github.com/GiulioTrovato/OutOfSightOutOfPlace}
}
```

## License

Code: [MIT](LICENSE). Data: CC BY 4.0.
