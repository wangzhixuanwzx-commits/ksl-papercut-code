# Input-side control for papercut generation: code and tables

Code and data tables for the paper *Digital preservation and symbol-driven generation of Ku Shulan's color-pasted papercutting* (npj Heritage Science, under revision).

The paper controls generation from the input side, without changing the models:

- **Outline thickening.** The same colour boundaries are drawn as a thin (2 px) and a thick (6 px) outline.
- **Layered prompts.** Prompts are built by fixed rules from symbol entries that each cite their source: subject, style sentence, symbol layer (visible features) and meaning layer (folk meaning), with a mismatched control.

This repository holds the code for these two steps, for generation with off-the-shelf models and their ControlNets, and for the two structural metrics (edge F1 and region closure).

## What is here

| File | What it does |
|---|---|
| `ksl/outline.py` | Extracts the thin and thick outlines from a flat-colour image |
| `ksl/prompts.py` | Builds the prompts L0–L3 and LX from a table of sourced entries |
| `ksl/metrics.py` | Edge precision, recall and F1, and region closure, against the input outline |
| `run_demo.py` | Runs the three steps above on a toy image. CPU only, no model download |
| `score.py` | Scores one generated image against its outline |
| `generate.py` | SDXL or SD 1.5 with ControlNet, with the settings of the paper |
| `generate_qwen.py` | Qwen-Image with ControlNet-Union, with the settings of the paper |
| `examples/` | A toy image and a placeholder entry table for the demo |
| `tables/` | The data tables that the paper refers to (see below) |

## Quick start

```bash
pip install -r requirements.txt
python run_demo.py
```

The demo writes the two outlines and the prompts to `outputs/` and prints the metrics of a self-check.

Generation needs a CUDA GPU and the packages in `requirements-gpu.txt`:

```bash
python generate.py sdxl outputs/toy_flower_thick.png "A paper cutting of a flower with a stem and two leaves, Ku Shulan pasted-paper style, flat bright paper colours, black paper outlines."
python score.py outputs/toy_flower_thick_sdxl_seed0.png outputs/toy_flower_thin.png
```

For Qwen-Image, encode the prompt first and then generate (see the top of `generate_qwen.py`).

All scripts were run for this release. On one design of the paper, with its prompt and seed, `generate.py` (SDXL and SD 1.5) and `generate_qwen.py` (with `QWEN_GGUF` set to the Q4_K_M file) reproduced the images of the paper pixel for pixel (one NVIDIA H100 20 GB slice; diffusers 0.32.2 for SDXL and SD 1.5, diffusers 0.41.0 for Qwen-Image).

## Using your own material

1. Prepare a flat-colour image of one element (clear boundaries, each region filled with one colour).
2. Write an entry table in the format of `examples/example_entries.csv`. The columns are explained at the top of `ksl/prompts.py`. Give every entry its source.
3. Call `ksl.outline.extract` and `ksl.prompts.build` as in `run_demo.py`.

## Tables

The tables that the paper refers to are in `tables/`. They are CSV files in UTF-8; column names and some cell contents are in Chinese, and the prompt phrases are in English.

| File | Content | Rows |
|---|---|---|
| `tables/design_subjects_and_motifs.csv` | Subject description and motif names of every design, with the catalog passage they rest on | 48 |
| `tables/prompts_all_designs.csv` | All prompts of the prompt experiment (L0-L3, LX) and of the window-flower and border designs (S) | 128 |
| `tables/prompt_experiment_entries_and_sources.csv` | Symbol-layer and meaning-layer entries of the 24 designs of the prompt experiment, with sources | 24 |
| `tables/meaning_entries.csv` | The 124 meaning-layer entries, with source and source excerpt | 124 |
| `tables/excluded_entries_with_reasons.csv` | The 23 entries left out of the prompts, each with the reason | 23 |
| `tables/paired_comparisons_automatic_metrics.csv` | Paired comparisons of the automatic metrics for every configuration | 125 |
| `tables/training_and_generation_time.csv` | Training and generation time of each configuration | 6 |
| `tables/recoloring_within_region_color_difference.csv` | Color difference inside the color regions of the recolored images | 7 |
| `tables/song_artwork_index.csv` | Index linking 77 songs to the works they accompany: song title, source book, number of lines, linked works and the captions of the works (title, size in cm, year). Song texts, notes and commentary are not included | 77 |

## Data

Apart from these tables, no data from the study is included. The toy image and the entries in `examples/` were made for this repository; they are placeholders and are not part of the dataset or the lexicon of the paper.

The original images come from published catalogues and cannot be redistributed. The recoloured elements, outlines, pattern-symbol images, the full lexicon of symbol entries, the texts of the songs and the generated images derive from Ku Shulan's works and are not public. They are available from the corresponding author of the paper on reasonable request, for non-commercial research.

## Licence

Code: MIT License (`LICENSE`). Tables in `tables/`: CC BY-NC 4.0; keep the source information of the entries when reusing them.

## Citation

Please cite the paper once it is published. Citation details will be added here.
