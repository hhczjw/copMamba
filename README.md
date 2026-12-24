# COP-Mamba

**A coupled state space model with polarity-preserving intensity calibration for multimodal sentiment analysis**

[Setup](#setup) · [Training and evaluation](#training-and-evaluation) · [Data preparation](#data-preparation) · [Code layout](#code-layout) · [Attribution](#attribution)

COP-Mamba predicts a continuous sentiment score from text, audio and facial features on CMU-MOSI and CMU-MOSEI. The LMVD transfer uses audio and video to predict a binary label. The following components describe the sentiment model.

|Component|Role|Implementation|
|---|---|---|
|**C**ross-modal fusion|Each target stream controls the readout and dynamics. Two other streams supply keys and values with learned, time-dependent weights.|[Fusion](cop_mamba/models/cross_modal.py), [gated residuals](cop_mamba/models/gcmn_fusion.py)|
|**O**rdinal supervision|Six soft signed thresholds, ranking within each polarity, and absolute intensity targets complement the regression loss.|[Objective](cop_mamba/training/objective.py)|
|**P**olarity-preserving calibration|A bounded positive multiplier changes the magnitude of the prediction while keeping the sign and zero fixed.|[Magnitude head](cop_mamba/models/magnitude.py)|

```mermaid
flowchart LR
    T[RoBERTa] --> I[Independent bidirectional encoders]
    A[Data2Vec · 50 windows] --> I
    V[OpenFace · 50 frames] --> I
    I --> F[Cross-modal Mamba-3 · MOSI × 2 · MOSEI × 1 or 2]
    F --> P[Mean pooling per stream]
    P --> C[Context and current clip · shared fusion layers]
    C --> H[Normalized joint features]
    H --> B[Base score]
    H --> M[Positive multiplier]
    B --> M
    M --> S[Calibrated score]
    S -. training .-> L[Regression + ordinal + ranking + magnitude]
```

Bidirectional scans operate **within** each modality. Cross-modal cells use the Mamba-3 SISO scan. For the context pass, the previous and current clip are fed to the same fusion layers in that order. See [the network](cop_mamba/models/network.py). The [LMVD transfer](cop_mamba/models/lmvd.py) uses bidirectional Mamba-3 encoders and pairwise audio/visual interaction. Its positive multiplier acts on the binary logit margin, and supervision uses label-smoothed cross-entropy.

## Mamba-3 source

- [MOSI and MOSEI cross-modal cell](cop_mamba/models/cross_modal.py) and [LMVD pairwise cell](cop_mamba/models/pairwise.py) call the [Mamba-3 SISO scan](third_party/mamba/mamba_ssm/ops/triton/mamba3/mamba3_siso_combined.py) directly.
- [BiMamba3](third_party/mamba/mamba_ssm/modules/bimamba3.py) implements the bidirectional LMVD encoder. The [base Mamba3 class](third_party/mamba/mamba_ssm/modules/mamba3.py) is included for comparison. [Forward](third_party/mamba/mamba_ssm/ops/triton/mamba3/mamba3_siso_fwd.py) and [backward](third_party/mamba/mamba_ssm/ops/triton/mamba3/mamba3_siso_bwd.py) kernels are in the same Triton package.

## Setup

The reference environment uses Linux x86-64, Python 3.10, PyTorch 2.9.0 with CUDA 12.8 and an NVIDIA GPU. Install the matching CUDA toolkit, including nvcc, for the extension build. Set CUDA_HOME to that toolkit. From the repository root run

```bash
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install ninja packaging setuptools wheel einops==0.8.2
python -m pip install --no-build-isolation -r requirements.txt
(cd third_party/mamba && MAX_JOBS=2 python setup.py build_ext --inplace)
python -m unittest discover -s tests -v
```

For a GPU-less build host, set TORCH_CUDA_ARCH_LIST explicitly to your target, e.g. 8.6 for RTX 3090. The vendored Python scan code provides the Vim-style bidirectional path. Start a fresh process if you previously imported another mamba_ssm. MOSI and MOSEI need RoBERTa-large and the BERT tokenizer. LMVD uses no text encoder. Their revisions are pinned in [the built-in presets](cop_mamba/presets.py).

To check that the LMVD model can be built without loading any data, run `python -m cop_mamba check --dataset lmvd`. The sentiment models also need the text assets. The optional [extraction dependencies](scripts/requirements.txt) are only needed when rebuilding features from media.

## Training and evaluation

Prepare the [input files](#data-preparation) from your own authorized data. Run commands from the project root, with one visible GPU and a new output folder for each run. The repository contains source code only. You will need to obtain pretrained models separately or use a local cache.

The [four presets](cop_mamba/presets.py) include model dimensions and training parameters. For MOSI and MOSEI the text encoder uses a learning rate of 1e-5. The LMVD model uses 128 time steps per window, 64 hidden channels and a state size of 32.

|Dataset|Preset|Encoder × fusion layers|Learning rate|Dropout|Batch|Checkpoint|
|---|---|---:|---:|---:|---:|---|
|CMU-MOSI|`mosi`|1 × 2|4e-4|0.6|4|Acc2|
|CMU-MOSEI|`mosei`|1 × 1|1e-4|0.4|4|Acc2|
|CMU-MOSEI|`mosei_1x2_mae`|1 × 2|1e-4|0.6|4|MAE|
|LMVD|`lmvd`|2 × 1|4e-5|0.2|8|Avg|

MOSI and MOSEI report binary accuracy (Acc2) and support-weighted F1 under both conventions.

|Convention|Included clips|Positive decision for both prediction and label|JSON fields|
|---|---|---|---|
|Non0|Exclude clips with a true label of zero|Score > 0|`Acc2_non0`, `F1_non0`|
|Has0|All clips, including zero labels|Score ≥ 0|`Acc2_has0`, `F1_has0`|

The original `Acc2` and `F1` fields refer to Non0. Validation Acc2 continues to use Non0 for checkpoint selection. Both conventions use the same predictions. The test counts are 656 Non0 and 686 Has0 for MOSI, and 3,634 Non0 and 4,659 Has0 for MOSEI. Accuracy and F1 are fractions in JSON and percentages in summaries. A missing Has0 value in older runs appears as a dash in Markdown or a blank CSV cell.

Acc7, MAE and Pearson correlation use all clips. LMVD reports video-level accuracy and positive-class F1. Avg is the arithmetic mean of accuracy, precision, recall and F1.

### Reproduce a dataset

Each command trains seeds 42, 1111 and 2024 sequentially, evaluates the selected weights, and prints the final row for that dataset.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_three_seeds.sh mosi data outputs/mosi
CUDA_VISIBLE_DEVICES=0 bash scripts/run_three_seeds.sh mosei data/mosei outputs/mosei
CUDA_VISIBLE_DEVICES=0 bash scripts/run_three_seeds.sh lmvd data/lmvd outputs/lmvd
```

To train the two-layer MOSEI configuration and display its validation-MAE selection, use a separate run directory and read the MAE row of the full summary.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_three_seeds.sh mosei data/mosei outputs/mosei_1x2 mosei_1x2_mae
python scripts/summarize.py outputs/mosei_1x2 --all-rules
```

### Train or evaluate one seed

```bash
export CUDA_VISIBLE_DEVICES=0
python -m cop_mamba train --dataset mosi  --seed 42 --data-dir data       --output outputs/mosi42
python -m cop_mamba train --dataset mosei --seed 42 --data-dir data/mosei --output outputs/mosei42
python -m cop_mamba train --dataset lmvd  --seed 42 --data-dir data/lmvd  --output outputs/lmvd42

python -m cop_mamba evaluate --dataset mosi --seed 42 --data-dir data \
    --checkpoint outputs/mosi42/best_Acc2.pt --output outputs/test_mosi42
python -m cop_mamba evaluate --dataset mosei --seed 42 --data-dir data/mosei \
    --checkpoint outputs/mosei42/best_Acc2.pt --output outputs/test_mosei42
python -m cop_mamba evaluate --dataset lmvd --seed 42 --data-dir data/lmvd \
    --checkpoint outputs/lmvd42/best_avg.pt --output outputs/test_lmvd42
```

The `check` command builds the model on CPU and optionally loads a checkpoint strictly. For example, run `python -m cop_mamba check --dataset lmvd --checkpoint outputs/lmvd42/best_avg.pt`. Use `--config` with a preset name or the path to a JSON file with the same fields as a preset. Use the same configuration and seed at evaluation. Older LMVD weights use the key `state_dict` and sentiment weights use `model`. Both are supported.

### Selection and recovery

- **MOSI and MOSEI** save validation Acc2, Acc7 and MAE weights. Accuracy ties prefer the lower validation MAE, then the earlier epoch. MAE ties favor the earlier epoch. Early stopping monitors validation MAE with patience 30. Validation Acc2 determines the MOSI and one-layer MOSEI results. The two-layer MOSEI result uses validation MAE.
- **MOSEI** evaluates the test split after validation each epoch. It stores AdamW moments on the GPU and keeps two generations of recovery state every 500 updates. Use a local filesystem supporting hard links with ample free space. The [safety checks](cop_mamba/training/mosei_safety.py) cover single-chunk reverse decay, wider LayerNorm arithmetic, same-batch retries before the optimizer update, and FP64 scan and gradient recovery. The checkpoint includes RNG states, both loader generators, sample-order digest, optimizer and scheduler.
- **LMVD** runs 120 epochs with BF16 autocast, AdamW and a cosine schedule. At each epoch it evaluates validation and test videos. It keeps the first maximum of validation Avg, accuracy, precision, recall and F1 separately. The main result uses `best_avg.pt`. A secondary sensitivity evaluation excludes cross-split duplicate feature pairs.
- To resume an interrupted MOSEI or LMVD run, repeat the corresponding training command with `--resume` and the original output folder. Keep the data and order unchanged. MOSEI needs at least one saved rolling state. LMVD restores the last complete epoch from `last.pt`. The release resumes its own training states. Earlier research checkpoints are supported for weight loading only.
- For new runs, `python scripts/summarize.py outputs/mosei` reads the completed evaluations, checks the three seeds and configurations, and prints the primary metrics. The optional `--all-rules` exposes auxiliary selections. Identical seeds and input order do not guarantee bitwise identical GPU training.

### MOSI ablations

The [control runner](scripts/run_mosi_controls.py) covers five changes, each over seeds 42, 1111 and 2024. E4 uses the current clip as its own context. E5 permutes context within each source video. E6 routes keys and values independently. E7 uses a single learned gain. E8 fixes the gain at one during training and fits a correction on validation predictions.

```bash
python scripts/run_mosi_controls.py --data-dir data --output outputs/controls --dry-run
```

Remove `--dry-run` to start training. These paired runs check the three MOSI files against the [reference SHA-256 values](cop_mamba/training/controls.py). Separately rebuilt feature files may differ. Standard training accepts the input formats below without requiring a hash match.

Run `python scripts/run_mosi_controls.py --summary --output outputs/controls` to export completed validation epochs in `validation_by_epoch.csv`, final test scores in `test_by_seed.csv` and three-seed means and sample standard deviations in `summary.csv`. The E8 rows distinguish the original predictions (`E8_raw`) from the validation-fitted adjustment (`E8`).

## Data preparation

[CMU-MOSI](#cmu-mosi) · [CMU-MOSEI](#cmu-mosei) · [LMVD](#lmvd)

### CMU-MOSI

Use the training, validation and test splits from your own authorized copy of CMU-MOSI. Place the following files in `data/`, or point `--data-dir` at a directory with **one** copy of each. Only load pickle files from a trusted source.

|File|Per-split dictionary keys|Expected arrays|
|---|---|---|
|unaligned_50.pkl|id, text_bert, regression_labels|N IDs, N × 3 × 50, N labels|
|mosi_audio_fullspan50.pkl|audio_ids, audio|N IDs, N × 50 × 768|
|split_vision_openface3.pkl|vision_ids, vision|N IDs, N × 50 × 18|

All files contain the keys `train`, `valid` and `test`. The reference sizes are 1,284, 229 and 686. External streams are reordered by normalized clip IDs. The text cache stores BERT token IDs, masks and segment IDs. The model decodes the IDs with the uncased BERT tokenizer and retokenizes with RoBERTa. When explicit context arrays are absent, the previous item in the original split provides context, with the first item repeated at position zero. Shuffling happens after this step.

#### Preparing external features

Skip this section if using existing feature caches. For raw inputs use one 16 kHz WAV and one video per utterance with paths of the form `<root>/<video_id>/<clip_id>.wav` and `<root>/<video_id>/<clip_id>.mp4`. Install the optional dependencies in an extraction environment that has PyTorch and Transformers. Obtain the OpenFace 3 detector and multitask model files separately. Use the files named `Alignment_RetinaFace.pth` and `MTL_backbone.pth`.

```bash
python -m pip install -r scripts/requirements.txt
python scripts/prepare_audio.py --mosi data/unaligned_50.pkl --wav data/wav \
  --output data/mosi_audio_fullspan50.pkl
python scripts/prepare_vision.py --mosi data/unaligned_50.pkl --video-dir data/video \
  --weights weights/openface --output data/split_vision_openface3.pkl
```

- Audio uses Data2Vec Audio Base. Each utterance retains the valid part of its six-second prefix. For a longer waveform the remaining encoder frames are taken from the full clip. The resulting valid sequence is integrated over 50 equal time windows with fractional edge weights. To reuse a historical six-second prefix cache, add `--prefix-cache data/mosi_audio_data2vec_full.pkl`. That cache must provide audio_ids and 299 × 768 frames per sample, saved by split.
- Vision uses 50 uniformly sampled frames. Features concatenate eight action unit outputs, two gaze values and eight emotion logits. A missing face reuses the previous feature, or zeros at the start. To split a precomputed dictionary keyed by clip ID, replace the video and weights options with `--features data/vision_openface3.pkl`.
- Raw media decoding and feature extraction may vary with library and model versions. No raw clips, dataset labels or model artifacts are published here.

### CMU-MOSEI

The final configuration reads a precomputed cache from `data/mosei`. The cache contains `index.json` mapping `train`, `valid`, `test` to ordered clip IDs, and the following NumPy files for each split. Each row corresponds to the same ID in all four files.

|File pattern|Shape|Type|
|---|---|---|
|`<split>_text.npy`|N × 3 × 50|float32|
|`<split>_audio.npy`|N × 50 × 768|float32|
|`<split>_vision.npy`|N × 50 × 18|float32|
|`<split>_labels.npy`|N|float32|

The official unaligned splits contain 16,326 training, 1,871 validation and 4,659 test clips. All clips remain in their original order before sampling, including clips with missing face detections. The binary metrics exclude zero labels, leaving 3,634 test clips. Each split supplies its own preceding context. The first entry uses itself. Cache files are memory-mapped.

To build this cache, use an authorized MOSEI split pickle with the same keys as the MOSI text file, the official `label.csv` with columns `mode,video_id,clip_id,label`, and audio and vision feature pickles in the formats above. Only open trusted pickle files. The following example assumes `data/raw_mosei` contains raw inputs and the target cache folder does not yet exist.

```bash
raw=data/raw_mosei
python scripts/prepare_audio.py --splits "$raw/unaligned_50-001.pkl" \
  --wav "$raw/wav" --output "$raw/audio.pkl"
python scripts/prepare_vision.py --splits "$raw/unaligned_50-001.pkl" \
  --video-dir "$raw/video" --weights weights --output "$raw/vision.pkl"
python scripts/prepare_mosei.py --splits "$raw/unaligned_50-001.pkl" \
  --labels "$raw/label.csv" --audio "$raw/audio.pkl" --vision "$raw/vision.pkl" \
  --output data/mosei
```

Skip the first two commands if the split feature pickles already exist. Audio processing can reuse archived 299-frame prefix arrays with `--prefix-dir <directory>`, using normalized clip IDs as filenames. The vision script expects `<video_id>/<clip_id>.mp4` or flat filenames of the form `<video_id>_<clip_id>.mp4`. OpenFace may also require `weights/mobilenetV1X0.25_pretrain.tar` for RetinaFace. If you have the archived cache, use it directly to avoid differences caused by media decoding and extractor versions.

### LMVD

Use the mapped audio/visual subset of 1,116 videos. The split contains 888 training, 122 validation and 106 test videos. Use an authorized mapping to preserve the exact subset, split and ordering. The code never infers IDs from sorted filenames. No subject-disjoint guarantee has been verified.

#### Existing features

Point `--data-dir` at a directory containing the prepared `manifest.json`. Alternatively prepare the directory with the following files.

|Path under `data/lmvd`|Contents|
|---|---|
|`labels.csv`|Original `index,label,fold` columns. Labels are 0 or 1, folds are train, valid or test. Keep leading zeros in IDs.|
|`index.csv`|Ordered rows of `index,audio_length,visual_length` for mapped videos only. Lengths exclude padding.|
|`audio/<index>.npy`|One 768-dimensional float32 vector per second.|
|`visual/<index>.npy`|One 18-dimensional float32 vector per second. Invalid frames are zero.|

```bash
python scripts/prepare_lmvd.py --data-dir data/lmvd --index data/lmvd/index.csv
```

The script computes feature statistics using only nonzero training frames. It retains the shorter of the two sequence lengths, so alignment is by a common prefix. Original labels and repeated feature pairs are preserved. The script computes exact feature hashes to identify cross-split duplicates. The reference sensitivity scores exclude three validation and two test videos. Full-split Avg determines checkpoint selection.

#### Optional extraction from videos

Use FFmpeg and FFprobe on the executable path and the optional [feature dependencies](scripts/requirements.txt). Supply a local Data2Vec Audio Base model directory readable by Transformers, and the OpenFace/RetinaFace files described under MOSI and MOSEI. Supply a CSV with `index,video,sidecar_wav` in the desired feature order, restricted to verified mappings. Media paths are relative to `--media`. A WAV sidecar is only used when a video has no audio stream.

```bash
python scripts/extract_lmvd.py --mapping data/raw_lmvd/mapping.csv \
  --media data/raw_lmvd --output data/lmvd_features --device cuda:0 \
  --audio-model weights/data2vec-audio-base --face-weights weights
# Place labels.csv in data/lmvd before converting the extracted features.
python scripts/prepare_lmvd.py --data-dir data/lmvd --index data/lmvd_features/manifest.json
```

Audio is decoded at 16 kHz, encoded in contiguous six-second chunks and aggregated by second. The face extractor samples one frame per second and records missing detections. The conversion step also accepts an existing extraction manifest with matching modality metadata and NPZ archives. Use one preparation route per output directory. For each training epoch, one crop per video is keyed by seed, epoch and ID. Validation and test use all windows including the shorter tail. Each window contributes in proportion to its number of valid time steps.

## Code layout

- [cop_mamba/presets.py](cop_mamba/presets.py) defines the four model and training presets.
- [cop_mamba/data](cop_mamba/data) implements ID alignment, preceding context, normalization and video windows.
- [cop_mamba/models](cop_mamba/models) contains the [sentiment](cop_mamba/models/network.py) and [LMVD](cop_mamba/models/lmvd.py) models.
- [cop_mamba/training](cop_mamba/training) contains objectives, optimizers, training, evaluation and checkpoint logic.
- [scripts](scripts) provides feature preparation, three-seed runs and summaries. [tests](tests) contains CPU protocol tests.
- [third_party/mamba](third_party/mamba) contains the scan sources and the bidirectional Mamba-3 module for LMVD.

## Attribution

- [Mamba](https://github.com/state-spaces/mamba) by Tri Dao, Albert Gu and contributors. The selected sources in [third_party/mamba](third_party/mamba) derive from the local fork based on revision `a14b1dff0454a3bc27d9eb31355dc01e4b2490ec`. The upstream authors and the full Apache License 2.0 for this subset appear below. The local bidirectional changes include the Vim-style branches of mamba_simple and the projection-free inner scan in selective_scan_interface. The release trims package exports and builds the scan extension separately. It includes the [Mamba3 reference module](third_party/mamba/mamba_ssm/modules/mamba3.py) and its [rotary helper](third_party/mamba/mamba_ssm/ops/triton/mamba3/mamba3_mimo_rotary_step.py). Optional TileLang MIMO and CuTe incremental decoding kernels are outside the three training configurations. The [cross-modal cell](cop_mamba/models/cross_modal.py) adapts the Mamba-3 projections and scan inputs.
- The bidirectional encoder follows the [Vision Mamba](https://github.com/hustvl/Vim) design. The global/local block and gated fusion draw on MSAmba and CAGMamba. COP-Mamba combines cross-modal coupling with ordinal supervision and magnitude correction.
- The local code expects separately obtained BERT and RoBERTa tokenizer assets, RoBERTa-large weights, and, for optional feature extraction, Data2Vec Audio Base and OpenFace 3. CMU-MOSI, CMU-MOSEI, LMVD and these models are not distributed in this repository.

- The [LMVD encoder](third_party/mamba/mamba_ssm/modules/bimamba3.py) and [pairwise cell](cop_mamba/models/pairwise.py) use the same Mamba-3 scan source. The LMVD split and common-prefix length convention follow the DepMamba data protocol. The multimodal features and model are specific to this study. Optional media extraction invokes FFmpeg and FFprobe from the local installation.

### Mamba source notices

The following upstream notices apply to the Mamba sources under `third_party/mamba`.

```text
Tri Dao, tri@tridao.me
Albert Gu, agu@andrew.cmu.edu
```

<details>
<summary>Apache License 2.0 for the Mamba source subset</summary>

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright 2023 Tri Dao, Albert Gu

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

</details>
