# The Compositional Thinker

Implementation of the AAAI 2027 paper **Can Machines Ideate? Modeling Artistic Ideation in Symbolic Music Generation** (Hu, Liu, Zhang, and Chen). This repository contains the MIDI-LLM implementation for training and text-to-MIDI inference.

Run the commands from the project root on Linux with Python 3.10 and BF16-capable CUDA GPUs. Install a CUDA-enabled PyTorch build and `python -m pip install -r requirements.txt`.

## 1. Data preprocessing

Download MidiCaps, put its training metadata at `data/train.json` (one JSON object per line), and extract the original MIDI files under `data/midicaps/`. Each metadata `location` must resolve relative to `data/midicaps/`. Do not include the held-out test pieces in training.

```bash
python code/preprocessing/p01a_extract_human_piece_features.py --jsonl data/train.json --midi-root data/midicaps --out-dir work/pieces
python code/preprocessing/p01b_extract_human_segment_features.py --jsonl data/train.json --midi-root data/midicaps --out-dir work/segments
python code/preprocessing/p01c_human_feature_merge.py --stage1-dir work/pieces --segment-dir work/segments --exclude-meta-features --out-dir work/features
```

This produces `work/features/path_feature_matrix.csv` (the paper's 159 MIDI descriptors in their original order) and `path_feature_ids.csv` (piece IDs aligned with the matrix). The merge keeps constant columns and fails if a required feature is missing; see `code/preprocessing/feature_schema_159.json`.

## 2. Training

**Sparse autoencoder.** Train a 64D representation from the descriptor matrix. The output includes `skill_vectors.csv`, `skill_autoencoder.pt`, and `skill_feature_scaler.joblib`.

```bash
python code/autoencoder/p02a_train_skill_basis.py --matrix work/features/path_feature_matrix.csv --ids work/features/path_feature_ids.csv --latent-dim 64 --hidden-dim 256 --sparsity-lambda 0.01 --out-dir models/autoencoder
```

**Conditional diffusion router.** Pair MidiCaps mood/genre-derived intents with the encoded skills, then train the router and save its TF-IDF encoder and skill memory.

```bash
python code/preprocessing/p02b_build_prompt_skill_table.py --jsonl data/train.json --skill-vectors models/autoencoder/skill_vectors.csv --out-dir work/table
python code/router/p03_train_skill_router.py train --table work/table/prompt_skill_table.csv --text-col C_general_intent --condition-encoder tfidf --min-df 2 --hidden-dim 512 --timesteps 500 --epochs 150 --eval-every 0 --out-dir models/router
```

**Skill-conditioned MIDI-LLM.** Prepare text/MIDI token sequences paired with skills, then train the LoRA adapter and skill modulator. This recipe uses two GPUs and keeps a 12,550-step learning-rate schedule while stopping at step 7,000.

```bash
python code/preprocessing/p04a_prepare_midillm_skill_sft_data.py --table work/table/prompt_skill_table.csv --midi-root data/midicaps --text-mode c --max-midi-tokens 2048 --excerpt-mode multi --write-split --out-dir work/sft
torchrun --standalone --nproc_per_node=2 code/generator/p04b_train_midillm_skill_lora.py --train-jsonl work/sft/train.valid.jsonl --out-dir models/generator --modulate-last-n-layers 4 --batch-size 1 --grad-accum 16 --bf16 --max-steps 12550 --stop-after-step 7000 --save-steps 500 --eval-every 0
```

## 3. Inference

You can skip training when using the matching pretrained artifacts. They are not included in the Git repository. Set `MODEL_ROOT` to the directory containing these three subdirectories:

```text
<MODEL_ROOT>/
  autoencoder/                       # skill_autoencoder.pt, skill_feature_scaler.joblib
  router/                            # diffusion_skill_router.pt, condition_encoder_config.json,
                                     # tfidf_vectorizer.joblib, human_skill_pool.csv
  generator/                         # skill_adapter_config.json, skill_modulator.pt,
                                     # lora_model/adapter_config.json and adapter weights
```

The autoencoder is used to construct the skill space during training and is not needed to generate MIDI with an existing router. The `slseanwu/MIDI-LLM_Llama-3.2-1B` base model is loaded separately. Use compatible dependencies and only trusted checkpoint files.

```bash
MODEL_ROOT=models
GENERATOR_DIR="$MODEL_ROOT/generator"
printf '%s\n' 'Compose a happy piece for a spring morning.' > prompt.txt
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=code/generator python code/inference/p05_generate_midillm_skill_lora.py --prompts-file prompt.txt --router-script code/router/p03_train_skill_router.py --router-dir "$MODEL_ROOT/router" --checkpoint "$GENERATOR_DIR" --skills-per-prompt 20 --temperature 0.6 --max-new-tokens 1536 --out-dir generated/morning
```

If you followed Section 2 instead, set `GENERATOR_DIR="$MODEL_ROOT/generator/checkpoint-7000"`. For a quick smoke run, change `--skills-per-prompt` to `2` and check that both rows in `generated/morning/generated_manifest.csv` have `status=ok` and both MIDI files exist.

Use a fresh output directory. The program samples candidate skills for each prompt, selects a diverse set, and writes the selected skill vectors, MIDI files, and a generation manifest. To enable the server implementation's optional repetition-triggered switching, pass `--enable-skill-switching` and configure `--switch-interval`, `--switch-window-tokens`, and `--switch-repetition-threshold`.

The recovered server implementation conditions the router on the original prompt and does not include the separate frozen-LLM interpretation call described in the paper. The example is a generation recipe, not a verified reproduction of the paper's experimental settings.

## Citation

```bibtex
@inproceedings{hu2027compositional,
  title     = {Can Machines Ideate? Modeling Artistic Ideation in Symbolic Music Generation},
  author    = {Hu, Zhejing and Liu, Yan and Zhang, Zhi and Chen, Gong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
