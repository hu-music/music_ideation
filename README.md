# The Compositional Thinker

Implementation of the AAAI 2027 paper **Can Machines Ideate? Modeling Artistic Ideation in Symbolic Music Generation** (Hu, Liu, Zhang, and Chen). This repository contains the MIDI-LLM implementation for training and text-to-MIDI inference.

Run the commands from the project root on Linux with Python 3.10 and BF16-capable CUDA GPUs. Install a CUDA-enabled PyTorch build and `python -m pip install -r requirements.txt`.

## 1. Data preprocessing

Download MidiCaps, put its training metadata at `data/train.json` (one JSON object per line), and extract the original MIDI files under `data/midicaps/`. Each metadata `location` must resolve relative to `data/midicaps/`.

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

Download the [pretrained models](https://drive.google.com/drive/folders/1vj4QcBe4_cUku3PUkVlKGYyPhM-Yv0PZ?usp=sharing) and place `router/` and `generator/` under `models/`. The MIDI-LLM base model is loaded separately.

**Direct routing (no API key):**

```bash
printf '%s\n' 'Compose a happy piece for a spring morning.' > prompt.txt
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=code/generator python code/inference/p05_generate_midillm_skill_lora.py --prompts-file prompt.txt --router-script code/router/p03_train_skill_router.py --router-dir models/router --checkpoint models/generator --skills-per-prompt 20 --temperature 0.6 --max-new-tokens 1536 --out-dir generated/morning
```

MIDI files are written to `generated/morning/`. For weights trained in Section 2, use `--checkpoint models/generator/checkpoint-7000`.

**With DeepSeek conceptual interpretation:** Enter your DeepSeek API key when prompted. This mode sends the prompt to DeepSeek and saves the interpretations alongside the generated MIDI files.

```bash
read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY; printf '\n'; export DEEPSEEK_API_KEY
printf '%s\n' 'Compose a happy piece for a spring morning.' > prompt.txt
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=code/generator python code/inference/p05_generate_midillm_skill_lora.py --prompts-file prompt.txt --router-script code/router/p03_train_skill_router.py --router-dir models/router --checkpoint models/generator --skills-per-prompt 20 --temperature 0.6 --max-new-tokens 1536 --out-dir "generated/morning_deepseek_$(date +%Y%m%d_%H%M%S)" --enable-conceptual-interpretation
```

## Citation

```bibtex
@inproceedings{hu2027compositional,
  title     = {Can Machines Ideate? Modeling Artistic Ideation in Symbolic Music Generation},
  author    = {Hu, Zhejing and Liu, Yan and Zhang, Zhi and Chen, Gong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
