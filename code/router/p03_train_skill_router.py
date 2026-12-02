from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors


def normalize_text(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9&+\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_terms(text: str) -> list[str]:
    text = str(text or "")
    if not text.strip():
        return []
    parts = re.split(r"[|,;/]+", text)
    return [normalize_text(x) for x in parts if normalize_text(x)]


def skill_columns(df: pd.DataFrame) -> list[str]:
    cols = sorted(
        [str(c) for c in df.columns if re.fullmatch(r"skill_\d+", str(c))],
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    if not cols:
        raise ValueError("No skill_* columns found")
    return cols


def metadata_blob(row: pd.Series) -> str:
    cols = [
        "C_general_intent", "R_hard_constraints", "R_soft_constraints",
        "I_instrumentation", "U_residual_instruction", "caption", "genre", "mood",
        "key", "time_signature", "tempo_word", "duration_word",
    ]
    return normalize_text(" ".join(str(row.get(c, "") or "") for c in cols if c in row.index))


def term_coverage_score(blob: str, terms: list[str]) -> float:
    if not terms:
        return 1.0
    blob = normalize_text(blob)
    hits = sum(1 for term in terms if term and term in blob)
    return hits / max(len(terms), 1)


def build_postfilter_terms(args: argparse.Namespace) -> dict[str, list[str]]:
    return {
        "hard": split_terms(getattr(args, "required_hard", "")),
        "instrument": split_terms(getattr(args, "required_instrument", "")),
        "soft": split_terms(getattr(args, "required_soft", "")),
        "residual": split_terms(getattr(args, "residual_query", "")),
    }


def postfilter_scores(neighbor_rows: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, list[str], list[str]]:
    terms = build_postfilter_terms(args)
    hard_weight = float(getattr(args, "hard_weight", 2.0))
    instrument_weight = float(getattr(args, "instrument_weight", 2.0))
    soft_weight = float(getattr(args, "soft_weight", 1.0))
    residual_weight = float(getattr(args, "residual_weight", 1.0))
    min_hard = float(getattr(args, "min_hard_match", 1.0))
    min_inst = float(getattr(args, "min_instrument_match", 1.0))
    denom = max(hard_weight + instrument_weight + soft_weight + residual_weight, 1e-8)

    scores: list[float] = []
    blobs: list[str] = []
    failures: list[str] = []
    for _, row in neighbor_rows.iterrows():
        blob = metadata_blob(row)
        blobs.append(blob)
        hard_score = term_coverage_score(blob, terms["hard"])
        inst_score = term_coverage_score(blob, terms["instrument"])
        soft_score = term_coverage_score(blob, terms["soft"])
        residual_score = term_coverage_score(blob, terms["residual"])
        score = (hard_weight * hard_score + instrument_weight * inst_score + soft_weight * soft_score + residual_weight * residual_score) / denom
        fail = []
        if terms["hard"] and hard_score < min_hard:
            fail.append("hard")
        if terms["instrument"] and inst_score < min_inst:
            fail.append("instrument")
        failures.append("|".join(fail))
        scores.append(score)
    return np.asarray(scores, dtype=np.float32), blobs, failures


def build_condition_text(row: pd.Series, text_col: str, include_i: bool = False, include_u: bool = False) -> str:
    parts = [str(row.get(text_col, "") or "")]
    if include_i and "I_instrumentation" in row:
        inst = str(row.get("I_instrumentation", "") or "")
        if inst:
            parts.append("instrumentation " + inst.replace("|", " "))
    if include_u and "U_residual_instruction" in row:
        u = str(row.get("U_residual_instruction", "") or "")
        if u:
            parts.append(u)
    return normalize_text(" ".join(parts))


def encode_texts_fit(texts: list[str], args: argparse.Namespace, out_dir: Path) -> tuple[np.ndarray, dict[str, Any], Any]:
    if args.condition_encoder == "tfidf":
        vectorizer = TfidfVectorizer(max_features=args.max_text_features, ngram_range=(1, 2), min_df=args.min_df)
        x = vectorizer.fit_transform(texts).astype(np.float32).toarray()
        joblib.dump(vectorizer, out_dir / "tfidf_vectorizer.joblib")
        config = {"condition_encoder": "tfidf", "cond_dim": int(x.shape[1])}
        (out_dir / "condition_encoder_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return x, config, vectorizer

    if args.condition_encoder == "sentence-transformer":
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            raise RuntimeError("Install sentence-transformers first: pip install sentence-transformers") from e
        model = SentenceTransformer(args.sentence_model, device=args.embed_device or args.device)
        x = model.encode(
            texts,
            batch_size=args.embed_batch_size,
            show_progress_bar=True,
            normalize_embeddings=bool(args.normalize_text_embeddings),
        ).astype(np.float32)
        config = {
            "condition_encoder": "sentence-transformer",
            "sentence_model": args.sentence_model,
            "normalize_text_embeddings": bool(args.normalize_text_embeddings),
            "cond_dim": int(x.shape[1]),
        }
        (out_dir / "condition_encoder_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return x, config, None

    raise ValueError(f"Unknown condition encoder: {args.condition_encoder}")


def encode_texts_transform(texts: list[str], router_dir: Path, device: str = "cuda", batch_size: int = 512) -> np.ndarray:
    config_path = router_dir / "condition_encoder_config.json"
    if not config_path.exists():
        # Backward compatibility with old TF-IDF checkpoints.
        vectorizer = joblib.load(router_dir / "tfidf_vectorizer.joblib")
        return vectorizer.transform(texts).astype(np.float32).toarray()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["condition_encoder"] == "tfidf":
        vectorizer = joblib.load(router_dir / "tfidf_vectorizer.joblib")
        return vectorizer.transform(texts).astype(np.float32).toarray()
    if config["condition_encoder"] == "sentence-transformer":
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            raise RuntimeError("Install sentence-transformers first: pip install sentence-transformers") from e
        model = SentenceTransformer(config["sentence_model"], device=device)
        return model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=bool(config.get("normalize_text_embeddings", True)),
        ).astype(np.float32)
    raise ValueError(f"Unknown encoder config: {config}")


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
        return emb


class SkillDenoiser(nn.Module):
    def __init__(self, skill_dim: int, cond_dim: int, hidden_dim: int = 512, time_dim: int = 128):
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.net = nn.Sequential(
            nn.Linear(skill_dim + hidden_dim + time_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, skill_dim),
        )
    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = self.cond_proj(cond)
        te = self.time_emb(t)
        return self.net(torch.cat([x_t, c, te], dim=-1))


class DiffusionSchedule:
    def __init__(self, timesteps: int, beta_start: float, beta_end: float, device: torch.device):
        self.timesteps = int(timesteps)
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alpha_bars = alpha_bars

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bars[t].unsqueeze(1)
        return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise


def make_split(df: pd.DataFrame, val_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if val_size <= 0:
        return df.reset_index(drop=True), df.iloc[:0].copy()
    train_df, val_df = train_test_split(df, test_size=val_size, random_state=seed, shuffle=True)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def load_table_for_training(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(Path(args.table).resolve())
    skills = skill_columns(df)
    df[skills] = df[skills].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=skills).copy()
    if args.text_col not in df.columns:
        raise ValueError(f"Missing text column: {args.text_col}")
    return df.reset_index(drop=True), skills


def train_epoch_loss(model: SkillDenoiser, loader: DataLoader, sched: DiffusionSchedule, timesteps: int, device: torch.device, opt: torch.optim.Optimizer | None) -> dict[str, float]:
    if opt is None:
        model.eval()
    else:
        model.train()
    losses: list[float] = []
    den_losses: list[float] = []
    for cond, x0 in loader:
        cond = cond.to(device)
        x0 = x0.to(device)
        b = x0.shape[0]
        t = torch.randint(0, timesteps, (b,), device=device)
        noise = torch.randn_like(x0)
        x_t = sched.q_sample(x0, t, noise)
        with torch.set_grad_enabled(opt is not None):
            pred = model(x_t, t, cond)
            den_loss = torch.mean((pred - noise) ** 2)
            loss = den_loss
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        losses.append(float(loss.detach().cpu()))
        den_losses.append(float(den_loss.detach().cpu()))
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "denoise_loss": float(np.mean(den_losses)) if den_losses else 0.0,
    }


@torch.no_grad()
def sample_ddim(model: SkillDenoiser, cond: torch.Tensor, n: int, skill_dim: int, schedule: DiffusionSchedule, sample_steps: int, eta: float) -> torch.Tensor:
    device = cond.device
    x = torch.randn(n, skill_dim, device=device)
    cond = cond.repeat(n, 1)
    times = torch.linspace(schedule.timesteps - 1, 0, sample_steps, device=device).long()
    for idx, t_val in enumerate(times):
        t = torch.full((n,), int(t_val.item()), device=device, dtype=torch.long)
        eps = model(x, t, cond)
        ab_t = schedule.alpha_bars[t].unsqueeze(1)
        x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
        if idx == len(times) - 1:
            x = x0
        else:
            t_prev_val = int(times[idx + 1].item())
            ab_prev = schedule.alpha_bars[torch.full((n,), t_prev_val, device=device, dtype=torch.long)].unsqueeze(1)
            if eta > 0:
                noise = torch.randn_like(x)
                x = torch.sqrt(ab_prev) * x0 + torch.sqrt(1.0 - ab_prev) * (eta * noise + (1.0 - eta) * eps)
            else:
                x = torch.sqrt(ab_prev) * x0 + torch.sqrt(1.0 - ab_prev) * eps
    return x


def greedy_diverse_select(x: np.ndarray, match_scores: np.ndarray, k: int, diversity_weight: float, seed: int, prior: np.ndarray | None = None) -> list[int]:
    if len(x) == 0:
        return []
    k = min(k, len(x))
    rng = np.random.default_rng(seed)
    score = match_scores + rng.random(len(x)) * 1e-8
    prior_dist = None
    if prior is not None and len(prior):
        prior_dist = pairwise_distances(x, prior, metric="euclidean").min(axis=1)
        scale = max(float(np.percentile(prior_dist, 95)), 1e-8)
        score += diversity_weight * np.clip(prior_dist / scale, 0.0, 1.0)
    selected = [int(np.argmax(score))]
    min_dist = pairwise_distances(x, x[selected], metric="euclidean").ravel()
    if prior_dist is not None:
        min_dist = np.minimum(min_dist, prior_dist)
    norm = np.percentile(min_dist, 95)
    norm = norm if norm > 1e-8 else 1.0
    while len(selected) < k:
        div = np.clip(min_dist / norm, 0.0, 1.0)
        score = match_scores + diversity_weight * div
        score[selected] = -np.inf
        idx = int(np.argmax(score))
        selected.append(idx)
        min_dist = np.minimum(min_dist, pairwise_distances(x, x[[idx]], metric="euclidean").ravel())
    return selected


def pairwise_mean_min(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return 0.0, 0.0
    d = pairwise_distances(x, metric="euclidean")
    tri = d[np.triu_indices_from(d, k=1)]
    return float(np.mean(tri)), float(np.min(tri))


def human_nn_stats(pool_x: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(pool_x)
    d = nn.kneighbors(pool_x, return_distance=True)[0][:, 1]
    return d, {
        "human_to_human_nn_dist_mean": float(np.mean(d)),
        "human_to_human_nn_dist_p50": float(np.quantile(d, 0.50)),
        "human_to_human_nn_dist_p90": float(np.quantile(d, 0.90)),
    }


def evaluate_generation(model: SkillDenoiser, val_df: pd.DataFrame, pool_df: pd.DataFrame, skills: list[str], skill_mean: np.ndarray, skill_std: np.ndarray, sched: DiffusionSchedule, args: argparse.Namespace, device: torch.device, epoch: int | None = None, router_dir: Path | None = None) -> dict[str, Any]:
    if val_df.empty:
        return {}
    rng = np.random.default_rng(int(args.seed) + (0 if epoch is None else int(epoch)))
    sample_n = min(int(args.eval_prompts), len(val_df))
    eval_rows = val_df.iloc[rng.choice(len(val_df), size=sample_n, replace=False)].reset_index(drop=True)
    pool_x = pool_df[skills].to_numpy(dtype=np.float32)
    human_nn_d, hstats = human_nn_stats(pool_x)
    threshold = float(np.quantile(human_nn_d, float(args.eval_nn_quantile)))
    nn1 = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(pool_x)

    gen_nn_all: list[float] = []
    validity_count = 0
    total_count = 0
    selected_pairwise_means: list[float] = []
    selected_pairwise_mins: list[float] = []
    exact_hits: list[float] = []
    selected_rows: list[int] = []

    texts = [build_condition_text(row, args.text_col, args.include_i, args.include_u) for _, row in eval_rows.iterrows()]
    if router_dir is None:
        raise ValueError("router_dir is required for condition encoding during eval")
    cond_all_np = encode_texts_transform(texts, router_dir, device=str(device), batch_size=int(getattr(args, "embed_batch_size", 512)))

    for idx_row, (_, row) in enumerate(eval_rows.iterrows()):
        cond = torch.from_numpy(cond_all_np[idx_row:idx_row + 1]).to(device)
        gen_scaled = sample_ddim(model, cond, int(args.eval_candidates), len(skills), sched, int(args.eval_sample_steps), float(args.eta))
        gen_scaled_np = gen_scaled.detach().cpu().numpy().astype(np.float32)
        gen = gen_scaled_np * skill_std.reshape(1, -1) + skill_mean.reshape(1, -1)
        d, idx = nn1.kneighbors(gen, return_distance=True)
        d = d.ravel()
        idx = idx.ravel()
        gen_nn_all.extend(d.tolist())
        validity_count += int(np.sum(d <= threshold))
        total_count += int(len(d))
        neighbor = pool_df.iloc[idx].reset_index(drop=True)
        if "C_general_intent" in row.index and "C_general_intent" in neighbor.columns:
            target_intent = str(row.get("C_general_intent", ""))
            exact_hits.append(float(np.mean(neighbor["C_general_intent"].astype(str).to_numpy() == target_intent)))
        density = -d
        if density.max() > density.min():
            match = (density - density.min()) / (density.max() - density.min())
        else:
            match = np.ones_like(density)
        selected_idx = greedy_diverse_select(gen, match.astype(np.float32), int(args.eval_k), float(args.diversity_weight), int(args.seed))
        sel = gen[selected_idx]
        m, mi = pairwise_mean_min(sel)
        selected_pairwise_means.append(m)
        selected_pairwise_mins.append(mi)
        selected_rows.append(len(selected_idx))

    return {
        "epoch": None if epoch is None else int(epoch),
        "eval_prompts": int(sample_n),
        "eval_candidates_per_prompt": int(args.eval_candidates),
        "eval_k": int(args.eval_k),
        "gen_to_human_nn_dist_mean": float(np.mean(gen_nn_all)) if gen_nn_all else 0.0,
        "gen_to_human_nn_dist_p50": float(np.quantile(gen_nn_all, 0.50)) if gen_nn_all else 0.0,
        "gen_to_human_nn_dist_p90": float(np.quantile(gen_nn_all, 0.90)) if gen_nn_all else 0.0,
        **hstats,
        "validity_ratio_at_human_q": float(validity_count / max(total_count, 1)),
        "selected_pairwise_dist_mean": float(np.mean(selected_pairwise_means)) if selected_pairwise_means else 0.0,
        "selected_pairwise_dist_min": float(np.mean(selected_pairwise_mins)) if selected_pairwise_mins else 0.0,
        "nearest_intent_exact_hit_rate": float(np.mean(exact_hits)) if exact_hits else 0.0,
        "selected_rows_mean": float(np.mean(selected_rows)) if selected_rows else 0.0,
        "eval_nn_quantile": float(args.eval_nn_quantile),
    }


def train(args: argparse.Namespace) -> None:
    table_path = Path(args.table).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    df, skills = load_table_for_training(args)
    train_df, val_df = make_split(df, args.val_size, args.seed)
    train_texts = [build_condition_text(row, args.text_col, args.include_i, args.include_u) for _, row in train_df.iterrows()]
    val_texts = [build_condition_text(row, args.text_col, args.include_i, args.include_u) for _, row in val_df.iterrows()]

    train_cond_x, cond_config, _ = encode_texts_fit(train_texts, args, out_dir)
    val_cond_x = encode_texts_transform(val_texts, out_dir, device=args.embed_device or args.device, batch_size=args.embed_batch_size) if len(val_df) else np.zeros((0, train_cond_x.shape[1]), dtype=np.float32)

    train_skill_raw = train_df[skills].to_numpy(dtype=np.float32)
    skill_mean = train_skill_raw.mean(axis=0, keepdims=True)
    skill_std = train_skill_raw.std(axis=0, keepdims=True)
    skill_std[skill_std < 1e-6] = 1.0
    train_skill_scaled = (train_skill_raw - skill_mean) / skill_std
    val_skill_raw = val_df[skills].to_numpy(dtype=np.float32) if len(val_df) else np.zeros((0, len(skills)), dtype=np.float32)
    val_skill_scaled = (val_skill_raw - skill_mean) / skill_std if len(val_df) else val_skill_raw

    train_ds = TensorDataset(torch.from_numpy(train_cond_x), torch.from_numpy(train_skill_scaled))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = None
    if len(val_df):
        val_ds = TensorDataset(torch.from_numpy(val_cond_x), torch.from_numpy(val_skill_scaled))
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = SkillDenoiser(
        skill_dim=len(skills),
        cond_dim=train_cond_x.shape[1],
        hidden_dim=args.hidden_dim,
        time_dim=args.time_dim,
    ).to(device)
    sched = DiffusionSchedule(args.timesteps, args.beta_start, args.beta_end, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state = None
    eval_jsonl = out_dir / "eval_history.jsonl"
    if eval_jsonl.exists():
        eval_jsonl.unlink()

    for epoch in range(1, args.epochs + 1):
        train_stats = train_epoch_loss(model, train_loader, sched, args.timesteps, device, opt)
        val_stats = None
        if val_loader is not None:
            val_stats = train_epoch_loss(model, val_loader, sched, args.timesteps, device, None)
            monitor = val_stats["denoise_loss"]
            if monitor < best_val:
                best_val = monitor
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        item = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_denoise_loss": train_stats["denoise_loss"],
            "val_loss": val_stats["loss"] if val_stats else None,
            "val_denoise_loss": val_stats["denoise_loss"] if val_stats else None,
        }
        history.append(item)
        do_log = epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs
        do_eval = args.eval_every > 0 and len(val_df) and (epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs)
        if do_log:
            print(json.dumps(item))
        if do_eval:
            model.eval()
            eval_report = evaluate_generation(
                model=model,
                val_df=val_df,
                pool_df=train_df,
                skills=skills,
                skill_mean=skill_mean.squeeze(0),
                skill_std=skill_std.squeeze(0),
                sched=sched,
                args=args,
                device=device,
                epoch=epoch,
                router_dir=out_dir,
            )
            eval_report.update(item)
            with eval_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(eval_report, ensure_ascii=False) + "\n")
            print(json.dumps({"eval": eval_report}, ensure_ascii=False))

    if best_state is not None and args.save_best:
        model.load_state_dict(best_state)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "skill_dim": len(skills),
            "cond_dim": train_cond_x.shape[1],
            "hidden_dim": args.hidden_dim,
            "time_dim": args.time_dim,
            "timesteps": args.timesteps,
            "beta_start": args.beta_start,
            "beta_end": args.beta_end,
            "skill_cols": skills,
            "skill_mean": skill_mean.squeeze(0),
            "skill_std": skill_std.squeeze(0),
            "condition_config": cond_config,
            "args": vars(args),
            "best_val_monitor": best_val if best_val < float("inf") else None,
        },
        out_dir / "diffusion_skill_router.pt",
    )

    pool_cols = [
        c for c in [
            "row_id", "location", "C_general_intent", "R_hard_constraints",
            "R_soft_constraints", "I_instrumentation", "U_residual_instruction", "caption",
            "genre", "mood", "key", "time_signature", "tempo_word", "duration_word",
        ] if c in df.columns
    ] + skills
    train_df[pool_cols].to_csv(out_dir / "human_skill_pool.csv", index=False)
    val_df[pool_cols].to_csv(out_dir / "validation_skill_pool.csv", index=False)

    report = {
        "table": str(table_path),
        "rows_total": int(len(df)),
        "rows_train": int(len(train_df)),
        "rows_val": int(len(val_df)),
        "val_size": float(args.val_size),
        "skill_dim": int(len(skills)),
        "cond_dim": int(train_cond_x.shape[1]),
        "condition_encoder": args.condition_encoder,
        "text_col": args.text_col,
        "include_i": bool(args.include_i),
        "include_u": bool(args.include_u),
        "best_val_monitor": best_val if best_val < float("inf") else None,
        "outputs": {
            "model": str(out_dir / "diffusion_skill_router.pt"),
            "condition_encoder_config": str(out_dir / "condition_encoder_config.json"),
            "pool": str(out_dir / "human_skill_pool.csv"),
            "validation_pool": str(out_dir / "validation_skill_pool.csv"),
            "eval_history": str(eval_jsonl),
        },
        "history": history,
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


def load_router(router_dir: Path, device: torch.device) -> tuple[dict[str, Any], SkillDenoiser, DiffusionSchedule]:
    ckpt = torch.load(router_dir / "diffusion_skill_router.pt", map_location="cpu", weights_only=False)
    model = SkillDenoiser(
        skill_dim=int(ckpt["skill_dim"]),
        cond_dim=int(ckpt["cond_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        time_dim=int(ckpt["time_dim"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    sched = DiffusionSchedule(int(ckpt["timesteps"]), float(ckpt["beta_start"]), float(ckpt["beta_end"]), device)
    return ckpt, model, sched


def sample(args: argparse.Namespace) -> None:
    router_dir = Path(args.router_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt, model, sched = load_router(router_dir, device)
    skills = list(ckpt["skill_cols"])
    skill_mean = np.asarray(ckpt["skill_mean"], dtype=np.float32)
    skill_std = np.asarray(ckpt["skill_std"], dtype=np.float32)

    prompt = normalize_text(args.prompt)
    cond_np = encode_texts_transform([prompt], router_dir, device=args.embed_device or args.device, batch_size=args.embed_batch_size)
    cond = torch.from_numpy(cond_np).to(device)
    gen_scaled = sample_ddim(model, cond, args.n_candidates, len(skills), sched, args.sample_steps, args.eta)
    gen_scaled_np = gen_scaled.detach().cpu().numpy().astype(np.float32)
    generated = gen_scaled_np * skill_std.reshape(1, -1) + skill_mean.reshape(1, -1)

    pool_path = Path(args.pool) if args.pool else router_dir / "human_skill_pool.csv"
    pool = pd.read_csv(pool_path)
    pool[skills] = pool[skills].apply(pd.to_numeric, errors="coerce")
    pool = pool.dropna(subset=skills).copy()
    pool_x = pool[skills].to_numpy(dtype=np.float32)
    nn2 = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(pool_x)
    train_nn_d = nn2.kneighbors(pool_x, return_distance=True)[0][:, 1]
    threshold = float(np.quantile(train_nn_d, args.nn_quantile)) if args.nn_threshold <= 0 else float(args.nn_threshold)
    nn1 = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(pool_x)
    cand_nn_d, cand_nn_idx = nn1.kneighbors(generated, return_distance=True)
    cand_nn_d = cand_nn_d.ravel()
    cand_nn_idx = cand_nn_idx.ravel()

    neighbor_rows_all = pool.iloc[cand_nn_idx].reset_index(drop=True)
    post_scores_all, _, post_fail_all = postfilter_scores(neighbor_rows_all, args)

    keep = cand_nn_d <= threshold
    if args.enable_postfilter:
        keep = keep & np.asarray([not reason for reason in post_fail_all], dtype=bool)
    if keep.sum() < args.k:
        density_tmp = -cand_nn_d
        density_tmp = (density_tmp - density_tmp.min()) / (density_tmp.max() - density_tmp.min()) if density_tmp.max() > density_tmp.min() else np.ones_like(density_tmp)
        combined_tmp = args.validity_weight * density_tmp + args.postfilter_weight * post_scores_all
        order = np.argsort(-combined_tmp)[: max(args.k, min(args.n_candidates, args.k * 2))]
    else:
        order = np.where(keep)[0]

    candidates = generated[order]
    candidate_scaled = gen_scaled_np[order]
    candidate_nn = cand_nn_d[order]
    candidate_nn_idx = cand_nn_idx[order]
    candidate_post = post_scores_all[order]
    candidate_fail = [post_fail_all[i] for i in order]

    density = -candidate_nn
    density = (density - density.min()) / (density.max() - density.min()) if density.max() > density.min() else np.ones_like(density)
    match = args.validity_weight * density + args.postfilter_weight * candidate_post
    match = (match - match.min()) / (match.max() - match.min()) if match.max() > match.min() else np.ones_like(match)
    prior = None
    if args.prior_skills:
        prior = np.asarray(json.loads(Path(args.prior_skills).read_text(encoding="utf-8")), dtype=np.float32)
        if prior.ndim != 2 or prior.shape[1] != len(skills) or not np.isfinite(prior).all():
            raise ValueError("Prior skills must be a JSON array of finite router skill vectors")
    selected_local = greedy_diverse_select(candidates, match.astype(np.float32), args.k, args.diversity_weight, args.seed, prior)
    selected = candidates[selected_local]
    selected_nn = candidate_nn[selected_local]
    selected_nn_idx = candidate_nn_idx[selected_local]
    selected_post = candidate_post[selected_local]
    selected_fail = [candidate_fail[i] for i in selected_local]
    selected_match = match[selected_local]
    pair_mean, pair_min = pairwise_mean_min(selected)

    rows: list[dict[str, Any]] = []
    for rank, (vec, m, d, pscore, fail, nn_idx) in enumerate(zip(selected, selected_match, selected_nn, selected_post, selected_fail, selected_nn_idx), start=1):
        nn_row = pool.iloc[int(nn_idx)]
        row = {
            "selection_rank": rank,
            "selection_match_score": float(m),
            "selection_postfilter_score": float(pscore),
            "selection_filter_failure": str(fail),
            "selection_nn_distance_to_human_pool": float(d),
            "selection_prompt": args.prompt,
            "selection_source": "diffusion_generated_postfiltered" if args.enable_postfilter else "diffusion_generated",
            "row_id": f"generated_{rank:04d}",
            "C_general_intent": args.prompt,
            "nearest_human_row_id": str(nn_row.get("row_id", "")),
            "nearest_human_C_general_intent": str(nn_row.get("C_general_intent", "")),
            "nearest_human_R_hard_constraints": str(nn_row.get("R_hard_constraints", "")),
            "nearest_human_R_soft_constraints": str(nn_row.get("R_soft_constraints", "")),
            "nearest_human_I_instrumentation": str(nn_row.get("I_instrumentation", "")),
            "nearest_human_U_residual_instruction": str(nn_row.get("U_residual_instruction", "")),
        }
        row.update({c: float(v) for c, v in zip(skills, vec)})
        rows.append(row)
    out = pd.DataFrame(rows)
    safe = re.sub(r"[^a-z0-9_\-]+", "_", normalize_text(args.prompt))[:80] or "prompt"
    out_csv = out_dir / f"generated_skills_{safe}_k{args.k}.csv"
    out.to_csv(out_csv, index=False)
    report = {
        "router_dir": str(router_dir),
        "prompt": args.prompt,
        "n_candidates": int(args.n_candidates),
        "kept_after_filter": int(len(candidates)),
        "k": int(args.k),
        "nn_threshold": float(threshold),
        "selected_nn_distance_mean": float(np.mean(selected_nn)) if len(selected_nn) else 0.0,
        "selected_pairwise_skill_distance_mean": float(pair_mean),
        "selected_pairwise_skill_distance_min": float(pair_min),
        "selected_postfilter_score_mean": float(np.mean(selected_post)) if len(selected_post) else 0.0,
        "output": str(out_csv),
    }
    (out_dir / f"sample_report_{safe}_k{args.k}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    show_cols = [
        "selection_rank", "selection_match_score",
        "selection_postfilter_score", "selection_nn_distance_to_human_pool", "nearest_human_C_general_intent", "nearest_human_I_instrumentation",
    ]
    show_cols = [c for c in show_cols if c in out.columns]
    print(out[show_cols].to_string(index=False))


def eval_mode(args: argparse.Namespace) -> None:
    router_dir = Path(args.router_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else router_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt, model, sched = load_router(router_dir, device)
    skills = list(ckpt["skill_cols"])
    skill_mean = np.asarray(ckpt["skill_mean"], dtype=np.float32)
    skill_std = np.asarray(ckpt["skill_std"], dtype=np.float32)
    val_path = Path(args.table) if args.table else router_dir / "validation_skill_pool.csv"
    pool_path = Path(args.pool) if args.pool else router_dir / "human_skill_pool.csv"
    val_df = pd.read_csv(val_path)
    pool_df = pd.read_csv(pool_path)
    val_df[skills] = val_df[skills].apply(pd.to_numeric, errors="coerce")
    pool_df[skills] = pool_df[skills].apply(pd.to_numeric, errors="coerce")
    val_df = val_df.dropna(subset=skills).copy()
    pool_df = pool_df.dropna(subset=skills).copy()
    if args.max_eval_rows and len(val_df) > args.max_eval_rows:
        val_df = val_df.sample(n=args.max_eval_rows, random_state=args.seed).reset_index(drop=True)
    stored = argparse.Namespace(**ckpt.get("args", {}))
    for k, v in vars(args).items():
        setattr(stored, k, v)
    stored.text_col = getattr(stored, "text_col", "C_general_intent")
    stored.include_i = bool(getattr(stored, "include_i", False))
    stored.include_u = bool(getattr(stored, "include_u", False))
    report = evaluate_generation(model, val_df, pool_df, skills, skill_mean, skill_std, sched, stored, device, epoch=None, router_dir=router_dir)
    out_json = out_dir / "eval_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out_json}")


def add_train_args(tr: argparse.ArgumentParser) -> None:
    tr.add_argument("--table", default="outputs/p02_prompt_skill_table/prompt_skill_table.csv")
    tr.add_argument("--out-dir", default="outputs/p07b_diffusion_skill_router")
    tr.add_argument("--text-col", default="C_general_intent")
    tr.add_argument("--include-i", action="store_true")
    tr.add_argument("--include-u", action="store_true")
    tr.add_argument("--condition-encoder", choices=["tfidf", "sentence-transformer"], default="sentence-transformer")
    tr.add_argument("--sentence-model", default="sentence-transformers/all-MiniLM-L6-v2")
    tr.add_argument("--normalize-text-embeddings", action="store_true", default=True)
    tr.add_argument("--embed-batch-size", type=int, default=1024)
    tr.add_argument("--embed-device", default="")
    tr.add_argument("--max-text-features", type=int, default=4096)
    tr.add_argument("--min-df", type=int, default=2)
    tr.add_argument("--hidden-dim", type=int, default=512)
    tr.add_argument("--time-dim", type=int, default=128)
    tr.add_argument("--timesteps", type=int, default=1000)
    tr.add_argument("--beta-start", type=float, default=1e-4)
    tr.add_argument("--beta-end", type=float, default=2e-2)
    tr.add_argument("--epochs", type=int, default=50)
    tr.add_argument("--batch-size", type=int, default=512)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--weight-decay", type=float, default=1e-5)
    tr.add_argument("--val-size", type=float, default=0.1)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--log-every", type=int, default=5)
    tr.add_argument("--eval-every", type=int, default=5)
    tr.add_argument("--eval-prompts", type=int, default=64)
    tr.add_argument("--eval-candidates", type=int, default=64)
    tr.add_argument("--eval-k", type=int, default=10)
    tr.add_argument("--eval-sample-steps", type=int, default=30)
    tr.add_argument("--eval-nn-quantile", type=float, default=0.95)
    tr.add_argument("--eta", type=float, default=0.0)
    tr.add_argument("--diversity-weight", type=float, default=0.7)
    tr.add_argument("--save-best", action="store_true")


def add_sample_filter_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--enable-postfilter", action="store_true")
    sp.add_argument("--required-hard", default="")
    sp.add_argument("--required-instrument", default="")
    sp.add_argument("--required-soft", default="")
    sp.add_argument("--residual-query", default="")
    sp.add_argument("--min-hard-match", type=float, default=1.0)
    sp.add_argument("--min-instrument-match", type=float, default=1.0)
    sp.add_argument("--hard-weight", type=float, default=2.0)
    sp.add_argument("--instrument-weight", type=float, default=2.0)
    sp.add_argument("--soft-weight", type=float, default=1.0)
    sp.add_argument("--residual-weight", type=float, default=1.0)
    sp.add_argument("--validity-weight", type=float, default=1.0)
    sp.add_argument("--postfilter-weight", type=float, default=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generative conditional diffusion router for 64-d compositional skill vectors A.")
    sub = parser.add_subparsers(dest="mode", required=True)

    tr = sub.add_parser("train")
    add_train_args(tr)
    tr.set_defaults(func=train)

    sp = sub.add_parser("sample")
    sp.add_argument("--router-dir", default="outputs/p07b_diffusion_skill_router")
    sp.add_argument("--out-dir", default="outputs/p07b_generated_skill_selection")
    sp.add_argument("--prompt", required=True)
    sp.add_argument("--prior-skills", default="", help="JSON vectors retained in earlier interpretation rounds.")
    sp.add_argument("--pool", default="")
    sp.add_argument("--n-candidates", type=int, default=256)
    sp.add_argument("--k", type=int, default=20)
    sp.add_argument("--sample-steps", type=int, default=50)
    sp.add_argument("--eta", type=float, default=0.0)
    sp.add_argument("--nn-quantile", type=float, default=0.95)
    sp.add_argument("--nn-threshold", type=float, default=-1.0)
    sp.add_argument("--diversity-weight", type=float, default=0.7)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--device", default="cuda")
    sp.add_argument("--embed-device", default="")
    sp.add_argument("--embed-batch-size", type=int, default=512)
    add_sample_filter_args(sp)
    sp.set_defaults(func=sample)

    ev = sub.add_parser("eval")
    ev.add_argument("--router-dir", default="outputs/p07b_diffusion_skill_router")
    ev.add_argument("--table", default="")
    ev.add_argument("--pool", default="")
    ev.add_argument("--out-dir", default="")
    ev.add_argument("--max-eval-rows", type=int, default=0)
    ev.add_argument("--eval-prompts", type=int, default=100)
    ev.add_argument("--eval-candidates", type=int, default=128)
    ev.add_argument("--eval-k", type=int, default=20)
    ev.add_argument("--eval-sample-steps", type=int, default=50)
    ev.add_argument("--eval-nn-quantile", type=float, default=0.95)
    ev.add_argument("--eta", type=float, default=0.0)
    ev.add_argument("--diversity-weight", type=float, default=0.7)
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--device", default="cuda")
    ev.add_argument("--embed-device", default="")
    ev.add_argument("--embed-batch-size", type=int, default=512)
    ev.set_defaults(func=eval_mode)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
