from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def reconstruction_metrics(x: np.ndarray, recon: np.ndarray) -> dict:
    err = recon - x
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    var = float(np.var(x))
    r2 = float(1.0 - mse / var) if var > 0 else 0.0
    feature_mse = np.mean(err**2, axis=0)
    return {
        "mse": mse,
        "mae": mae,
        "r2_variance_explained": r2,
        "feature_mse_mean": float(np.mean(feature_mse)),
        "feature_mse_p95": float(np.percentile(feature_mse, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a sparse autoencoder skill basis A=E(phi(Y)) from path features."
    )
    parser.add_argument("--matrix", default="outputs/p02_path_features_midi_only/path_feature_matrix.csv")
    parser.add_argument("--ids", default="outputs/p02_path_features_midi_only/path_feature_ids.csv")
    parser.add_argument("--out-dir", default="outputs/p02_skill_basis")
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--sparsity-lambda", type=float, default=1e-3)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    seed_everything(args.seed)
    matrix_path = Path(args.matrix).resolve()
    ids_path = Path(args.ids).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"matrix={matrix_path}")
    print(f"ids={ids_path}")
    print(f"out_dir={out_dir}")
    print(f"device={args.device}")

    x_df = pd.read_csv(matrix_path)
    ids = pd.read_csv(ids_path)
    if len(x_df) != len(ids):
        raise ValueError(f"matrix rows {len(x_df)} != ids rows {len(ids)}")

    feature_cols = list(x_df.columns)
    x_raw = x_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x_raw = x_raw.fillna(x_raw.median(numeric_only=True)).fillna(0.0).to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    x = scaler.fit_transform(x_raw).astype(np.float32)

    idx = np.arange(len(x))
    train_idx, val_idx = train_test_split(idx, test_size=args.val_size, random_state=args.seed)
    train_ds = TensorDataset(torch.from_numpy(x[train_idx]))
    val_tensor = torch.from_numpy(x[val_idx]).to(args.device)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = SparseAutoencoder(
        input_dim=x.shape[1],
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
    ).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    mse_loss = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        train_recon = []
        train_sparse = []
        for (batch,) in train_loader:
            batch = batch.to(args.device)
            recon, z = model(batch)
            recon_loss = mse_loss(recon, batch)
            sparse_loss = torch.mean(torch.abs(z))
            loss = recon_loss + args.sparsity_lambda * sparse_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.detach().cpu()))
            train_recon.append(float(recon_loss.detach().cpu()))
            train_sparse.append(float(sparse_loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            val_recon, val_z = model(val_tensor)
            val_recon_loss = mse_loss(val_recon, val_tensor)
            val_sparse = torch.mean(torch.abs(val_z))
            val_loss = val_recon_loss + args.sparsity_lambda * val_sparse
        item = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "train_recon_mse": float(np.mean(train_recon)),
            "train_l1_latent": float(np.mean(train_sparse)),
            "val_loss": float(val_loss.detach().cpu()),
            "val_recon_mse": float(val_recon_loss.detach().cpu()),
            "val_l1_latent": float(val_sparse.detach().cpu()),
        }
        history.append(item)
        if item["val_loss"] < best_val:
            best_val = item["val_loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"epoch {epoch:03d} train={item['train_loss']:.5f} "
                f"val={item['val_loss']:.5f} val_mse={item['val_recon_mse']:.5f} "
                f"l1={item['val_l1_latent']:.5f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    all_z = []
    all_recon = []
    with torch.no_grad():
        for start in range(0, len(x), args.batch_size):
            batch = torch.from_numpy(x[start : start + args.batch_size]).to(args.device)
            recon, z = model(batch)
            all_z.append(z.detach().cpu().numpy())
            all_recon.append(recon.detach().cpu().numpy())
    z = np.concatenate(all_z, axis=0)
    recon = np.concatenate(all_recon, axis=0)

    skill_cols = [f"skill_{i:02d}" for i in range(args.latent_dim)]
    skill_df = pd.DataFrame(z, columns=skill_cols)
    id_cols = [c for c in ["row_id", "location", "caption", "key", "time_signature", "tempo", "duration"] if c in ids.columns]
    out_skill = pd.concat([ids[id_cols].reset_index(drop=True), skill_df], axis=1)
    out_skill.to_csv(out_dir / "skill_vectors.csv", index=False)
    skill_df.to_csv(out_dir / "skill_matrix.csv", index=False)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": x.shape[1],
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
            "feature_cols": feature_cols,
            "args": vars(args),
        },
        out_dir / "skill_autoencoder.pt",
    )
    joblib.dump(scaler, out_dir / "skill_feature_scaler.joblib")

    metrics = reconstruction_metrics(x, recon)
    latent_abs = np.abs(z)
    report = {
        "matrix": str(matrix_path),
        "ids": str(ids_path),
        "rows": int(len(x)),
        "input_dim": int(x.shape[1]),
        "latent_dim": int(args.latent_dim),
        "hidden_dim": int(args.hidden_dim),
        "best_val_loss": float(best_val),
        "reconstruction": metrics,
        "latent_abs_mean": float(latent_abs.mean()),
        "latent_abs_median": float(np.median(latent_abs)),
        "latent_near_zero_rate_abs_lt_0_05": float(np.mean(latent_abs < 0.05)),
        "history": history,
    }
    (out_dir / "skill_autoencoder_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
    print(f"wrote {out_dir / 'skill_vectors.csv'}")
    print(f"wrote {out_dir / 'skill_autoencoder.pt'}")


if __name__ == "__main__":
    main()
