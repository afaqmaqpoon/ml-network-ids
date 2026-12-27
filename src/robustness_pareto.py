import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
RAW_2018_DIR = Path("data/raw_2018")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

SHAP_TOP_5 = [
    "Bwd Packet Length Std",
    "Destination Port",
    "Average Packet Size",
    "Total Length of Bwd Packets",
    "Init_Win_bytes_backward",
]
SHAP_NEXT_5 = [
    "Init_Win_bytes_forward",
    "PSH Flag Count",
    "Bwd Packet Length Mean",
    "Bwd Packets/s",
    "Bwd Header Length",
]
SHAP_TOP_10 = SHAP_TOP_5 + SHAP_NEXT_5


def load_col_map(source_path: Path) -> dict:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "COL_MAP_2018_TO_2017":
                    return ast.literal_eval(node.value)
    raise ValueError("COL_MAP_2018_TO_2017 not found")


def load_2017(feature_cols: list[str]):
    df = pd.read_csv(DATA_PATH)
    y = df["is_attack"].astype(int).to_numpy() if "is_attack" in df.columns else (
        df["Label_Binary"].astype(int).to_numpy() if "Label_Binary" in df.columns
        else (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int).to_numpy()
    )
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def load_2018_sample(csv_path: Path, col_map: dict, feature_cols: list[str], n: int = 30_000):
    if not csv_path.exists():
        return None, None
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df[df["Label"].astype(str).str.strip() != "Label"].copy()
    df = df.rename(columns=col_map)
    if "Fwd Header Length.1" not in df.columns and "Fwd Header Length" in df.columns:
        df["Fwd Header Length.1"] = df["Fwd Header Length"]
    y_all = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = X_all.notna().all(axis=1)
    comb = X_all.loc[valid].copy()
    comb["_y"] = y_all.loc[valid].to_numpy()
    comb = comb.drop_duplicates()
    if len(comb) > n:
        comb, _ = train_test_split(comb, train_size=n, stratify=comb["_y"], random_state=RANDOM_STATE)
    return comb[feature_cols].reset_index(drop=True), comb["_y"].astype(int).to_numpy()


def blend_toward(X_att: pd.DataFrame, cols: list[str], anchor: pd.Series, alpha: float) -> pd.DataFrame:
    X_mod = X_att.copy()
    for c in cols:
        X_mod[c] = (1.0 - alpha) * X_mod[c] + alpha * anchor[c]
    return X_mod


def augment_subspace(X_att: pd.DataFrame, pool_cols: list[str], med: pd.Series, p25: pd.Series, ratio: float, rng: np.random.Generator) -> pd.DataFrame:
    n_aug = int(len(X_att) * ratio)
    if n_aug <= 0:
        return pd.DataFrame(columns=X_att.columns)
    idx = rng.choice(len(X_att), size=n_aug, replace=False)
    X_aug = X_att.iloc[idx].copy().reset_index(drop=True)
    col_mat = X_aug[pool_cols].to_numpy(dtype=float)
    med_v = med[pool_cols].to_numpy(dtype=float)
    p25_v = p25[pool_cols].to_numpy(dtype=float)
    keep = rng.uniform(0.25, 0.70, size=(n_aug, 1))
    mask = (rng.random(size=(n_aug, len(pool_cols))) < keep).astype(float)
    alpha = rng.uniform(0.25, 1.00, size=(n_aug, 1))
    use_p25 = (rng.random(size=(n_aug, 1)) < 0.35).astype(float)
    target = (1.0 - use_p25) * med_v + use_p25 * p25_v
    blend = mask * alpha
    X_aug[pool_cols] = (1.0 - blend) * col_mat + blend * target
    return X_aug


def make_plot(df: pd.DataFrame, out_path: Path):
    x = np.arange(len(df))
    labels = df["config"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(x, df["top10_a100_rec"], marker="o", label="Top-10 Mimicry (a=1.0)", color="#0ea5e9")
    axes[0].plot(x, df["ranks6_10_a050_rec"], marker="s", label="Ranks 6-10 (a=0.5)", color="#10b981")
    axes[0].plot(x, df["ranks6_10_a100_rec"], marker="^", label="Ranks 6-10 (a=1.0)", color="#f59e0b")
    axes[0].set_title("Adversarial Recall vs. Augmentation Ratio")
    axes[0].set_ylabel("Recall")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.08)
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    if df["bruteforce_auc"].notna().any():
        axes[1].plot(x, df["bruteforce_auc"], marker="o", label="Unseen BruteForce AUC", color="#ef4444")
    if df["botnet_auc"].notna().any():
        axes[1].plot(x, df["botnet_auc"], marker="s", label="Unseen Botnet AUC", color="#8b5cf6")
    axes[1].plot(x, df["clean_macro_f1"], marker="^", label="Clean Macro-F1", color="#0f172a")
    axes[1].set_title("Generalization Trade-Off (Unseen 2018 Families)")
    axes[1].set_ylabel("AUC / Macro-F1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylim(0.4, 1.05)
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    fig.suptitle("Robustness vs. Generalization Pareto Curve (v4.4)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    rng = np.random.default_rng(RANDOM_STATE)
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    col_map = load_col_map(Path("src/cross_dataset_eval.py"))

    X_tr, X_te, y_tr, y_te = load_2017(feature_cols)
    ben_tr = X_tr.iloc[np.where(y_tr == 0)[0]]
    att_tr = X_tr.iloc[np.where(y_tr == 1)[0]]
    med, p25 = ben_tr.median(), ben_tr.quantile(0.25)
    pool_cols = sorted(set(SHAP_TOP_10 + list(att_tr.std().sort_values(ascending=False).head(15).index)))

    X_att = X_te.iloc[np.where(y_te == 1)[0]].reset_index(drop=True)
    y_att = np.ones(len(X_att), dtype=int)
    X_top10_1 = blend_toward(X_att, SHAP_TOP_10, med, 1.00)
    X_r6_05 = blend_toward(X_att, SHAP_NEXT_5, med, 0.50)
    X_r6_10 = blend_toward(X_att, SHAP_NEXT_5, med, 1.00)

    X_bf, y_bf = load_2018_sample(RAW_2018_DIR / "02-14-2018.csv", col_map, feature_cols)
    X_bot, y_bot = load_2018_sample(RAW_2018_DIR / "03-02-2018.csv", col_map, feature_cols)

    models = {}
    rows = []

    def score_prob_fn(name: str, prob_fn):
        p_clean = prob_fn(X_te)
        f1 = float(f1_score(y_te, (p_clean >= 0.5).astype(int), average="macro"))
        rec_t10 = float(recall_score(y_att, (prob_fn(X_top10_1) >= 0.5).astype(int)))
        rec_r6_05 = float(recall_score(y_att, (prob_fn(X_r6_05) >= 0.5).astype(int)))
        rec_r6_10 = float(recall_score(y_att, (prob_fn(X_r6_10) >= 0.5).astype(int)))
        bf_auc = float(roc_auc_score(y_bf, prob_fn(X_bf))) if X_bf is not None else np.nan
        bot_auc = float(roc_auc_score(y_bot, prob_fn(X_bot))) if X_bot is not None else np.nan
        rows.append({
            "config": name,
            "clean_macro_f1": round(f1, 4),
            "top10_a100_rec": round(rec_t10, 4),
            "ranks6_10_a050_rec": round(rec_r6_05, 4),
            "ranks6_10_a100_rec": round(rec_r6_10, 4),
            "bruteforce_auc": round(bf_auc, 4) if not np.isnan(bf_auc) else np.nan,
            "botnet_auc": round(bot_auc, 4) if not np.isnan(bot_auc) else np.nan,
        })

    for ratio in (0.0, 0.10, 0.25, 0.50, 0.75):
        lbl = f"Aug {int(ratio*100)}%"
        print(f"Training {lbl}...")
        if ratio == 0.0:
            X_fit, y_fit = X_tr, y_tr
        else:
            X_aug = augment_subspace(att_tr, pool_cols, med, p25, ratio, rng)
            X_fit = pd.concat([X_tr, X_aug], ignore_index=True)
            y_fit = np.concatenate([y_tr, np.ones(len(X_aug), dtype=int)])
        mdl = HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)
        mdl.fit(X_fit, y_fit)
        models[ratio] = mdl
        score_prob_fn(lbl, lambda X, m=mdl: m.predict_proba(X)[:, 1])

    # 50/50 Probability Ensemble of Clean (0%) + Hardened (50%)
    m_clean, m_hard = models[0.0], models[0.50]
    score_prob_fn(
        "Ensemble 0%+50%",
        lambda X: 0.5 * m_clean.predict_proba(X)[:, 1] + 0.5 * m_hard.predict_proba(X)[:, 1],
    )

    res_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "robustness_pareto_results.csv"
    png_out = RESULTS_DIR / "robustness_pareto_curve.png"
    res_df.to_csv(csv_out, index=False)
    make_plot(res_df, png_out)

    print("\nRobustness vs. Generalization Pareto Table (v4.4):")
    print(res_df.to_string(index=False))
    print(f"\nSaved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")


if __name__ == "__main__":
    main()