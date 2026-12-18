#!/usr/bin/env python3
"""Previsão de potência GPU em workloads de IA (Versão Final Completa).

Inclui:
- Descoberta automática do dataset e remoção de duplicados via SHA-256.
- Engenharia de atributos: dinâmicas (delta/aceleração) e estatísticas agregadas das 8 GPUs.
- Previsão da variação (Delta P) com proteção física (>= 0 W).
- Otimização de hiperparâmetros (RandomizedSearchCV com GroupKFold) e Validação Cruzada Estratificada por Sessão.
- Avaliação segmentada: Patamares estáveis vs. Transições bruscas, Hardware (H100/B200) e Workload.
- Cálculo de Permutation Importance, Impacto Energético/Financeiro (kWh, €, CO2) e gráficos PNG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import NamedTuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET_ABS = "target_next_W"
TARGET_DELTA = "target_delta_W"
CATEGORICAL_FEATURES = ["hardware", "workload_family"]

# Parâmetros energéticos e financeiros de referência
ELECTRICITY_PRICE_EUR_KWH = 0.16
CARBON_INTENSITY_KG_KWH = 0.18
PUE_FACTOR = 1.25
TRANSITION_THRESHOLD_W = 250.0  # Variação > 250 W/s classifica o instante como transição brusca


class CsvSource(NamedTuple):
    name: str
    digest: str
    reader: object


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_zip_member(zf: zipfile.ZipFile, member: str) -> str:
    h = hashlib.sha256()
    with zf.open(member) as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_default_dataset(project_dir: Path) -> tuple[Path | None, Path | None]:
    zip_candidates = [
        p for p in (list(project_dir.glob("*AI*Data*Center*Workloads*.zip")) +
                    list(project_dir.parent.glob("*AI*Data*Center*Workloads*.zip")))
        if p.is_file()
    ]
    if zip_candidates:
        return zip_candidates[0], None
    dir_candidates = [p for p in project_dir.iterdir() if p.is_dir() and (p / "Node_Dataset").is_dir()]
    if dir_candidates:
        return None, dir_candidates[0]
    if (project_dir / "Node_Dataset").is_dir():
        return None, project_dir
    return None, None


def find_node_folder(root: Path) -> Path:
    if root.name == "Node_Dataset" and root.is_dir():
        return root
    direct = root / "Node_Dataset"
    if direct.is_dir():
        return direct
    matches = [p for p in root.rglob("Node_Dataset") if p.is_dir()]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Pasta Node_Dataset não encontrada em: {root}")


def iter_unique_sources(dataset_zip: Path | None, dataset_dir: Path | None) -> tuple[list[CsvSource], int]:
    seen: set[str] = set()
    sources: list[CsvSource] = []

    if dataset_zip is not None:
        with zipfile.ZipFile(dataset_zip) as zf:
            members = [
                n for n in zf.namelist()
                if n.lower().endswith(".csv") and "Node_Dataset/" in n.replace("\\", "/")
            ]
            csv_count = len(members)
            for member in members:
                digest = sha256_zip_member(zf, member)
                if digest not in seen:
                    seen.add(digest)
                    sources.append(CsvSource(member, digest, (str(dataset_zip), member)))
    else:
        if dataset_dir is None:
            raise ValueError("Indica --dataset-zip ou --dataset-dir.")
        node_dir = find_node_folder(dataset_dir)
        files = sorted(p for p in node_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
        csv_count = len(files)
        for path in files:
            digest = sha256_path(path)
            if digest not in seen:
                seen.add(digest)
                sources.append(CsvSource(str(path), digest, str(path)))

    return sources, csv_count


def source_to_relative_name(name: str) -> str:
    normalized = name.replace("\\", "/")
    return normalized.split("Node_Dataset/", 1)[1] if "Node_Dataset/" in normalized else Path(normalized).name


def infer_metadata(name: str) -> tuple[str, str, str]:
    rel = source_to_relative_name(name)
    parts = rel.split("/")
    hardware = next((p for p in parts if p in {"H100", "B200"}), "unknown")
    if "Image Generation Diffusion Models" in rel:
        workload = "image_generation_diffusion"
    elif "Text Generation LLMs" in rel:
        workload = "llm_text_generation"
    else:
        workload = "unknown"
    return rel, hardware, workload


def read_source(source: CsvSource) -> pd.DataFrame:
    if isinstance(source.reader, tuple):
        zip_path, member = source.reader
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(member) as stream:
                return pd.read_csv(stream, low_memory=False)
    return pd.read_csv(source.reader, low_memory=False)


def process_session(source: CsvSource) -> tuple[pd.DataFrame, dict]:
    rel, hardware, workload = infer_metadata(source.name)
    session_id = source.digest[:12]
    df = read_source(source)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    gpu_power_cols = [f"gpu{i}_power_W" for i in range(8)]
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()

    for col in df.columns:
        if col != "timestamp":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["gpu_cluster_power_W"] = df[gpu_power_cols].sum(axis=1, min_count=8)
    df = df.set_index("timestamp").sort_index()
    one_second = df.resample("1s").mean(numeric_only=True)

    target_current = one_second["gpu_cluster_power_W"]
    features = pd.DataFrame(index=one_second.index)

    # Atributos autorregressivos sem colinearidade perfeita
    features["gpu_cluster_power_current_W"] = target_current
    features["gpu_cluster_power_lag_5s_W"] = target_current.shift(5)
    features["gpu_cluster_power_lag_10s_W"] = target_current.shift(10)
    features["gpu_cluster_power_rollmean_prev5s_W"] = target_current.shift(1).rolling(5, min_periods=5).mean()
    features["gpu_cluster_power_rollstd_prev5s_W"] = target_current.shift(1).rolling(5, min_periods=5).std()

    # Derivadas temporais (velocidade e aceleração)
    diff_1s = target_current - target_current.shift(1)
    features["power_diff_1s_W"] = diff_1s
    features["power_accel_1s_W"] = diff_1s - diff_1s.shift(1)

    # Agregação estatística entre as 8 GPUs
    for metric in ["utilization_percent", "mem_utilization", "mem_used_MB", "temp_C"]:
        cols = [f"gpu{i}_{metric}" for i in range(8) if f"gpu{i}_{metric}" in one_second.columns]
        if cols:
            features[f"gpu_cluster_{metric}_mean"] = one_second[cols].mean(axis=1)
            features[f"gpu_cluster_{metric}_max"] = one_second[cols].max(axis=1)
            features[f"gpu_cluster_{metric}_std"] = one_second[cols].std(axis=1)

    for col in ["cpu_utilization_percent", "cpu_freq_MHz"]:
        if col in one_second.columns and one_second[col].notna().any():
            features[col] = one_second[col]

    features[TARGET_ABS] = target_current.shift(-1)
    features[TARGET_DELTA] = features[TARGET_ABS] - target_current

    features["input_timestamp"] = one_second.index
    features["target_timestamp"] = pd.Series(one_second.index, index=one_second.index).shift(-1)
    features["target_position"] = np.arange(len(one_second)) + 1
    features["session_n_bins"] = len(one_second)
    features["session_id"] = session_id
    features["source_file"] = rel
    features["hardware"] = hardware
    features["workload_family"] = workload
    features["stratum"] = f"{hardware}_{workload}"

    mandatory = [
        "gpu_cluster_power_current_W", "gpu_cluster_power_lag_10s_W",
        "gpu_cluster_power_rollmean_prev5s_W", "power_accel_1s_W", TARGET_ABS, TARGET_DELTA
    ]
    clean_df = features.dropna(subset=mandatory).reset_index(drop=True)

    inventory = {
        "session_id": session_id,
        "source_file": rel,
        "hardware": hardware,
        "workload_family": workload,
        "one_second_bins": len(one_second),
        "valid_rows": len(clean_df),
        "power_mean_W": round(float(target_current.mean()), 2),
        "power_max_W": round(float(target_current.max()), 2),
    }
    return clean_df, inventory


def build_pipeline(model_name: str, numeric_cols: list[str]) -> Pipeline:
    if model_name == "Regressão Linear (Ridge)":
        num_prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        estimator = Ridge(alpha=1.0, random_state=SEED)
    elif model_name == "Random Forest":
        num_prep = Pipeline([("imputer", SimpleImputer(strategy="median"))])
        estimator = RandomForestRegressor(
            n_estimators=80, max_depth=12, min_samples_leaf=4, max_features=0.8, n_jobs=-1, random_state=SEED
        )
    elif model_name == "Gradient Boosting":
        num_prep = Pipeline([("imputer", SimpleImputer(strategy="median"))])
        estimator = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED
        )
    else:
        raise ValueError(model_name)

    cat_prep = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", num_prep, numeric_cols),
        ("cat", cat_prep, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocessor", preprocess), ("model", estimator)])


def tune_gradient_boosting(train_df: pd.DataFrame, x_cols: list[str], numeric_cols: list[str]) -> Pipeline:
    """Otimiza hiperparâmetros do HistGradientBoosting usando GroupKFold (compatível com alvo contínuo)."""
    base_pipe = build_pipeline("Gradient Boosting", numeric_cols)
    param_dist = {
        "model__max_iter": [100, 150, 200],
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__l2_regularization": [0.1, 1.0, 5.0],
        "model__min_samples_leaf": [10, 20, 40],
    }
    # CORRIGIDO: GroupKFold aceita alvos contínuos (ao contrário de StratifiedGroupKFold)
    cv = GroupKFold(n_splits=4)
    search = RandomizedSearchCV(
        base_pipe,
        param_distributions=param_dist,
        n_iter=8,
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
    )
    search.fit(train_df[x_cols], train_df[TARGET_DELTA], groups=train_df["session_id"])
    print(f"  Melhores hiperparâmetros GB encontrados: {search.best_params_}", flush=True)
    return search.best_estimator_


def reconstruct_power(current_w: np.ndarray, delta_pred: np.ndarray) -> np.ndarray:
    return np.maximum(current_w + delta_pred, 0.0)


def score_predictions(y_true_abs: pd.Series, y_pred_abs: np.ndarray) -> dict:
    return {
        "MAE_W": float(mean_absolute_error(y_true_abs, y_pred_abs)),
        "RMSE_W": float(np.sqrt(mean_squared_error(y_true_abs, y_pred_abs))),
        "R2": float(r2_score(y_true_abs, y_pred_abs)),
        "n": int(len(y_true_abs)),
    }


def analyze_segments(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Avalia o erro por regime (Patamar vs Transição), por Hardware e por Workload."""
    records = []
    delta_real = (df["actual_next_power_W"] - df["baseline_persistence_W"]).abs()
    df = df.copy()
    df["regime"] = np.where(delta_real > TRANSITION_THRESHOLD_W, "Transição Brusca (>250W/s)", "Patamar Estável")

    for group_col in ["regime", "hardware", "workload_family"]:
        for val, sub in df.groupby(group_col):
            scores = score_predictions(sub["actual_next_power_W"], sub[pred_col].to_numpy())
            records.append({"segmento": group_col, "categoria": val, **scores})

    return pd.DataFrame(records)


def compute_energy_impact(df: pd.DataFrame, pred_col: str) -> dict:
    real_kwh_gpu = df["actual_next_power_W"].sum() / 3_600_000.0
    pred_kwh_gpu = df[pred_col].sum() / 3_600_000.0
    pred_kwh_dc = pred_kwh_gpu * PUE_FACTOR

    return {
        "energia_real_gpus_kWh": round(real_kwh_gpu, 4),
        "energia_prevista_gpus_kWh": round(pred_kwh_gpu, 4),
        "erro_energetico_percent": round(abs(pred_kwh_gpu - real_kwh_gpu) / max(real_kwh_gpu, 1e-9) * 100, 2),
        "energia_estimada_dc_com_PUE_kWh": round(pred_kwh_dc, 4),
        "custo_estimado_EUR": round(pred_kwh_dc * ELECTRICITY_PRICE_EUR_KWH, 4),
        "emissoes_estimadas_kgCO2": round(pred_kwh_dc * CARBON_INTENSITY_KG_KWH, 4),
    }


def generate_plots(
    df_temp_res: pd.DataFrame,
    test_out: pd.DataFrame,
    imp_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Gera gráficos PNG de comparação de modelos, série temporal e importância de atributos."""
    # 1. Comparação MAE e RMSE
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(df_temp_res["model"], df_temp_res["MAE_W"], color="#2b5c8f")
    axes[0].set_title("MAE no Teste Temporal (Menor é melhor)")
    axes[0].set_ylabel("Erro Absoluto Médio (W)")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(df_temp_res["model"], df_temp_res["RMSE_W"], color="#d95f02")
    axes[1].set_title("RMSE no Teste Temporal (Menor é melhor)")
    axes[1].set_ylabel("Raiz do Erro Quadrático Médio (W)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_comparison_v2.png", dpi=160)
    plt.close(fig)

    # 2. Exemplo de Série Temporal (primeiros 250s da maior sessão)
    sid = test_out["session_id"].value_counts().index[0]
    sub = test_out[test_out["session_id"] == sid].sort_values("target_timestamp").head(250)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(sub["target_timestamp"], sub["actual_next_power_W"], label="Potência Real", linewidth=2, color="black")
    ax.plot(sub["target_timestamp"], sub["baseline_persistence_W"], label="Baseline (Persistência)", alpha=0.6, linestyle="--")
    for col in [c for c in sub.columns if c.endswith("_W") and c not in {"actual_next_power_W", "baseline_persistence_W"}]:
        ax.plot(sub["target_timestamp"], sub[col], label=col.replace("_W", ""), alpha=0.85)
    ax.set_title(f"Potência Real vs. Prevista (Previsão via Delta P) — Sessão {sid}")
    ax.set_ylabel("Potência Agregada 8 GPUs (W)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "forecast_example_v2.png", dpi=160)
    plt.close(fig)

    # 3. Top 15 Permutation Importance
    top_imp = imp_df.head(15).sort_values("importance_MAE_increase_W")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_imp["feature"], top_imp["importance_MAE_increase_W"], xerr=top_imp["std"], color="#1b9e77")
    ax.set_title("Top 15 Atributos — Permutation Importance (Aumento de MAE ao permutar)")
    ax.set_xlabel("Aumento do MAE (W)")
    fig.tight_layout()
    fig.savefig(output_dir / "permutation_importance_v2.png", dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Previsão de potência GPU (Versão Final).")
    parser.add_argument("--dataset-zip", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results_v2")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "models_v2")
    args = parser.parse_args()

    dataset_zip, dataset_dir = args.dataset_zip, args.dataset_dir
    if dataset_zip is None and dataset_dir is None:
        dataset_zip, dataset_dir = discover_default_dataset(Path(__file__).resolve().parent)
    if dataset_zip is None and dataset_dir is None:
        parser.error("Dataset não encontrado. Usa --dataset-zip ou --dataset-dir.")

    output_dir, model_dir = args.output_dir, args.model_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    sources, csv_total = iter_unique_sources(dataset_zip, dataset_dir)
    print(f"Sessões únicas carregadas: {len(sources)} (de {csv_total} CSVs)", flush=True)

    frames, inventories = [], []
    for s in sources:
        f, inv = process_session(s)
        frames.append(f)
        inventories.append(inv)

    all_data = pd.concat(frames, ignore_index=True)
    pd.DataFrame(inventories).to_csv(output_dir / "session_inventory_v2.csv", index=False)

    excluded = {
        TARGET_ABS, TARGET_DELTA, "input_timestamp", "target_timestamp", "target_position",
        "session_n_bins", "session_id", "source_file", "hardware", "workload_family", "stratum"
    }
    numeric_cols = [c for c in all_data.columns if c not in excluded and pd.api.types.is_numeric_dtype(all_data[c])]
    x_cols = numeric_cols + CATEGORICAL_FEATURES
    print(f"Observações totais: {len(all_data):,} | Atributos numéricos: {len(numeric_cols)}", flush=True)

    # 1. DIVISÃO TEMPORAL (Treino 70% | Validação 15% | Teste 15%)
    frac = all_data["target_position"] / all_data["session_n_bins"]
    train_t = all_data[frac <= 0.70].copy()
    val_t = all_data[(frac > 0.70) & (frac <= 0.85)].copy()
    test_t = all_data[frac > 0.85].copy()

    temporal_results = []
    cur_test_w = test_t["gpu_cluster_power_current_W"].to_numpy()
    temporal_results.append({"model": "Baseline (persistência)", **score_predictions(test_t[TARGET_ABS], cur_test_w)})

    test_out = test_t[["session_id", "hardware", "workload_family", "input_timestamp", "target_timestamp", TARGET_ABS]].copy()
    test_out = test_out.rename(columns={TARGET_ABS: "actual_next_power_W"})
    test_out["baseline_persistence_W"] = cur_test_w

    best_val_mae = float("inf")
    best_temporal_pipe = None
    best_temporal_name = ""

    print("\nA treinar e otimizar modelos no cenário temporal...", flush=True)
    models_list = ["Regressão Linear (Ridge)", "Random Forest", "Gradient Boosting (Otimizado)"]

    for name in models_list:
        if name == "Gradient Boosting (Otimizado)":
            pipe = tune_gradient_boosting(train_t, x_cols, numeric_cols)
        else:
            pipe = build_pipeline(name, numeric_cols)
            pipe.fit(train_t[x_cols], train_t[TARGET_DELTA])

        # Seleção feita na validação (sem tocar no teste)
        val_pred_abs = reconstruct_power(val_t["gpu_cluster_power_current_W"].to_numpy(), pipe.predict(val_t[x_cols]))
        val_mae = mean_absolute_error(val_t[TARGET_ABS], val_pred_abs)

        # Avaliação final no teste
        test_pred_abs = reconstruct_power(cur_test_w, pipe.predict(test_t[x_cols]))
        scores = score_predictions(test_t[TARGET_ABS], test_pred_abs)
        temporal_results.append({"model": name, **scores})

        safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
        test_out[f"{safe_name}_W"] = test_pred_abs

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_temporal_pipe = pipe
            best_temporal_name = name

    df_temp_res = pd.DataFrame(temporal_results).sort_values("MAE_W")
    df_temp_res.to_csv(output_dir / "metrics_temporal_v2.csv", index=False)
    test_out.to_csv(output_dir / "predictions_test_temporal_v2.csv", index=False)

    print("\n=== RESULTADOS NO TESTE TEMPORAL ===")
    print(df_temp_res.to_string(index=False, formatters={"MAE_W": "{:.2f}".format, "RMSE_W": "{:.2f}".format, "R2": "{:.4f}".format}))

    # Análise Segmentada (Patamar vs Transição, Hardware, Workload)
    best_col = re.sub(r"[^a-zA-Z0-9]+", "_", best_temporal_name).strip("_").lower() + "_W"
    seg_df = analyze_segments(test_out, best_col)
    seg_df.to_csv(output_dir / "segmented_analysis_v2.csv", index=False)
    print(f"\n=== ANÁLISE SEGMENTADA ({best_temporal_name}) ===")
    print(seg_df.to_string(index=False, formatters={"MAE_W": "{:.2f}".format, "RMSE_W": "{:.2f}".format, "R2": "{:.4f}".format}))

    # Impacto Energético e Financeiro
    energy_report = compute_energy_impact(test_out, best_col)
    (output_dir / "energy_financial_report.json").write_text(json.dumps(energy_report, indent=2), encoding="utf-8")
    print(f"\nEstimativa Energética e Financeira:", energy_report)

    # Permutation Importance
    print("\nA calcular Permutation Importance...", flush=True)
    perm = permutation_importance(
        best_temporal_pipe, test_t[x_cols], test_t[TARGET_DELTA],
        n_repeats=5, random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=-1
    )
    imp_df = pd.DataFrame({
        "feature": x_cols,
        "importance_MAE_increase_W": perm.importances_mean,
        "std": perm.importances_std
    }).sort_values("importance_MAE_increase_W", ascending=False)
    imp_df.to_csv(output_dir / "permutation_importance_v2.csv", index=False)

    # Gerar gráficos PNG
    generate_plots(df_temp_res, test_out, imp_df, output_dir)

    # 2. VALIDAÇÃO CRUZADA ESTRATIFICADA POR SESSÃO (5 FOLDS)
    print("\nA executar StratifiedGroupKFold (5 folds) em sessões não observadas...", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=5)
    cv_records = []

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(all_data, all_data["stratum"], all_data["session_id"]), start=1):
        tr_df, te_df = all_data.iloc[tr_idx], all_data.iloc[te_idx]
        cur_te_w = te_df["gpu_cluster_power_current_W"].to_numpy()
        cv_records.append({"fold": fold, "model": "Baseline (persistência)", **score_predictions(te_df[TARGET_ABS], cur_te_w)})

        for name in ["Regressão Linear (Ridge)", "Random Forest", "Gradient Boosting"]:
            pipe = build_pipeline(name, numeric_cols)
            pipe.fit(tr_df[x_cols], tr_df[TARGET_DELTA])
            p_abs = reconstruct_power(cur_te_w, pipe.predict(te_df[x_cols]))
            cv_records.append({"fold": fold, "model": name, **score_predictions(te_df[TARGET_ABS], p_abs)})

    cv_df = pd.DataFrame(cv_records)
    cv_df.to_csv(output_dir / "cv_unseen_sessions_folds_v2.csv", index=False)

    cv_summary = cv_df.groupby("model").agg(
        MAE_mean=("MAE_W", "mean"), MAE_std=("MAE_W", "std"),
        RMSE_mean=("RMSE_W", "mean"), RMSE_std=("RMSE_W", "std"),
        R2_mean=("R2", "mean"), R2_std=("R2", "std")
    ).reset_index().sort_values("MAE_mean")
    cv_summary.to_csv(output_dir / "cv_unseen_sessions_summary_v2.csv", index=False)

    print("\n=== VALIDAÇÃO CRUZADA: SESSÕES NÃO OBSERVADAS (Média ± DP) ===")
    for _, r in cv_summary.iterrows():
        print(f"{r['model']:25s} | MAE: {r['MAE_mean']:6.2f} ± {r['MAE_std']:5.2f} W | RMSE: {r['RMSE_mean']:6.2f} ± {r['RMSE_std']:5.2f} W | R2: {r['R2_mean']:.4f} ± {r['R2_std']:.4f}")

    # Guardar modelo final e resumo
    joblib.dump({
        "pipeline": best_temporal_pipe,
        "model_name": best_temporal_name,
        "predicts_delta": True,
        "numeric_features": numeric_cols,
        "categorical_features": CATEGORICAL_FEATURES,
    }, model_dir / "best_model_v2.joblib")

    print(f"\nConcluído! Todos os CSVs, gráficos PNG e modelo guardados em: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Execução interrompida.", file=sys.stderr)
        raise SystemExit(130)
