#!/usr/bin/env python3
"""Previsão de potência GPU e Otimização Energética em Workloads de IA (Versão 3).

Novidades da V3 (sem sobrecarga computacional):
1. Extração de hiperparâmetros da carga via regex (BatchSize, ModelSize/Lamma, SeqLength, DeepSpeed).
2. Atributos de antecipação física: variação da utilização das GPUs e razão Watts/% Utilização.
3. Ensemble (VotingRegressor: 65% Gradient Boosting + 35% Random Forest) para reduzir variância.
4. Intervalos de Confiança (Regressão Quantílica: quantis 0.05 e 0.95) para proteção contra picos.
5. Simulador de Poupança Real (Dynamic Power Capping + Tarifa Bi-horária + Aproveitamento Térmico).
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
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET_ABS = "target_next_W"
TARGET_DELTA = "target_delta_W"
CATEGORICAL_FEATURES = ["hardware", "workload_family", "deepspeed_stage"]

# Parâmetros energéticos e financeiros (Portugal/UE referência empresarial)
TARIFA_PONTA_EUR_KWH = 0.24
TARIFA_VAZIO_EUR_KWH = 0.11
CARBON_INTENSITY_KG_KWH = 0.18
PUE_FACTOR = 1.25
TRANSITION_THRESHOLD_W = 250.0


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


def parse_workload_hyperparams(rel_path: str) -> dict:
    """Extrai metadados estruturais do nome do ficheiro CSV via regex."""
    fname = Path(rel_path).name

    batch_m = re.search(r"BatchSize(\d+)", fname, re.IGNORECASE)
    batch_size = float(batch_m.group(1)) if batch_m else np.nan

    seq_m = re.search(r"SeqLength(\d+)", fname, re.IGNORECASE)
    seq_length = float(seq_m.group(1)) if seq_m else 0.0

    img_m = re.search(r"ImageSize(\d+)", fname, re.IGNORECASE)
    image_size = float(img_m.group(1)) if img_m else 0.0

    # Tamanho do modelo: Lamma8B -> 8.0, ModelSize512 -> 0.512
    llm_m = re.search(r"Lamma(\d+)B", fname, re.IGNORECASE)
    diff_m = re.search(r"ModelSize(\d+)", fname, re.IGNORECASE)
    if llm_m:
        model_scale = float(llm_m.group(1))
    elif diff_m:
        model_scale = float(diff_m.group(1)) / 1000.0
    else:
        model_scale = np.nan

    ds_m = re.search(r"Deepspeed(?:ds_)?(z\d+)", fname, re.IGNORECASE)
    deepspeed_stage = ds_m.group(1).lower() if ds_m else "none"

    return {
        "cfg_batch_size": batch_size,
        "cfg_seq_length": seq_length,
        "cfg_image_size": image_size,
        "cfg_model_scale": model_scale,
        "deepspeed_stage": deepspeed_stage,
    }


def infer_metadata(name: str) -> tuple[str, str, str, dict]:
    rel = source_to_relative_name(name)
    parts = rel.split("/")
    hardware = next((p for p in parts if p in {"H100", "B200"}), "unknown")
    if "Image Generation Diffusion Models" in rel:
        workload = "image_generation_diffusion"
    elif "Text Generation LLMs" in rel:
        workload = "llm_text_generation"
    else:
        workload = "unknown"
    extra_cfg = parse_workload_hyperparams(rel)
    return rel, hardware, workload, extra_cfg


def read_source(source: CsvSource) -> pd.DataFrame:
    if isinstance(source.reader, tuple):
        zip_path, member = source.reader
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(member) as stream:
                return pd.read_csv(stream, low_memory=False)
    return pd.read_csv(source.reader, low_memory=False)


def process_session(source: CsvSource) -> tuple[pd.DataFrame, dict]:
    rel, hardware, workload, extra_cfg = infer_metadata(source.name)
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

    # 1. Atributos autorregressivos e dinâmicas
    features["gpu_cluster_power_current_W"] = target_current
    features["gpu_cluster_power_lag_5s_W"] = target_current.shift(5)
    features["gpu_cluster_power_lag_10s_W"] = target_current.shift(10)
    features["gpu_cluster_power_rollmean_prev5s_W"] = target_current.shift(1).rolling(5, min_periods=5).mean()
    features["gpu_cluster_power_rollstd_prev5s_W"] = target_current.shift(1).rolling(5, min_periods=5).std()

    diff_1s = target_current - target_current.shift(1)
    features["power_diff_1s_W"] = diff_1s
    features["power_accel_1s_W"] = diff_1s - diff_1s.shift(1)

    # 2. Agregação estatística entre as 8 GPUs
    for metric in ["utilization_percent", "mem_utilization", "mem_used_MB", "temp_C"]:
        cols = [f"gpu{i}_{metric}" for i in range(8) if f"gpu{i}_{metric}" in one_second.columns]
        if cols:
            features[f"gpu_cluster_{metric}_mean"] = one_second[cols].mean(axis=1)
            features[f"gpu_cluster_{metric}_max"] = one_second[cols].max(axis=1)
            features[f"gpu_cluster_{metric}_std"] = one_second[cols].std(axis=1)

    # 3. Antecipação física: derivada da utilização e eficiência (Watts por % de utilização)
    if "gpu_cluster_utilization_percent_mean" in features.columns:
        util_mean = features["gpu_cluster_utilization_percent_mean"]
        features["gpu_util_diff_1s"] = util_mean - util_mean.shift(1)
        features["watts_per_util_pct"] = target_current / np.maximum(util_mean, 1.0)

    for col in ["cpu_utilization_percent", "cpu_freq_MHz"]:
        if col in one_second.columns and one_second[col].notna().any():
            features[col] = one_second[col]

    # 4. Contexto da carga extraído do nome do ficheiro
    for k, v in extra_cfg.items():
        features[k] = v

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
        "batch_size": extra_cfg["cfg_batch_size"],
        "model_scale": extra_cfg["cfg_model_scale"],
        "deepspeed": extra_cfg["deepspeed_stage"],
        "valid_rows": len(clean_df),
        "power_mean_W": round(float(target_current.mean()), 2),
        "power_max_W": round(float(target_current.max()), 2),
    }
    return clean_df, inventory


def make_preprocessor(numeric_cols: list[str], scale_num: bool = False) -> ColumnTransformer:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        steps.append(("scaler", StandardScaler()))
    num_prep = Pipeline(steps)

    cat_prep = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_prep, numeric_cols),
        ("cat", cat_prep, CATEGORICAL_FEATURES),
    ])


def build_pipeline(model_name: str, numeric_cols: list[str]) -> Pipeline:
    if model_name == "Regressão Linear (Ridge)":
        return Pipeline([
            ("preprocessor", make_preprocessor(numeric_cols, scale_num=True)),
            ("model", Ridge(alpha=1.0, random_state=SEED)),
        ])

    gb_est = HistGradientBoostingRegressor(
        max_iter=160, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED
    )
    rf_est = RandomForestRegressor(
        n_estimators=70, max_depth=12, min_samples_leaf=4, max_features=0.8, n_jobs=-1, random_state=SEED
    )

    if model_name == "Random Forest":
        estimator = rf_est
    elif model_name == "Gradient Boosting":
        estimator = gb_est
    elif model_name == "Ensemble (GB + RF)":
        estimator = VotingRegressor([("gb", gb_est), ("rf", rf_est)], weights=[0.65, 0.35])
    else:
        raise ValueError(model_name)

    return Pipeline([
        ("preprocessor", make_preprocessor(numeric_cols, scale_num=False)),
        ("model", estimator),
    ])


def train_quantile_bounds(train_df: pd.DataFrame, x_cols: list[str], numeric_cols: list[str]) -> tuple[Pipeline, Pipeline]:
    """Treina modelos rápidos para os percentis 5% e 95% (banda de incerteza operacional)."""
    q_low = Pipeline([
        ("preprocessor", make_preprocessor(numeric_cols, scale_num=False)),
        ("model", HistGradientBoostingRegressor(
            loss="quantile", quantile=0.05, max_iter=100, learning_rate=0.07, max_leaf_nodes=20, random_state=SEED
        )),
    ])
    q_high = Pipeline([
        ("preprocessor", make_preprocessor(numeric_cols, scale_num=False)),
        ("model", HistGradientBoostingRegressor(
            loss="quantile", quantile=0.95, max_iter=100, learning_rate=0.07, max_leaf_nodes=20, random_state=SEED
        )),
    ])
    q_low.fit(train_df[x_cols], train_df[TARGET_DELTA])
    q_high.fit(train_df[x_cols], train_df[TARGET_DELTA])
    return q_low, q_high


def reconstruct_power(current_w: np.ndarray, delta_pred: np.ndarray) -> np.ndarray:
    return np.maximum(current_w + delta_pred, 0.0)


def score_predictions(y_true_abs: pd.Series, y_pred_abs: np.ndarray) -> dict:
    return {
        "MAE_W": float(mean_absolute_error(y_true_abs, y_pred_abs)),
        "RMSE_W": float(np.sqrt(mean_squared_error(y_true_abs, y_pred_abs))),
        "R2": float(r2_score(y_true_abs, y_pred_abs)),
        "n": int(len(y_true_abs)),
    }


def simulate_business_savings(df: pd.DataFrame, pred_col: str, power_cap_reduction: float = 0.15) -> dict:
    """Simula poupança real para empresas através de:
    1. Dynamic Power Capping (redução de 15% quando o modelo prevê patamar alto estável > 3500 W).
    2. Deslocamento de carga para horário de vazio (tarifa 0.11 €/kWh vs 0.24 €/kWh em ponta).
    3. Potencial de reaproveitamento térmico (calor residual captável em refrigeração líquida).
    """
    real_w = df["actual_next_power_W"].to_numpy()
    pred_w = df[pred_col].to_numpy()
    delta_pred = np.abs(pred_w - df["baseline_persistence_W"].to_numpy())

    # Identificar instantes onde a IA autoriza Dynamic Power Capping (patamar alto estável)
    cap_active = (pred_w > 3500.0) & (delta_pred <= TRANSITION_THRESHOLD_W)
    # Redução de potência aplicando limitador (com ligeiro aumento de 3% no tempo de execução)
    optimized_w = np.where(cap_active, real_w * (1.0 - power_cap_reduction) * 1.03, real_w)

    kwh_sem_ia = (real_w.sum() / 3_600_000.0) * PUE_FACTOR
    kwh_com_capping = (optimized_w.sum() / 3_600_000.0) * PUE_FACTOR
    kwh_poupados = max(kwh_sem_ia - kwh_com_capping, 0.0)

    # Custos: Cenário Base (50% ponta / 50% vazio) vs Cenário Otimizado (Power Capping + 85% em vazio)
    tarifa_mista = 0.5 * TARIFA_PONTA_EUR_KWH + 0.5 * TARIFA_VAZIO_EUR_KWH
    tarifa_otimizada = 0.15 * TARIFA_PONTA_EUR_KWH + 0.85 * TARIFA_VAZIO_EUR_KWH

    custo_sem_ia_eur = kwh_sem_ia * tarifa_mista
    custo_com_ia_eur = kwh_com_capping * tarifa_otimizada
    poupanca_eur = max(custo_sem_ia_eur - custo_com_ia_eur, 0.0)
    poupanca_percent = (poupanca_eur / max(custo_sem_ia_eur, 1e-9)) * 100.0

    # Extrapolação anual para um cluster de 10 nós (80 GPUs) operando 16h/dia, 300 dias/ano
    horas_amostra = len(df) / 3600.0
    fator_anual_10_nos = (16.0 * 300.0 / max(horas_amostra, 1e-6)) * 10.0

    # Aproveitamento térmico: ~70% da energia das GPUs é recuperável como calor útil
    calor_recuperavel_kwh_ano = (kwh_com_capping / PUE_FACTOR) * 0.70 * fator_anual_10_nos

    return {
        "amostra_energia_sem_IA_kWh": round(kwh_sem_ia, 4),
        "amostra_energia_com_PowerCapping_kWh": round(kwh_com_capping, 4),
        "amostra_energia_poupada_kWh": round(kwh_poupados, 4),
        "amostra_custo_sem_IA_EUR": round(custo_sem_ia_eur, 4),
        "amostra_custo_com_IA_EUR": round(custo_com_ia_eur, 4),
        "reducao_custo_percent": round(poupanca_percent, 2),
        "projecao_anual_10nos_poupanca_EUR": round(poupanca_eur * fator_anual_10_nos, 2),
        "projecao_anual_10nos_CO2_evitado_kg": round(kwh_poupados * CARBON_INTENSITY_KG_KWH * fator_anual_10_nos, 2),
        "projecao_anual_10nos_calor_reaproveitavel_kWh": round(calor_recuperavel_kwh_ano, 2),
    }


def analyze_segments(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    records = []
    delta_real = (df["actual_next_power_W"] - df["baseline_persistence_W"]).abs()
    df = df.copy()
    df["regime"] = np.where(delta_real > TRANSITION_THRESHOLD_W, "Transição Brusca (>250W/s)", "Patamar Estável")

    for group_col in ["regime", "hardware", "workload_family"]:
        for val, sub in df.groupby(group_col):
            scores = score_predictions(sub["actual_next_power_W"], sub[pred_col].to_numpy())
            records.append({"segmento": group_col, "categoria": val, **scores})

    return pd.DataFrame(records)


def generate_plots(
    df_temp_res: pd.DataFrame,
    test_out: pd.DataFrame,
    imp_df: pd.DataFrame,
    best_col: str,
    output_dir: Path,
) -> None:
    # 1. Comparação MAE e RMSE
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(df_temp_res["model"], df_temp_res["MAE_W"], color="#2b5c8f")
    axes[0].set_title("MAE no Teste Temporal V3 (Menor é melhor)")
    axes[0].set_ylabel("MAE (W)")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(df_temp_res["model"], df_temp_res["RMSE_W"], color="#d95f02")
    axes[1].set_title("RMSE no Teste Temporal V3 (Menor é melhor)")
    axes[1].set_ylabel("RMSE (W)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_comparison_v3.png", dpi=160)
    plt.close(fig)

    # 2. Série Temporal com Banda de Confiança (Quantis 5%-95%)
    sid = test_out["session_id"].value_counts().index[0]
    sub = test_out[test_out["session_id"] == sid].sort_values("target_timestamp").head(220)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(sub["target_timestamp"], sub["actual_next_power_W"], label="Potência Real", linewidth=2, color="black")
    ax.plot(sub["target_timestamp"], sub[best_col], label="Previsão Ensemble V3", color="#1b9e77", linewidth=1.8)
    if "pred_q05_W" in sub.columns and "pred_q95_W" in sub.columns:
        ax.fill_between(
            sub["target_timestamp"], sub["pred_q05_W"], sub["pred_q95_W"],
            color="#1b9e77", alpha=0.2, label="Intervalo Confiança 90% (Q05-Q95)"
        )
    ax.set_title(f"Previsão com Banda de Incerteza (V3) — Sessão {sid}")
    ax.set_ylabel("Potência Agregada 8 GPUs (W)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "forecast_uncertainty_v3.png", dpi=160)
    plt.close(fig)

    # 3. Permutation Importance
    top_imp = imp_df.head(15).sort_values("importance_MAE_increase_W")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_imp["feature"], top_imp["importance_MAE_increase_W"], xerr=top_imp["std"], color="#7570b3")
    ax.set_title("Top 15 Atributos V3 — Permutation Importance")
    ax.set_xlabel("Aumento do MAE ao permutar (W)")
    fig.tight_layout()
    fig.savefig(output_dir / "permutation_importance_v3.png", dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Previsão de potência GPU e Otimização Energética (V3).")
    parser.add_argument("--dataset-zip", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results_v3")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "models_v3")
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
    pd.DataFrame(inventories).to_csv(output_dir / "session_inventory_v3.csv", index=False)

    excluded = {
        TARGET_ABS, TARGET_DELTA, "input_timestamp", "target_timestamp", "target_position",
        "session_n_bins", "session_id", "source_file", "hardware", "workload_family",
        "deepspeed_stage", "stratum"
    }
    numeric_cols = [c for c in all_data.columns if c not in excluded and pd.api.types.is_numeric_dtype(all_data[c])]
    x_cols = numeric_cols + CATEGORICAL_FEATURES
    print(f"Observações totais: {len(all_data):,} | Atributos numéricos V3: {len(numeric_cols)}", flush=True)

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

    models_list = ["Regressão Linear (Ridge)", "Random Forest", "Gradient Boosting", "Ensemble (GB + RF)"]
    print("\nA treinar modelos V3 (incluindo Ensemble GB+RF)...", flush=True)

    for name in models_list:
        pipe = build_pipeline(name, numeric_cols)
        pipe.fit(train_t[x_cols], train_t[TARGET_DELTA])

        val_pred_abs = reconstruct_power(val_t["gpu_cluster_power_current_W"].to_numpy(), pipe.predict(val_t[x_cols]))
        val_mae = mean_absolute_error(val_t[TARGET_ABS], val_pred_abs)

        test_pred_abs = reconstruct_power(cur_test_w, pipe.predict(test_t[x_cols]))
        scores = score_predictions(test_t[TARGET_ABS], test_pred_abs)
        temporal_results.append({"model": name, **scores})

        safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
        test_out[f"{safe_name}_W"] = test_pred_abs

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_temporal_pipe = pipe
            best_temporal_name = name

    # Intervalos de Confiança (Quantis 5% e 95%)
    print("A treinar modelos quantílicos para banda de incerteza (90%)...", flush=True)
    q_low_pipe, q_high_pipe = train_quantile_bounds(train_t, x_cols, numeric_cols)
    test_out["pred_q05_W"] = reconstruct_power(cur_test_w, q_low_pipe.predict(test_t[x_cols]))
    test_out["pred_q95_W"] = reconstruct_power(cur_test_w, q_high_pipe.predict(test_t[x_cols]))

    coverage = ((test_out["actual_next_power_W"] >= test_out["pred_q05_W"]) &
                (test_out["actual_next_power_W"] <= test_out["pred_q95_W"])).mean() * 100.0
    print(f"Cobertura real do intervalo de confiança 90%: {coverage:.1f}%", flush=True)

    df_temp_res = pd.DataFrame(temporal_results).sort_values("MAE_W")
    df_temp_res.to_csv(output_dir / "metrics_temporal_v3.csv", index=False)
    test_out.to_csv(output_dir / "predictions_test_temporal_v3.csv", index=False)

    print("\n=== RESULTADOS NO TESTE TEMPORAL (V3) ===")
    print(df_temp_res.to_string(index=False, formatters={"MAE_W": "{:.2f}".format, "RMSE_W": "{:.2f}".format, "R2": "{:.4f}".format}))

    best_col = re.sub(r"[^a-zA-Z0-9]+", "_", best_temporal_name).strip("_").lower() + "_W"

    # Análise Segmentada
    seg_df = analyze_segments(test_out, best_col)
    seg_df.to_csv(output_dir / "segmented_analysis_v3.csv", index=False)
    print(f"\n=== ANÁLISE SEGMENTADA ({best_temporal_name}) ===")
    print(seg_df.to_string(index=False, formatters={"MAE_W": "{:.2f}".format, "RMSE_W": "{:.2f}".format, "R2": "{:.4f}".format}))

    # Simulador de Poupança Real para Empresas
    savings_report = simulate_business_savings(test_out, best_col)
    (output_dir / "business_savings_report_v3.json").write_text(json.dumps(savings_report, indent=2), encoding="utf-8")
    print("\n=== SIMULAÇÃO DE POUPANÇA EMPRESARIAL (Dynamic Power Capping + Tarifa Bi-horária) ===")
    for k, v in savings_report.items():
        print(f"  {k}: {v}")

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
    imp_df.to_csv(output_dir / "permutation_importance_v3.csv", index=False)

    generate_plots(df_temp_res, test_out, imp_df, best_col, output_dir)

    # 2. VALIDAÇÃO CRUZADA ESTRATIFICADA POR SESSÃO (5 FOLDS)
    print("\nA executar StratifiedGroupKFold (5 folds) em sessões não observadas...", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=5)
    cv_records = []

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(all_data, all_data["stratum"], all_data["session_id"]), start=1):
        tr_df, te_df = all_data.iloc[tr_idx], all_data.iloc[te_idx]
        cur_te_w = te_df["gpu_cluster_power_current_W"].to_numpy()
        cv_records.append({"fold": fold, "model": "Baseline (persistência)", **score_predictions(te_df[TARGET_ABS], cur_te_w)})

        for name in models_list:
            pipe = build_pipeline(name, numeric_cols)
            pipe.fit(tr_df[x_cols], tr_df[TARGET_DELTA])
            p_abs = reconstruct_power(cur_te_w, pipe.predict(te_df[x_cols]))
            cv_records.append({"fold": fold, "model": name, **score_predictions(te_df[TARGET_ABS], p_abs)})

    cv_df = pd.DataFrame(cv_records)
    cv_df.to_csv(output_dir / "cv_unseen_sessions_folds_v3.csv", index=False)

    cv_summary = cv_df.groupby("model").agg(
        MAE_mean=("MAE_W", "mean"), MAE_std=("MAE_W", "std"),
        RMSE_mean=("RMSE_W", "mean"), RMSE_std=("RMSE_W", "std"),
        R2_mean=("R2", "mean"), R2_std=("R2", "std")
    ).reset_index().sort_values("MAE_mean")
    cv_summary.to_csv(output_dir / "cv_unseen_sessions_summary_v3.csv", index=False)

    print("\n=== VALIDAÇÃO CRUZADA V3: SESSÕES NÃO OBSERVADAS (Média ± DP) ===")
    for _, r in cv_summary.iterrows():
        print(f"{r['model']:25s} | MAE: {r['MAE_mean']:6.2f} ± {r['MAE_std']:5.2f} W | RMSE: {r['RMSE_mean']:6.2f} ± {r['RMSE_std']:5.2f} W | R2: {r['R2_mean']:.4f} ± {r['R2_std']:.4f}")

    # Guardar pacote completo de modelos (principal + quantis) para o Streamlit
    joblib.dump({
        "pipeline": best_temporal_pipe,
        "q_low_pipeline": q_low_pipe,
        "q_high_pipeline": q_high_pipe,
        "model_name": best_temporal_name,
        "predicts_delta": True,
        "numeric_features": numeric_cols,
        "categorical_features": CATEGORICAL_FEATURES,
        "train_power_stats": {
            "mean": float(train_t["gpu_cluster_power_current_W"].mean()),
            "std": float(train_t["gpu_cluster_power_current_W"].std()),
            "q99": float(train_t["gpu_cluster_power_current_W"].quantile(0.99)),
        }
    }, model_dir / "best_model_v3.joblib")

    print(f"\nConcluído! Resultados V3 guardados em: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Execução interrompida.", file=sys.stderr)
        raise SystemExit(130)
