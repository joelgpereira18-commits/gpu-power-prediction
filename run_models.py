#!/usr/bin/env python3
"""Previsao de potencia GPU em workloads de IA (dataset UCI-like? no: dataset publico AI DC).

- Lê o Node_Dataset a partir do ZIP ou de uma pasta extraída.
- Remove CSVs duplicados byte-a-byte (o dataset repete algumas sessões em várias pastas).
- Agrega medições sub-segundo para médias por segundo.
- Prevé a potência agregada das 8 GPUs no segundo seguinte.
- Avalia baseline de persistência, Regressão Linear, Random Forest e Gradient Boosting.
- Compara dois protocolos: corte temporal por sessão e teste em sessões não vistas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Iterator, NamedTuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "target_next_W"
CATEGORICAL_FEATURES = ["hardware", "workload_family"]


class CsvSource(NamedTuple):
    name: str
    digest: str
    reader: object  # path string, or (ZipFile, member name)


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


def find_node_folder(root: Path) -> Path:
    if root.name == "Node_Dataset" and root.is_dir():
        return root
    direct = root / "Node_Dataset"
    if direct.is_dir():
        return direct
    matches = [p for p in root.rglob("Node_Dataset") if p.is_dir()]
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Não encontrei a pasta Node_Dataset em: {root}. "
        "Indica a pasta extraída que contém Node_Dataset."
    )


def iter_unique_sources(dataset_zip: Path | None, dataset_dir: Path | None) -> tuple[list[CsvSource], int]:
    """Descobre os CSV do Node_Dataset e elimina duplicados com SHA-256."""
    seen: set[str] = set()
    sources: list[CsvSource] = []
    csv_count = 0

    if dataset_zip is not None:
        if not dataset_zip.exists():
            raise FileNotFoundError(f"ZIP não encontrado: {dataset_zip}")
        with zipfile.ZipFile(dataset_zip) as zf:
            members = [
                n for n in zf.namelist()
                if n.lower().endswith(".csv") and "/Node_Dataset/" in ("/" + n.replace("\\", "/"))
            ]
            # A condição acima também funciona se o nome começar diretamente em Node_Dataset/.
            if not members:
                members = [n for n in zf.namelist() if n.lower().endswith(".csv") and "Node_Dataset/" in n.replace("\\", "/")]
            csv_count = len(members)
            for member in members:
                digest = sha256_zip_member(zf, member)
                if digest in seen:
                    continue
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
            if digest in seen:
                continue
            seen.add(digest)
            sources.append(CsvSource(str(path), digest, str(path)))

    return sources, csv_count


def source_to_relative_name(name: str) -> str:
    normalized = name.replace("\\", "/")
    if "Node_Dataset/" in normalized:
        return normalized.split("Node_Dataset/", 1)[1]
    return Path(normalized).name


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

    if "timestamp" not in df.columns:
        raise ValueError(f"Não existe coluna 'timestamp' em {source.name}")

    gpu_power_cols = [f"gpu{i}_power_W" for i in range(8)]
    missing_power_cols = [c for c in gpu_power_cols if c not in df.columns]
    if missing_power_cols:
        raise ValueError(
            f"Sessão {source.name} não contém as 8 colunas esperadas de potência GPU: {missing_power_cols}"
        )

    raw_rows = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"]).copy()
    if df.empty:
        raise ValueError(f"Nenhum timestamp válido em {source.name}")

    for col in df.columns:
        if col != "timestamp":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Potência GPU agregada instantânea: soma das 8 GPUs medidas na mesma observação.
    # min_count=8 evita tratar uma GPU sem medição como potência zero.
    df["gpu_cluster_power_W"] = df[gpu_power_cols].sum(axis=1, min_count=8)
    target_missing_rate = float(df["gpu_cluster_power_W"].isna().mean())

    df = df.set_index("timestamp").sort_index()
    # Média por segundo: apropriada para variáveis de potência, utilização, memória e temperatura.
    one_second = df.resample("1s").mean(numeric_only=True)
    if "gpu_cluster_power_W" not in one_second or one_second["gpu_cluster_power_W"].notna().sum() < 100:
        raise ValueError(f"Poucos valores de potência válidos após agregação: {source.name}")

    # Colunas telemétricas observadas no instante t. Não usamos timestamp nem cpu_power_W/
    # cpu_temp_C, que no Node_Dataset fornecido estão totalmente vazias.
    telemetry_cols = []
    for col in one_second.columns:
        if col == "gpu_cluster_power_W":
            continue
        if col in {"cpu_power_W", "cpu_temp_C"}:
            continue
        if re.fullmatch(r"gpu\d+_power_W", col):
            continue  # representa as parcelas que já estão resumidas em gpu_cluster_power_W
        if re.fullmatch(r"gpu\d+_Power_TDP", col):
            continue  # coluna redundante em relação à potência/limite GPU no ficheiro
        if one_second[col].notna().any():
            telemetry_cols.append(col)

    target_current = one_second["gpu_cluster_power_W"]
    features = pd.DataFrame(index=one_second.index)
    features["gpu_cluster_power_current_W"] = target_current
    features["gpu_cluster_power_lag_1s_W"] = target_current.shift(1)
    features["gpu_cluster_power_lag_5s_W"] = target_current.shift(5)
    features["gpu_cluster_power_lag_10s_W"] = target_current.shift(10)
    features["gpu_cluster_power_rollmean_prev5s_W"] = target_current.shift(1).rolling(5, min_periods=5).mean()
    for col in telemetry_cols:
        features[col] = one_second[col]

    # Prever a média de potência GPU do segundo imediatamente seguinte.
    features[TARGET] = target_current.shift(-1)
    features["input_timestamp"] = one_second.index
    features["target_timestamp"] = pd.Series(one_second.index, index=one_second.index).shift(-1)
    features["target_position"] = np.arange(len(one_second)) + 1  # posição temporal do valor-alvo
    features["session_n_bins"] = len(one_second)
    features["session_id"] = session_id
    features["source_file"] = rel
    features["hardware"] = hardware
    features["workload_family"] = workload

    # O início da sessão não dispõe ainda de histórico suficiente para os lags.
    mandatory = [
        "gpu_cluster_power_current_W", "gpu_cluster_power_lag_1s_W",
        "gpu_cluster_power_lag_5s_W", "gpu_cluster_power_lag_10s_W",
        "gpu_cluster_power_rollmean_prev5s_W", TARGET,
    ]
    features = features.dropna(subset=mandatory).copy()

    inventory = {
        "session_id": session_id,
        "source_file": rel,
        "hardware": hardware,
        "workload_family": workload,
        "raw_rows": raw_rows,
        "invalid_timestamps": invalid_ts,
        "one_second_bins": len(one_second),
        "model_rows_after_lags": len(features),
        "duration_seconds_approx": round((one_second.index.max() - one_second.index.min()).total_seconds(), 3),
        "target_missing_rate_raw": target_missing_rate,
        "target_power_min_W": float(target_current.min(skipna=True)),
        "target_power_mean_W": float(target_current.mean(skipna=True)),
        "target_power_max_W": float(target_current.max(skipna=True)),
    }
    return features.reset_index(drop=True), inventory


def discover_default_dataset(project_dir: Path) -> tuple[Path | None, Path | None]:
    zip_candidates = list(project_dir.glob("*AI*Data*Center*Workloads*.zip")) + list(project_dir.parent.glob("*AI*Data*Center*Workloads*.zip"))
    zip_candidates = [p for p in zip_candidates if p.is_file()]
    if zip_candidates:
        return zip_candidates[0], None
    dir_candidates = [p for p in project_dir.iterdir() if p.is_dir() and (p / "Node_Dataset").is_dir()]
    if dir_candidates:
        return None, dir_candidates[0]
    return None, None


def make_splits(data: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Cria split cronológico por sessão e split por sessões completas não vistas."""
    temporal = data.copy()
    frac = temporal["target_position"] / temporal["session_n_bins"]
    temporal["temporal_split"] = np.where(frac <= 0.70, "train", np.where(frac <= 0.85, "validation", "test"))
    temporal_sets = {
        part: temporal[temporal["temporal_split"] == part].copy()
        for part in ["train", "validation", "test"]
    }

    # Teste em sessões não vistas. A divisão é estratificada por família de workload e hardware.
    session_table = data[["session_id", "hardware", "workload_family", "source_file"]].drop_duplicates("session_id")
    rng = np.random.default_rng(SEED)
    assignment: dict[str, str] = {}
    for _, group in session_table.groupby(["hardware", "workload_family"], dropna=False):
        ids = group["session_id"].tolist()
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        # Guardar pelo menos uma sessão de treino em cada estrato.
        while n_test + n_val >= n:
            if n_test >= n_val:
                n_test -= 1
            else:
                n_val -= 1
        for sid in ids[:n_test]:
            assignment[sid] = "test"
        for sid in ids[n_test:n_test + n_val]:
            assignment[sid] = "validation"
        for sid in ids[n_test + n_val:]:
            assignment[sid] = "train"

    grouped = data.copy()
    grouped["group_split"] = grouped["session_id"].map(assignment)
    group_sets = {
        part: grouped[grouped["group_split"] == part].copy()
        for part in ["train", "validation", "test"]
    }
    return temporal_sets, group_sets


def build_pipeline(model_name: str, numeric_cols: list[str]) -> Pipeline:
    if model_name == "Regressão Linear":
        numeric_preprocess = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        estimator = LinearRegression()
    elif model_name == "Random Forest":
        numeric_preprocess = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        estimator = RandomForestRegressor(
            n_estimators=50,
            max_depth=14,
            min_samples_leaf=3,
            max_features=0.8,
            n_jobs=-1,
            random_state=SEED,
        )
    elif model_name == "Gradient Boosting":
        numeric_preprocess = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        # Implementação por histogramas da família Gradient Boosting: mais rápida
        # para dados tabulares e adequada ao volume deste projeto.
        estimator = HistGradientBoostingRegressor(
            max_iter=80,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        )
    else:
        raise ValueError(model_name)

    categorical_preprocess = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_preprocess, numeric_cols),
        ("cat", categorical_preprocess, CATEGORICAL_FEATURES),
    ], remainder="drop")
    return Pipeline([
        ("preprocessor", preprocess),
        ("model", estimator),
    ])


def score(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "MAE_W": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_W": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def evaluate_scenario(
    scenario_name: str,
    splits: dict[str, pd.DataFrame],
    numeric_cols: list[str],
    output_dir: Path,
    model_dir: Path,
) -> tuple[list[dict], pd.DataFrame, dict[str, Pipeline]]:
    train_df, val_df, test_df = splits["train"], splits["validation"], splits["test"]
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(f"Split vazio na experiência {scenario_name}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    x_cols = numeric_cols + CATEGORICAL_FEATURES
    models: dict[str, Pipeline] = {}
    metrics: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []

    # Baseline de persistência: potência medida no segundo atual prevê o segundo seguinte.
    for split_name, split_df in [("validation", val_df), ("test", test_df)]:
        baseline_pred = split_df["gpu_cluster_power_current_W"].to_numpy(dtype=float)
        result = score(split_df[TARGET], baseline_pred)
        metrics.append({"scenario": scenario_name, "split": split_name, "model": "Baseline (persistência)", **result})
        if split_name == "test":
            base = split_df[["session_id", "source_file", "hardware", "workload_family", "input_timestamp", "target_timestamp", TARGET]].copy()
            base = base.rename(columns={TARGET: "actual_next_power_W"})
            base["baseline_persistence_W"] = baseline_pred
            prediction_frames.append(base.set_index(["session_id", "input_timestamp"]))

    test_predictions: dict[str, np.ndarray] = {}
    for model_name in ["Regressão Linear", "Random Forest", "Gradient Boosting"]:
        print(f"  A treinar {model_name} — cenário: {scenario_name}...", flush=True)
        pipeline = build_pipeline(model_name, numeric_cols)
        pipeline.fit(train_df[x_cols], train_df[TARGET])
        models[model_name] = pipeline

        for split_name, split_df in [("validation", val_df), ("test", test_df)]:
            prediction = pipeline.predict(split_df[x_cols])
            result = score(split_df[TARGET], prediction)
            metrics.append({"scenario": scenario_name, "split": split_name, "model": model_name, **result})
            if split_name == "test":
                test_predictions[model_name] = prediction

    # Alinhar previsões ao conjunto de teste.
    test_output = test_df[["session_id", "source_file", "hardware", "workload_family", "input_timestamp", "target_timestamp", TARGET]].copy()
    test_output = test_output.rename(columns={TARGET: "actual_next_power_W"})
    test_output["baseline_persistence_W"] = test_df["gpu_cluster_power_current_W"].to_numpy(dtype=float)
    for model_name, prediction in test_predictions.items():
        safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", model_name).strip("_").lower()
        test_output[f"{safe_name}_W"] = prediction
    pred_path = output_dir / f"predictions_test_{scenario_name}.csv"
    test_output.to_csv(pred_path, index=False)

    metric_df = pd.DataFrame(metrics)
    metric_path = output_dir / f"metrics_{scenario_name}.csv"
    metric_df.to_csv(metric_path, index=False)
    return metrics, test_output, models


def plot_metrics(metrics_df: pd.DataFrame, scenario: str, output_dir: Path) -> None:
    df = metrics_df[(metrics_df["scenario"] == scenario) & (metrics_df["split"] == "test")].copy()
    if df.empty:
        return
    order = ["Baseline (persistência)", "Regressão Linear", "Random Forest", "Gradient Boosting"]
    df["model"] = pd.Categorical(df["model"], categories=order, ordered=True)
    df = df.sort_values("model")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(df["model"].astype(str), df["MAE_W"])
    axes[0].set_title("MAE no conjunto de teste")
    axes[0].set_ylabel("Erro absoluto médio (W)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(df["model"].astype(str), df["RMSE_W"])
    axes[1].set_title("RMSE no conjunto de teste")
    axes[1].set_ylabel("Raiz do erro quadrático médio (W)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.suptitle(f"Comparação de modelos — {scenario.replace('_', ' ')}")
    fig.tight_layout()
    fig.savefig(output_dir / f"metrics_comparison_{scenario}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_example_predictions(predictions: pd.DataFrame, scenario: str, output_dir: Path) -> None:
    if predictions.empty:
        return
    # Escolher uma única sessão para não ligar sequências temporais independentes num mesmo gráfico.
    sid = predictions["session_id"].value_counts().index[0]
    df = predictions[predictions["session_id"] == sid].sort_values("target_timestamp").head(300)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(df["target_timestamp"], df["actual_next_power_W"], label="Potência real", linewidth=2)
    ax.plot(df["target_timestamp"], df["baseline_persistence_W"], label="Baseline: persistência", alpha=0.8)
    for col, label in [
        ("regressao_linear_W", "Regressão Linear"),
        ("random_forest_W", "Random Forest"),
        ("gradient_boosting_W", "Gradient Boosting"),
    ]:
        if col in df:
            ax.plot(df["target_timestamp"], df[col], label=label, alpha=0.8)
    ax.set_title(f"Potência GPU real vs prevista — {scenario.replace('_', ' ')}\nSessão: {sid}")
    ax.set_xlabel("Instante previsto")
    ax.set_ylabel("Potência agregada das 8 GPUs (W)")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / f"forecast_example_{scenario}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_rf_importance(model: Pipeline, numeric_cols: list[str], output_dir: Path, scenario: str) -> None:
    try:
        names = model.named_steps["preprocessor"].get_feature_names_out()
        importance = model.named_steps["model"].feature_importances_
        imp = pd.Series(importance, index=names).sort_values(ascending=False).head(20).sort_values()
        imp.to_csv(output_dir / f"random_forest_importance_{scenario}.csv", header=["importance"])
        fig, ax = plt.subplots(figsize=(10, 7))
        imp.plot(kind="barh", ax=ax)
        ax.set_title(f"20 atributos mais importantes — Random Forest ({scenario.replace('_', ' ')})")
        ax.set_xlabel("Importância interna do modelo (não implica causalidade)")
        fig.tight_layout()
        fig.savefig(output_dir / f"random_forest_importance_{scenario}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        warnings.warn(f"Não foi possível produzir a importância das variáveis: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Previsão de potência GPU em workloads de IA.")
    parser.add_argument("--dataset-zip", type=Path, help="Caminho para o ZIP original do dataset")
    parser.add_argument("--dataset-dir", type=Path, help="Pasta extraída que contém Node_Dataset")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results", help="Pasta dos resultados")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "models", help="Pasta para modelos treinados")
    args = parser.parse_args()

    if args.dataset_zip and args.dataset_dir:
        parser.error("Indica apenas --dataset-zip ou --dataset-dir, não ambos.")
    dataset_zip, dataset_dir = args.dataset_zip, args.dataset_dir
    if dataset_zip is None and dataset_dir is None:
        dataset_zip, dataset_dir = discover_default_dataset(Path(__file__).resolve().parent)
    if dataset_zip is None and dataset_dir is None:
        parser.error("Dataset não encontrado. Usa --dataset-zip CAMINHO.zip ou --dataset-dir PASTA_EXTRAÍDA.")

    output_dir: Path = args.output_dir
    model_dir: Path = args.model_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("A descobrir CSV do Node_Dataset e a remover duplicados...", flush=True)
    sources, csv_total = iter_unique_sources(dataset_zip, dataset_dir)
    print(f"CSV encontrados: {csv_total}; sessões únicas por SHA-256: {len(sources)}; duplicados ignorados: {csv_total-len(sources)}", flush=True)
    if len(sources) < 8:
        raise ValueError("Foram encontradas menos de 8 sessões únicas; verifica o caminho do dataset.")

    session_frames: list[pd.DataFrame] = []
    inventories: list[dict] = []
    for i, source in enumerate(sources, start=1):
        rel = source_to_relative_name(source.name)
        print(f"[{i:02d}/{len(sources):02d}] A processar {rel}", flush=True)
        frame, inventory = process_session(source)
        session_frames.append(frame)
        inventories.append(inventory)
        del frame

    all_data = pd.concat(session_frames, ignore_index=True)
    target_stats = all_data[TARGET].dropna()

    print("\nESTATÍSTICAS DA POTÊNCIA")
    print(f"Média: {target_stats.mean():.2f} W")
    print(f"Desvio-padrão: {target_stats.std():.2f} W")
    print(f"Número de observações: {len(target_stats)}")

    inventory_df = pd.DataFrame(inventories).sort_values(["hardware", "workload_family", "source_file"])
    inventory_df.to_csv(output_dir / "session_inventory.csv", index=False)

    # Numeric predictors are all telemetry features plus current and past aggregated GPU power.
    excluded_meta = {
        TARGET, "input_timestamp", "target_timestamp", "target_position", "session_n_bins",
        "session_id", "source_file", "hardware", "workload_family", "temporal_split", "group_split",
    }
    feature_cols = [c for c in all_data.columns if c not in excluded_meta]
    # Remove numeric predictors empty across all sessions; such features cannot be used reliably.
    numeric_cols = [c for c in feature_cols if c not in CATEGORICAL_FEATURES and pd.api.types.is_numeric_dtype(all_data[c]) and all_data[c].notna().any()]
    # Explicitly ensure the target-at-time-t input is included for the persistence baseline.
    if "gpu_cluster_power_current_W" not in numeric_cols:
        raise ValueError("A feature de potência atual não foi criada corretamente.")

    feature_schema = {
        "target": "Potência média agregada das 8 GPUs no segundo seguinte (W)",
        "prediction_horizon": "1 segundo à frente, após agregação por segundo",
        "numeric_features": numeric_cols,
        "categorical_features": CATEGORICAL_FEATURES,
        "n_unique_sessions": int(all_data["session_id"].nunique()),
        "n_rows_after_feature_engineering": int(len(all_data)),
        "target_definition": "Média por segundo da soma de gpu0_power_W ... gpu7_power_W; não inclui CPU, HVAC ou a instalação completa.",
    }
    (output_dir / "feature_schema.json").write_text(json.dumps(feature_schema, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nLinhas após feature engineering: {len(all_data):,}", flush=True)
    print(f"Sessões únicas: {all_data['session_id'].nunique()}", flush=True)
    print(f"Atributos numéricos: {len(numeric_cols)}; categóricos: {CATEGORICAL_FEATURES}", flush=True)
    print("Alvo: potência média agregada das 8 GPUs no segundo seguinte (W).", flush=True)

    temporal_splits, group_splits = make_splits(all_data)
    for scenario, split_dict in [("temporal", temporal_splits), ("unseen_sessions", group_splits)]:
        print(f"\nDivisão {scenario}:", flush=True)
        for part, part_df in split_dict.items():
            print(f"  {part:10s}: {len(part_df):,} linhas, {part_df['session_id'].nunique()} sessões", flush=True)

    temporal_metrics, temporal_preds, temporal_models = evaluate_scenario(
        "temporal", temporal_splits, numeric_cols, output_dir, model_dir
    )
    group_metrics, group_preds, group_models = evaluate_scenario(
        "unseen_sessions", group_splits, numeric_cols, output_dir, model_dir
    )

    metrics_df = pd.DataFrame(temporal_metrics + group_metrics)
    metrics_df.to_csv(output_dir / "metrics_all_experiments.csv", index=False)
    plot_metrics(metrics_df, "temporal", output_dir)
    plot_metrics(metrics_df, "unseen_sessions", output_dir)
    plot_example_predictions(temporal_preds, "temporal", output_dir)
    plot_example_predictions(group_preds, "unseen_sessions", output_dir)
    plot_rf_importance(temporal_models["Random Forest"], numeric_cols, output_dir, "temporal")

    # Guardar o modelo temporal com melhor MAE na validação (o teste não é usado para o escolher).
    temporal_val = metrics_df[(metrics_df.scenario == "temporal") & (metrics_df.split == "validation") & (metrics_df.model != "Baseline (persistência)")]
    best_name = temporal_val.sort_values("MAE_W").iloc[0]["model"]
    best_bundle = {
        "pipeline": temporal_models[best_name],
        "model_name": best_name,
        "numeric_features": numeric_cols,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": feature_schema["target"],
        "horizon": "1 segundo",
        "units": "W",
        "selection_rule": "Menor MAE de validação no protocolo temporal; o conjunto de teste não foi utilizado na seleção.",
    }
    joblib.dump(best_bundle, model_dir / "best_model_temporal.joblib")

    # Resumo interpretável da execução.
    summary_lines = [
        "PROJETO: Previsão de potência GPU em workloads de IA",
        f"CSV Node encontrados: {csv_total}",
        f"Sessões únicas após deduplicação: {len(sources)}",
        f"Linhas após agregação e lags: {len(all_data)}",
        f"Target: {feature_schema['target']}",
        "Nota: o target mede apenas a potência agregada das 8 GPUs; não mede potência de CPU, HVAC ou de todo o data center.",
        "",
        "MÉTRICAS NO TESTE:",
    ]
    test_table = metrics_df[metrics_df.split == "test"].sort_values(["scenario", "MAE_W"])
    for _, row in test_table.iterrows():
        summary_lines.append(
            f"{row['scenario']} | {row['model']} | MAE={row['MAE_W']:.3f} W | RMSE={row['RMSE_W']:.3f} W | R2={row['R2']:.4f} | n={int(row['n'])}"
        )
    summary_lines += [
        "",
        f"Modelo escolhido por MAE de validação temporal: {best_name}",
        "O protocolo temporal testa segmentos finais de sessões observadas anteriormente.",
        "O protocolo unseen_sessions testa sessões completas que não entraram no treino.",
        "Os dois protocolos respondem a perguntas de generalização diferentes; não devem ser misturados.",
    ]
    (output_dir / "summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n=== RESULTADOS NO TESTE ===")
    print(test_table[["scenario", "model", "MAE_W", "RMSE_W", "R2", "n"]].to_string(index=False, formatters={"MAE_W": "{:.2f}".format, "RMSE_W": "{:.2f}".format, "R2": "{:.4f}".format}))
    print(f"\nModelo selecionado pela validação temporal: {best_name}")
    print(f"Resultados: {output_dir.resolve()}")
    print(f"Modelos: {model_dir.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Execução interrompida pelo utilizador.", file=sys.stderr)
        raise SystemExit(130)
