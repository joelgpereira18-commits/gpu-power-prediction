
from pathlib import Path
import platform
import importlib.metadata

script = Path("run_models.py")
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

packages = ["pandas", "numpy", "scikit-learn", "matplotlib"]

lines = [
    "REPRODUTIBILIDADE DO PROJETO",
    "=" * 35,
    f"Python: {platform.python_version()}",
    f"Sistema: {platform.platform()}",
    "",
    "VERSÕES DAS BIBLIOTECAS"
]

for package in packages:
    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        version = "Não instalada"
    lines.append(f"{package}: {version}")

lines += ["", "CONFIGURAÇÕES ENCONTRADAS NO run_models.py"]

if script.exists():
    keywords = [
        "random_state", "LinearRegression",
        "RandomForestRegressor", "HistGradientBoostingRegressor",
        "n_estimators", "max_depth", "learning_rate",
        "max_iter", "min_samples_leaf"
    ]

    for number, line in enumerate(
        script.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if any(word in line for word in keywords):
            lines.append(f"Linha {number}: {line.strip()}")
else:
    lines.append("ERRO: run_models.py não encontrado nesta pasta.")

report = "\n".join(lines)
(output_dir / "reproducibility_environment.txt").write_text(
    report, encoding="utf-8"
)

print(report)
print("\nRelatório guardado em results/reproducibility_environment.txt")
