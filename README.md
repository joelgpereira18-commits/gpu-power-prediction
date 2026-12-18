# GPU Power Prediction

Previsao da potencia de GPUs (H100/B200) em workloads de IA (LLM/Diffusion), segundo a segundo.

## Dataset
High-resolution AI Data Center Training Workloads Dataset (FigShare).
32 sessoes unicas, 28.468 observacoes apos feature engineering.

## Abordagem
- Feature engineering temporal (lags, diferencas, atributos fisicos)
- Modelos: Random Forest, Gradient Boosting, Ensemble, Quantile Regression
- Validacao temporal e por sessoes nao vistas (StratifiedGroupKFold, 5 folds)
- Intervalos de confianca 90% e simulador de poupanca (power capping + tarifa bi-horaria)

## Resultados (V3, teste temporal)
- Ensemble: MAE 148.45 W, RMSE 269.20 W, R2 0.9785
- Cobertura IC90%: 89.3%
- Simulador: ~10.240 EUR/ano e 1.8t CO2 evitados (10 nos)

## Como correr
```bash
pip install pandas numpy scikit-learn streamlit joblib
python run_models_V3.py
streamlit run app.py
```

Projeto do CTeSP em Desenvolvimento e Aplicacao de IA (ISLA Gaia).
