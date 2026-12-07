# Solar PV Power Prediction – Complete MLOps Lab

A beginner-friendly end-to-end regression project for SET 10. The system predicts next-hour average AC solar output in kW.

## 1. Project structure

```text
solar-pv-mlops/
├── data/
│   ├── raw/                 # generated V1 and V2 CSVs
│   └── splits/              # train, validation, locked test CSVs
├── feature_store/           # reusable engineered feature CSV
├── models/                  # frozen fitted pipeline + registry version
├── reports/                 # validation and locked-test metrics + PDF
├── scripts/make_report.py
├── src/
│   ├── generate_data.py
│   ├── data_pipeline.py
│   ├── features.py
│   ├── train.py
│   ├── flow.py
│   ├── api.py
│   └── predict.py
├── tests/
└── .github/workflows/ci.yml
```

## 2. Windows setup (VS Code terminal)

Install Python 3.11 and Git. Open this folder in VS Code, then run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt terminal or run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\activate
```

## 3. Run the complete MLOps pipeline

From the project root:

```powershell
python -m src.flow
```

This runs, in order:
1. Generates V1 (800 rows, seed 42) and V2 (400 rows, seed 43).
2. Creates per-version 60/20/20 train/validation/test CSVs using seed 21.
3. Creates a reusable engineered feature store.
4. Trains Ridge, Random Forest and HistGradientBoosting candidates.
5. Tunes Random Forest using validation RMSE.
6. Selects using pooled validation RMSE only.
7. Refits the selected pipeline on train + validation (never the locked test).
8. Registers the model in MLflow and evaluates selected model and Ridge baseline on V1, V2 and pooled locked test records.

The exact metrics are written to `reports/locked_test_metrics.csv` and `reports/validation_comparison.csv`.

## 4. MLflow experiment UI

In a second terminal:
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open http://127.0.0.1:5000. Show the experiment, parameters, validation metrics and registered model `SolarPVPower`.

## 5. Run automated tests

```powershell
pytest -q
```
Tests include valid input, negative irradiance rejection, and inverter efficiency above 99 rejection.

## 6. Start API and test without Swagger

Start server:
```powershell
uvicorn src.api:app --reload
```

In a second terminal, test health:
```powershell
curl.exe http://127.0.0.1:8000/health
```

Valid prediction 1:
```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"record_id\":\"demo_1\",\"forecast_irradiance\":800,\"cloud_cover\":20,\"module_temperature\":45,\"soiling_index\":5,\"inverter_efficiency\":97,\"available_capacity\":350,\"shading_fraction\":10,\"rain_expected\":0}"
```

Valid prediction 2:
```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"record_id\":\"demo_2\",\"forecast_irradiance\":600,\"cloud_cover\":55,\"module_temperature\":50,\"soiling_index\":12,\"inverter_efficiency\":94,\"available_capacity\":250,\"shading_fraction\":20,\"rain_expected\":1}"
```

Invalid request (must return HTTP 422):
```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"record_id\":\"bad_1\",\"forecast_irradiance\":-5,\"cloud_cover\":20,\"module_temperature\":45,\"soiling_index\":5,\"inverter_efficiency\":97,\"available_capacity\":350,\"shading_fraction\":10,\"rain_expected\":0}"
```

Postman can be used instead: method POST, URL `http://127.0.0.1:8000/predict`, Body → raw → JSON. Save screenshots of the two valid responses and invalid response in `evidence/`.

## 7. Batch prediction CLI

Create an input CSV with `record_id` and all eight required physical input columns. Then run:
```powershell
python -m src.predict --input sample_input.csv --output sample_predictions.csv
```
Output columns are `record_id,prediction`.

## 8. Generate the PDF report

After the pipeline completes:
```powershell
python scripts/make_report.py
```
The PDF is saved to `reports/solar_pv_mlops_report.pdf`.

## 9. Push to GitHub

Create an empty public GitHub repository named `solar-pv-mlops`. In the VS Code terminal:
```powershell
git init
git add .
git commit -m "Build Solar PV MLOps prediction pipeline"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/solar-pv-mlops.git
git push -u origin main
```
Replace `YOUR-USERNAME` with your GitHub username.

## 10. Important viva points

- This is a regression problem because output is a continuous number in kW.
- `record_id` is only an identifier and is never passed to the model.
- V1 and V2 represent different operating/weather distributions.
- Feature engineering adds irradiance-after-clouds, thermal-stress, clean/unshaded factor and capacity-times-irradiance.
- Imputer and scaler are fitted inside the sklearn Pipeline on training data only.
- RMSE is the primary selection metric; lower is better. MAE is average absolute error. R² measures explained variance.
- The locked test set is used only after model selection.
- MLflow tracks experiments and stores the registered model.
- Prefect orchestrates generation, preparation, training and evaluation.
- FastAPI exposes `/health` and `/predict`.
- GitHub Actions automatically runs input validation tests on pushes and pull requests.

## Notes
The pipeline is designed for a local lab demonstration. Keep the generated datasets, model artifacts and MLflow database in your repository if your submission size permits. Do not commit `.venv/`. Do not claim metrics before running the pipeline; use the actual CSV results in your report.
