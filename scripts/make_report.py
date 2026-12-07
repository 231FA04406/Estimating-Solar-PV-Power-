"""Create a concise PDF report after the training pipeline has completed."""
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

def main():
    summary = json.loads((REPORTS / "training_summary.json").read_text())
    test = pd.read_csv(REPORTS / "locked_test_metrics.csv")
    compare = pd.read_csv(REPORTS / "validation_comparison.csv")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Solar PV Power Prediction – MLOps Lab Report", styles["Title"]),
        Spacer(1, 10),
        Paragraph("Objective", styles["Heading2"]),
        Paragraph("Predict next-hour average AC solar output (kW) from forecast weather and equipment conditions using a reproducible MLOps workflow.", styles["BodyText"]),
        Paragraph("Architecture and methodology", styles["Heading2"]),
        Paragraph("Synthetic V1/V2 data generation → deterministic feature engineering → train/validation/locked-test split → fitted preprocessing → model comparison and tuning → MLflow registration → FastAPI serving. Prefect orchestrates the workflow and GitHub Actions runs input validation tests.", styles["BodyText"]),
        Paragraph("Selected model", styles["Heading2"]),
        Paragraph(f"Algorithm: {summary['selected_model']} | Features: {summary['feature_set']} | MLflow registry: {summary['mlflow_registered_name']} version {summary['mlflow_registered_version']}", styles["BodyText"]),
        Paragraph("Validation experiment comparison", styles["Heading2"]),
    ]
    comp_data = [list(compare.columns)] + compare.round(4).astype(str).values.tolist()
    t = Table(comp_data, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightblue),("GRID",(0,0),(-1,-1),0.4,colors.grey),("FONTSIZE",(0,0),(-1,-1),7)]))
    story += [t, Spacer(1, 10), Paragraph("Locked test performance (selection was completed using validation data only)", styles["Heading2"])]
    test_data = [list(test.columns)] + test.round(4).astype(str).values.tolist()
    t2 = Table(test_data, repeatRows=1)
    t2.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightblue),("GRID",(0,0),(-1,-1),0.4,colors.grey),("FONTSIZE",(0,0),(-1,-1),8)]))
    story += [t2, Spacer(1, 10), Paragraph("Reproducibility and deployment", styles["Heading2"]),
              Paragraph("Dataset generation seeds: V1=42 and V2=43. Train/validation/test split seed=21. The fitted pipeline is saved under models/final_pipeline.joblib and registered in MLflow. FastAPI exposes /health and /predict. Run pytest for valid and invalid input checks. API requests can be demonstrated using Postman or curl.", styles["BodyText"]),
              Paragraph("Note: Report metrics are generated from the actual run on the local environment. Do not edit or fabricate measured results.", styles["Italic"])]
    doc = SimpleDocTemplate(str(REPORTS / "solar_pv_mlops_report.pdf"), pagesize=A4)
    doc.build(story)
    print("Created reports/solar_pv_mlops_report.pdf")

if __name__ == "__main__":
    main()
