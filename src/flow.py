"""Prefect workflow: generate data, split/features, train and evaluate."""
from prefect import flow, task
from src.generate_data import main as generate
from src.data_pipeline import main as prepare
from src.train import main as train

@task(name="Generate-versioned-datasets")
def generate_task():
    generate()

@task(name="Split-and-build-feature-store")
def prepare_task():
    prepare()

@task(name="Train-track-register-and-evaluate")
def train_task():
    train()

@flow(name="Solar-PV-MLOps-Pipeline")
def solar_mlops_flow():
    generate_task()
    prepare_task()
    train_task()

if __name__ == "__main__":
    solar_mlops_flow()
