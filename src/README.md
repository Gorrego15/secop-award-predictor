# SECOP I - Public Tenders Award Percentage Predictor

This repository contains an end-to-end Machine Learning pipeline designed to predict the award percentage of civil engineering contracts using open data from SECOP I in Colombia.

The project covers everything from raw data extraction and cleaning using NLP (Fuzzy Matching and regular expressions), to the training, hyperparameter tuning, and evaluation of a Neural Network (Multilayer Perceptron) using TensorFlow/Keras and MLflow for experiment tracking.

## Project Structure

The code follows a modular architecture:

* `main.py`: The main orchestrator that executes the entire pipeline sequentially.
* `src/preprocessing.py`: The `SecopPreprocessor` class, responsible for ETL, filtering, time calculations, and identifying civil engineering projects using NLP.
* `src/model.py`: The `SecopMLPModel` class, which defines, trains, optimizes (via GridSearchCV), and evaluates the neural network, while managing logging with MLflow.

## Prerequisites

1.  Python 3.9+ installed on your system.
2.  It is highly recommended to create a virtual environment (`venv` or `conda`).
3.  Install the project dependencies:

    ```bash
    pip install -r requirements.txt
    ```

## Data Acquisition

Due to GitHub's file size restrictions, the original datasets are **not** included in this repository. To run the pipeline, you must:

1.  Create a folder named `data/` in the root directory of the project.
2.  Download the original SECOP I dataset from the Colombian Open Data platform (Datos.gov.co).
3.  Save the downloaded file in the `data/` folder and ensure the filename matches the one configured in `main.py` (e.g., `2025.06.21_SECOP_I_licitacion_publica.csv`).
4.  If you use additional scraped dates, make sure to place the `fechas.csv` file in the same folder.

## Running the Pipeline

To execute the complete pipeline (Preprocessing -> Training -> Evaluation), simply run the main orchestrator:

```bash
python main.py