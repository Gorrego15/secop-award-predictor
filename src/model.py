import pandas as pd
import numpy as np
import logging
import os
import gzip
import pickle
import matplotlib.pyplot as plt
import warnings

# Scikit-Learn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# TensorFlow / Keras & SciKeras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import Huber
from scikeras.wrappers import KerasRegressor

# MLflow
import mlflow
import mlflow.sklearn

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def build_mlp_model(n_features, hidden_layer_sizes=(512, 256, 128, 64),
                    learning_rate=0.001, dropout=0.3, activation='relu',
                    optimizer='adam', huber_delta=1.0):
    model = Sequential()
    model.add(Input(shape=(n_features,)))
    
    # Input Layer
    model.add(Dense(hidden_layer_sizes[0], activation=activation))
    model.add(BatchNormalization())
    model.add(Dropout(dropout))
    
    # Hidden Layers
    for units in hidden_layer_sizes[1:]:
        model.add(Dense(units, activation=activation))
        model.add(BatchNormalization())
        model.add(Dropout(dropout))
        
    # Output Layer (Linear for regression)
    model.add(Dense(1, activation='linear'))

    # Optimizer Selection
    if optimizer == 'adam': opt = Adam(learning_rate=learning_rate)
    elif optimizer == 'sgd': opt = SGD(learning_rate=learning_rate)
    elif optimizer == 'rmsprop': opt = RMSprop(learning_rate=learning_rate)
    else: raise ValueError(f"Optimizer {optimizer} is not supported")

    model.compile(optimizer=opt, loss=Huber(delta=huber_delta), metrics=['mae', 'mse'])
    return model


class SecopMLPModel:
    def __init__(self, data_dir="data/", tracking_uri="http://127.0.0.1:5000"):
        """Initializes the Machine Learning pipeline, sets up MLflow and directories."""
        self.data_dir = data_dir
        self.best_model = None
        self.preprocessor = None
        
        self.y_scaler = StandardScaler()
        self.drop_targets = ["% adjudicacion", "Cuantia Contrato"]
        
        
        # Categorical and Numerical Features
        self.categorical_features = ['Tipo de Obra', 'Tipo de Entidad', 'Orden Entidad', 'Departamento Entidad', 'Nombre Grupo']
        self.numerical_features = ['Plazo contrato', 'Plazo del proceso', 'Cuantia Proceso']
        
        self.X = {}
        self.y = {}
        
        os.makedirs("files/output", exist_ok=True)
        os.makedirs("files/models", exist_ok=True)

        mlflow.set_tracking_uri(uri=tracking_uri)
        mlflow.set_experiment("SECOP_I_MLP_Predictor")

    def _load_and_clean_split(self, filename):
        filepath = os.path.join(self.data_dir, filename)
        df = pd.read_csv(filepath, sep=';', index_col=False)
        df.dropna(inplace=True)
        if "%PO" in df.columns:
            df.rename(columns={"%PO": "% adjudicacion"}, inplace=True)
        return df

    def prepare_data(self, train_file, val_file, test_file):
        logging.info("Loading and preparing datasets...")
        
        df_train = self._load_and_clean_split(train_file)
        df_val = self._load_and_clean_split(val_file)
        df_test = self._load_and_clean_split(test_file)

        
        # 1. We extract the values as a 2D array (required by StandardScaler)
        y_train_raw = df_train[["% adjudicacion"]].values.astype('float32')
        y_val_raw = df_val[["% adjudicacion"]].values.astype('float32')
        y_test_raw = df_test[["% adjudicacion"]].values.astype('float32')

        # 2. We fit the scaler only on the training target and then transform all splits
        self.y['train'] = self.y_scaler.fit_transform(y_train_raw)
        self.y['val'] = self.y_scaler.transform(y_val_raw)
        self.y['test'] = self.y_scaler.transform(y_test_raw)

        x_train_raw = df_train.drop(self.drop_targets, axis=1)
        x_val_raw = df_val.drop(self.drop_targets, axis=1)
        x_test_raw = df_test.drop(self.drop_targets, axis=1)

        self.preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown='ignore', sparse_output=False), self.categorical_features),
            ("num", StandardScaler(), self.numerical_features)
        ])

        logging.info("Fitting preprocessor on training data...")
        # We fit the preprocessor only on the training features and then transform all splits
        self.X['train'] = self.preprocessor.fit_transform(x_train_raw).astype('float32')
        self.X['val'] = self.preprocessor.transform(x_val_raw).astype('float32')
        self.X['test'] = self.preprocessor.transform(x_test_raw).astype('float32')
        
        logging.info(f"Data prepared. Training features shape: {self.X['train'].shape}")
        return self

    def train_and_tune(self):
        logging.info("Initializing KerasRegressor and GridSearchCV...")
        
        # We pass the build_mlp_model function to KerasRegressor, which will call it with the appropriate parameters during GridSearch
        keras_reg = KerasRegressor(
            model=build_mlp_model,
            verbose=0,
            epochs=100,
            batch_size=256
        )

        param_grid = {
            "model__n_features": [self.X['train'].shape[1]], 
            "model__hidden_layer_sizes": [(128,64,32),(64,32)], 
            "model__learning_rate": [1e-3], 
            "model__dropout": [0.3], 
            "batch_size": [100], 
            "epochs": [100], 
            "model__activation": ['relu'], 
            "model__optimizer": ['adam'], 
            "model__huber_delta": [1.0, 2.0, 5.0]
        }

        grid_search = GridSearchCV(
            keras_reg, param_grid, cv=10,
            scoring="neg_mean_squared_error",
            verbose=2, n_jobs=1, error_score='raise', refit=True
        )

        early_stop = EarlyStopping(
            monitor="val_loss", patience=20, mode="min",
            restore_best_weights=True, verbose=0
        )

        logging.info("Starting MLflow Run & Training...")
        with mlflow.start_run() as run:
            grid_search.fit(
                self.X['train'], self.y['train'],
                validation_data=(self.X['val'], self.y['val']),
                callbacks=[early_stop],
                verbose=0
            )

            self.best_model = grid_search.best_estimator_
            
            for param, val in grid_search.best_params_.items():
                mlflow.log_param(param, val)

            logging.info("Evaluating Model...")
            self._evaluate_and_log_all()
            
            self._save_artifacts()
            mlflow.sklearn.log_model(self.best_model, "keras_mlp_model")
            
        logging.info(f"Training complete. MLflow Run ID: {run.info.run_id}")
        return self

    def _evaluate_and_log_all(self):
        """Internal method to generate metrics and plots for all splits."""
        self.metrics_results = []
        
        for split_name in ['train', 'val', 'test']:
            # 1.   We obtain the scaled true values (80–100) for this split
            y_true_scaled = self.y[split_name] 
            
            # 2. We make the PREDICTIONS (they will be scaled)
            y_pred_scaled = self.best_model.predict(self.X[split_name])
            
            # 3. We inverse-transform both to return to percentage values (80–100)
            y_true = self.y_scaler.inverse_transform(y_true_scaled).ravel()
            y_pred = self.y_scaler.inverse_transform(y_pred_scaled).ravel()
            
            # 4. We calculate metrics in the original scale and log them to MLflow
            mse = mean_squared_error(y_true, y_pred)
            rmse = float(np.sqrt(mse))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            mlflow.log_metric(f"mse_{split_name}", mse)
            mlflow.log_metric(f"rmse_{split_name}", rmse)
            mlflow.log_metric(f"mae_{split_name}", mae)
            mlflow.log_metric(f"r2_{split_name}", r2)
            
            self.metrics_results.append({
                "dataset": split_name, "type": "metrics",
                "mse": mse, "rmse": rmse, "mae": mae, "r2": r2
            })
            
            plot_path = f"files/output/pred_vs_real_{split_name}_keras.png"
            self._scatter_plot(y_true, y_pred, f"Predicciones vs Reales - {split_name.capitalize()}", plot_path)
            mlflow.log_artifact(plot_path)

    def _scatter_plot(self, y_true, y_pred, title, out_path):
        """Generates and saves scatter plots."""
        plt.figure(figsize=(8, 6))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([80, 100], [80, 100], 'r--', label="Ideal")
        plt.title(title)
        plt.xlabel("Valor real (% adjudicación)")
        plt.ylabel("Predicción (% adjudicación)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()

    def _save_artifacts(self):
        """Saves the JSON metrics and the compressed model."""
        json_path = 'files/output/metrics_model_keras.json'
        pd.DataFrame(self.metrics_results).to_json(json_path, orient='records', lines=True)
        mlflow.log_artifact(json_path)

        model_path = "files/models/model_keras_dl.pkl.gz"
        with gzip.open(model_path, "wb") as f:
            pickle.dump(self.best_model, f)
        mlflow.log_artifact(model_path)
        logging.info("Model and metrics saved successfully.")