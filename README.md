# Network Intrusion Detection Using PyTorch, Optuna and MLflow

## Project Overview

This project implements a Deep Learning-based Network Intrusion Detection System (NIDS) using **PyTorch**, **Optuna**, and **MLflow**. It uses the CIC-IDS2017 dataset to identify benign network traffic and different types of cyberattacks through a Multi-Layer Perceptron (MLP) neural network.

The project follows an end-to-end machine learning workflow, including data preparation, preprocessing, neural network development, model training, hyperparameter optimization, model evaluation, and experiment tracking.

A Streamlit dashboard is also developed to visualize model performance, attack classification results, training progress, and prediction demonstrations.

## Project Objectives

- Develop a deep learning model for network intrusion detection.
- Prepare and preprocess network traffic data for PyTorch.
- Implement a Multi-Layer Perceptron neural network.
- Train and evaluate a baseline model.
- Optimize hyperparameters using Optuna.
- Track experiments and model performance using MLflow.
- Evaluate the final model using multiple classification metrics.
- Develop an interactive Streamlit dashboard.

## Dataset

**Dataset:** CIC-IDS2017

**Source:** [CIC-IDS2017 Dataset on Kaggle](https://www.kaggle.com/datasets/dhoogla/cicids2017)

The dataset contains network traffic records representing benign activities and different types of cyberattacks.

The project uses a stratified sample of the dataset to maintain representation across the different traffic classes.

### Dataset Preparation

The dataset preparation workflow includes:

1. Loading and inspecting the network traffic data.
2. Creating a stratified sample.
3. Splitting the dataset into training, validation, and testing sets.
4. Handling missing and invalid feature values.
5. Encoding categorical features.
6. Preparing numerical features for neural network training.
7. Converting the processed data into NumPy arrays and PyTorch-compatible tensors.

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 45,649 |
| Validation | 9,782 |
| Testing | 9,782 |
| **Total** | **65,213** |

The split was designed to maintain class representation across the three subsets.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Preprocessing and evaluation |
| PyTorch | Neural network development and training |
| Optuna | Hyperparameter optimization |
| MLflow | Experiment tracking and model logging |
| Streamlit | Interactive dashboard |
| Plotly | Interactive visualizations |
| Matplotlib | Data visualization |
| Databricks | Cloud-based experiment tracking and execution |

## Project Architecture

The project consists of the following major stages:

1. **Data Preparation:** Creating and verifying training, validation, and testing datasets.
2. **Preprocessing:** Handling missing values, transforming numerical features, and encoding categorical features.
3. **Model Development:** Building a Multi-Layer Perceptron neural network using PyTorch.
4. **Model Training:** Training the baseline neural network and monitoring validation performance.
5. **Hyperparameter Optimization:** Using Optuna to identify better model configurations.
6. **Experiment Tracking:** Logging parameters, metrics, and model artifacts using MLflow.
7. **Model Evaluation:** Evaluating the final tuned model on the held-out test dataset.
8. **Dashboard Development:** Presenting model performance and prediction results through Streamlit.

## Deep Learning Model

The project uses a **Multi-Layer Perceptron (MLP)** for multi-class network traffic classification.

### Final Tuned Model Architecture

| Layer | Configuration |
|---|---|
| Input Layer | 88 features |
| Hidden Layer 1 | 512 neurons |
| Batch Normalization | Applied |
| Activation | ReLU |
| Dropout | 0.3368 |
| Hidden Layer 2 | 256 neurons |
| Batch Normalization | Applied |
| Activation | ReLU |
| Dropout | 0.3368 |
| Hidden Layer 3 | 64 neurons |
| Activation | ReLU |
| Output Layer | 15 classes |

**Total trainable parameters:** 195,855

### Training Configuration

- Framework: PyTorch
- Optimizer: AdamW
- Loss Function: Weighted Cross-Entropy Loss
- Learning Rate: 0.00144477
- Weight Decay: 0.00002508
- Batch Size: 256
- Maximum Epochs: 30
- Early Stopping Patience: 7
- Learning Rate Scheduler: ReduceLROnPlateau
- Training Hardware: CPU

Class weighting was used to address class imbalance during training.

## Hyperparameter Optimization Using Optuna

Optuna was used to optimize the neural network configuration.

The optimization process included five trials, with eight training epochs per trial.

### Best Hyperparameters

| Hyperparameter | Best Value |
|---|---:|
| Hidden Layer 1 | 512 |
| Hidden Layer 2 | 256 |
| Dropout | 0.33682 |
| Learning Rate | 0.00144477 |
| Weight Decay | 0.00002508 |
| Best Validation Macro F1 | 0.84562 |

The best configuration was selected using validation Macro F1 as the optimization objective.

The final tuned model was subsequently trained using the selected configuration.

## MLflow Experiment Tracking

MLflow was used to track model training and optimization experiments.

The following information was logged:

- Model hyperparameters
- Training and validation metrics
- Optuna trial results
- Final test metrics
- Trained model artifacts
- Model checkpoints
- Classification reports
- Confusion matrix results

### MLflow Experiment

**Experiment Name:** Network_Intrusion_PyTorch

**Platform:** Databricks MLflow

**Final Run:** NIDS_Final_Tuned_PyTorch_Model

[View MLflow Experiment and Final Model](https://dbc-f9c9159d-b937.cloud.databricks.com/ml/experiments/471162922155942/models/m-cab2d41d60844984a733175ec4290067?o=7474655222711428)

## Final Model Performance

The final tuned model was evaluated on the held-out test dataset.

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Test Accuracy | 95.11% |
| Macro Precision | 82.29% |
| Macro Recall | 83.79% |
| Macro F1-Score | 81.01% |
| Weighted F1-Score | 94.99% |

### Training Results

| Metric | Result |
|---|---:|
| Best Validation Macro F1 | 85.07% |
| Best Checkpoint Epoch | 16 |
| Total Training Epochs | 23 |

The results show that the tuned neural network achieved strong overall classification performance. The difference between macro and weighted F1 also highlights the challenges associated with class imbalance and rare attack categories.

## Project Reports and Visualizations

The project generates several reports to evaluate model performance and training behavior.

These include:

- Classification report
- Confusion matrix
- Test metrics
- Test predictions
- Training history
- Class distribution by dataset split
- Optuna trial results
- Prediction demonstration samples

These reports are stored in the `reports/` and `assets/` directories.

## Streamlit Dashboard

An interactive Streamlit dashboard was developed to present the project results.

### Dashboard Sections

1. **Project Overview:** Introduction, objectives, and project information.
2. **Model Performance:** Evaluation metrics and classification results.
3. **Attack Classification:** Class-wise performance and confusion matrix.
4. **Training and Optuna:** Training progress and hyperparameter optimization results.
5. **Prediction Demo:** Demonstration of predictions on prepared network traffic samples.
6. **MLflow Tracking:** Experiment tracking information and model details.

**Live Dashboard:** [Add your Streamlit Cloud URL here]

## Project Structure

```text
Network-Intrusion-Detection-PyTorch-MLflow/
│
├── assets/
│   ├── class_names.json
│   ├── classification_report.csv
│   ├── confusion_matrix.csv
│   ├── final_model_state_dict.pt
│   ├── metrics.json
│   ├── optuna_trials.csv
│   ├── test_samples.csv
│   └── training_history.csv
│
├── data/
│   └── README.md
│
├── models/
│   ├── best_pytorch_model.pt
│   ├── feature_preprocessor.joblib
│   ├── label_encoder.joblib
│   └── preprocessing_metadata.json
│
├── reports/
│   ├── class_distribution_by_split.csv
│   ├── classification_report.csv
│   ├── confusion_matrix.csv
│   ├── test_metrics.json
│   ├── test_predictions.csv
│   └── training_history.csv
│
├── src/
│   ├── data/
│   │   ├── create_splits.py
│   │   └── verify_splits.py
│   │
│   ├── evaluation/
│   │   └── evaluate_model.py
│   │
│   ├── models/
│   │   └── neural_network.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── custom_transformers.py
│   │   └── prepare_features.py
│   │
│   ├── tracking/
│   │   └── log_baseline_run.py
│   │
│   ├── training/
│   │   ├── data_loader.py
│   │   └── train_model.py
│   │
│   ├── tuning/
│   │   └── __init__.py
│   │
│   └── app.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Network-Intrusion-Detection-PyTorch-MLflow
```

### 3. Create a Virtual Environment

```bash
python -m venv .pytorch_env
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.pytorch_env\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Dashboard

```bash
streamlit run src/app.py
```

**Note:** The dashboard requires its corresponding model and asset files. Ensure these files are available in the expected project directories before running the application.

## Important Notes

- The project uses a stratified sample of CIC-IDS2017 rather than the entire original dataset for model development.
- Training was performed using CPU-based PyTorch.
- MLflow experiment tracking was performed using Databricks.
- The prediction demonstration uses prepared test samples and does not represent live network traffic monitoring.
- Dataset files and local environment folders are excluded from the GitHub repository to avoid unnecessary large uploads.

## Learning Outcomes

Through this project, we gained practical experience in:

- Deep learning for cybersecurity applications.
- Building neural networks with PyTorch.
- Preparing and transforming network traffic datasets.
- Handling imbalanced multi-class classification problems.
- Hyperparameter optimization using Optuna.
- Experiment tracking using MLflow.
- Model evaluation and performance visualization.
- Developing interactive dashboards using Streamlit.

## Team Contributions

This project was developed collaboratively by a four-member team.

The work was divided into the following areas:

1. Data preparation and preprocessing.
2. Neural network development and training.
3. Model evaluation, optimization, and MLflow tracking.
4. Dashboard development and GitHub repository integration.

## Conclusion

This project demonstrates an end-to-end deep learning workflow for network intrusion detection using PyTorch, Optuna, and MLflow.

The final tuned neural network achieved 95.11% test accuracy and an 81.01% Macro F1-score. Hyperparameter optimization improved the model's validation performance, while MLflow provided experiment tracking and model management.

The Streamlit dashboard makes the model's results and training experiments easier to explore and understand.

**Project Focus:** Deep Learning | Cybersecurity | Network Intrusion Detection | PyTorch | Optuna | MLflow