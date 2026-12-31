# 🏠 House Price Predictor AI

A machine-learning application built with **Python and PyTorch** that predicts California housing median values using a trained neural network.

The application supports model training, performance evaluation, interchangeable model checkpoints, and predictions through user-provided input. It is also available as a standalone Windows executable.

## 🚀 Version 2.5.0

### Features

- **AI Model Training:** Train a neural network using the California Housing dataset.
- **Model Evaluation:** Evaluate performance using:
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
  - R² Score
- **User Input Prediction:** Enter housing statistics and receive a predicted median value.
- **Input Validation:** Handles invalid numerical input.
- **Model Checkpoints:** Save and load trained neural networks.
- **Multiple AI Models:** Switch between trained models by replacing `brain.pth` with another compatible checkpoint.
- **Normalization System:** Stores and reuses training normalization statistics for consistent predictions.
- **Windows Executable:** Run the application without manually launching Python.

## 🧠 How It Works

The application uses a PyTorch neural network trained on the California Housing dataset.

It takes eight input features:

1. Median Income
2. House Age
3. Average Rooms
4. Average Bedrooms
5. Population
6. Average Occupancy
7. Latitude
8. Longitude

The model processes these features and predicts the median house value for the corresponding geographical block.

**Important:** Predictions represent geographical-block median housing values, not guaranteed individual property selling prices.

## 📊 Model Evaluation

The model is evaluated using three regression metrics:

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| RMSE | Penalizes larger prediction errors |
| R² | Measures how much target variance the model explains |

Example evaluation results:

- MAE: `0.3361`
- RMSE: `0.5035`
- R²: `0.8065`

These are example results from a previous evaluation run. Actual performance depends on the trained checkpoint and evaluation data.

## 📁 Project Structure

```text
House-Price-Predictor/
│
├── Data/
│   ├── brain.pth
│   └── normalization.pth
│
├── user_input/
│   └── user.py
│
├── assets/
│   └── app_icon.ico
│
├── main.py
├── requirements.txt
└── README.md
```

The packaged release also includes the Windows executable.

## 🔄 Switching AI Models

The application supports interchangeable trained model checkpoints.

To switch models:

1. Locate the `Data` directory.
2. Replace `brain.pth` with another compatible trained model checkpoint.
3. Keep the filename exactly as `brain.pth`.
4. Launch the application again.

**Note:** The checkpoint must match the model architecture. Its normalization statistics must also correspond to the training data used for that model.

## 💻 Installation

### Option 1: Windows Executable

1. Download the Windows release.
2. Extract the downloaded archive.
3. Keep the `Data` directory alongside the executable.
4. Run `HousePricePredictor.exe`.

No separate Python installation is required.

### Option 2: Run from Source

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd House-Price-Predictor
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch:

```bash
python main.py
```

## 🛠️ Technologies

- Python
- PyTorch
- NumPy
- Scikit-learn
- Rich
- PyInstaller

## ⚠️ Disclaimer

This project is an educational machine-learning application.

Predictions are estimates based on the California Housing dataset. They should not be treated as professional property valuations or financial advice.

## 📌 Version

**Current Version: 2.5.0**

Developed as a personal machine-learning project.