# House Price Predictor 2.2.0

A machine learning project built with Python and PyTorch that trains neural networks to predict California housing values using the California Housing dataset.

## Features

- **Model Training:** Train neural networks using the California Housing dataset.
- **Model Evaluation:** Evaluate trained models using MAE, RMSE, and R².
- **Multiple AI Brains:** Switch between different trained models by replacing the `brain.pth` file.
- **Model Saving:** Save trained models for future use.
- **Model Loading:** Load previously trained models without retraining.
- **User Input Prediction:** Enter housing-related data through the CLI and receive a price prediction.
- **Input Processing:** Prepare and normalize user input using the training data's preprocessing parameters.
- **CLI Interface:** Navigate the application's features through an interactive terminal menu.

## Requirements

- Python 3.10+
- PyTorch
- NumPy
- scikit-learn

Install dependencies:

```bash
pip install torch numpy scikit-learn
```

## Installation

Clone the repository:

```bash
git clone https://github.com/tahalaghzal2012-dot/house-price-predictor.git
```

Navigate into the project directory:

```bash
cd house-price-predictor
```

Install the required dependencies, then run:

```bash
python main.py
```

## Multiple AI Brains

The application supports different trained neural networks.

To switch between models, replace the existing `brain.pth` file inside the `Data` directory with another compatible model file, keeping the filename as `brain.pth`.

The replacement model must use a compatible architecture and input/output format.

## User Input Prediction

You can now provide housing-related data directly through the terminal.

The application processes your input and passes it through the selected trained model to generate a predicted median housing value.

**Important:** The model uses geographical-block statistics from the California Housing dataset. Its predictions represent estimated median house values for areas, not guaranteed prices for individual properties.

## Model Evaluation

The project evaluates model performance using:

- **MAE:** Mean Absolute Error.
- **RMSE:** Root Mean Squared Error.
- **R²:** Coefficient of Determination.

These metrics help measure prediction error and how well the model generalizes to evaluation data.

## Project Structure

```text
House-Price-Predictor/
│
├── Data/
│   ├── brain.pth
│   └── ...
│
├── main.py
├── ...
└── README.md
```

The exact project structure may evolve between releases.

## Disclaimer

This project is educational and experimental. Predictions are estimates based on the California Housing dataset and should not be treated as professional real-estate valuations.

## Author

Developed by [tahalaghzal2012-dot](https://github.com/tahalaghzal2012-dot).