# House Price Predictor

A neural-network-based house price prediction project developed using Python and PyTorch, trained on the California Housing dataset.

**Current Version:** `v1.1.0`

## Overview

House Price Predictor is a machine learning application designed to predict housing prices using a neural network.

The project has evolved from an initial model-training experiment into a modular application with separated model, evaluation, and application logic.

## Features

- Neural network built with PyTorch.
- Model training and evaluation.
- Object-Oriented Programming (OOP) integration.
- Modular multi-file architecture.
- Model persistence using PyTorch.
- Evaluation metrics:
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
  - R² Score
- Command-line application interface.
- Centralized application management through `main.py`.

## Project Structure

```text
House-Price-Predictor/
│
├── assets/
│
├── Data/
│   ├── brain.pth
│   └── evaluation_data.npz
│
├── Evaluation/
│   └── eval.py
│
├── model/
│   └── ai_model.py
│
├── .gitignore
├── main.py
└── README.md
```

## Model Evaluation

Current evaluation results:

| Metric | Result |
|---|---:|
| MAE | 0.3519 |
| RMSE | 0.5165 |
| R² | 0.7965 |

The model currently achieves an R² score of approximately 0.80 on its evaluation dataset.

## Installation

Clone the repository:

```bash
git clone https://github.com/tahalaghzal2012-dot/house-price-predictor
cd house-price-predictor
```

Install dependencies:

```bash
pip install torch numpy scikit-learn
```

## Running the Application

Execute the main application:

```bash
python main.py
```

The application currently provides three options:

1. Train Model
2. Evaluate Model
3. Exit

## Technologies Used

- **Python:** Core programming language.
- **PyTorch:** Neural network implementation and training.
- **NumPy:** Numerical operations and data handling.
- **Scikit-learn:** Dataset loading and data preprocessing.

## Development Roadmap

### Current Release: v1.1.0

- Integrated application entry point.
- Introduced OOP-based organization.
- Separated model and evaluation components.
- Integrated multiple modules into one application.
- Established a more maintainable project structure.

### Planned Improvements

- Fix remaining application bugs.
- Improve neural network architecture.
- Improve prediction performance.
- Implement custom user input.
- Expand evaluation functionality.
- Improve application usability.

## Current Limitations

- Custom user-provided house features are not yet supported.
- The model is still undergoing development.
- Some known application bugs remain.

## Version History

| Version | Description |
|---|---|
| v1.0.0 | Initial model and application release |
| v1.1.0 | OOP integration, modular architecture and main application integration |

---

**Project Status:** Active Development

**Developer:** Taha

