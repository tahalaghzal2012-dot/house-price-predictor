# 🏠 House Price Predictor

**Version 1.2.0**

A house price prediction application built with Python and PyTorch. It uses a neural network trained on housing data to estimate house prices from eight input features.

## Features

- Neural network powered by PyTorch.
- Model training and evaluation.
- MAE, RMSE and R² evaluation metrics.
- Model saving and loading.
- Multiple AI Brains support.
- Organized training and evaluation workflow.
- Improved stability and bug fixes in v1.2.0.

## Multiple AI Brains 🧠

The project supports multiple trained AI models, called **AI Brains**.

You can keep multiple trained models with different architectures or training configurations and switch between them without changing the application code.

### How to switch between AI Brains

1. Locate the `Data` directory.
2. Find the AI Brain (`.pth` file) you want to use which is located in `older_models`.
3. Replace the existing `brain.pth` with your chosen model.
4. Rename the selected model to:

   `brain.pth`

5. Run the application.

The application will load the model stored under the expected filename.

**Important:** The selected model must be compatible with the application's expected neural network architecture, input dimensions, saved format and preprocessing. Renaming an incompatible model will not make it compatible.

## Project Structure

```text
House-Price-Predictor/
│
├── Data/
│   ├── brain.pth
│   └── ...
│
├── older_models_storage/
│   └── ...
│
├── ai_model.py
├── main.py
├── ...
│
└── README.md
```

*The structure above illustrates the main organization; additional modules may exist.*

## Running the Project

Install the required dependencies:

```bash
pip install torch numpy
```

Run the application:

```bash
python main.py
```

## Application Menu

The application currently provides:

- **Train Model:** Train a neural network using the available training data.
- **Evaluate Model:** Evaluate a trained AI Brain.
- **Exit:** Close the application.

User-provided prediction input is planned for a future release.

## Version History

### v1.2.0
- Numerous bug fixes.
- Improved application stability.
- Improved model loading and evaluation handling.
- Multiple AI Brains workflow.
- Improved file management.

### Future Release
- User input functionality.
- Interactive house price predictions.

## Technologies

- Python
- PyTorch
- NumPy

---

**House Price Predictor**

Built with Python and PyTorch.