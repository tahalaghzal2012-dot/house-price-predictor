# California Housing Price Prediction

A machine learning project built with Python and PyTorch to predict California housing values using a neural network.

## About the Project

This project uses the California Housing dataset to train a neural network that predicts median house values based on eight input features.

The model is implemented and trained independently using PyTorch.

## Dataset

The dataset contains eight features:

- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Average Occupancy
- Latitude
- Longitude

**Target:** Median house value for a California block group.

## Model Architecture

- Input layer: 8 features
- Hidden layers: [Add your layer sizes]
- Output layer: 1 prediction
- Framework: PyTorch
- Optimizer: Adam
- Loss function: Mean Squared Error (MSE)
- Learning rate: 0.001

## Training

The initial experiment trains the model using the full dataset.

- Epochs: [Your final epoch count]
- Initial training loss: [Your initial loss]
- Final training loss: [Your final loss]

**Note:** This is an initial training experiment. Its predictive performance on unseen data has not yet been independently evaluated.

## Project Structure

```text
california-housing/
├── model.py
├── README.md
└── ...
```

## Future Improvements

- Implement a proper training/testing split.
- Evaluate predictions on unseen data.
- Calculate MAE, MSE and R².
- Experiment with model architecture and hyperparameters.

## Technologies

- Python
- PyTorch
- Scikit-learn
- NumPy

## Author

Created as an independent machine learning learning project.