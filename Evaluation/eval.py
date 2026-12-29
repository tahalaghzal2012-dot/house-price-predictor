import numpy as np
import torch 
import torch.nn as nn
import sys

def training_data_loading():

    try:
        
        loaded_data = np.load("Data/eval_data.npz")
        x_test = torch.tensor(loaded_data['x'], dtype=torch.float32)
        y_test = torch.tensor(loaded_data['y'], dtype=torch.float32)
        std = torch.tensor(loaded_data['std'], dtype=torch.float32)
        mean = torch.tensor(loaded_data['mean'], dtype=torch.float32)

        return x_test, y_test, std, mean

    except (FileExistsError, FileNotFoundError):
        print("Training Data's Missing...Train the model and put training data in the Data folder in the main directory")
        sys.exit(1)

x_test, y_test, std, mean = training_data_loading()


model = nn.Sequential(
    nn.Linear(8, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

model.load_state_dict(
    torch.load("Data/brain.pth", map_location="cpu", weights_only=True)
)

model.eval()

with torch.no_grad():
    prediction = model(x_test)

for i in range(100):
    print(
        f"Actual: {y_test[i].item():.3f} | "
        f"Predicted: {prediction[i].item():.3f}"
    )

errors = prediction- y_test

# Mean Absolute Error
mae = torch.mean(torch.abs(errors))

# Root Mean Squared Error
rmse = torch.sqrt(torch.mean(errors ** 2))

# R² Score
ss_res = torch.sum(errors ** 2)
ss_tot = torch.sum((y_test - y_test.mean()) ** 2)

r2 = 1 - (ss_res / ss_tot)

print("\n--- MODEL EVALUATION ---")
print(f"MAE:  {mae.item():.4f}")
print(f"RMSE: {rmse.item():.4f}")
print(f"R²:   {r2.item():.4f}")
