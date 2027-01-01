import torch
import numpy as np
import sys


class EvalStep:

    def __init__(self, model):

        self.model = model

    def DataLoader(self):

        try:

            with np.load("Data/evaluation_data.npz") as data:
                x = data["x"]
                y = data["y"]
                loaded_data = data

            x_eval = torch.tensor(x, dtype=torch.float32)
            y_eval = torch.tensor(y, dtype=torch.float32)

            return x_eval, y_eval

        except FileNotFoundError:
            print(
                "Training Data's Missing...Train the model and put training data in the Data folder in the main directory"
            )
            sys.exit(1)
        except KeyError as e:
            print(
                f"Missing expected array {e} in the .npz file, please delete it and retrain the model"
            )
            sys.exit(1)
        except (EOFError, ValueError):
            print(
                "The .npz file is actually corrupted or empty, please delete it and retrain the model"
            )
            sys.exit(1)

    def Evaluation(self):

        self.model.load_state_dict(
            torch.load("Data/brain.pth", map_location="cpu", weights_only=True)
        )

        self.model.eval()

        x, y = self.DataLoader()

        with torch.no_grad():
            prediction = self.model(x)

        for i in range(100):
            print(
                f"Actual: {y[i].item():.3f} | "
                f"Predicted: {prediction[i].item():.3f}"
                f"Accuracy: {(1 - abs(prediction[i].item() - y[i].item()) / prediction[i].item()) * 100}%"
            )

        errors = prediction - y

        # Mean Absolute Error
        mae = torch.mean(torch.abs(errors))

        # Root Mean Squared Error
        rmse = torch.sqrt(torch.mean(errors**2))

        # R² Score
        ss_res = torch.sum(errors**2)
        ss_tot = torch.sum((y - y.mean()) ** 2)

        r2 = 1 - (ss_res / ss_tot)

        print("\n--- MODEL EVALUATION ---")
        print(f"MAE:  {mae.item():.4f}")
        print(f"RMSE: {rmse.item():.4f}")
        print(f"R²:   {r2.item():.4f}")
