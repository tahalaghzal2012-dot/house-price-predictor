import torch
import torch.nn as nn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time

class AIBrain:

    def __init__(self):

        self.model = nn.Sequential(
            nn.Linear(8, 20),
            nn.ReLU(),

            nn.Linear(20, 20),
            nn.ReLU(),

            nn.Linear(20, 8),
            nn.ReLU(),

            nn.Linear(8, 1),
        )

        self.lossfn = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.epoch_range = 300

    def datasets(self):

        housing = fetch_california_housing()
        x = torch.tensor(housing.data, dtype=torch.float32)
        y = torch.tensor(housing.target, dtype=torch.float32).unsqueeze(1)

        x_train, x_eval, y_train, y_eval = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42
        )

        mean = x_train.mean(dim=0)
        std = x_train.std(dim=0)


        torch.save({
         "mean": mean,
         "std": std
        }, "Data/normalization.pth")

        x_train = (x_train - mean) / std
        x_eval = (x_eval - mean) / std

        np.savez("Data/evaluation_data.npz",
                 x=x_eval.numpy(),
                 y=y_eval.numpy())

        dataset = TensorDataset(x_train, y_train)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

        return dataloader

    def training(self):

        dloader = self.datasets()

        for epoch in range(self.epoch_range):

            total_loss = 0
            
            for batch_x, batch_y in dloader:

                self.optimizer.zero_grad()

                prediction = self.model(batch_x)

                loss = self.lossfn(prediction, batch_y)

                loss.backward()

                self.optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(dloader)
            
            print(f"Epoch {epoch + 1} | Loss: {avg_loss:.4f}")

        torch.save(self.model.state_dict(),"Data/brain.pth")

        print("Model Brain Saved Succesfully, Ready To Evaluate!")
        time.sleep(2)





