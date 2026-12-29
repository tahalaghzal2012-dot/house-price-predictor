import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import torch.nn as nn
import time
import numpy as np

housing = fetch_california_housing()



x = torch.tensor(housing.data, dtype=torch.float32)
y = torch.tensor(housing.target, dtype=torch.float32).unsqueeze(1)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


mean = x_train.mean(dim=0)
std = x_train.std(dim=0)

x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

#y_train = (x_train - mean) / std

np.savez("Data/eval_data.npz",
         x=x_test.numpy(),
         y=y_test.numpy(),
         std=std.numpy(),
         mean=mean.numpy())

assert x_train.shape[0] == y_train.shape[0]
assert x_test.shape[0] == y_test.shape[0]

assert x_train.shape[1] == 8
assert x_test.shape[1] == 8

assert torch.all(std > 0)

dataset = TensorDataset(x_train,y_train)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)


model = nn.Sequential(
    nn.Linear(8, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)


lossfn = nn.MSELoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


for epoch in range(300):
    total_loss = 0
    for batch_x, batch_y in dataloader:

        optimizer.zero_grad()

        prediction = model(batch_x)

        loss = lossfn(prediction, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch + 1} | Loss: {avg_loss:.4f}")

torch.save(model.state_dict(), "Data/brain.pth")

print("Model Trained And Saved Succesfully!")
time.sleep(1)



