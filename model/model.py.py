import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_california_housing
import torch.nn as nn
import time

housing = fetch_california_housing()



x = torch.tensor(housing.data, dtype=torch.float32)
y = torch.tensor(housing.target, dtype=torch.float32).unsqueeze(1)

print(x.size)
print(y.size)

mean = x.mean(dim=0)
std = x.std(dim=0)

x = (x - mean) / std

dataset = TensorDataset(x,y)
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

torch.save(model.state_dict(), "trained_brain.pth")

print("Model Trained And Saved Succesfully!")
time.sleep(1)



