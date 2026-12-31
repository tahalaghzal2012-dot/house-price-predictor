import torch
import time
import numpy as np
from rich import print


class uinput:

    def __init__(self, model):

        self.model = model
        self.x = None

    def input(self):

        stats = torch.load(
             "Data/normalization.pth",
             map_location="cpu",
             weights_only=True
        )

        mean = stats['mean']
        std = stats['std']

        time.sleep(1)

        prompts = [
        "Insert Average Income: ",
        "Insert Average Household Age: ",
        "Insert Average Rooms: ",
        "Insert Average Bedrooms: ",
        "Total Population of the block: ",
        "Average people living per household: ",
        "Insert block Latitude: ",
        "Insert block Longitude: "
         ]

        values = []

        try:
            for promt in prompts:
                ui = float(input(promt))
                values.append(ui)
        except ValueError:
            print("Please Insert Integers...")
            return

        array2tensor = np.array(values, dtype=np.float32)

        array2tensor = (array2tensor - mean.numpy()) / std.numpy()

        self.x = torch.tensor(
            array2tensor,
            dtype=torch.float32
        ).unsqueeze(0)
        


    def prediction(self):

        if self.x is None:
            print("Cannot predict: Invalid or missing input.")
            return

        self.model.load_state_dict(
                torch.load("Data/brain.pth", map_location="cpu", weights_only=True)
            )

        self.model.eval()

        with torch.no_grad():

            prediciton = self.model(self.x)

            price_usd = prediciton.item() * 100000

        print(f"House price is:  [bold green]{price_usd:.6f}$[/bold green]")
        time.sleep(2)


