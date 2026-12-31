import torch
import time
import numpy as np


class uinput:

    def __init__(self, model):

        self.model = model
        self.x = None

    def input(self):

        time.sleep(1)

        MI = float(input("Insert Average Income: "))
        HA = float(input("Insert Average Household Age: "))
        AR = float(input("Insert Average rooms: "))
        AB = float(input("Insert Average Bedrooms: "))
        PP = float(input("Total Population of the block: "))
        AO = float(input("Average peapol living per household: "))
        LA = float(input("Insert block Latitude: "))
        LO = float(input("Insert Block Longitude: "))

        array2tensor = np.array([MI, HA, AR, AB, PP, AO, LA, LO])

        mean = array2tensor.mean(axis=0)
        std = array2tensor.std(axis=0)
        
        array2tensor = (array2tensor - mean) / std

        self.x = torch.tensor(array2tensor, dtype=torch.float32)


    def prediction(self):

        self.model.load_state_dict(
                torch.load("Data/brain.pth", map_location="cpu", weights_only=True)
            )

        self.model.eval()

        with torch.no_grad():

            prediciton = self.model(self.x)

            price_usd = prediciton.item() * 100000

        print(f"[bold greenHouse price is:   {price_usd}[/bold green]")
        time.sleep(2)


