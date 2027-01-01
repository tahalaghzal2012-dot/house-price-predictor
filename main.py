from model.ai_model import AIBrain
from Evaluation.eval import EvalStep
from user_input.user import uinput
from rich import print
import os
import sys
import time as t

runing = True


def Datachecker():
    if os.path.isdir("Data"):
        pass
    else:
        print(
            "Missing Data/ folder in the main directory, please recreat it with this exact name'Data'."
        )
        sys.exit(1)


def brain_exists() -> bool:
    base_dir = (
        os.path.dirname(sys.executable)
        if getattr(sys, "frozen", False)
        else os.path.dirname(os.path.abspath(__file__))
    )
    return os.path.isfile(os.path.join(base_dir, "Data", "brain.pth"))


brain = AIBrain()
evaluation = EvalStep(brain.model)
uin = uinput(brain.model)


try:
    while runing:

        print("[bold green]Welcome to House price predictore [/bold green]")
        print()
        print("----------------1 Train Model ---------------")
        print("----------------2 Evaluate Model ------------")
        print("----------------3 User Input----------------- ")
        print("----------------4 Exit ----------------------")

        UI = input("Insert Your Choice: ")
        if UI == "1":

            result_checking = brain_exists()

            if result_checking:
                print(
                    "Are Your Sure? The Old Training Data will be permanatly removed? (y/n)"
                )
                u = input("Your choice: ").lower()

                if u == "y":

                    print("Training Will Start in...")
                    for i in range(1, 6, 1):
                        print(i)
                        t.sleep(1)

                    os.remove("Data/brain.pth")
                    print("[bold red]Deleting Old training data...[/bold red]")
                    t.sleep(1)
                    print("Old data got deleted")
                    print("[bold green]Training start[/bold green]")
                    t.sleep(1)
                    brain.training()
                elif u == "n":
                    continue
                else:
                    print("Please Insert Somthing Valid..")
                    continue
            if not result_checking:
                print("Training Will Start in...")
                for i in range(1, 6, 1):
                    print(i)
                    t.sleep(1)

                print("1")
                print("Training start")
                brain.training()
        elif UI == "2":
            evaluation.DataLoader()
            evaluation.Evaluation()

        elif UI == "3":
            uin.input()
            uin.prediction()

        elif UI == "4":

            print("Bye Bye!")
            t.sleep(1)
            sys.exit(0)

        else:
            print("Please Insert Somthing Valid")

except KeyboardInterrupt:
    print()
    print()
    print("[bold red]ctrl+c detected, cleaning up befor quitting...[/bold red] ")
    t.sleep(2)
    sys.exit(0)
