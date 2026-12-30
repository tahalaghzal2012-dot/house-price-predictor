from model.ai_model import AIBrain
from Evaluation.eval import EvalStep
from rich import print
import os
import sys
import time as t
runing = True

def brain_exists() -> bool:
    base_dir = (
        os.path.dirname(sys.executable)
        if getattr(sys, "frozen", False)
        else os.path.dirname(os.path.abspath(__file__))
    )
    return os.path.isfile(os.path.join(base_dir, "Data", "brain.pth"))

brain = AIBrain()
evaluation = EvalStep(brain.model)

while runing:

    print("[bold green]Welcome to House price predictore [/bold green]")
    print()
    print("----------------1 Train Model ---------------")
    print("----------------2 Evaluate Model ------------")
    print("----------------3 Exit ----------------------")
    print("-----User Input is coming soon [rocket]------ ")

    UI = input("Insert Your Choice: ")
    if UI == "1":

        result_checking = brain_exists()

        if result_checking:
            print("Are Your Sure? The Old Training Data will be permanatly removed? (y/n)")
            u = input("Your choice: ").lower()

            if u == "y":

                print("Training Will Start in...")
                t.sleep(1)
                print("5")
                t.sleep(1)
                print("4")
                t.sleep(1)
                print("3")
                t.sleep(1)
                print("2")
                t.sleep(1)
                print("1")
                os.remove("Data/brain.pth")
                print("Training start")
                brain.training()
            if u == "n":
                continue
        if not result_checking:
            print("Training Will Start in...")
            t.sleep(1)
            print("5")
            t.sleep(1)
            print("4")
            t.sleep(1)
            print("3")
            t.sleep(1)
            print("2")
            t.sleep(1)
            print("1")
            print("Training start")
            brain.training()
    elif UI == "2":

        evaluation.Evaluation()

    elif UI == "3":

        print("Bye Bye!")
        t.sleep(1)
        sys.exit(0)

    else:
        print("Please Insert Somthing Valid")



                