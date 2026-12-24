"""Quick command-line check of the saved model, without starting the API."""
from app import EXAMPLE, Customer, predict

if __name__ == "__main__":
    print(predict(Customer(**EXAMPLE)).model_dump())
