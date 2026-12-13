from pathlib import Path
import joblib

model_path = (
    Path(__file__).resolve().parent
    / "models"
    / "sms_model.pkl"
)

model = joblib.load(model_path)

print("Welcome to ScamShield AI")
print("Type 'exit' to stop scanning.")

while True:
    message = input("\nEnter an SMS message: ").strip()

    if message.lower() == "exit":
        print("Thank you for using ScamShield AI")
        break

    if not message:
        print("Please enter a valid message.")
        continue

    prediction = model.predict([message])[0]

    if prediction == 1:
        print("Result: Potential spam")
    else:
        print("Result: Predicted legitimate")

    print("Experimental model - verify independently.")