import joblib

# Load trained model
model = joblib.load("models/spam_model.pkl")

print("\n📱 SMS Spam Detector")
print("----------------------")

while True:
    msg = input("\nEnter SMS (type 'exit' to stop): ")

    if msg.lower() == "exit":
        print("Goodbye 👋")
        break

    prediction = model.predict([msg])[0]

    if prediction == "spam":
        print("🚫 SPAM")
    else:
        print("✅ HAM (Not Spam)")