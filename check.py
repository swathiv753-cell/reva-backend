import pickle

with open("data.pkl", "rb") as f:
    data = pickle.load(f)

print("Loaded successfully ✅")
print(data.keys())