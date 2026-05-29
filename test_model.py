import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("STARTING CODE...")

# ✅ Load model
print("Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded ✅")

# ✅ Load PKL file
print("Loading PKL...")
with open("data.pkl", "rb") as f:
    data = pickle.load(f)

print("PKL loaded ✅")

# ✅ Extract data
questions = data["questions"]   # list of questions
answers = data["answers"]       # list of answers
embeddings = data["embeddings"] # saved embeddings

# ✅ Fix embeddings shape (VERY IMPORTANT)
embeddings = np.array(embeddings)

# if shape is (n,1,384) → convert to (n,384)
if len(embeddings.shape) == 3:
    embeddings = embeddings.reshape(embeddings.shape[0], embeddings.shape[2])

print("Embeddings shape:", embeddings.shape)

# ✅ Take user input
user_input = input("Ask something: ")

# ✅ Convert input to embedding
user_embedding = model.encode(user_input)

# convert (384,) → (1,384)
user_embedding = user_embedding.reshape(1, -1)

print("User embedding shape:", user_embedding.shape)

# ✅ Compute similarity
similarity = cosine_similarity(user_embedding, embeddings)

# ✅ Get best match index
best_index = np.argmax(similarity)

# ✅ Get answer
best_question = questions[best_index]
best_answer = answers[best_index]
best_score = similarity[0][best_index]

# ✅ Print result
print("\n----- RESULT -----")
print("Matched Question:", best_question)
print("Answer:", best_answer)
print("Similarity Score:", best_score)