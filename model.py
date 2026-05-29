import pandas as pd
from transformers import AutoTokenizer, AutoModel
import torch
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("datasets.csv")
questions = df["Question"].tolist()
answers = df["Answer"].tolist()

# Load model
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).detach().numpy()

question_embeddings = [get_embedding(q) for q in questions]

def get_best_answer(user_input):
    user_embedding = get_embedding(user_input)

    similarities = [
        cosine_similarity(user_embedding, qe)[0][0]
        for qe in question_embeddings
    ]

    best_index = similarities.index(max(similarities))
    return answers[best_index]