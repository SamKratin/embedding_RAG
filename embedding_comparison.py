from openai import OpenAI
import numpy as np
import os
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def create_embedding(text, model="text-embedding-3-small"):
    response = client.embeddings.create(
        input=text,
        model=model
    )
    return response.data[0].embedding

base_embedding = create_embedding("The quick brown fox jumps over the lazy dog.")

s1_embedding = create_embedding("A fast dark-colored fox leaps above a sleepy canine.")
s2_embedding = create_embedding("An apple a day keeps the doctor away.")
s3_embedding = create_embedding("Lorem ipsum dolor sit amet, consectetur adipiscing elit.")

s1_similarity = cosine_similarity(base_embedding, s1_embedding)
s2_similarity = cosine_similarity(base_embedding, s2_embedding)
s3_similarity = cosine_similarity(base_embedding, s3_embedding)

print(f"Similarity with s1: {s1_similarity}")
print(f"Similarity with s2: {s2_similarity}")
print(f"Similarity with s3: {s3_similarity}")