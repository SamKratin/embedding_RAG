from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
text = "The quick brown fox jumped over the lazy dog"
response = client.embeddings.create(
    input=text,
    model="text-embedding-3-small"
)

embedding = response.data[0].embedding

print(embedding[0:5])  # Print the first 10 dimensions of the embedding
print(len(embedding))    # Print the total number of dimensions in the embedding