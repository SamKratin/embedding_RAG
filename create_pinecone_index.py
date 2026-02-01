from openai import OpenAI
import csv
from pinecone import ServerlessSpec
from pinecone.grpc import PineconeGRPC as Pinecone
import os
from dotenv import load_dotenv
load_dotenv()

openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
pinecone_client = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))

index_name = "faq-index"

if index_name not in pinecone_client.list_indexes().names():
    pinecone_client.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print(f"Created index '{index_name}'")

index = pinecone_client.Index(index_name)

def load_faq_from_csv(file_path, limit=None):
    faqs = []
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            faqs.append({
                'question': row['Question'], #name of the column in CSV
                'answer': row['Answer'] #name of the column in CSV
            })
            if limit and len(faqs) >= limit:
                break
    return faqs

faq_items = load_faq_from_csv('ai_faq.csv', limit=100)

vectors_to_upsert = []
for i, item in enumerate(faq_items):
    vectors_to_upsert.append({
        'id': str(i),
        'values': openai_client.embeddings.create(
            input=item['question'],
            model="text-embedding-3-small"
        ).data[0].embedding,
        'metadata': {
            'question': item['question'],
            'answer': item['answer']
        }
    })

index.upsert(vectors=vectors_to_upsert)
print(f"Upserted {len(vectors_to_upsert)} vectors into index '{index_name}'")
print("Pinecone index setup complete.")