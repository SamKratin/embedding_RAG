from openai import OpenAI
import csv
import os
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

def load_faq_from_csv(file_path, limit=None):
    faqs = []
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            faqs.append({
                'question': row['Question'], #name of the column in CSV
                'answer': row['Answer'] #name of the column in CSV
            })
    return faqs

def create_embedding(faqs, model="text-embedding-3-small"):

    questions = [item['question'] for item in faqs]

    response = client.embeddings.create(
        input=questions,
        model=model
    )

    result = []

    for i, item in enumerate(response.data):
        result.append({
            'question': faqs[i]['question'],
            'answer': faqs[i]['answer'],
            'question_embedding': item.embedding
        })

    return result

faqs = load_faq_from_csv('ai_faq.csv')
faqs_with_embeddings = create_embedding(faqs)
for faq in faqs_with_embeddings:
    print(f"Question: {faq['question']}")
    print(f"Answer: {faq['answer']}")
    print(f"Embedding (first 5 dimensions): {faq['question_embedding'][:5]}")
    print()