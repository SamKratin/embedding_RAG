from openai import OpenAI
import os
from dotenv import load_dotenv
from pinecone import Pinecone
import sys 
load_dotenv()

PINECONE_INDEX= "faq-index"
PINECONE_REGION= "us-east-1"
TOP_K=5
THRESHOLD=0.55

try:
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    pinecone_client = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))

    index = pinecone_client.Index(PINECONE_INDEX)
except Exception as e:
    print(f"Помилка при ініціалізації клієнтів: {str(e)}")
    sys.exit(1)

def generate_embedding(question: str, model: str = "text-embedding-3-small"):
    try:
        response = client.embeddings.create(
            input=question,
            model=model
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Помилка при генерації ембеддингу: {str(e)}")
        return None

def search_faq(question: str, top_k: int = TOP_K, threshold: float = THRESHOLD):
    embedding = generate_embedding(question)
    if embedding is None:
        return []

    try:
        results = index.query(
            vector=embedding,
            top_k=top_k,
            include_metadata=True
        )
    except Exception as e:
        print(f"Помилка при пошуку в індексі Pinecone: {str(e)}")
        return []
    
    matches = results.get('matches', [])
    if not matches:
        print("Немає збігів у індексі Pinecone.")
        return []
    
    relevant_results = []

    print('Резульати Pinecone:')
    for match in matches:
        score = match.get('score', 0)
        metadata = match.get('metadata', {})
        print(f" (Score: {score:.4f} | Answer: {metadata.get('answer', 'N/A')})")

        if score >= threshold:
            relevant_results.append({
                'question': metadata.get('question', ''),
                'answer': metadata.get('answer', ''),
                'score': score
            })
    return relevant_results

def generate_response_with_llm(question: str, context: str, model: str = "gpt-4o-mini") -> str:
    
    system_prompt = """Ти є дружелюбним асистентом FAQ-бота для AI компанії. Користувачі задають тобі питання про послуги, ціни, умови та інше. 
    Відповідай чітко (2-3 речення) по суті і максимально люб'язно. 
    Звертайся до користувача у другій особі (ви/ти). Якщо питання не пов'язане з інформацією в контексті, скажи це чесно."""

    user_prompt = f"""Ось інформація, яка може допомогти тобі відповісти на питання користувача:
    {context}
    Відповідь на питання користувача: {question}
    """

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )
        response_text = response.choices[0].message.content.strip()
        response_text = response_text.replace("\n\n", "\n")

        return response_text
    
    except Exception as e:
        return f"Вибачте, сталася помилка при генерації відповіді: {str(e)}."
    
def process_question(question: str):
    faq_results = search_faq(question)
    
    if faq_results:
        context = "\n".join([f"Q: {r['question']}\nA: {r['answer']}" for r in faq_results])
    else:
        context = "Вибачте, я не зміг знайти відповідну інформацію у FAQ."

    final_response = generate_response_with_llm(question, context)
    return final_response

def print_welcome_message():
    print("Ласкаво просимо до FAQ-бота AI компанії!")
    print("Введіть ваше питання")
    print("Щоб вийти, введіть 'quit','exit' або натисніть Ctrl+C.")

def get_user_input() -> str:
    try:
        user_input = input("\nВаше питання: ").strip()
        return user_input
    except (KeyboardInterrupt, EOFError):
        print("\nВихід з програми. До побачення!")
        sys.exit(0)

def main_loop():
    print_welcome_message()
    while True:
        question = get_user_input()
        if question.lower() in ['quit', 'exit']:
            print("Вихід з програми. До побачення!")
            break

        response = process_question(question)
        print(f"\nВідповідь:\n{response}\n")

try:
    if __name__ == "__main__":
        main_loop()
except KeyboardInterrupt:
    print("\nВихід з програми. До побачення!")
    sys.exit(0)
except Exception as e:
    print(f"Сталася непередбачена помилка: {str(e)}")
    sys.exit(1)