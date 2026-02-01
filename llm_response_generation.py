from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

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
    
    
    
    