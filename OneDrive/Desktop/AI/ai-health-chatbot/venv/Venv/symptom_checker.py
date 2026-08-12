import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

def get_medical_advice(user_query):
    try:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return "❌ Error: GEMINI_API_KEY missing in .env file."

        # Read medical KB if exists
        context = ""
        if os.path.exists("medical_kb.txt"):
            with open("medical_kb.txt", "r", encoding="utf-8") as f:
                context = f.read()

        client = genai.Client(api_key=api_key)

        prompt = f"""You are a helpful AI Health Assistant.

Medical Knowledge Base Context:
{context}

User Query:
{user_query}

Provide clear, helpful, and concise medical guidance.
Always end with a standard medical disclaimer advising the user to consult a certified doctor."""

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )

        return response.text

    except Exception as e:
        return f"❌ Error: {str(e)}"