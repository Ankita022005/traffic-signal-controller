import os
import ollama

# 1. resume_data.txt read kar
file_path = os.path.join(os.path.dirname(__file__), "resume_data.txt")
with open(file_path, "r", encoding="utf-8") as f:
    resume_data = f.read()

print("=== Ankita's AI Assistant is Ready ===")
print("Type 'exit' to close\n")

while True:
    # 2. User kadun prashna ghein
    user_input = input("You: ")
    
    if user_input.lower() == "exit":
        break

    # 3. Ollama la resume sobat prashna pathav
    prompt = f"You are Ankita's AI assistant. Answer ONLY based on this data:\n\n{resume_data}\n\nQuestion: {user_input}"

    response = ollama.chat(model='llama3.1:8b', messages=[
      {'role': 'user', 'content': prompt}
    ])

    print("\nAI:", response['message']['content'], "\n")