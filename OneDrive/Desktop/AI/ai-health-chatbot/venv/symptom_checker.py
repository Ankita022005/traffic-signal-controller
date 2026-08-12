import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Red-flag symptoms for immediate triage
EMERGENCY_KEYWORDS = [
    "chest pain", "shortness of breath", "severe bleeding", 
    "fainting", "paralysis", "slurred speech", "sudden numbness", "coughing blood"
]

class SymptomCheckerBot:
    def __init__(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        self.vectorstore = Chroma(
            persist_directory="./chroma_db", 
            embedding_function=self.embeddings
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 2})
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.1)

        self.prompt_template = PromptTemplate(
            template="""
            You are a helpful and cautious AI Medical Assistant. Use ONLY the provided context to offer preliminary health guidance.

            Context:
            {context}

            User Query: {question}

            Format your response clearly as:
            - **Disclaimer:** State you are an AI, not a doctor.
            - **Possible Considerations:** Mention 1-2 potential conditions based on context.
            - **General Self-Care:** Provide simple non-medical care steps.
            - **Specialist Referral:** Suggest the right doctor type to visit.
            """,
            input_variables=["context", "question"]
        )

    def check_emergency(self, query: str) -> bool:
        """Scan input for life-threatening symptom keywords."""
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in EMERGENCY_KEYWORDS)

    def get_response(self, query: str) -> str:
        # Step 1: Safety check
        if self.check_emergency(query):
            return (
                "🚨 **EMERGENCY ALERT** 🚨\n\n"
                "Your symptoms may indicate a critical medical emergency. "
                "Please call your local emergency services (e.g., 911 / 112) or go to the nearest emergency room immediately."
            )

        # Step 2: Retrieve context
        retrieved_docs = self.retriever.get_relevant_documents(query)
        context_str = "\n\n".join([doc.page_content for doc in retrieved_docs])

        # Step 3: Generate structured response
        formatted_prompt = self.prompt_template.format(
            context=context_str, 
            question=query
        )
        response = self.llm.invoke(formatted_prompt)
        return response.content