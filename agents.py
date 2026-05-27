from transformers import pipeline
from vector_store import search_documents

# Summarization Agent
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
    framework="pt"
)

# Text Generation Agent
generator = pipeline(
    "text-generation",
    model="gpt2",
    framework="pt"
)


class RetrievalAgent:

    def retrieve(self, query):
        return search_documents(query)


class SummaryAgent:

    def summarize(self, text):

        summary = summarizer(
            text,
            max_length=60,
            min_length=20,
            do_sample=False
        )

        return summary[0]["summary_text"]


class AnswerAgent:

    def generate_answer(self, query, context):

        prompt = f"""
Question: {query}

Context:
{context}

Answer:
"""

        response = generator(
            prompt,
            max_length=120,
            num_return_sequences=1,
            temperature=0.7
        )

        return response[0]["generated_text"]