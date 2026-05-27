from agents import RetrievalAgent, SummaryAgent, AnswerAgent

# Initialize agents
retrieval_agent = RetrievalAgent()
summary_agent = SummaryAgent()
answer_agent = AnswerAgent()

print("=" * 60)
print("MULTI-AGENT AI WORKFLOW")
print("=" * 60)

while True:

    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    print("\n[1] Retrieval Agent Searching...")

    retrieved_docs = retrieval_agent.retrieve(query)

    combined_text = " ".join(retrieved_docs)

    print("\nRetrieved Documents:")
    for doc in retrieved_docs:
        print(f"- {doc}")

    print("\n[2] Summary Agent Summarizing...")

    summary = summary_agent.summarize(combined_text)

    print("\nSummary:")
    print(summary)

    print("\n[3] Answer Agent Generating Final Response...")

    final_answer = answer_agent.generate_answer(query, summary)

    print("\nFinal Response:")
    print(final_answer)

    print("\n" + "=" * 60)