import streamlit as st
from agents import RetrievalAgent, SummaryAgent, AnswerAgent

# Initialize agents
retrieval_agent = RetrievalAgent()
summary_agent = SummaryAgent()
answer_agent = AnswerAgent()

st.set_page_config(page_title="Multi-Agent Workflow", layout="centered")

st.title("🤖 Multi-Agent AI Workflow")

query = st.text_input("Ask a Question")

if st.button("Run Workflow"):

    if query:

        with st.spinner("Retrieval Agent Searching..."):
            docs = retrieval_agent.retrieve(query)

        combined_text = " ".join(docs)

        with st.spinner("Summary Agent Summarizing..."):
            summary = summary_agent.summarize(combined_text)

        with st.spinner("Answer Agent Generating..."):
            answer = answer_agent.generate_answer(query, summary)

        st.subheader("📄 Retrieved Documents")

        for doc in docs:
            st.write("- ", doc)

        st.subheader("📝 Summary")
        st.write(summary)

        st.subheader("🤖 Final Answer")
        st.write(answer)