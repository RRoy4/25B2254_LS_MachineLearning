import streamlit as st
import google.generativeai as genai
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple

class AcademicRetrievalEngine:
    def __init__(self, similarity_threshold: float = 0.05):
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self.knowledge_base: List[Dict[str, str]] = []
        self.document_matrix = None
        self.is_trained = False
        self.similarity_threshold = similarity_threshold

    def ingest_knowledge(self, documents: List[Dict[str, str]]):
        if not documents:
            return
        self.knowledge_base = documents
        corpus = [doc['content'] for doc in self.knowledge_base]
        self.document_matrix = self.vectorizer.fit_transform(corpus)
        self.is_trained = True

    def retrieve_context(self, query: str, top_k: int = 2) -> List[Tuple[Dict[str, str], float]]:
        if not self.is_trained:
            return []
        query_vector = self.vectorizer.transform([query])
        similarity_scores = cosine_similarity(query_vector, self.document_matrix).flatten()
        top_indices = np.argsort(similarity_scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            score = similarity_scores[idx]
            if score >= self.similarity_threshold:
                results.append((self.knowledge_base[idx], score))
        return results

st.set_page_config(page_title="AI Academic Assistant", page_icon="🎓", layout="wide")
st.title("🎓 AI Academic Assistant (RAG Engine)")
st.caption("Powered by TF-IDF Semantic Retrieval & Google Gemini")

with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter your Gemini API Key:", type="password")
    
    st.divider()
    st.subheader("📚 Loaded Course Materials")
    
    default_materials = [
        {
            "title": "Module 1: Linear Algebra in ML",
            "source": "Week 1 Lecture Notes",
            "content": "Vectors represent quantities with magnitude and direction. In machine learning, high-dimensional vectors represent features of data points. The dot product of two vectors measures directional alignment and is critical for computing projections."
        },
        {
            "title": "Module 2: NLP & Embeddings",
            "source": "Week 2 Reading Assignment",
            "content": "Word embeddings map words or phrases to numerical vectors in a continuous vector space. Semantic similarity between text chunks is frequently measured using cosine similarity, which calculates the cosine of the angle between two embedding vectors."
        },
        {
            "title": "Module 3: Overfitting and Regularization",
            "source": "Textbook Chapter 4",
            "content": "Overfitting occurs when a statistical model learns the training data too closely, capturing noise rather than underlying patterns. Regularization techniques like L1 (Lasso) and L2 (Ridge) add penalty terms to the loss function to shrink weights and prevent overfitting."
        }
    ]
    
    for doc in default_materials:
        st.markdown(f"- **{doc['title']}** *(Source: {doc['source']})*")
    
    st.info("Tip: The assistant will only answer questions based on the modules listed above to prevent hallucinations!")

if "retriever" not in st.session_state:
    retriever = AcademicRetrievalEngine()
    retriever.ingest_knowledge(default_materials)
    st.session_state.retriever = retriever

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your AI Academic Assistant. Ask me anything about your course notes (Linear Algebra, NLP, or Regularization)!"}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your lectures..."):
    if not api_key:
        st.error("⚠️ Please enter your Gemini API Key in the sidebar to generate answers.")
        st.stop()
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching lecture notes and generating explanation..."):
            try:
                retrieved_chunks = st.session_state.retriever.retrieve_context(prompt, top_k=2)
                
                if not retrieved_chunks:
                    full_response = "I couldn't find sufficient information in your ingested course notes to answer this. Please stick to topics covered in Modules 1, 2, or 3!"
                else:
                    context_text = "\n\n".join([f"Source ({doc['source']}): {doc['content']}" for doc, _ in retrieved_chunks])
                    
                    genai.configure(api_key=api_key)
                    model = genai.GenerativeModel('gemini-2.5-flash')
                    
                    system_prompt = f"""
                    You are an expert academic tutor for college students.
                    Answer the student's question using ONLY the provided academic context below.
                    Do NOT use outside knowledge. If the answer cannot be fully determined from the context, explicitly state your limitations.
                    Explain concepts clearly, concisely, and use formatting (bullet points/bold text) to make it easy to study.

                    --- ACADEMIC CONTEXT ---
                    {context_text}

                    --- STUDENT QUESTION ---
                    {prompt}
                    """
                    
                    response = model.generate_content(system_prompt)
                    
                    citations = "\n\n---\n**📚 Grounded Sources:**\n" + "\n".join([f"- *{doc['title']}* ({doc['source']}) | Relevance: `{round(score*100, 1)}%`" for doc, score in retrieved_chunks])
                    full_response = response.text + citations
                
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")