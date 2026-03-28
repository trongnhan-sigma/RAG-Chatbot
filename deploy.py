import streamlit as st
from chatbot import initialize_rag_chain
import os

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .chat-message {
        padding: 1.25rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .chat-message.user {
        background-color: #e3f2fd;
        margin-left: 2rem;
    }
    .chat-message.assistant {
        background-color: #f5f5f5;
        margin-right: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

# ================= INITIALIZE SESSION STATE =================
@st.cache_resource
def load_rag_chain():
    """Initialize RAG chain - cached to avoid reloading on every interaction"""
    try:
        rag_chain = initialize_rag_chain()
        return rag_chain
    except Exception as e:
        st.error(f"❌ Error initializing RAG chain: {str(e)}")
        return None

# ================= MAIN INTERFACE =================
def main():
    st.title(" RAG Chatbot")
    st.markdown("---")
    
    # Initialize RAG chain
    rag_chain = load_rag_chain()
    
    if rag_chain is None:
        st.error("Failed to initialize the chatbot. Please check your setup.")
        return
    
    # Initialize chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Bạn hỏi (Ask something)..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = rag_chain.invoke(prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
    
    # Sidebar with info
    with st.sidebar:
        st.markdown("### About")
        st.markdown(
            """
            This is a **RAG (Retrieval-Augmented Generation) Chatbot** that:
            - Retrieves relevant documents from your PDF collection
            - Uses **Ollama (Llama3)** for response generation
            - Provides citations for all answers
            
            **How to use:**
            1. Add PDF files to the `papers/` folder
            2. Ask questions about the content
            3. Get answers with source citations
            """
        )
        
        st.markdown("---")
        st.markdown("### Settings")
        
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
        
        st.markdown("---")
        st.markdown("### Documents Info")
        with st.expander("View documents in papers folder"):
            papers_dir = "./papers"
            if os.path.exists(papers_dir):
                pdf_files = [f for f in os.listdir(papers_dir) if f.endswith('.pdf')]
                if pdf_files:
                    for pdf in pdf_files:
                        st.text(f" {pdf}")
                else:
                    st.info("No PDF files found in papers folder")
            else:
                st.warning("papers folder not found")

if __name__ == "__main__":
    main()
