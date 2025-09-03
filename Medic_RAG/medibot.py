import streamlit as st
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
l
# load environment variables
load_dotenv()
# Path for the vectorstore
DB_FAISS_PATH = "/Users/pratyakshtrivedi/Developer/Medic_RAG/.venv/vector_store/db_faiss"

# System prompt
CUSTOM_PROMPT = """
Use the pieces of information provided in the context to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Don't provide anything outside the given context.

context: {context}
question: {question}

Start the answer directly. No small talk please!
"""


@st.cache_resource
def get_vectorstore():
    try:
        embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        db = FAISS.load_local(
            DB_FAISS_PATH,
            embedding_model,
            allow_dangerous_deserialization=True
        )
        return db
    except Exception as e:
        st.error(f"Failed to load vectorstore: {str(e)}")
        return None

@st.cache_resource
def load_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("Google API key not found. Please set GOOGLE_API_KEY in your .env file.")
        return None
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-pro",
        temperature=0.6,
        max_output_tokens=512,
        google_api_key=api_key
    )

def set_custom_prompt(prompt_template=CUSTOM_PROMPT):
    return PromptTemplate(template=prompt_template,
                          input_variables=["context", "question"])

def main():
    st.title("MediBot")
    st.write("Welcome to MediBot!")

    # Maintain chat history
    if 'message' not in st.session_state:
        st.session_state['message'] = []

    for message in st.session_state['message']:
        st.chat_message(message['role']).markdown(message['content'])

    prompt = st.chat_input("Ask your Query: ")

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state['message'].append({'role': 'user', 'content': prompt})

        try:
            vectorstore = get_vectorstore()
            llm = load_llm()

            if not vectorstore or not llm:
                return

            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectorstore.as_retriever(search_kwargs={"k": 10}),
                return_source_documents=True,
                chain_type_kwargs={"prompt": set_custom_prompt()}
            )
            response = qa_chain.invoke({"query": prompt})

            result = response['result']
            source_documents = response['source_documents']

            sources = "\n\n".join([doc.page_content for doc in source_documents])
            result_to_show = f"**Answer:**\n{result}\n\n**Sources:**\n{sources}"

            st.chat_message("assistant").markdown(result_to_show)
            st.session_state['message'].append({'role': 'assistant', 'content': result_to_show})

        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()