import os
from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
DB_FAISS_PATH = "/Users/pratyakshtrivedi/Developer/Medic_RAG/.venv/vector_store/db_faiss"



# Step-1: Setup LLM
huggingface_repo_id = "tiiuae/falcon-7b-instruct"
def load_llm(repo_id=huggingface_repo_id, token=hf_token):
    llm = HuggingFaceEndpoint(
        repo_id = repo_id,
        temperature=0.6,
        max_new_tokens = 512,
        huggingfacehub_api_token=token
    )
    return llm


# Step-2: Connect LLM with FAISS and create a chain

custom_prompt_template= """
Use the pieces of information provided in the context to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Dont try to provide anything or any answer out of the given context.

context: {context}
question: {question}

Start the answer directly. No small talk please!
"""


def set_custom_prompt(prompt_template=custom_prompt_template):
    prompt = PromptTemplate(template=prompt_template,
                            input_variables=["context", "question"])
    return prompt

# Load database
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db=FAISS.load_local(DB_FAISS_PATH,
                    embedding_function=embedding_model,
                    allow_dangerous_deserialization=True)

# Create a chain
qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(huggingface_repo_id, hf_token),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 10}),
    return_source_documents=True,
    chain_type_kwargs={"prompt":set_custom_prompt(custom_prompt_template)})

# Now invoke the chain with a single query
query = input("Write query here: ")
response = qa_chain({"query": query})
print("Result:",response["result"])
print("Source Documents:",response["source_documents"])

