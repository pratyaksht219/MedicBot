from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_LOADER_PATH = "/Users/pratyakshtrivedi/Developer/Medic_RAG/.venv/Data/"
DB_FAISS_PATH = "/Users/pratyakshtrivedi/Developer/Medic_RAG/.venv/vector_store/db_faiss"



# Step-1: Load the data (PDF's and medical research papers) into a memory

# function to load the PDF files from the data_loader_path directory
def load_pdf_files(data):
    loader = DirectoryLoader(data,
                             glob = "*.pdf",
                             loader_cls = PyPDFLoader)
    documents = loader.load()
    return documents




# Step-2: Create the chunks from the loaded dataset

# Function to split the entire corpus into smaller chunks
# for better semantic searching
def create_chunks(corpus):

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,
                                                   chunk_overlap=50)
    chunks = text_splitter.split_documents(corpus)
    return chunks


# Step-3: Create Vector Embeddings for each chunk

# Function to get an embedding model from huggingface
def get_embedding_model():
    model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return model





# Step-4: Store the embeddings in a Vector Database (FAISS in this case)





documents = load_pdf_files(data=DATA_LOADER_PATH)
print(f"No of pages :{len(documents)}")

chunks=create_chunks(documents)
print(f"No of chunks:{len(chunks)}")

embedding_model=get_embedding_model()

db = FAISS.from_documents(documents=chunks, embedding=embedding_model)
db.save_local(DB_FAISS_PATH)



