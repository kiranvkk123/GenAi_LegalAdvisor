from langchain_huggingface.embeddings import HuggingFaceEmbeddings

def get_embedding_model():
    return HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")

embedding_model = get_embedding_model()


