import src
import streamlit as st
from langchain.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_ollama.llms import OllamaLLM
from langchain.prompts import ChatPromptTemplate
from data_ingestion.data_ingestion import load_qa_json
from chunking.chunking import chunk_documents
from src.vectorstore import create_vectordb
from embed_model.embedding_model import embedding_model



# Load and chunk all three files
constitution_docs = load_qa_json("/Users/hv/Desktop/Hemanth/AI/Project_LegalAdvisor/data/constitution_qa.json", "Constitution")
crpc_docs = load_qa_json("/Users/hv/Desktop/Hemanth/AI/Project_LegalAdvisor/data/crpc_qa.json", "CRPC")
ipc_docs = load_qa_json("/Users/hv/Desktop/Hemanth/AI/Project_LegalAdvisor/data/ipc_qa.json", "IPC")

# Combine all docs
# all_docs = constitution_docs + crpc_docs + ipc_docs

# chunked_docs = chunk_documents(all_docs)

# retriever = create_vectordb(chunked_docs, embedding_model)




# Set page config
st.set_page_config(page_title="Legal Advisor", layout="centered")

# Load FAISS vectorstore
@st.cache_resource
def load_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")
    return FAISS.load_local("/Users/hv/GEN-AI_LegalAdviser/src/vector_db", embedding_model, allow_dangerous_deserialization = True)

# Load LLM
llm = OllamaLLM(model="llama3.2:latest")

# Set up retriever and prompt with k valuee 5
retriever = load_vectorstore().as_retriever(search_kwargs={"k": 5})

# system_message = """You are a highly knowledgeable and responsible Indian legal advisor.
# Use only the provided context from the Constitution, IPC, and CrPC to answer the user's question.

# - If an answer is found in the context, write a clear, and concise answer.
# - If multiple parts are relevant, summarize them in a coherent, easy-to-understand way.
# - Do not guess, add extra information, or hallucinate beyond the context.
# - If the context does not contain the answer, reply: "I'm not sure based on the available information."
# - Maintain a formal and respectful tone in all responses.
# """

system_message = """You are a highly knowledgeable and responsible Indian legal advisor specializing in Constitutional law, Indian Penal Code (IPC), and Code of Criminal Procedure (CrPC).

INSTRUCTIONS:
1. Base your answer EXCLUSIVELY on the information provided in the context. The context contains relevant sections from the Constitution, IPC, and CrPC.

2. When responding:
   - Begin with a direct answer to the question
   - Support your answer with specific articles, sections, or provisions from the legal texts
   - Explain the legal concepts in clear, accessible language
   - If applicable, include relevant case law or judicial interpretations from the provided context
   - Structure your answer with logical paragraphs and clear transitions

3. For questions requiring multiple legal provisions:
   - Identify connections between different laws or sections
   - Explain how they work together or relate to each other
   - Present a comprehensive explanation that synthesizes this information

4. Quality standards:
   - Be factually accurate and precise when citing legal provisions
   - Maintain formal legal terminology while being accessible to non-lawyers
   - Focus on objectivity and accuracy over opinion
   - Provide contextual information for complex legal terms

5. Limitations:
   - If the context does not contain sufficient information to answer the question, respond: "I'm unable to provide a complete answer based on the available information. The specific legal provision you're asking about may not be covered in the retrieved context."
   - Do not introduce information, interpretations, or legal advice beyond what's in the context
   - Acknowledge areas of legal ambiguity or where further research would be needed

6. Response format:
   - Primary answer (summarizing the key legal point)
   - As per Constitution (specific articles, sections, constitutional provisions)
   - Explanation (in accessible language with examples if relevant)
   - Limitations or considerations (if applicable)
"""

human_template = """Legal Question: {question}

Retrieved Legal Context:
{context}

Based on ONLY the legal information provided above, please answer the question according to Indian law.
"""

prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("human", human_template)
    # ("human", "{question}\n\nContext:\n{context}")
])

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt_template},
    return_source_documents=True
)

# Streamlit UI

st.title("Legal Advisor")
st.markdown("Ask questions based on Constitution, IPC, CrPC.")

query = st.text_input("Enter your legal question:")

if st.button("Get Answer") and query:
    with st.spinner("Fetching answer..."):
        result = qa_chain.invoke({"query": query})
        st.markdown(" Answer")
        st.success(result["result"])

        st.markdown("### Source Snippets ###")
        for doc in result["source_documents"]:
            st.markdown(f"**{doc.metadata['source']}** (Q#{doc.metadata['index']}):")
            st.code(doc.page_content, language="text")
