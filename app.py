import json
import os
import sys
import boto3
import streamlit as st

## We will be using Titan Embeddings Model To generate Embedding

# Ensure all necessary imports are present
from langchain_community.embeddings import BedrockEmbeddings
from langchain.llms.bedrock import Bedrock
from langchain_community.vectorstores import FAISS

## Data Ingestion
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Vector Embedding And Vector Store
import numpy as np # Imported but not explicitly used in provided code snippet

## LLm Models
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# --- Firebase / Canvas Note: For this RAG application, we assume the environment
# --- (AWS Bedrock, Boto3 configuration, and local file access) is correctly
# --- set up outside of the Canvas/Firestore environment, as is typical for RAG demos.
# --- The provided code uses Boto3 and local files, which are standard RAG practices.
# --- No Firestore initialization is required here.

## Bedrock Clients
# Note: Ensure your AWS CLI is configured and the current IAM role/user has
# access to the Bedrock models (amazon.titan-embed-text-v1, ai21.j2-mid-v1, meta.llama2-70b-chat-v1)
try:
    bedrock = boto3.client(service_name="bedrock-runtime", region_name="us-east-1") # Specify region for reliability
except Exception as e:
    st.error(f"Error initializing Boto3 Bedrock client: {e}")
    st.stop()

# --- MODEL ID UPDATE: Using a current Titan Embeddings model ---
bedrock_embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v2:0", client=bedrock)


## Data ingestion
def data_ingestion():
    # Make sure to create a directory named 'data' and place your PDFs inside it
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()

    # - in our testing Character split works better with this PDF data set
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000,
                                                   chunk_overlap=1000)
    
    docs = text_splitter.split_documents(documents)
    return docs

## Vector Embedding and vector store
def get_vector_store(docs):
    st.info("Creating FAISS Index...")
    vectorstore_faiss = FAISS.from_documents(
        docs,
        bedrock_embeddings
    )
    vectorstore_faiss.save_local("faiss_index")
    st.success("FAISS Index created and saved locally!")

def get_haiku_llm():
    ## Create the Anthropic Claude 3 Haiku Model
    # Haiku is efficient and a great replacement for older J2 models.
    llm = Bedrock(model_id="anthropic.claude-3-haiku-20240307-v1:0", client=bedrock,
                  model_kwargs={'max_tokens_to_sample': 512})
    
    return llm

def get_llama3_llm():
    ## Create the Llama 3 8B Instruct Model
    # --- MODEL ID UPDATE: Using Llama 3 8B Instruction model for better efficiency/availability ---
    llm = Bedrock(model_id="meta.llama3-8b-instruct-v1:0", client=bedrock,
                  model_kwargs={'max_gen_len': 512})
    
    return llm

prompt_template = """

Human: Use the following pieces of context to provide a 
concise answer to the question at the end but usse atleast summarize with 
250 words with detailed explaantions. If you don't know the answer, 
just say that you don't know, don't try to make up an answer.
<context>
{context}
</context>

Question: {question}

Assistant:"""

PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

def get_response_llm(llm, vectorstore_faiss, query):
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore_faiss.as_retriever(
            search_type="similarity", search_kwargs={"k": 3}
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    # The result is accessed via ['result'] in the provided code
    answer = qa.invoke({"query": query}) 
    return answer['result']


def main():
    st.set_page_config(page_title="Chat PDF", layout="wide")
    
    st.header("Chat with PDF using AWS Bedrock and LangChain RAG 📚")
    st.markdown("---")

    user_question = st.text_area("Ask a Question from the PDF Files:", height=100, placeholder="E.g., What is the main thesis of the document?")

    # --- Sidebar for Data/Vector Store Management ---
    with st.sidebar:
        st.title("1. Data Ingestion")
        st.markdown("Place PDFs in a folder named `data/` in the application directory.")
        
        if st.button("Vectors Update/Create"):
            with st.spinner("Processing documents and creating vector store..."):
                docs = data_ingestion()
                get_vector_store(docs)
                st.success("Vector Store is Ready!")

    # --- Main Chat Area ---
    st.title("2. Get Answer")

    col1 = st.columns(1)[0]

    with col1:
        # --- BUTTON TEXT UPDATE: Reflects the Llama 3 8B model change ---
        if st.button("Get Llama 3 8B Output"):
            if os.path.exists("faiss_index") and user_question:
                # --- SPINNER TEXT UPDATE: Reflects the Llama 3 model change ---
                with st.spinner("Waiting for Llama 3 8B Response..."):
                    # === FIX APPLIED HERE ===
                    # Added allow_dangerous_deserialization=True to address ValueError
                    faiss_index = FAISS.load_local("faiss_index", bedrock_embeddings, allow_dangerous_deserialization=True)
                    # --- FUNCTION CALL UPDATE: Changed to the Llama 3 function (now using 8B) ---
                    llm = get_llama3_llm()
                    
                    response = get_response_llm(llm, faiss_index, user_question)
                    # --- HEADER TEXT UPDATE: Reflects the Llama 3 8B model change ---
                    st.subheader("Llama 3 8B Response:")
                    st.write(response)
                    st.success("Done")
            else:
                st.warning("Please create the FAISS index first or enter a question.")


if __name__ == "__main__":
    main()