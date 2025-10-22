# Bedrock RAG Engine: Contextual AI for Documents

This project implements a Retrieval-Augmented Generation (RAG) application that allows users to chat with their PDF documents. It uses LangChain for orchestrating the RAG pipeline, FAISS for vector storage and retrieval, and AWS Bedrock as the backend for both text embeddings (Titan) and the Large Language Models (LLMs) (Claude 3 Haiku and Llama 3 8B). The user interface is powered by Streamlit.

## Prerequisites

Before running the application, ensure you have the following installed and configured:

Conda/Miniconda: Used for managing the Python environment.

## AWS Account & Credentials:

You must have an AWS account with configured credentials (e.g., via the AWS CLI or environment variables) that the application can access.

Your IAM user/role must have permissions to use the Amazon Bedrock service, specifically the bedrock:InvokeModel action for the selected models (Titan, Claude 3 Haiku, Llama 3 8B).

Data: Create a directory named data/ in the root of the project and place your PDF files inside it.

1. Environment Setup

First, create and activate a dedicated Conda environment for the project.

# Create the Conda environment
conda create --name rag-bedrock python=3.10

# Activate the environment
conda activate rag-bedrock


2. Installation of Dependencies

This project requires a mix of Conda and Pip installations to correctly handle faiss-cpu dependencies.

Step 2.1: Conda Installation (Core Libraries & FAISS)

Use conda install with the conda-forge channel for core libraries and to ensure faiss-cpu is compiled correctly.

conda install -c conda-forge langchain langchain-community pypdf streamlit faiss-cpu


Step 2.2: Pip Installation (AWS SDKs)

Use pip to install the AWS CLI and the Boto3 SDK, which handles the connection to AWS Bedrock.

pip install awscli boto3


3. Configure AWS Credentials

Ensure your AWS credentials are set up. The application typically looks for credentials in the following order:

Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)

AWS credentials file (~/.aws/credentials)

IAM role (if running on EC2, ECS, or SageMaker)

You can configure them using the AWS CLI:

aws configure


4. Running the Application

Step 4.1: Prepare Documents

Make sure your PDF files are placed in the data/ directory.

Step 4.2: Run the Streamlit App

Execute the Python file using the Streamlit command:

streamlit run app.py


Step 4.3: Usage

The Streamlit interface will open in your web browser.

In the sidebar, click the Vectors Update/Create button. This step processes your PDFs, creates embeddings using Amazon Titan, and saves the vector store locally as faiss_index/.

Once the vector store is ready, enter your question into the text area.

Choose your desired LLM by clicking Get Llama 3 8B Output to generate the RAG answer.