# 🤖 Bedrock RAG Engine: Contextual AI for Documents

This project implements a Retrieval-Augmented Generation (RAG) application that allows users to chat with their PDF documents. It leverages the secure and scalable foundation of **AWS Bedrock** for high-performance large language models (Claude 3 Haiku, Llama 3 8B) and Amazon Titan embeddings. LangChain orchestrates the RAG pipeline, using FAISS for efficient vector storage and retrieval, and Streamlit provides a user-friendly interface.

## Prerequisites

Before running the application, ensure you have the following installed and configured:

1. **Conda/Miniconda:** Used for managing the Python environment.

2. **AWS Account & Credentials:**

   * You must have an AWS account with configured credentials (e.g., via the AWS CLI or environment variables) that the application can access.

   * **Note on Authentication:** The AWS SDK (Boto3) uses a "Default Credential Provider Chain," meaning it automatically searches for credentials in your environment (e.g., environment variables, `~/.aws/credentials` file, or an attached IAM role if running on EC2/Lambda) without requiring them to be explicitly passed in the code.

   * Your IAM user/role must have permissions to use the **Amazon Bedrock** service, specifically the `bedrock:InvokeModel` action for the selected models (Titan, Claude 3 Haiku, Llama 3 8B).

3. **Data:** Create a directory named `data/` in the root of the project and place your PDF files inside it.

## 1. Environment Setup

First, create and activate a dedicated Conda environment for the project.

Create the Conda environment
conda create --name rag-bedrock python=3.10

Activate the environment
conda activate rag-bedrock

## 2. Installation of Dependencies

This project requires a mix of Conda and Pip installations to correctly handle `faiss-cpu` dependencies.

### Step 2.1: Conda Installation (Core Libraries & FAISS)

Use `conda install` with the `conda-forge` channel for core libraries and to ensure `faiss-cpu` is compiled correctly.
```sh
 conda install -c conda-forge langchain langchain-community pypdf streamlit faiss-cpu
```
### Step 2.2: Pip Installation (AWS SDKs)

Use `pip` to install the AWS CLI and the Boto3 SDK, which handles the connection to AWS Bedrock.
```sh
pip install awscli boto3
```
## 3. Configure AWS Credentials

Ensure your AWS credentials are set up. The application typically looks for credentials in the following order:

1. Environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)

2. AWS credentials file (`~/.aws/credentials`)

3. IAM role (if running on EC2, ECS, or SageMaker)

You can configure them using the AWS CLI:

```sh
aws Configure
```
## 4. Running the Application

### Step 4.1: Prepare Documents

Make sure your PDF files are placed in the `data/` directory.

### Step 4.2: Run the Streamlit App

Execute the Python file using the Streamlit command:
```sh
streamlit run app.py
```
### Step 4.3: Usage

1. The Streamlit interface will open in your web browser.

2. In the sidebar, click the **Vectors Update/Create** button. This step processes your PDFs, creates embeddings using Amazon Titan, and saves the vector store locally as `faiss_index/`.

3. Once the vector store is ready, enter your question into the text area.

4. Choose your desired LLM by clicking either **Get Claude 3 Haiku Output** or **Get Llama 3 8B Output** to generate the RAG answer.