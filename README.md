# Enterprise Knowledge Base Q&A Assistant

A Streamlit application that lets users ask questions against an Amazon Bedrock Knowledge Base.

The app uses Amazon Bedrock RetrieveAndGenerate to retrieve relevant document context and generate grounded answers.

## Features

- Chat-style Streamlit interface
- Amazon Bedrock Knowledge Base integration
- Source/citation display for retrieved document chunks
- Environment-based configuration
- Local development setup with `requirements.txt`

## Project Structure

```text
enterprise-knowledge-assistant/
|-- app.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- amazon_bedrock_KB.jpg
|-- sreamlit_UI.jpg
|-- Zoom Power_compressed.pdf
`-- README.md
```

## Environment Setup

Create a local `.env` file from the example:

```bash
copy .env.example .env
```

Update `.env` with your AWS and Bedrock settings:

```env
AWS_REGION=us-east-1
KNOWLEDGE_BASE_ID=your-knowledge-base-id
MODEL_ARN=your-model-or-inference-profile-arn
AWS_ACCESS_KEY_ID=your-access-key
AWS_SECRET_ACCESS_KEY=your-secret-key
AWS_SESSION_TOKEN=your-session-token
```

AWS credentials are optional if your machine or server already has AWS credentials configured through the AWS CLI, environment variables, or an IAM role.

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at:

```text
http://localhost:8501
```

## GitHub Setup

This project is prepared as an independent repository. Add your own GitHub repository as the remote before pushing:

```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin master
```

Do not commit `.env` or real AWS credentials.
