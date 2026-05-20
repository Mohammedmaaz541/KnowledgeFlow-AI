import logging
import os

import boto3
import streamlit as st
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REGION = os.getenv("AWS_REGION", "us-east-1")
KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID")
DEFAULT_MODEL_ARN = f"arn:aws:bedrock:{REGION}::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0"
MODEL_ARN = os.getenv("MODEL_ARN", DEFAULT_MODEL_ARN)


@st.cache_resource
def init_bedrock_client():
    """Initialize and cache the Amazon Bedrock Agent Runtime client."""
    try:
        client_kwargs = {"region_name": REGION}
        access_key = os.getenv("AWS_ACCESS_KEY_ID")
        secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        session_token = os.getenv("AWS_SESSION_TOKEN")

        if access_key and secret_key:
            client_kwargs.update(
                {
                    "aws_access_key_id": access_key,
                    "aws_secret_access_key": secret_key,
                }
            )
            if session_token:
                client_kwargs["aws_session_token"] = session_token

        return boto3.client("bedrock-agent-runtime", **client_kwargs)
    except Exception as exc:
        logger.error("Failed to initialize Bedrock client: %s", exc)
        return None


def query_knowledge_base(client, query: str, session_id: str | None = None):
    """Send a natural-language query to Amazon Bedrock Knowledge Base."""
    if not KNOWLEDGE_BASE_ID:
        raise ValueError("KNOWLEDGE_BASE_ID environment variable is missing.")

    request_payload = {
        "input": {"text": query},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": KNOWLEDGE_BASE_ID,
                "modelArn": MODEL_ARN,
            },
        },
    }

    if session_id:
        request_payload["sessionId"] = session_id

    logger.info("Querying Bedrock KB: %r", query[:50])
    return client.retrieve_and_generate(**request_payload)


def parse_citations(citations_list):
    """Extract text chunks and source URIs from Bedrock citations."""
    sources = []
    if not citations_list:
        return sources

    for citation in citations_list:
        for ref in citation.get("retrievedReferences", []):
            text = ref.get("content", {}).get("text", "")
            uri = ref.get("location", {}).get("s3Location", {}).get(
                "uri",
                "Knowledge Base document",
            )
            if text:
                sources.append({"text": text, "uri": uri})

    return sources


def render_sources(sources):
    if not sources:
        return

    with st.expander("View Sources"):
        for idx, source in enumerate(sources, start=1):
            st.markdown(f"**Source {idx}:** `{source['uri']}`")
            st.info(source["text"])


def main():
    st.set_page_config(
        page_title="Enterprise Knowledge Assistant",
        page_icon="KB",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.title("Enterprise KB")
        st.markdown("---")
        st.markdown(
            "**Zoom Power General Trading LLC**\n\n"
            "Securely query private product catalogues, manuals, and company documentation.\n\n"
            "Responses are grounded in the configured Amazon Bedrock Knowledge Base."
        )
        st.markdown("---")
        st.markdown("**How to use:**")
        st.markdown(
            "1. Enter your question below.\n"
            "2. Read the synthesized answer.\n"
            "3. Expand 'View Sources' to audit the document chunks used for the response."
        )
        if st.button("Clear Conversation", type="primary"):
            st.session_state.messages = []
            st.session_state.session_id = None
            st.rerun()

    st.title("Enterprise Knowledge Assistant")
    st.caption("Powered by Amazon Bedrock")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = None

    client = init_bedrock_client()

    if not KNOWLEDGE_BASE_ID:
        st.warning("**System Configuration Required:** Set `KNOWLEDGE_BASE_ID` in your `.env` file.")
        st.stop()

    if not client:
        st.error("**System Error:** Cannot connect to AWS Bedrock. Check your AWS configuration.")
        st.stop()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_sources(msg.get("citations"))

    if prompt := st.chat_input("Ask about Zoom Power products, specs, or policies..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching Enterprise Knowledge Base..."):
                try:
                    response = query_knowledge_base(
                        client=client,
                        query=prompt,
                        session_id=st.session_state.session_id,
                    )

                    answer = response.get("output", {}).get(
                        "text",
                        "No information found in the knowledge base.",
                    )
                    parsed_sources = parse_citations(response.get("citations", []))

                    if "sessionId" in response:
                        st.session_state.session_id = response["sessionId"]

                    st.markdown(answer)
                    render_sources(parsed_sources)

                    if parsed_sources:
                        citations = parsed_sources
                    else:
                        citations = []
                        if answer != "No information found in the knowledge base.":
                            st.caption(
                                "No direct quotes were cited, but the response was synthesized from available context."
                            )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "citations": citations,
                        }
                    )

                except ClientError as exc:
                    logger.error("AWS API Error: %s", exc)
                    message = exc.response.get("Error", {}).get("Message", str(exc))
                    st.error(
                        "AWS API Error: Ensure your IAM role has `bedrock:RetrieveAndGenerate` "
                        f"permission. Details: {message}"
                    )
                except Exception as exc:
                    logger.error("Unexpected Error: %s", exc)
                    st.error("An unexpected application error occurred while processing your request.")


if __name__ == "__main__":
    main()
