"""
LLM Client Factory
Creates appropriate LLM client (OpenAI or Azure OpenAI) based on configuration
"""
import logging
from typing import Optional
from langchain_openai import ChatOpenAI, OpenAIEmbeddings, AzureChatOpenAI, AzureOpenAIEmbeddings
from agent_config import config

logger = logging.getLogger(__name__)

def create_chat_llm(model: Optional[str] = None, temperature: float = 0.3) -> ChatOpenAI:
    """
    Create a ChatOpenAI client (standard or Azure)
    
    Args:
        model: Model name (overrides config)
        temperature: Temperature for generation
        
    Returns:
        ChatOpenAI or AzureChatOpenAI instance
    """
    model_name = model or config.LLM_MODEL
    
    if config.USE_AZURE_OPENAI:
        if not config.AZURE_OPENAI_API_KEY:
            raise ValueError("AZURE_OPENAI_API_KEY must be set when USE_AZURE_OPENAI=True")
        if not config.AZURE_OPENAI_ENDPOINT:
            raise ValueError("AZURE_OPENAI_ENDPOINT must be set when USE_AZURE_OPENAI=True")
        
        # Use deployment name if specified, otherwise use model name
        deployment_name = config.AZURE_DEPLOYMENT_NAME or model_name
        
        logger.info(f"Using Azure OpenAI with deployment: {deployment_name}")
        
        return AzureChatOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            azure_deployment=deployment_name,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION
        )
    else:
        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY must be set when USE_AZURE_OPENAI=False")
        
        logger.info(f"Using standard OpenAI with model: {model_name}")
        
        return ChatOpenAI(
            model=model_name,
            api_key=config.OPENAI_API_KEY,
            temperature=temperature
        )

def create_embeddings(model: Optional[str] = None) -> OpenAIEmbeddings:
    """
    Create an OpenAIEmbeddings client (standard or Azure)
    Uses separate Azure endpoint for embeddings
    
    Args:
        model: Embedding model name (overrides config)
        
    Returns:
        OpenAIEmbeddings or AzureOpenAIEmbeddings instance
    """
    model_name = model or config.EMBEDDING_MODEL
    
    if config.USE_AZURE_OPENAI:
        # Use separate embedding endpoint
        api_key = config.AZURE_EMBEDDING_API_KEY
        endpoint = config.AZURE_EMBEDDING_ENDPOINT
        deployment = config.AZURE_EMBEDDING_DEPLOYMENT
        api_version = config.AZURE_EMBEDDING_API_VERSION
        
        if not api_key:
            raise ValueError("AZURE_EMBEDDING_API_KEY must be set for embeddings")
        if not endpoint:
            raise ValueError("AZURE_EMBEDDING_ENDPOINT must be set for embeddings")
        
        logger.info(f"Using Azure OpenAI Embeddings: {deployment} at {endpoint}")
        
        return AzureOpenAIEmbeddings(
            azure_endpoint=endpoint,
            azure_deployment=deployment,
            api_key=api_key,
            api_version=api_version
        )
    else:
        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY must be set when USE_AZURE_OPENAI=False")
        
        logger.info(f"Using standard OpenAI Embeddings with model: {model_name}")
        
        return OpenAIEmbeddings(
            model=model_name,
            openai_api_key=config.OPENAI_API_KEY
        )
