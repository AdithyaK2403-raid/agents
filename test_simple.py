"""
Simple test script to verify Azure OpenAI connection
"""
import asyncio
import sys
import os
from agent_config import config
from llm_client import create_chat_llm
from langchain_core.messages import HumanMessage

async def test_azure_connection():
    """Test Azure OpenAI connection"""
    print("Testing Azure OpenAI Connection...")
    print(f"Use Azure: {config.USE_AZURE_OPENAI}")
    print(f"Endpoint: {config.AZURE_OPENAI_ENDPOINT}")
    print(f"Model: {config.LLM_MODEL}")
    print(f"Deployment: {config.AZURE_DEPLOYMENT_NAME or config.LLM_MODEL}")
    print()
    
    try:
        llm = create_chat_llm()
        print("✅ LLM client created successfully")
        
        # Test a simple call
        print("Testing simple LLM call...")
        response = await llm.ainvoke([HumanMessage(content="Say 'Hello, Azure OpenAI!' in one sentence.")])
        print(f"✅ Response received: {response.content[:100]}")
        print("\n✅ Azure OpenAI connection working!")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(test_azure_connection())
    sys.exit(0 if success else 1)
