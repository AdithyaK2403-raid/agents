# Quick Start Guide

## 1. Set Up Azure OpenAI

Create a `.env` file in the `agents` directory:

```bash
# Azure OpenAI Configuration
USE_AZURE_OPENAI=true
AZURE_OPENAI_API_KEY=YOUR_AZURE_OPENAI_API_KEY_HERE
AZURE_OPENAI_ENDPOINT=https://transient-demo.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-12-01-preview
LLM_MODEL=gpt-5-mini
AZURE_DEPLOYMENT_NAME=gpt-5-mini

# Embedding Model
EMBEDDING_MODEL=text-embedding-3-small
```

## 2. Install Dependencies

```bash
cd agents
pip install -r requirements.txt
```

## 3. Test Azure Connection

```bash
python test_simple.py
```

You should see:
```
✅ LLM client created successfully
✅ Response received: Hello, Azure OpenAI!
✅ Azure OpenAI connection working!
```

## 4. Run Full Flow

```bash
python main.py '"multi-person gaze"'
```

Or test with your own concept:
```bash
python main.py '"transformer architecture"'
```

## What Happens

1. **Search**: Finds papers on your concept from arXiv and OpenAlex
2. **Extract**: MDAA extracts detailed metadata from each paper (datasets, metrics, models, etc.)
3. **Aggregate**: UMR collates patterns across papers (most common datasets, metrics, etc.)
4. **Outline**: ROGA generates a comprehensive "State of Research" outline

## Output

- **Console**: Shows progress, statistics, and the research outline
- **File**: `research_outline_results.json` contains complete results

## Troubleshooting

### "AzureChatOpenAI not available"
```bash
pip install --upgrade langchain-openai
```

### "API Key not set"
Check your `.env` file has `AZURE_OPENAI_API_KEY` set correctly.

### "Endpoint error"
Ensure `AZURE_OPENAI_ENDPOINT` has no trailing slash and is correct.

### "Deployment not found"
Verify `AZURE_DEPLOYMENT_NAME` matches your Azure deployment name.
