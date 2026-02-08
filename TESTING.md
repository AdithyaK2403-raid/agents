# Testing Guide

## Quick Start Testing

### 1. Set Up Environment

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

### 2. Install Dependencies

```bash
cd agents
pip install -r requirements.txt
```

### 3. Run a Test

#### Basic Test
```bash
python main.py '"multi-person gaze"'
```

#### Test with Different Query
```bash
python main.py '"transformer architecture"'
```

#### Test with Specific Concept
```bash
python main.py '"neural machine translation"'
```

## What to Expect

The system will:

1. **Search** for papers on your concept (from arXiv and OpenAlex)
2. **Extract** detailed metadata from each paper (datasets, metrics, models, etc.)
3. **Aggregate** patterns across papers (most common datasets, metrics, etc.)
4. **Generate** a comprehensive "State of Research" outline

### Output Files

- `research_outline_results.json` - Complete results with all metadata

### Console Output

You'll see:
- Repository statistics (total papers, sources)
- Aggregated metadata (top datasets, metrics, models)
- Graph statistics (nodes, edges)
- Sample paper metadata
- Research outline

## Testing Individual Components

### Test Data Sources Only

```python
from data_sources import global_corpus
import asyncio

async def test_search():
    results = await global_corpus.search('"multi-person gaze"', limit_per_source=10)
    print(f"Found papers: {sum(len(papers) for papers in results.values())}")
    for source, papers in results.items():
        print(f"{source}: {len(papers)} papers")

asyncio.run(test_search())
```

### Test MDAA Only

```python
from agents.agents.mdaa import MetadataAugmentationAgent
import asyncio

async def test_mdaa():
    mdaa = MetadataAugmentationAgent()
    # Mock paper data
    papers = {
        'arxiv': [{
            'title': 'Test Paper',
            'abstract': 'This paper uses ImageNet dataset and achieves 95% accuracy...',
            'authors': [{'name': 'John Doe'}]
        }]
    }
    result = await mdaa.augment_metadata(papers)
    print(f"Extracted metadata: {result[0].get('datasets')}")

asyncio.run(test_mdaa())
```

### Test UMR Aggregation

```python
from agents.agents.umr import UnifiedMetadataRepository
from agents.agents.mdaa import MetadataAugmentationAgent
import asyncio

async def test_umr():
    # First get papers and augment
    # ... (use MDAA to get augmented papers)
    
    umr = UnifiedMetadataRepository()
    # umr.store_papers(augmented_papers)
    aggregated = umr.get_aggregated_metadata()
    print(f"Top datasets: {aggregated.get('top_datasets', [])[:3]}")

asyncio.run(test_umr())
```

## Troubleshooting

### Azure OpenAI Connection Issues

1. **Check API Key**: Ensure `AZURE_OPENAI_API_KEY` is correct
2. **Check Endpoint**: Verify `AZURE_OPENAI_ENDPOINT` is correct (no trailing slash)
3. **Check Deployment**: Ensure `AZURE_DEPLOYMENT_NAME` matches your Azure deployment
4. **Check API Version**: Use `2024-12-01-preview` or your Azure-supported version

### No Papers Found

- Try different query formats
- Use quoted phrases: `'"exact phrase"'`
- Check if arXiv/OpenAlex APIs are accessible

### LLM Extraction Fails

- Check Azure OpenAI quota/limits
- Verify model name is correct
- Check logs for specific error messages

### Import Errors

- Ensure you're in the `agents` directory
- Run `pip install -r requirements.txt`
- Check Python version (3.8+)

## Expected Runtime

- **Small query** (10-20 papers): 2-5 minutes
- **Medium query** (50-100 papers): 5-15 minutes
- **Large query** (100+ papers): 15-30 minutes

Time depends on:
- Number of papers found
- LLM extraction time (per paper)
- Network speed

## Sample Output

```
================================================================================
RESEARCH OUTLINE GENERATION RESULTS
================================================================================

📊 Repository Statistics:
   Total Papers: 45
   Sources: {'arxiv': 25, 'openalex': 20}
   Average Quality Score: 0.72

📈 Aggregated Metadata Across Papers:
   Top Datasets: ImageNet, COCO, CIFAR-10
   Top Metrics: accuracy, mAP, F1-score
   Top Models: ResNet-50, Transformer, BERT
   Top Baselines: ResNet-50, VGG-16

🕸️  Graph Statistics:
   Nodes: 45
   Edges: 120

📝 Research Outline:
--------------------------------------------------------------------------------
# State of Research: Multi-Person Gaze

## Current State of the Field
...
--------------------------------------------------------------------------------
```
