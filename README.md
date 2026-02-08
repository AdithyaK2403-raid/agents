# Research Outline Generation Agents

LangGraph-based agent system for generating research outlines from academic papers.

## Architecture

The system implements a multi-agent flow:

1. **Global Corpus** - Searches across Semantic Scholar, arXiv, and OpenAlex
2. **MDAA** (Metadata Augmentation Agent) - Enriches and standardizes paper metadata
3. **UMR** (Unified Metadata Repository) - Stores standardized metadata
4. **GVR** (Graph Visualization Repository) - Builds graph structures
5. **VGM** (Visualization Generation Module) - Generates visualizations
6. **ROGA** (Research Outline Generation Agent) - Uses RAG to generate research outline

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   Create a `.env` file in the `agents` directory:
   ```bash
   # Azure OpenAI (Recommended)
   USE_AZURE_OPENAI=true
   AZURE_OPENAI_API_KEY=your-azure-openai-api-key
   AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
   AZURE_OPENAI_API_VERSION=2024-12-01-preview
   LLM_MODEL=gpt-5-mini
   AZURE_DEPLOYMENT_NAME=gpt-5-mini
   
   # OR Standard OpenAI
   # USE_AZURE_OPENAI=false
   # OPENAI_API_KEY=your-openai-api-key-here
   ```

3. **Run the agent flow:**
   ```bash
   python main.py "your research query"
   ```

   Or use a quoted phrase for better results:
   ```bash
   python main.py '"multi-person gaze"'
   ```

## Features

- **Quoted Search**: Automatically uses quoted phrases for better relevance
- **Multi-Source Search**: Searches across arXiv and OpenAlex
- **Detailed Metadata Extraction**: Uses LLM to extract:
  - **Datasets** used
  - **Evaluation metrics** (accuracy, F1, mAP, BLEU, etc.)
  - **SOTA comparisons** and baseline methods
  - **Models/architectures** used or proposed
  - **Methodology** and approach
  - **Architecture** details
  - **Related works** year range
  - **Problem statement**
  - **Key contributions**
  - **Performance results** (actual numbers)
  - **Limitations** acknowledged
  - **Training details** (epochs, batch size, learning rate, optimizer)
  - **Loss functions** used
  - **Key findings** and conclusions
  - **Evaluation protocol** (cross-validation, train/test split, etc.)
  - **Domain/application area**
  - **Preprocessing** steps
  - **Hardware requirements**
  - **Code availability**
- **Graph Visualization**: Builds citation networks and topic graphs
- **RAG-based Outline Generation**: Uses retrieval-augmented generation for outline creation

## Configuration

Edit `config.py` to customize:
- `MAX_PAPERS_PER_SOURCE`: Maximum papers per data source (default: 50)
- `MAX_TOTAL_PAPERS`: Maximum total papers (default: 200)
- `LLM_MODEL`: OpenAI model for generation (default: "gpt-4-turbo-preview")
- `EMBEDDING_MODEL`: Model for embeddings (default: "text-embedding-3-small")
- `USE_QUOTED_SEARCH`: Use quoted phrases for search (default: True)

## Output

The system generates:
- Research outline in markdown format
- Graph visualization data
- Repository statistics
- List of papers used

Results are saved to `research_outline_results.json`.

## Notes

- The system uses quoted search queries by default for better relevance
- Only arXiv and OpenAlex are used as data sources
- Papers are deduplicated by DOI or title+author similarity
- MDAA uses LLM (GPT-4) to extract detailed metadata from abstracts
- The knowledge base is built using FAISS for efficient similarity search
- Detailed metadata extraction includes: datasets, metrics, SOTA comparisons, models, methodology, architecture, related works range, and problem statement