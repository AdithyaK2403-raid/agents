# Usage Guide

## Quick Start

1. **Install dependencies:**
   ```bash
   cd agents
   pip install -r requirements.txt
   ```

2. **Set up environment:**
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

3. **Run the agent flow:**
   ```bash
   python main.py "your research query"
   ```

## Example Queries

### Quoted Phrase Search (Recommended)
```bash
python main.py '"multi-person gaze"'
```

### Regular Query
```bash
python main.py "machine learning transformers"
```

### Complex Query
```bash
python main.py '"neural networks" AND "computer vision"'
```

## Understanding the Flow

The system follows this flow:

1. **Global Corpus Search** → Searches Semantic Scholar, arXiv, OpenAlex
2. **MDAA** → Enriches and standardizes metadata
3. **UMR** → Stores papers in unified repository
4. **GVR** → Builds citation network graph
5. **VGM** → Generates visualization data
6. **ROGA** → Uses RAG to generate research outline

## Output

The system generates:
- `research_outline_results.json` - Complete results including:
  - Research outline (markdown format)
  - Graph visualization data
  - Repository statistics
  - List of papers used

## Configuration

Edit `config.py` to customize:
- `MAX_PAPERS_PER_SOURCE`: Papers per source (default: 50)
- `LLM_MODEL`: OpenAI model (default: "gpt-4-turbo-preview")
- `USE_QUOTED_SEARCH`: Use quoted phrases (default: True)

## Troubleshooting

### OpenAI API Key Error
Make sure `OPENAI_API_KEY` is set in `.env` file.

### Import Errors
Ensure you're running from the `agents` directory and all dependencies are installed.

### No Results
Try using quoted phrases for better relevance:
```bash
python main.py '"exact phrase here"'
```
