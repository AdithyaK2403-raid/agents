"""
Research Outline Generation Agent (ROGA)
Uses RAG to generate research outline from papers
"""
import logging
from typing import Dict, List, Any, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from llm_client import create_chat_llm, create_embeddings

logger = logging.getLogger(__name__)

class ResearchOutlineGenerationAgent:
    """
    ROGA - Research Outline Generation Agent
    Uses Retrieval Augmented Generation to create research outline
    """
    
    def __init__(
        self, 
        llm_model: str = None,
        embedding_model: str = None
    ):
        self.llm = create_chat_llm(model=llm_model, temperature=0.3)
        self.embeddings = create_embeddings(model=embedding_model)
        self.vectorstore: Optional[FAISS] = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    def build_knowledge_base(self, papers: List[Dict[str, Any]]):
        """
        Build vector knowledge base from papers for RAG
        
        Args:
            papers: List of papers with metadata
        """
        logger.info(f"ROGA: Building knowledge base from {len(papers)} papers")
        
        documents = []
        metadatas = []
        
        for paper in papers:
            # Create document text from paper
            doc_text = self._create_document_text(paper)
            
            # Split into chunks
            chunks = self.text_splitter.split_text(doc_text)
            
            for chunk in chunks:
                documents.append(chunk)
                metadatas.append({
                    'paper_id': paper.get('id'),
                    'title': paper.get('title', ''),
                    'year': paper.get('year'),
                    'source': paper.get('source', '')
                })
        
        # Create vector store
        if documents:
            self.vectorstore = FAISS.from_texts(
                documents,
                self.embeddings,
                metadatas=metadatas
            )
            logger.info(f"ROGA: Knowledge base built with {len(documents)} chunks")
        else:
            logger.warning("ROGA: No documents to build knowledge base")
    
    def _create_document_text(self, paper: Dict[str, Any]) -> str:
        """Create text representation of a paper for embedding"""
        parts = []
        
        if paper.get('title'):
            parts.append(f"Title: {paper['title']}")
        
        if paper.get('abstract'):
            parts.append(f"Abstract: {paper['abstract']}")
        
        if paper.get('authors'):
            author_names = [
                a.get('name', '') if isinstance(a, dict) else str(a)
                for a in paper['authors']
            ]
            parts.append(f"Authors: {', '.join(author_names)}")
        
        if paper.get('field_categories'):
            parts.append(f"Categories: {', '.join(paper['field_categories'])}")
        
        return "\n\n".join(parts)
    
    async def generate_outline(
        self, 
        query: str,
        aggregated_metadata: Dict[str, Any],
        num_papers: int = 20,
        outline_type: str = "comprehensive"
    ) -> Dict[str, Any]:
        """
        Generate state-of-research outline using RAG and aggregated metadata
        
        Args:
            query: Research query/topic (concept searched)
            aggregated_metadata: Aggregated metadata from UMR showing patterns across papers
            num_papers: Number of relevant papers to retrieve
            outline_type: Type of outline (comprehensive, brief, structured)
            
        Returns:
            Generated research outline showing current state of research
        """
        logger.info(f"ROGA: Generating state-of-research outline for concept: {query}")
        
        if not self.vectorstore:
            logger.error("ROGA: Knowledge base not built. Call build_knowledge_base first.")
            return {
                'outline': 'Error: Knowledge base not available',
                'papers_used': [],
                'error': 'Knowledge base not built'
            }
        
        # Retrieve relevant papers using RAG
        relevant_docs = self.vectorstore.similarity_search_with_score(
            query,
            k=num_papers
        )
        
        # Extract paper information
        papers_used = []
        context_texts = []
        
        for doc, score in relevant_docs:
            metadata = doc.metadata
            papers_used.append({
                'id': metadata.get('paper_id'),
                'title': metadata.get('title'),
                'year': metadata.get('year'),
                'relevance_score': float(score)
            })
            context_texts.append(doc.page_content)
        
        # Combine context
        context = "\n\n---\n\n".join(context_texts)
        
        # Generate state-of-research outline using LLM with aggregated metadata
        outline = await self._generate_state_of_research_outline(
            query, context, aggregated_metadata, outline_type
        )
        
        logger.info(f"ROGA: State-of-research outline generated using {len(papers_used)} papers")
        
        return {
            'outline': outline,
            'papers_used': papers_used,
            'query': query,
            'outline_type': outline_type
        }
    
    async def _generate_state_of_research_outline(
        self, 
        query: str, 
        context: str,
        aggregated_metadata: Dict[str, Any],
        outline_type: str
    ) -> str:
        """Generate state-of-research outline using LLM with context and aggregated metadata"""
        
        system_prompt = """You are an expert research analyst specializing in synthesizing the current state of research in a field.
Your task is to create a comprehensive "State of Research" outline that synthesizes findings across multiple papers.

The outline should present:
1. **Current State of the Field** - What is the current state of research in this concept/topic?
2. **Common Approaches** - What methodologies, models, and architectures are commonly used?
3. **Standard Practices** - What datasets, metrics, and evaluation protocols are standard?
4. **Performance Landscape** - What are typical performance levels? What's state-of-the-art?
5. **Research Trends** - What are emerging trends and recent developments?
6. **Gaps and Limitations** - What limitations are commonly acknowledged? What gaps exist?
7. **Future Directions** - Where is the field heading?

Use the aggregated metadata to identify patterns, commonalities, and trends across papers.
Make the outline comprehensive, well-organized, and based on evidence from the papers."""
        
        # Format aggregated metadata for the prompt
        metadata_summary = self._format_aggregated_metadata(aggregated_metadata)
        
        user_prompt = f"""Create a comprehensive "State of Research" outline for the following concept/topic:

**Concept/Topic**: {query}

**Aggregated Metadata Across Papers** (showing patterns and commonalities):
{metadata_summary}

**Relevant Research Papers**:
{context}

Please create a detailed state-of-research outline that:
- Synthesizes the current state of research in this concept
- Identifies common approaches, datasets, metrics, and methodologies
- Describes the performance landscape and state-of-the-art
- Highlights research trends and recent developments
- Identifies gaps, limitations, and future directions
- Is based on evidence from the provided papers and aggregated metadata

Organize it into clear sections with subsections and bullet points. Make it comprehensive and useful for understanding the current state of research in this field."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        try:
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"ROGA: Error generating state-of-research outline: {e}")
            return f"Error generating outline: {str(e)}"
    
    def _format_aggregated_metadata(self, aggregated_metadata: Dict[str, Any]) -> str:
        """Format aggregated metadata for inclusion in prompt"""
        if not aggregated_metadata:
            return "No aggregated metadata available."
        
        lines = []
        
        # Top datasets
        if aggregated_metadata.get('top_datasets'):
            datasets = [f"{item['name']} ({item['count']} papers, {item['percentage']:.1f}%)" 
                       for item in aggregated_metadata['top_datasets'][:5]]
            lines.append(f"**Most Common Datasets**: {', '.join(datasets)}")
        
        # Top metrics
        if aggregated_metadata.get('top_metrics'):
            metrics = [f"{item['name']} ({item['count']} papers, {item['percentage']:.1f}%)" 
                      for item in aggregated_metadata['top_metrics'][:5]]
            lines.append(f"**Most Common Metrics**: {', '.join(metrics)}")
        
        # Top models
        if aggregated_metadata.get('top_models'):
            models = [f"{item['name']} ({item['count']} papers, {item['percentage']:.1f}%)" 
                     for item in aggregated_metadata['top_models'][:5]]
            lines.append(f"**Most Common Models/Architectures**: {', '.join(models)}")
        
        # Top baselines
        if aggregated_metadata.get('top_baselines'):
            baselines = [f"{item['name']} ({item['count']} papers, {item['percentage']:.1f}%)" 
                       for item in aggregated_metadata['top_baselines'][:5]]
            lines.append(f"**Most Common Baselines**: {', '.join(baselines)}")
        
        # Domains
        if aggregated_metadata.get('top_domains'):
            domains = [f"{item['name']} ({item['count']} papers)" 
                      for item in aggregated_metadata['top_domains']]
            lines.append(f"**Application Domains**: {', '.join(domains)}")
        
        # Coverage statistics
        coverage = aggregated_metadata.get('coverage_statistics', {})
        if coverage:
            lines.append(f"\n**Coverage**: {coverage.get('papers_with_datasets_pct', 0):.1f}% papers report datasets, "
                        f"{coverage.get('papers_with_metrics_pct', 0):.1f}% report metrics, "
                        f"{coverage.get('papers_with_performance_pct', 0):.1f}% report performance results")
        
        # Related works range
        if aggregated_metadata.get('related_works_year_range'):
            range_info = aggregated_metadata['related_works_year_range']
            lines.append(f"**Related Works Year Range**: {range_info.get('start')} - {range_info.get('end')}")
        
        return "\n".join(lines) if lines else "Limited aggregated metadata available."