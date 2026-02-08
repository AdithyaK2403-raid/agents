"""
Data source adapters for the agents
Handles search with quoted queries for better relevance
"""
import sys
import os
from typing import List, Dict, Optional
import asyncio
import logging

# Add RAID_application backend to path to import data sources
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'RAID_application', 'backend'))

from services.data_sources import arxiv, openalex
# Note: The data sources may import config from RAID_application/backend/config
# This is fine as they use their own settings

logger = logging.getLogger(__name__)

class GlobalCorpus:
    """
    Global Corpus that searches across arXiv and OpenAlex
    Uses quoted search queries for better relevance
    """
    
    def __init__(self):
        self.sources = {
            'arxiv': arxiv,
            'openalex': openalex
        }
    
    def _prepare_query(self, query: str, use_quoted: bool = True) -> Dict[str, str]:
        """
        Prepare search queries for different sources
        Uses quoted phrases for better relevance
        """
        queries = {}
        
        # Check if query already has quotes
        has_quotes = query.strip().startswith('"') and query.strip().endswith('"')
        
        if use_quoted and not has_quotes:
            # Extract key phrases and quote them
            # For multi-word queries, quote the entire phrase
            words = query.strip().split()
            if len(words) > 1:
                # Quote the entire phrase for exact match
                quoted_query = f'"{query.strip()}"'
            else:
                quoted_query = query.strip()
        else:
            quoted_query = query.strip()
        
        # arXiv - needs special formatting
        if has_quotes or (use_quoted and len(words) > 1):
            # Remove quotes and use arXiv phrase search format
            clean_query = quoted_query.strip('"')
            queries['arxiv'] = f'ti:"{clean_query}" OR abs:"{clean_query}"'
        else:
            queries['arxiv'] = query.strip()
        
        # OpenAlex - supports filter format with quotes
        queries['openalex'] = quoted_query.strip('"')
        
        return queries
    
    async def search(
        self, 
        query: str, 
        limit_per_source: int = 50,
        use_quoted: bool = True
    ) -> Dict[str, List[Dict]]:
        """
        Search across all sources concurrently
        Returns results organized by source
        """
        queries = self._prepare_query(query, use_quoted)
        
        logger.info(f"Searching Global Corpus with query: {query}")
        logger.info(f"Prepared queries: {queries}")
        
        # Create tasks for concurrent search
        tasks = []
        source_names = []
        
        # arXiv
        if 'arxiv' in self.sources:
            task = self.sources['arxiv'].fetch_arxiv(
                queries['arxiv'],
                limit=limit_per_source
            )
            tasks.append(task)
            source_names.append('arxiv')
        
        # OpenAlex
        if 'openalex' in self.sources:
            task = self.sources['openalex'].fetch_openalex(
                queries['openalex'],
                limit=limit_per_source,
                use_filter=True
            )
            tasks.append(task)
            source_names.append('openalex')
        
        # Execute all searches concurrently
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Organize results by source
        corpus_results = {}
        for i, result in enumerate(results):
            source_name = source_names[i]
            if isinstance(result, Exception):
                logger.error(f"Error searching {source_name}: {result}")
                corpus_results[source_name] = []
            else:
                corpus_results[source_name] = result or []
                logger.info(f"Found {len(corpus_results[source_name])} papers from {source_name}")
        
        total_papers = sum(len(papers) for papers in corpus_results.values())
        logger.info(f"Total papers retrieved from Global Corpus: {total_papers}")
        
        return corpus_results

# Global instance
global_corpus = GlobalCorpus()
