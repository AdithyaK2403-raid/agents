"""
Metadata Augmentation Agent (MDAA)
Extracts detailed metadata from papers using LLM
Extracts: datasets, metrics, SOTA, models, methodology, architecture, related works, problem statement
"""
import logging
from typing import Dict, List, Any, Optional
from langchain_core.messages import HumanMessage, SystemMessage
import json
import re
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from llm_client import create_chat_llm

logger = logging.getLogger(__name__)

class MetadataAugmentationAgent:
    """
    MDAA - Metadata Augmentation Agent
    Uses LLM to extract detailed research metadata from paper abstracts and content
    """
    
    def __init__(self, llm_model: str = None):
        self.llm = create_chat_llm(model=llm_model, temperature=0.1)
    
    async def augment_metadata(
        self, 
        papers_by_source: Dict[str, List[Dict]]
    ) -> List[Dict[str, Any]]:
        """
        Augment and extract detailed metadata from multiple sources
        
        Args:
            papers_by_source: Dictionary mapping source names to paper lists
            
        Returns:
            List of augmented papers with detailed standardized metadata
        """
        logger.info(f"MDAA: Starting metadata augmentation for {len(papers_by_source)} sources")
        
        all_papers = []
        
        # Process papers from each source
        for source_name, papers in papers_by_source.items():
            logger.info(f"MDAA: Processing {len(papers)} papers from {source_name}")
            
            for paper in papers:
                # First, do basic standardization
                standardized_paper = self._standardize_basic_metadata(paper, source_name)
                
                # Then, extract detailed metadata using LLM
                try:
                    detailed_metadata = await self._extract_detailed_metadata(standardized_paper)
                    standardized_paper.update(detailed_metadata)
                except Exception as e:
                    logger.warning(f"MDAA: Failed to extract detailed metadata for {standardized_paper.get('title', 'Unknown')}: {e}")
                    # Continue with basic metadata only
                
                all_papers.append(standardized_paper)
        
        # Deduplicate by DOI or title+author similarity
        deduplicated = self._deduplicate_papers(all_papers)
        
        logger.info(f"MDAA: Augmented {len(all_papers)} papers, {len(deduplicated)} unique after deduplication")
        
        return deduplicated
    
    def _standardize_basic_metadata(self, paper: Dict, source: str) -> Dict[str, Any]:
        """
        Standardize basic metadata fields (non-LLM extraction)
        """
        return {
            'id': paper.get('paperId') or paper.get('id') or paper.get('arxiv_id'),
            'title': paper.get('title') or paper.get('display_name', ''),
            'authors': self._extract_authors(paper),
            'abstract': paper.get('abstract') or paper.get('summary') or '',
            'year': paper.get('year') or paper.get('publication_year'),
            'doi': self._extract_doi(paper),
            'venue': self._extract_venue(paper),
            'citation_count': paper.get('citationCount') or paper.get('citation_count') or paper.get('cited_by_count', 0),
            'reference_count': paper.get('referenceCount') or paper.get('reference_count', 0),
            'pdf_url': paper.get('pdf_url') or (paper.get('openAccessPdf', {}).get('url') if isinstance(paper.get('openAccessPdf'), dict) else paper.get('openAccessPdf')),
            'url': paper.get('url') or paper.get('id'),
            'field_categories': self._extract_categories(paper),
            'source': source,
            'quality_score': self._calculate_quality_score(paper),
            'metadata': {
                'original_source': source,
                'has_abstract': bool(paper.get('abstract') or paper.get('summary')),
                'has_pdf': bool(paper.get('pdf_url') or paper.get('openAccessPdf')),
                'is_open_access': paper.get('is_oa', False) or paper.get('isOpenAccess', False),
            }
        }
    
    async def _extract_detailed_metadata(self, paper: Dict[str, Any]) -> Dict[str, Any]:
        """
        Use LLM to extract detailed metadata from paper abstract and title
        """
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        
        if not abstract and not title:
            return {}
        
        # Prepare text for extraction
        paper_text = f"Title: {title}\n\nAbstract: {abstract}"
        
        # Create extraction prompt
        system_prompt = """You are an expert research analyst. Extract detailed metadata from research papers.
Extract the following information in JSON format. If information is not available, use null or empty lists.

Extract:
1. **datasets**: List of datasets used (e.g., ["ImageNet", "COCO", "CIFAR-10"])
2. **metrics**: List of evaluation metrics used (e.g., ["accuracy", "F1-score", "mAP", "BLEU", "ROUGE"])
3. **sota_comparisons**: List of state-of-the-art methods/models compared against
4. **models**: List of models/architectures used or proposed (e.g., ["ResNet-50", "Transformer", "BERT"])
5. **methodology**: Brief description of the methodology/approach used
6. **architecture**: Description of the model architecture (if applicable)
7. **related_works_range**: Year range of related works cited (e.g., {"start": 2015, "end": 2023})
8. **problem_statement**: Clear description of the problem being solved
9. **contributions**: List of key contributions of this paper (e.g., ["novel attention mechanism", "new dataset"])
10. **baselines**: List of specific baseline methods/models compared against (e.g., ["ResNet-50", "VGG-16"])
11. **performance_results**: Dictionary of performance metrics with values (e.g., {"accuracy": "95.2%", "mAP": "0.87"})
12. **limitations**: List of limitations acknowledged by the authors
13. **training_details**: Dictionary with training information (e.g., {"epochs": 100, "batch_size": 32, "learning_rate": "0.001", "optimizer": "Adam"})
14. **loss_functions**: List of loss functions used (e.g., ["cross-entropy", "focal loss", "L1 loss"])
15. **key_findings**: List of main results/conclusions from the paper
16. **evaluation_protocol**: Description of evaluation methodology (e.g., "5-fold cross-validation", "train/test split 80/20")
17. **domain**: Application domain or field (e.g., "computer vision", "NLP", "robotics", "medical imaging")
18. **preprocessing**: List of preprocessing steps mentioned (e.g., ["data augmentation", "normalization", "resizing"])
19. **hardware_requirements**: Hardware used if mentioned (e.g., "4x NVIDIA V100 GPUs", "TPU v3")
20. **code_availability**: Code availability mentioned (e.g., "GitHub: https://...", "Code will be released")

Return ONLY valid JSON, no markdown formatting, no explanations."""
        
        user_prompt = f"""Extract detailed metadata from this research paper:

{paper_text}

Return a JSON object with the following structure:
{{
    "datasets": ["dataset1", "dataset2"],
    "metrics": ["metric1", "metric2"],
    "sota_comparisons": ["method1", "method2"],
    "models": ["model1", "model2"],
    "methodology": "description of methodology",
    "architecture": "description of architecture",
    "related_works_range": {{"start": 2015, "end": 2023}},
    "problem_statement": "description of the problem",
    "contributions": ["contribution1", "contribution2"],
    "baselines": ["baseline1", "baseline2"],
    "performance_results": {{"metric1": "value1", "metric2": "value2"}},
    "limitations": ["limitation1", "limitation2"],
    "training_details": {{"epochs": 100, "batch_size": 32, "learning_rate": "0.001", "optimizer": "Adam"}},
    "loss_functions": ["loss1", "loss2"],
    "key_findings": ["finding1", "finding2"],
    "evaluation_protocol": "description of evaluation",
    "domain": "application domain",
    "preprocessing": ["step1", "step2"],
    "hardware_requirements": "hardware used",
    "code_availability": "code availability info"
}}"""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        try:
            response = await self.llm.ainvoke(messages)
            content = response.content.strip()
            
            # Remove markdown code blocks if present
            if content.startswith('```'):
                content = re.sub(r'```json\n?', '', content)
                content = re.sub(r'```\n?', '', content)
            
            # Parse JSON
            extracted = json.loads(content)
            
            # Validate and clean extracted data
            return {
                'datasets': self._clean_list(extracted.get('datasets', [])),
                'metrics': self._clean_list(extracted.get('metrics', [])),
                'sota_comparisons': self._clean_list(extracted.get('sota_comparisons', [])),
                'models': self._clean_list(extracted.get('models', [])),
                'methodology': self._clean_string(extracted.get('methodology')),
                'architecture': self._clean_string(extracted.get('architecture')),
                'related_works_range': self._clean_range(extracted.get('related_works_range')),
                'problem_statement': self._clean_string(extracted.get('problem_statement')),
                'contributions': self._clean_list(extracted.get('contributions', [])),
                'baselines': self._clean_list(extracted.get('baselines', [])),
                'performance_results': self._clean_dict(extracted.get('performance_results', {})),
                'limitations': self._clean_list(extracted.get('limitations', [])),
                'training_details': self._clean_dict(extracted.get('training_details', {})),
                'loss_functions': self._clean_list(extracted.get('loss_functions', [])),
                'key_findings': self._clean_list(extracted.get('key_findings', [])),
                'evaluation_protocol': self._clean_string(extracted.get('evaluation_protocol')),
                'domain': self._clean_string(extracted.get('domain')),
                'preprocessing': self._clean_list(extracted.get('preprocessing', [])),
                'hardware_requirements': self._clean_string(extracted.get('hardware_requirements')),
                'code_availability': self._clean_string(extracted.get('code_availability'))
            }
            
        except json.JSONDecodeError as e:
            logger.warning(f"MDAA: Failed to parse JSON from LLM response: {e}")
            logger.debug(f"MDAA: LLM response was: {response.content[:500]}")
            return {}
        except Exception as e:
            logger.warning(f"MDAA: Error extracting detailed metadata: {e}")
            return {}
    
    def _clean_list(self, value: Any) -> List[str]:
        """Clean and validate list values"""
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if item and str(item).strip()]
    
    def _clean_string(self, value: Any) -> Optional[str]:
        """Clean and validate string values"""
        if not value:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned and cleaned.lower() != 'null' else None
    
    def _clean_range(self, value: Any) -> Optional[Dict[str, int]]:
        """Clean and validate year range"""
        if not value or not isinstance(value, dict):
            return None
        start = value.get('start')
        end = value.get('end')
        if start and end:
            try:
                return {'start': int(start), 'end': int(end)}
            except (ValueError, TypeError):
                return None
        return None
    
    def _clean_dict(self, value: Any) -> Dict[str, Any]:
        """Clean and validate dictionary values"""
        if not value or not isinstance(value, dict):
            return {}
        cleaned = {}
        for k, v in value.items():
            if v is not None:
                if isinstance(v, (str, int, float, bool)):
                    cleaned[str(k)] = v
                elif isinstance(v, list):
                    cleaned[str(k)] = self._clean_list(v)
                elif isinstance(v, dict):
                    cleaned[str(k)] = self._clean_dict(v)
        return cleaned
    
    def _extract_authors(self, paper: Dict) -> List[Dict]:
        """Extract and normalize authors"""
        authors = []
        
        if 'authors' in paper:
            for author in paper['authors']:
                if isinstance(author, dict):
                    authors.append({
                        'name': author.get('name') or author.get('display_name', ''),
                        'author_id': author.get('authorId') or author.get('id'),
                        'affiliations': author.get('affiliations', [])
                    })
                elif isinstance(author, str):
                    authors.append({'name': author})
        
        return authors
    
    def _extract_doi(self, paper: Dict) -> Optional[str]:
        """Extract and normalize DOI"""
        doi = paper.get('doi')
        if doi:
            # Clean DOI format
            doi = str(doi).replace('https://doi.org/', '').replace('http://dx.doi.org/', '').strip()
            return doi
        return None
    
    def _extract_venue(self, paper: Dict) -> str:
        """Extract venue/journal information"""
        venue = paper.get('venue') or paper.get('journal')
        if isinstance(venue, dict):
            return venue.get('name', '') or venue.get('display_name', '')
        return str(venue) if venue else ''
    
    def _extract_categories(self, paper: Dict) -> List[str]:
        """Extract field categories"""
        categories = []
        
        # Try different field name variations
        for field_name in ['fieldsOfStudy', 'field_categories', 'concepts', 's2FieldsOfStudy']:
            if field_name in paper:
                field_data = paper[field_name]
                if isinstance(field_data, list):
                    for item in field_data:
                        if isinstance(item, dict):
                            categories.append(item.get('display_name') or item.get('category') or item.get('name', ''))
                        elif isinstance(item, str):
                            categories.append(item)
        
        return [c for c in categories if c]
    
    def _calculate_quality_score(self, paper: Dict) -> float:
        """Calculate quality score for a paper"""
        score = 0.0
        
        # Has abstract
        if paper.get('abstract') or paper.get('summary'):
            score += 0.3
        
        # Has DOI
        if self._extract_doi(paper):
            score += 0.2
        
        # Has citations
        citation_count = paper.get('citationCount') or paper.get('citation_count') or 0
        if citation_count > 0:
            score += min(0.3, citation_count / 100)
        
        # Recent paper
        year = paper.get('year') or paper.get('publication_year')
        if year and year >= 2020:
            score += 0.2
        
        return min(1.0, score)
    
    def _deduplicate_papers(self, papers: List[Dict]) -> List[Dict]:
        """
        Deduplicate papers by DOI or title+author similarity
        """
        seen_dois = set()
        seen_titles = {}
        unique_papers = []
        
        for paper in papers:
            doi = paper.get('doi')
            title = paper.get('title', '').lower().strip()
            authors = paper.get('authors', [])
            author_names = '|'.join(sorted([a.get('name', '') for a in authors if isinstance(a, dict) and a.get('name')]))
            
            # Check by DOI first (most reliable)
            if doi:
                if doi not in seen_dois:
                    seen_dois.add(doi)
                    unique_papers.append(paper)
                continue
            
            # Check by title + authors
            title_key = f"{title}|{author_names}"
            if title_key not in seen_titles:
                seen_titles[title_key] = paper
                unique_papers.append(paper)
            else:
                # Merge with existing paper if this one has better metadata
                existing = seen_titles[title_key]
                if paper.get('quality_score', 0) > existing.get('quality_score', 0):
                    # Replace with better version
                    unique_papers.remove(existing)
                    unique_papers.append(paper)
                    seen_titles[title_key] = paper
        
        return unique_papers
