"""
Unified Metadata Repository (UMR)
Stores and manages standardized paper metadata
"""
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

class UnifiedMetadataRepository:
    """
    UMR - Unified Metadata Repository
    Stores standardized metadata from MDAA
    """
    
    def __init__(self):
        self.papers: List[Dict[str, Any]] = []
        self.metadata_index: Dict[str, Any] = {}
        self.created_at = datetime.now()
    
    def store_papers(self, papers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Store augmented papers in the repository and aggregate metadata across papers
        
        Args:
            papers: List of augmented papers from MDAA
            
        Returns:
            Repository statistics and aggregated metadata
        """
        logger.info(f"UMR: Storing {len(papers)} papers in repository")
        
        # Add papers to repository
        self.papers.extend(papers)
        
        # Build metadata index
        self._build_index()
        
        # Aggregate metadata across papers
        aggregated_metadata = self._aggregate_metadata()
        
        stats = self.get_statistics()
        stats['aggregated_metadata'] = aggregated_metadata
        
        logger.info(f"UMR: Repository now contains {stats['total_papers']} papers")
        logger.info(f"UMR: Aggregated metadata across papers")
        
        return stats
    
    def _build_index(self):
        """Build searchable index of metadata"""
        self.metadata_index = {
            'by_year': {},
            'by_venue': {},
            'by_category': {},
            'by_author': {},
            'by_source': {}
        }
        
        for paper in self.papers:
            # Index by year
            year = paper.get('year')
            if year:
                if year not in self.metadata_index['by_year']:
                    self.metadata_index['by_year'][year] = []
                self.metadata_index['by_year'][year].append(paper['id'])
            
            # Index by venue
            venue = paper.get('venue')
            if venue:
                if venue not in self.metadata_index['by_venue']:
                    self.metadata_index['by_venue'][venue] = []
                self.metadata_index['by_venue'][venue].append(paper['id'])
            
            # Index by category
            categories = paper.get('field_categories', [])
            for category in categories:
                if category not in self.metadata_index['by_category']:
                    self.metadata_index['by_category'][category] = []
                self.metadata_index['by_category'][category].append(paper['id'])
            
            # Index by author
            authors = paper.get('authors', [])
            for author in authors:
                author_name = author.get('name', '') if isinstance(author, dict) else str(author)
                if author_name:
                    if author_name not in self.metadata_index['by_author']:
                        self.metadata_index['by_author'][author_name] = []
                    self.metadata_index['by_author'][author_name].append(paper['id'])
            
            # Index by source
            source = paper.get('source', 'unknown')
            if source not in self.metadata_index['by_source']:
                self.metadata_index['by_source'][source] = []
            self.metadata_index['by_source'][source].append(paper['id'])
    
    def get_papers(self, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Retrieve papers with optional filters
        
        Args:
            filters: Dictionary of filter criteria
            
        Returns:
            Filtered list of papers
        """
        if not filters:
            return self.papers
        
        filtered = self.papers
        
        # Apply filters
        if 'min_quality_score' in filters:
            filtered = [p for p in filtered if p.get('quality_score', 0) >= filters['min_quality_score']]
        
        if 'min_citations' in filters:
            filtered = [p for p in filtered if p.get('citation_count', 0) >= filters['min_citations']]
        
        if 'year_range' in filters:
            year_min, year_max = filters['year_range']
            filtered = [p for p in filtered if p.get('year') and year_min <= p['year'] <= year_max]
        
        if 'sources' in filters:
            filtered = [p for p in filtered if p.get('source') in filters['sources']]
        
        return filtered
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get repository statistics"""
        if not self.papers:
            return {
                'total_papers': 0,
                'sources': {},
                'year_range': None,
                'average_quality_score': 0.0,
                'total_citations': 0
            }
        
        sources = {}
        years = []
        quality_scores = []
        citation_counts = []
        
        for paper in self.papers:
            source = paper.get('source', 'unknown')
            sources[source] = sources.get(source, 0) + 1
            
            if paper.get('year'):
                years.append(paper['year'])
            
            quality_scores.append(paper.get('quality_score', 0))
            citation_counts.append(paper.get('citation_count', 0))
        
        return {
            'total_papers': len(self.papers),
            'sources': sources,
            'year_range': (min(years), max(years)) if years else None,
            'average_quality_score': sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
            'total_citations': sum(citation_counts),
            'papers_with_abstract': sum(1 for p in self.papers if p.get('abstract')),
            'papers_with_pdf': sum(1 for p in self.papers if p.get('pdf_url'))
        }
    
    def _aggregate_metadata(self) -> Dict[str, Any]:
        """
        Aggregate and collate metadata across all papers
        Identifies common patterns, trends, and statistics
        """
        if not self.papers:
            return {}
        
        logger.info("UMR: Aggregating metadata across papers")
        
        # Aggregate datasets
        dataset_counts = {}
        metric_counts = {}
        model_counts = {}
        baseline_counts = {}
        domain_counts = {}
        methodology_keywords = {}
        loss_function_counts = {}
        optimizer_counts = {}
        limitation_keywords = {}
        
        # Performance results aggregation
        all_performance_results = []
        all_training_details = []
        
        # Related works year ranges
        related_works_years = []
        
        for paper in self.papers:
            # Datasets
            for dataset in paper.get('datasets', []):
                dataset_counts[dataset] = dataset_counts.get(dataset, 0) + 1
            
            # Metrics
            for metric in paper.get('metrics', []):
                metric_counts[metric] = metric_counts.get(metric, 0) + 1
            
            # Models
            for model in paper.get('models', []):
                model_counts[model] = model_counts.get(model, 0) + 1
            
            # Baselines
            for baseline in paper.get('baselines', []):
                baseline_counts[baseline] = baseline_counts.get(baseline, 0) + 1
            
            # Domain
            domain = paper.get('domain')
            if domain:
                domain_counts[domain] = domain_counts.get(domain, 0) + 1
            
            # Loss functions
            for loss in paper.get('loss_functions', []):
                loss_function_counts[loss] = loss_function_counts.get(loss, 0) + 1
            
            # Training details
            training_details = paper.get('training_details', {})
            if training_details:
                all_training_details.append(training_details)
                optimizer = training_details.get('optimizer')
                if optimizer:
                    optimizer_counts[optimizer] = optimizer_counts.get(optimizer, 0) + 1
            
            # Performance results
            perf_results = paper.get('performance_results', {})
            if perf_results:
                all_performance_results.append(perf_results)
            
            # Methodology keywords (simple extraction)
            methodology = paper.get('methodology', '')
            if methodology:
                # Extract key terms (simplified)
                words = methodology.lower().split()
                for word in words:
                    if len(word) > 4:  # Filter short words
                        methodology_keywords[word] = methodology_keywords.get(word, 0) + 1
            
            # Limitations
            for limitation in paper.get('limitations', []):
                # Extract key terms
                words = limitation.lower().split()
                for word in words:
                    if len(word) > 4:
                        limitation_keywords[word] = limitation_keywords.get(word, 0) + 1
            
            # Related works range
            related_range = paper.get('related_works_range')
            if related_range:
                if related_range.get('start'):
                    related_works_years.append(related_range['start'])
                if related_range.get('end'):
                    related_works_years.append(related_range['end'])
        
        # Get top items
        top_datasets = sorted(dataset_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        top_metrics = sorted(metric_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        top_models = sorted(model_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        top_baselines = sorted(baseline_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        top_domains = sorted(domain_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        top_loss_functions = sorted(loss_function_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        top_optimizers = sorted(optimizer_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        top_methodology_keywords = sorted(methodology_keywords.items(), key=lambda x: x[1], reverse=True)[:15]
        top_limitation_keywords = sorted(limitation_keywords.items(), key=lambda x: x[1], reverse=True)[:10]
        
        # Calculate coverage statistics
        total_papers = len(self.papers)
        papers_with_datasets = sum(1 for p in self.papers if p.get('datasets'))
        papers_with_metrics = sum(1 for p in self.papers if p.get('metrics'))
        papers_with_models = sum(1 for p in self.papers if p.get('models'))
        papers_with_performance = sum(1 for p in self.papers if p.get('performance_results'))
        papers_with_limitations = sum(1 for p in self.papers if p.get('limitations'))
        
        # Average training details
        avg_training = {}
        if all_training_details:
            epochs = [td.get('epochs') for td in all_training_details if td.get('epochs')]
            batch_sizes = [td.get('batch_size') for td in all_training_details if td.get('batch_size')]
            learning_rates = [td.get('learning_rate') for td in all_training_details if td.get('learning_rate')]
            
            if epochs:
                try:
                    avg_training['avg_epochs'] = sum(int(e) for e in epochs if isinstance(e, (int, str)) and str(e).isdigit()) / len(epochs)
                except:
                    pass
            if batch_sizes:
                try:
                    avg_training['avg_batch_size'] = sum(int(b) for b in batch_sizes if isinstance(b, (int, str)) and str(b).isdigit()) / len(batch_sizes)
                except:
                    pass
        
        # Related works year range
        related_works_range = None
        if related_works_years:
            related_works_range = {'start': min(related_works_years), 'end': max(related_works_years)}
        
        return {
            'top_datasets': [{'name': name, 'count': count, 'percentage': (count/total_papers)*100} 
                            for name, count in top_datasets],
            'top_metrics': [{'name': name, 'count': count, 'percentage': (count/total_papers)*100} 
                           for name, count in top_metrics],
            'top_models': [{'name': name, 'count': count, 'percentage': (count/total_papers)*100} 
                          for name, count in top_models],
            'top_baselines': [{'name': name, 'count': count, 'percentage': (count/total_papers)*100} 
                             for name, count in top_baselines],
            'top_domains': [{'name': name, 'count': count, 'percentage': (count/total_papers)*100} 
                           for name, count in top_domains],
            'top_loss_functions': [{'name': name, 'count': count, 'percentage': (count/total_papers)*100} 
                                  for name, count in top_loss_functions],
            'top_optimizers': [{'name': name, 'count': count, 'percentage': (count/total_papers)*100} 
                              for name, count in top_optimizers],
            'top_methodology_keywords': top_methodology_keywords[:15],
            'top_limitation_keywords': top_limitation_keywords[:10],
            'coverage_statistics': {
                'papers_with_datasets': papers_with_datasets,
                'papers_with_datasets_pct': (papers_with_datasets/total_papers)*100 if total_papers > 0 else 0,
                'papers_with_metrics': papers_with_metrics,
                'papers_with_metrics_pct': (papers_with_metrics/total_papers)*100 if total_papers > 0 else 0,
                'papers_with_models': papers_with_models,
                'papers_with_models_pct': (papers_with_models/total_papers)*100 if total_papers > 0 else 0,
                'papers_with_performance': papers_with_performance,
                'papers_with_performance_pct': (papers_with_performance/total_papers)*100 if total_papers > 0 else 0,
                'papers_with_limitations': papers_with_limitations,
                'papers_with_limitations_pct': (papers_with_limitations/total_papers)*100 if total_papers > 0 else 0,
            },
            'average_training_details': avg_training,
            'related_works_year_range': related_works_range,
            'total_unique_datasets': len(dataset_counts),
            'total_unique_metrics': len(metric_counts),
            'total_unique_models': len(model_counts),
        }
    
    def get_aggregated_metadata(self) -> Dict[str, Any]:
        """Get aggregated metadata across all papers"""
        return self._aggregate_metadata()
    
    def clear(self):
        """Clear the repository"""
        self.papers = []
        self.metadata_index = {}
        logger.info("UMR: Repository cleared")
