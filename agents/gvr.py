"""
Graph Visualization Repository (GVR)
Stores graph structures for visualization
"""
import logging
from typing import Dict, List, Any, Optional, Set
from collections import defaultdict

logger = logging.getLogger(__name__)

class GraphVisualizationRepository:
    """
    GVR - Graph Visualization Repository
    Stores graph structures (nodes and edges) for visualization
    """
    
    def __init__(self):
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []
        self.node_attributes: Dict[str, Dict[str, Any]] = defaultdict(dict)
    
    def add_paper_node(self, paper: Dict[str, Any]) -> str:
        """
        Add a paper as a node in the graph
        
        Args:
            paper: Paper dictionary with metadata
            
        Returns:
            Node ID
        """
        node_id = paper.get('id') or f"paper_{len(self.nodes)}"
        
        node = {
            'id': node_id,
            'type': 'paper',
            'label': paper.get('title', 'Untitled'),
            'data': {
                'title': paper.get('title', ''),
                'authors': paper.get('authors', []),
                'year': paper.get('year'),
                'venue': paper.get('venue', ''),
                'citation_count': paper.get('citation_count', 0),
                'quality_score': paper.get('quality_score', 0),
                'source': paper.get('source', 'unknown')
            }
        }
        
        self.nodes[node_id] = node
        logger.debug(f"GVR: Added paper node {node_id}")
        
        return node_id
    
    def add_concept_node(self, concept: str, metadata: Optional[Dict] = None) -> str:
        """
        Add a concept/topic as a node
        
        Args:
            concept: Concept name
            metadata: Optional metadata for the concept
            
        Returns:
            Node ID
        """
        node_id = f"concept_{concept.lower().replace(' ', '_')}"
        
        node = {
            'id': node_id,
            'type': 'concept',
            'label': concept,
            'data': metadata or {}
        }
        
        self.nodes[node_id] = node
        logger.debug(f"GVR: Added concept node {node_id}")
        
        return node_id
    
    def add_edge(
        self, 
        source_id: str, 
        target_id: str, 
        edge_type: str = 'related',
        weight: float = 1.0,
        metadata: Optional[Dict] = None
    ):
        """
        Add an edge between nodes
        
        Args:
            source_id: Source node ID
            target_id: Target node ID
            edge_type: Type of relationship (citation, reference, topic, etc.)
            weight: Edge weight (0.0 to 1.0)
            metadata: Optional edge metadata
        """
        edge = {
            'source': source_id,
            'target': target_id,
            'type': edge_type,
            'weight': weight,
            'metadata': metadata or {}
        }
        
        # Check for duplicate edges
        existing = next(
            (e for e in self.edges 
             if e['source'] == source_id and e['target'] == target_id and e['type'] == edge_type),
            None
        )
        
        if existing:
            # Update weight if edge exists
            existing['weight'] = max(existing['weight'], weight)
            if metadata:
                existing['metadata'].update(metadata)
        else:
            self.edges.append(edge)
            logger.debug(f"GVR: Added edge {source_id} -> {target_id} ({edge_type})")
    
    def build_citation_network(self, papers: List[Dict[str, Any]]):
        """
        Build citation network from papers
        
        Args:
            papers: List of papers with citation information
        """
        logger.info(f"GVR: Building citation network from {len(papers)} papers")
        
        # Add all papers as nodes
        paper_ids = {}
        for paper in papers:
            node_id = self.add_paper_node(paper)
            paper_ids[paper.get('id')] = node_id
        
        # Add citation edges (if citation data is available)
        # Note: This would require citation data from the papers
        # For now, we'll add edges based on shared concepts/categories
        
        # Build topic-based connections
        self._build_topic_connections(papers, paper_ids)
        
        logger.info(f"GVR: Citation network built: {len(self.nodes)} nodes, {len(self.edges)} edges")
    
    def _build_topic_connections(self, papers: List[Dict], paper_ids: Dict[str, str]):
        """Build connections based on shared topics/categories"""
        # Group papers by categories
        category_papers = defaultdict(list)
        
        for paper in papers:
            paper_id = paper.get('id')
            if not paper_id or paper_id not in paper_ids:
                continue
            
            categories = paper.get('field_categories', [])
            for category in categories:
                category_papers[category].append(paper_id)
        
        # Add edges between papers sharing categories
        for category, pids in category_papers.items():
            if len(pids) > 1:
                # Connect papers in the same category
                for i, pid1 in enumerate(pids):
                    for pid2 in pids[i+1:]:
                        if pid1 in paper_ids and pid2 in paper_ids:
                            self.add_edge(
                                paper_ids[pid1],
                                paper_ids[pid2],
                                edge_type='shared_topic',
                                weight=0.5,
                                metadata={'topic': category}
                            )
    
    def get_graph_data(self) -> Dict[str, Any]:
        """
        Get graph data in format suitable for visualization
        
        Returns:
            Dictionary with nodes and edges
        """
        return {
            'nodes': list(self.nodes.values()),
            'edges': self.edges,
            'stats': {
                'total_nodes': len(self.nodes),
                'total_edges': len(self.edges),
                'paper_nodes': sum(1 for n in self.nodes.values() if n['type'] == 'paper'),
                'concept_nodes': sum(1 for n in self.nodes.values() if n['type'] == 'concept')
            }
        }
    
    def clear(self):
        """Clear the graph repository"""
        self.nodes = {}
        self.edges = []
        self.node_attributes = defaultdict(dict)
        logger.info("GVR: Graph repository cleared")
