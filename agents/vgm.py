"""
Visualization Generation Module (VGM)
Generates visualizations from graph data
"""
import logging
from typing import Dict, List, Any, Optional
from agents.gvr import GraphVisualizationRepository

logger = logging.getLogger(__name__)

class VisualizationGenerationModule:
    """
    VGM - Visualization Generation Module
    Generates visualizations from graph data in GVR
    """
    
    def __init__(self, gvr: GraphVisualizationRepository):
        self.gvr = gvr
    
    def generate_visualization(
        self, 
        visualization_type: str = "citation_network",
        config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Generate visualization from graph data
        
        Args:
            visualization_type: Type of visualization to generate
            config: Optional configuration for visualization
            
        Returns:
            Visualization data structure
        """
        logger.info(f"VGM: Generating {visualization_type} visualization")
        
        graph_data = self.gvr.get_graph_data()
        
        if visualization_type == "citation_network":
            return self._generate_citation_network(graph_data, config)
        elif visualization_type == "topic_flow":
            return self._generate_topic_flow(graph_data, config)
        elif visualization_type == "semantic_map":
            return self._generate_semantic_map(graph_data, config)
        elif visualization_type == "timeline":
            return self._generate_timeline(graph_data, config)
        else:
            logger.warning(f"VGM: Unknown visualization type {visualization_type}, using citation_network")
            return self._generate_citation_network(graph_data, config)
    
    def _generate_citation_network(
        self, 
        graph_data: Dict[str, Any], 
        config: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate citation network visualization"""
        nodes = graph_data['nodes']
        edges = graph_data['edges']
        
        # Filter edges to citation-related types
        citation_edges = [
            e for e in edges 
            if e['type'] in ['citation', 'reference', 'shared_topic']
        ]
        
        # Calculate node positions (simplified - in real implementation, use force-directed layout)
        positioned_nodes = []
        for i, node in enumerate(nodes):
            # Simple grid layout (would use D3 force simulation in real implementation)
            x = (i % 10) * 100
            y = (i // 10) * 100
            positioned_nodes.append({
                **node,
                'x': x,
                'y': y,
                'size': node['data'].get('citation_count', 0) / 10 + 10  # Node size based on citations
            })
        
        return {
            'type': 'citation_network',
            'nodes': positioned_nodes,
            'edges': citation_edges,
            'layout': 'force-directed',
            'config': config or {}
        }
    
    def _generate_topic_flow(
        self, 
        graph_data: Dict[str, Any], 
        config: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate topic flow visualization"""
        # Group nodes by topics/categories
        topic_groups = {}
        
        for node in graph_data['nodes']:
            if node['type'] == 'paper':
                categories = node['data'].get('field_categories', [])
                for category in categories:
                    if category not in topic_groups:
                        topic_groups[category] = []
                    topic_groups[category].append(node)
        
        return {
            'type': 'topic_flow',
            'topic_groups': topic_groups,
            'edges': graph_data['edges'],
            'config': config or {}
        }
    
    def _generate_semantic_map(
        self, 
        graph_data: Dict[str, Any], 
        config: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate semantic map visualization"""
        # Similar to citation network but with semantic clustering
        return {
            'type': 'semantic_map',
            'nodes': graph_data['nodes'],
            'edges': graph_data['edges'],
            'clusters': self._identify_clusters(graph_data),
            'config': config or {}
        }
    
    def _generate_timeline(
        self, 
        graph_data: Dict[str, Any], 
        config: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate timeline visualization"""
        # Group nodes by year
        nodes_by_year = {}
        
        for node in graph_data['nodes']:
            if node['type'] == 'paper':
                year = node['data'].get('year')
                if year:
                    if year not in nodes_by_year:
                        nodes_by_year[year] = []
                    nodes_by_year[year].append(node)
        
        return {
            'type': 'timeline',
            'nodes_by_year': nodes_by_year,
            'edges': graph_data['edges'],
            'config': config or {}
        }
    
    def _identify_clusters(self, graph_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Identify clusters in the graph (simplified implementation)"""
        # Simple clustering based on connected components
        clusters = []
        visited = set()
        
        for node in graph_data['nodes']:
            node_id = node['id']
            if node_id in visited:
                continue
            
            # Find connected component
            cluster = self._get_connected_component(node_id, graph_data, visited)
            if cluster:
                clusters.append({
                    'id': f"cluster_{len(clusters)}",
                    'nodes': cluster,
                    'size': len(cluster)
                })
        
        return clusters
    
    def _get_connected_component(
        self, 
        start_node_id: str, 
        graph_data: Dict[str, Any], 
        visited: set
    ) -> List[str]:
        """Get connected component starting from a node"""
        component = []
        queue = [start_node_id]
        
        while queue:
            node_id = queue.pop(0)
            if node_id in visited:
                continue
            
            visited.add(node_id)
            component.append(node_id)
            
            # Find neighbors
            neighbors = [
                e['target'] for e in graph_data['edges'] 
                if e['source'] == node_id
            ] + [
                e['source'] for e in graph_data['edges'] 
                if e['target'] == node_id
            ]
            
            for neighbor in neighbors:
                if neighbor not in visited:
                    queue.append(neighbor)
        
        return component
