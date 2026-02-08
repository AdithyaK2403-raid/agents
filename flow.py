"""
LangGraph-based flow for Research Outline Generation
Implements the flow: User Query -> Global Corpus -> MDAA -> UMR -> VGM -> RAG -> ROGA
"""
import logging
from typing import Dict, List, Any, TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
import operator

from agent_config import config
from data_sources import global_corpus
from agents import (
    MetadataAugmentationAgent,
    UnifiedMetadataRepository,
    GraphVisualizationRepository,
    VisualizationGenerationModule,
    ResearchOutlineGenerationAgent
)

logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    """State passed between agents"""
    user_query: str
    papers_by_source: Dict[str, List[Dict]]
    augmented_papers: List[Dict[str, Any]]
    umr_stats: Dict[str, Any]
    graph_data: Dict[str, Any]
    visualization: Dict[str, Any]
    research_outline: Dict[str, Any]
    error: str

def create_research_outline_flow():
    """
    Create the LangGraph flow for research outline generation
    
    Flow:
    1. Global Corpus Search
    2. MDAA - Metadata Augmentation
    3. UMR - Unified Metadata Repository
    4. GVR - Graph Visualization Repository
    5. VGM - Visualization Generation Module
    6. ROGA - Research Outline Generation Agent
    """
    
    # Initialize agents (created fresh for each flow execution)
    agents = {
        'mdaa': None,
        'umr': None,
        'gvr': None,
        'vgm': None,
        'roga': None
    }
    
    # Define nodes
    async def global_corpus_search(state: AgentState) -> AgentState:
        """Node 1: Search Global Corpus"""
        logger.info(f"Flow: Global Corpus Search - Query: {state['user_query']}")
        
        try:
            papers_by_source = await global_corpus.search(
                state['user_query'],
                limit_per_source=config.MAX_PAPERS_PER_SOURCE,
                use_quoted=config.USE_QUOTED_SEARCH
            )
            
            return {
                **state,
                'papers_by_source': papers_by_source
            }
        except Exception as e:
            logger.error(f"Flow: Error in Global Corpus Search: {e}")
            return {
                **state,
                'error': f"Global Corpus Search failed: {str(e)}"
            }
    
    async def metadata_augmentation(state: AgentState) -> AgentState:
        """Node 2: MDAA - Metadata Augmentation"""
        logger.info("Flow: MDAA - Metadata Augmentation")
        
        if agents['mdaa'] is None:
            agents['mdaa'] = MetadataAugmentationAgent(llm_model=None)  # Uses config
        
        try:
            augmented_papers = await agents['mdaa'].augment_metadata(state['papers_by_source'])
            
            return {
                **state,
                'augmented_papers': augmented_papers
            }
        except Exception as e:
            logger.error(f"Flow: Error in MDAA: {e}")
            return {
                **state,
                'error': f"Metadata Augmentation failed: {str(e)}"
            }
    
    async def unified_metadata_repository(state: AgentState) -> AgentState:
        """Node 3: UMR - Unified Metadata Repository"""
        logger.info("Flow: UMR - Unified Metadata Repository")
        
        if agents['umr'] is None:
            agents['umr'] = UnifiedMetadataRepository()
        
        try:
            umr_stats = agents['umr'].store_papers(state['augmented_papers'])
            
            return {
                **state,
                'umr_stats': umr_stats
            }
        except Exception as e:
            logger.error(f"Flow: Error in UMR: {e}")
            return {
                **state,
                'error': f"Unified Metadata Repository failed: {str(e)}"
            }
    
    async def graph_visualization_repository(state: AgentState) -> AgentState:
        """Node 4: GVR - Graph Visualization Repository"""
        logger.info("Flow: GVR - Graph Visualization Repository")
        
        if agents['umr'] is None:
            agents['umr'] = UnifiedMetadataRepository()
            agents['umr'].store_papers(state['augmented_papers'])
        if agents['gvr'] is None:
            agents['gvr'] = GraphVisualizationRepository()
        
        try:
            # Get papers from UMR
            papers = agents['umr'].get_papers()
            
            # Build graph
            agents['gvr'].build_citation_network(papers)
            
            # Get graph data
            graph_data = agents['gvr'].get_graph_data()
            
            return {
                **state,
                'graph_data': graph_data
            }
        except Exception as e:
            logger.error(f"Flow: Error in GVR: {e}")
            return {
                **state,
                'error': f"Graph Visualization Repository failed: {str(e)}"
            }
    
    async def visualization_generation(state: AgentState) -> AgentState:
        """Node 5: VGM - Visualization Generation Module"""
        logger.info("Flow: VGM - Visualization Generation Module")
        
        if agents['gvr'] is None:
            agents['gvr'] = GraphVisualizationRepository()
        if agents['vgm'] is None:
            agents['vgm'] = VisualizationGenerationModule(agents['gvr'])
        
        try:
            visualization = agents['vgm'].generate_visualization(
                visualization_type="citation_network"
            )
            
            return {
                **state,
                'visualization': visualization
            }
        except Exception as e:
            logger.error(f"Flow: Error in VGM: {e}")
            return {
                **state,
                'error': f"Visualization Generation failed: {str(e)}"
            }
    
    async def research_outline_generation(state: AgentState) -> AgentState:
        """Node 6: ROGA - Research Outline Generation Agent"""
        logger.info("Flow: ROGA - Research Outline Generation Agent")
        
        if agents['umr'] is None:
            agents['umr'] = UnifiedMetadataRepository()
            agents['umr'].store_papers(state['augmented_papers'])
        if agents['roga'] is None:
            agents['roga'] = ResearchOutlineGenerationAgent(
                llm_model=None,  # Uses config
                embedding_model=None  # Uses config
            )
        
        try:
            # Build knowledge base from papers
            papers = agents['umr'].get_papers()
            agents['roga'].build_knowledge_base(papers)
            
            # Get aggregated metadata from UMR
            aggregated_metadata = agents['umr'].get_aggregated_metadata()
            
            # Generate state-of-research outline
            research_outline = await agents['roga'].generate_outline(
                query=state['user_query'],
                aggregated_metadata=aggregated_metadata,
                num_papers=min(20, len(papers))
            )
            
            return {
                **state,
                'research_outline': research_outline
            }
        except Exception as e:
            logger.error(f"Flow: Error in ROGA: {e}")
            return {
                **state,
                'error': f"Research Outline Generation failed: {str(e)}"
            }
    
    # Build the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("global_corpus_search", global_corpus_search)
    workflow.add_node("metadata_augmentation", metadata_augmentation)
    workflow.add_node("unified_metadata_repository", unified_metadata_repository)
    workflow.add_node("graph_visualization_repository", graph_visualization_repository)
    workflow.add_node("visualization_generation", visualization_generation)
    workflow.add_node("research_outline_generation", research_outline_generation)
    
    # Define edges
    workflow.set_entry_point("global_corpus_search")
    workflow.add_edge("global_corpus_search", "metadata_augmentation")
    workflow.add_edge("metadata_augmentation", "unified_metadata_repository")
    workflow.add_edge("unified_metadata_repository", "graph_visualization_repository")
    workflow.add_edge("graph_visualization_repository", "visualization_generation")
    workflow.add_edge("visualization_generation", "research_outline_generation")
    workflow.add_edge("research_outline_generation", END)
    
    # Compile the graph
    app = workflow.compile()
    
    return app

# Create the flow instance
research_outline_flow = create_research_outline_flow()

async def run_research_outline_generation(query: str) -> Dict[str, Any]:
    """
    Run the complete research outline generation flow
    
    Args:
        query: User's research query
        
    Returns:
        Complete results including outline, visualization, and metadata
    """
    initial_state: AgentState = {
        'user_query': query,
        'papers_by_source': {},
        'augmented_papers': [],
        'umr_stats': {},
        'graph_data': {},
        'visualization': {},
        'research_outline': {},
        'error': ''
    }
    
    # Run the flow
    final_state = await research_outline_flow.ainvoke(initial_state)
    
    return final_state
