"""
Main entry point for testing the Research Outline Generation Agents
"""
import asyncio
import logging
import sys
from agent_config import config
from flow import run_research_outline_generation
import json
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

async def main():
    """Main function to test the agent flow"""
    
    # Check for API key (Azure or standard OpenAI)
    if config.USE_AZURE_OPENAI:
        if not config.AZURE_OPENAI_API_KEY:
            logger.error("AZURE_OPENAI_API_KEY not set. Please set it in .env file.")
            logger.info("Required: USE_AZURE_OPENAI=true, AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT")
            return
        if not config.AZURE_OPENAI_ENDPOINT:
            logger.error("AZURE_OPENAI_ENDPOINT not set. Please set it in .env file.")
            return
    else:
        if not config.OPENAI_API_KEY:
            logger.error("OPENAI_API_KEY not set. Please set it in .env file or environment variable.")
            logger.info("You can create a .env file with: OPENAI_API_KEY=your-key-here")
            return
    
    # Get query from command line or use default
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = '"multi-person gaze"'
        logger.info(f"No query provided, using default: {query}")
    
    logger.info(f"Starting Research Outline Generation for query: {query}")
    logger.info("=" * 80)
    
    try:
        # Run the flow
        results = await run_research_outline_generation(query)
        
        # Print results
        print("\n" + "=" * 80)
        print("RESEARCH OUTLINE GENERATION RESULTS")
        print("=" * 80)
        
        if results.get('error'):
            print(f"\n❌ Error: {results['error']}")
            return
        
        # Print statistics
        if results.get('umr_stats'):
            stats = results['umr_stats']
            print(f"\n📊 Repository Statistics:")
            print(f"   Total Papers: {stats.get('total_papers', 0)}")
            print(f"   Sources: {stats.get('sources', {})}")
            print(f"   Average Quality Score: {stats.get('average_quality_score', 0):.2f}")
            
            # Print aggregated metadata
            aggregated = stats.get('aggregated_metadata', {})
            if aggregated:
                print(f"\n📈 Aggregated Metadata Across Papers:")
                if aggregated.get('top_datasets'):
                    print(f"   Top Datasets: {', '.join([d['name'] for d in aggregated['top_datasets'][:5]])}")
                if aggregated.get('top_metrics'):
                    print(f"   Top Metrics: {', '.join([m['name'] for m in aggregated['top_metrics'][:5]])}")
                if aggregated.get('top_models'):
                    print(f"   Top Models: {', '.join([m['name'] for m in aggregated['top_models'][:5]])}")
                if aggregated.get('top_baselines'):
                    print(f"   Top Baselines: {', '.join([b['name'] for b in aggregated['top_baselines'][:3]])}")
        
        # Print graph data
        if results.get('graph_data'):
            graph_stats = results['graph_data'].get('stats', {})
            print(f"\n🕸️  Graph Statistics:")
            print(f"   Nodes: {graph_stats.get('total_nodes', 0)}")
            print(f"   Edges: {graph_stats.get('total_edges', 0)}")
        
        # Print detailed metadata sample
        if results.get('augmented_papers'):
            print(f"\n📊 Sample Paper Metadata (showing first 3 papers):")
            print("-" * 80)
            for i, paper in enumerate(results['augmented_papers'][:3], 1):
                print(f"\n   Paper {i}: {paper.get('title', 'Unknown')[:60]}...")
                if paper.get('domain'):
                    print(f"      Domain: {paper['domain']}")
                if paper.get('datasets'):
                    print(f"      Datasets: {', '.join(paper['datasets'][:5])}")
                if paper.get('metrics'):
                    print(f"      Metrics: {', '.join(paper['metrics'][:5])}")
                if paper.get('models'):
                    print(f"      Models: {', '.join(paper['models'][:5])}")
                if paper.get('baselines'):
                    print(f"      Baselines: {', '.join(paper['baselines'][:3])}")
                if paper.get('performance_results'):
                    perf = paper['performance_results']
                    perf_str = ', '.join([f"{k}: {v}" for k, v in list(perf.items())[:3]])
                    print(f"      Performance: {perf_str}")
                if paper.get('contributions'):
                    print(f"      Contributions: {', '.join(paper['contributions'][:2])}")
                if paper.get('problem_statement'):
                    print(f"      Problem: {paper['problem_statement'][:100]}...")
            print("-" * 80)
        
        # Print research outline
        if results.get('research_outline'):
            outline_data = results['research_outline']
            print(f"\n📝 Research Outline:")
            print("-" * 80)
            print(outline_data.get('outline', 'No outline generated'))
            print("-" * 80)
            
            if outline_data.get('papers_used'):
                print(f"\n📚 Papers Used ({len(outline_data['papers_used'])}):")
                for i, paper in enumerate(outline_data['papers_used'][:10], 1):
                    print(f"   {i}. {paper.get('title', 'Unknown')} ({paper.get('year', 'N/A')})")
        
        # Save full results to file with query name
        # Sanitize query for filename (remove special chars)
        safe_query = "".join(c if c.isalnum() or c in (' ', '-', '_') else '' for c in query).strip()
        safe_query = safe_query[:50]  # Limit length
        output_file = f"research_outline_results_{safe_query}.json"
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n💾 Full results saved to: {output_file}")
        
        # Also save a summary markdown file
        summary_file = f"research_outline_summary_{safe_query}.md"
        with open(summary_file, 'w') as f:
            f.write(f"# Research Outline: {query}\n\n")
            
            # Metadata table
            f.write("## 📊 Metadata Overview\n\n")
            f.write("| Field | Value |\n")
            f.write("|-------|-------|\n")
            if results.get('umr_stats'):
                stats = results['umr_stats']
                f.write(f"| **Total Papers** | {stats.get('total_papers', 0)} |\n")
                f.write(f"| **Sources** | {stats.get('sources', {})} |\n")
                f.write(f"| **Avg Quality Score** | {stats.get('average_quality_score', 0):.2f} |\n")
            if results.get('graph_data'):
                graph_stats = results['graph_data'].get('stats', {})
                f.write(f"| **Graph Nodes** | {graph_stats.get('total_nodes', 0)} |\n")
                f.write(f"| **Graph Edges** | {graph_stats.get('total_edges', 0)} |\n")
            f.write("\n")
            
            # Top datasets, metrics, models
            if results.get('umr_stats', {}).get('aggregated_metadata'):
                agg = results['umr_stats']['aggregated_metadata']
                
                if agg.get('top_datasets'):
                    f.write("## 📁 Top Datasets\n\n")
                    f.write("| Dataset | Count |\n")
                    f.write("|---------|-------|\n")
                    for d in agg['top_datasets'][:10]:
                        f.write(f"| {d['name']} | {d['count']} |\n")
                    f.write("\n")
                
                if agg.get('top_metrics'):
                    f.write("## 📏 Top Metrics\n\n")
                    f.write("| Metric | Count |\n")
                    f.write("|--------|-------|\n")
                    for m in agg['top_metrics'][:10]:
                        f.write(f"| {m['name']} | {m['count']} |\n")
                    f.write("\n")
                
                if agg.get('top_models'):
                    f.write("## 🤖 Top Models\n\n")
                    f.write("| Model | Count |\n")
                    f.write("|-------|-------|\n")
                    for m in agg['top_models'][:10]:
                        f.write(f"| {m['name']} | {m['count']} |\n")
                    f.write("\n")
            
            # Papers used table
            if results.get('research_outline', {}).get('papers_used'):
                f.write("## 📚 Papers Used\n\n")
                f.write("| # | Paper ID | Title | Year | Relevance |\n")
                f.write("|---|----------|-------|------|----------|\n")
                seen = set()
                for i, p in enumerate(results['research_outline']['papers_used'], 1):
                    pid = p.get('id', 'N/A')
                    if pid not in seen:  # Deduplicate
                        seen.add(pid)
                        title = p.get('title', 'Unknown')[:60]
                        year = p.get('year', 'N/A')
                        rel = p.get('relevance_score', 0)
                        f.write(f"| {len(seen)} | {pid} | {title} | {year} | {rel:.3f} |\n")
                f.write("\n")
            
            # Research outline
            if results.get('research_outline', {}).get('outline'):
                f.write("## 📝 Research Outline\n\n")
                f.write(results['research_outline']['outline'])
                f.write("\n")
        
        print(f"📄 Summary saved to: {summary_file}")
        
    except Exception as e:
        logger.error(f"Error running research outline generation: {e}", exc_info=True)
        print(f"\n❌ Error: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())
