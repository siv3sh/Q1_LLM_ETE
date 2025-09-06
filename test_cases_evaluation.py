"""
Comprehensive Test Cases and Evaluation Framework
================================================

This module provides extensive test cases to demonstrate the generalization
capabilities of transformer-based NLP pipelines across different domains,
styles, and complexity levels.
"""

import json
import time
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
from transformer_nlp_pipelines import TransformerNLPProcessor, NERResult, SummarizationResult, TranslationResult
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

@dataclass
class TestCase:
    """Data class for individual test cases"""
    id: str
    category: str
    subcategory: str
    text: str
    expected_entities: List[str] = None
    expected_summary_length: Tuple[int, int] = None
    expected_translation_keywords: List[str] = None
    difficulty: str = "medium"  # easy, medium, hard
    domain: str = "general"

@dataclass
class TestResults:
    """Data class for test results"""
    test_case: TestCase
    ner_results: List[NERResult]
    summarization_result: SummarizationResult
    translation_result: TranslationResult
    processing_time: float
    success: bool
    error_message: str = None

class NLPEvaluationFramework:
    """
    Comprehensive evaluation framework for testing transformer-based NLP pipelines
    across diverse domains and complexity levels.
    """
    
    def __init__(self):
        """Initialize the evaluation framework"""
        self.processor = TransformerNLPProcessor()
        self.test_cases = self._create_comprehensive_test_cases()
        self.results = []
    
    def _create_comprehensive_test_cases(self) -> List[TestCase]:
        """
        Create comprehensive test cases covering various domains, styles, and complexity levels.
        """
        test_cases = [
            # News and Media Domain
            TestCase(
                id="news_001",
                category="News",
                subcategory="Politics",
                text="President Joe Biden announced new climate policies during his visit to Washington D.C. yesterday. The White House press secretary Jen Psaki confirmed the administration's commitment to reducing carbon emissions by 50% by 2030.",
                expected_entities=["Joe Biden", "Washington D.C.", "White House", "Jen Psaki"],
                expected_summary_length=(20, 40),
                expected_translation_keywords=["président", "politiques", "climat"],
                difficulty="medium",
                domain="politics"
            ),
            
            TestCase(
                id="news_002",
                category="News",
                subcategory="Technology",
                text="Apple Inc. reported record quarterly revenue of $125.6 billion, driven by strong iPhone sales and services growth. CEO Tim Cook attributed the success to increased demand in China and Europe. The company's stock price rose 8% in after-hours trading on NASDAQ.",
                expected_entities=["Apple Inc.", "Tim Cook", "China", "Europe", "NASDAQ"],
                expected_summary_length=(25, 45),
                expected_translation_keywords=["Apple", "revenus", "iPhone"],
                difficulty="medium",
                domain="technology"
            ),
            
            # Scientific and Academic Domain
            TestCase(
                id="sci_001",
                category="Science",
                subcategory="Biology",
                text="Researchers at Harvard Medical School discovered a new protein mechanism that regulates cellular aging. Dr. Sarah Johnson and her team published their findings in Nature journal, revealing how telomerase activity can be modulated to extend cell lifespan. The study was conducted in collaboration with MIT and Stanford University.",
                expected_entities=["Harvard Medical School", "Dr. Sarah Johnson", "Nature", "MIT", "Stanford University"],
                expected_summary_length=(30, 50),
                expected_translation_keywords=["recherche", "protéine", "vieillissement"],
                difficulty="hard",
                domain="biology"
            ),
            
            TestCase(
                id="sci_002",
                category="Science",
                subcategory="Physics",
                text="The Large Hadron Collider at CERN in Geneva, Switzerland, has detected evidence of a new subatomic particle. Physicists from around the world, including teams from Caltech and Oxford University, are analyzing the data. This discovery could revolutionize our understanding of quantum mechanics and particle physics.",
                expected_entities=["Large Hadron Collider", "CERN", "Geneva", "Switzerland", "Caltech", "Oxford University"],
                expected_summary_length=(25, 45),
                expected_translation_keywords=["collisionneur", "particule", "physique"],
                difficulty="hard",
                domain="physics"
            ),
            
            # Business and Finance Domain
            TestCase(
                id="biz_001",
                category="Business",
                subcategory="Finance",
                text="Goldman Sachs reported a 15% increase in quarterly profits, reaching $3.2 billion. The investment bank's CEO David Solomon announced expansion plans for their London and Tokyo offices. The Federal Reserve's interest rate decisions significantly impacted trading revenues across Wall Street.",
                expected_entities=["Goldman Sachs", "David Solomon", "London", "Tokyo", "Federal Reserve", "Wall Street"],
                expected_summary_length=(20, 40),
                expected_translation_keywords=["Goldman Sachs", "profits", "bureau"],
                difficulty="medium",
                domain="finance"
            ),
            
            # Literature and Arts Domain
            TestCase(
                id="lit_001",
                category="Literature",
                subcategory="Fiction",
                text="The protagonist Emma Thompson embarked on a journey through the mystical forests of Scotland, seeking the ancient wisdom of the Celtic druids. Her mentor Professor MacLeod guided her through the Highlands, where she discovered hidden manuscripts in the ruins of Iona Abbey.",
                expected_entities=["Emma Thompson", "Scotland", "Professor MacLeod", "Highlands", "Iona Abbey"],
                expected_summary_length=(25, 45),
                expected_translation_keywords=["voyage", "forêt", "Écosse"],
                difficulty="medium",
                domain="literature"
            ),
            
            # Historical Domain
            TestCase(
                id="hist_001",
                category="History",
                subcategory="Ancient",
                text="Julius Caesar crossed the Rubicon River in 49 BCE, defying the Roman Senate's orders. This act marked the beginning of the Roman Civil War, ultimately leading to Caesar's dictatorship. The phrase 'crossing the Rubicon' has since become synonymous with passing a point of no return.",
                expected_entities=["Julius Caesar", "Rubicon River", "Roman Senate", "Roman Civil War"],
                expected_summary_length=(20, 40),
                expected_translation_keywords=["César", "Rubicon", "guerre"],
                difficulty="medium",
                domain="history"
            ),
            
            # Technical Documentation Domain
            TestCase(
                id="tech_001",
                category="Technology",
                subcategory="Software",
                text="The implementation of microservices architecture requires careful consideration of service boundaries and communication protocols. Netflix pioneered this approach with their streaming platform, enabling independent deployment and scaling of individual services. Docker containers and Kubernetes orchestration have become essential tools for managing microservices infrastructure.",
                expected_entities=["Netflix", "Docker", "Kubernetes"],
                expected_summary_length=(30, 50),
                expected_translation_keywords=["microservices", "architecture", "Docker"],
                difficulty="hard",
                domain="software"
            ),
            
            # Medical Domain
            TestCase(
                id="med_001",
                category="Medical",
                subcategory="Research",
                text="Dr. Maria Rodriguez at Johns Hopkins Hospital conducted a clinical trial testing a new immunotherapy treatment for melanoma. The study involved 200 patients across multiple centers including Mayo Clinic and Cleveland Clinic. Preliminary results showed a 40% improvement in survival rates compared to traditional chemotherapy.",
                expected_entities=["Dr. Maria Rodriguez", "Johns Hopkins Hospital", "Mayo Clinic", "Cleveland Clinic"],
                expected_summary_length=(25, 45),
                expected_translation_keywords=["essai", "immunothérapie", "mélanome"],
                difficulty="hard",
                domain="medical"
            ),
            
            # Sports Domain
            TestCase(
                id="sports_001",
                category="Sports",
                subcategory="Football",
                text="Lionel Messi scored a hat-trick in Barcelona's 4-2 victory over Real Madrid at Camp Nou stadium. The Argentine forward's performance earned praise from coach Xavi Hernandez and fans worldwide. This victory secured Barcelona's position at the top of La Liga standings.",
                expected_entities=["Lionel Messi", "Barcelona", "Real Madrid", "Camp Nou", "Xavi Hernandez", "La Liga"],
                expected_summary_length=(20, 40),
                expected_translation_keywords=["Messi", "Barcelone", "victoire"],
                difficulty="easy",
                domain="sports"
            ),
            
            # Complex Multi-Sentence Test Cases
            TestCase(
                id="complex_001",
                category="Complex",
                subcategory="Multi-Domain",
                text="The European Space Agency's Mars rover Perseverance, built by NASA's Jet Propulsion Laboratory in Pasadena, California, successfully landed in Jezero Crater on February 18, 2021. The mission aims to search for signs of ancient microbial life and collect rock samples for future return to Earth. Scientists from Imperial College London and the University of Arizona are leading the analysis of geological data transmitted from the Red Planet.",
                expected_entities=["European Space Agency", "Mars rover Perseverance", "NASA", "Jet Propulsion Laboratory", "Pasadena", "California", "Jezero Crater", "Imperial College London", "University of Arizona"],
                expected_summary_length=(40, 60),
                expected_translation_keywords=["Mars", "rover", "mission"],
                difficulty="hard",
                domain="space"
            ),
            
            # Ambiguous Entity Test Case
            TestCase(
                id="ambiguous_001",
                category="Ambiguous",
                subcategory="Entity Resolution",
                text="The Washington Post reported that Washington state officials met with representatives from Washington D.C. to discuss federal funding for infrastructure projects. The meeting took place in Seattle, Washington, where Governor Jay Inslee emphasized the importance of collaboration between state and federal governments.",
                expected_entities=["Washington Post", "Washington", "Washington D.C.", "Seattle", "Jay Inslee"],
                expected_summary_length=(25, 45),
                expected_translation_keywords=["Washington", "rencontre", "projets"],
                difficulty="hard",
                domain="politics"
            ),
            
            # Low-Resource Language Context
            TestCase(
                id="multilingual_001",
                category="Multilingual",
                subcategory="Mixed Content",
                text="The Tokyo Olympics showcased athletes from over 200 countries competing in various sports. Japanese Prime Minister Yoshihide Suga welcomed participants to the Olympic Stadium in Tokyo. The event featured traditional Japanese cultural performances alongside modern athletic competitions.",
                expected_entities=["Tokyo Olympics", "Yoshihide Suga", "Olympic Stadium", "Tokyo"],
                expected_summary_length=(25, 45),
                expected_translation_keywords=["Tokyo", "Olympiques", "athlètes"],
                difficulty="medium",
                domain="sports"
            ),
            
            # Long Document Test Case
            TestCase(
                id="long_001",
                category="Long Document",
                subcategory="Academic Paper",
                text="Artificial intelligence has revolutionized numerous fields including healthcare, finance, and transportation. Machine learning algorithms, particularly deep neural networks, have achieved remarkable success in image recognition, natural language processing, and game playing. Companies like Google, Microsoft, and Amazon have invested billions in AI research and development. The emergence of large language models such as GPT-3 and BERT has transformed how we interact with computers and process information. However, challenges remain including bias in AI systems, interpretability of model decisions, and the need for robust evaluation metrics. Future research directions include developing more efficient training methods, improving model generalization, and addressing ethical concerns in AI deployment.",
                expected_entities=["Google", "Microsoft", "Amazon", "GPT-3", "BERT"],
                expected_summary_length=(50, 80),
                expected_translation_keywords=["intelligence", "artificielle", "apprentissage"],
                difficulty="hard",
                domain="technology"
            ),
            
            # Edge Case: Very Short Text
            TestCase(
                id="short_001",
                category="Edge Case",
                subcategory="Short Text",
                text="Apple stock rose 5%.",
                expected_entities=["Apple"],
                expected_summary_length=(5, 15),
                expected_translation_keywords=["Apple", "actions"],
                difficulty="easy",
                domain="finance"
            ),
            
            # Edge Case: No Named Entities
            TestCase(
                id="no_entities_001",
                category="Edge Case",
                subcategory="No Entities",
                text="The weather is beautiful today with clear skies and warm temperatures perfect for outdoor activities and relaxation.",
                expected_entities=[],
                expected_summary_length=(15, 30),
                expected_translation_keywords=["temps", "beau", "ciel"],
                difficulty="easy",
                domain="general"
            )
        ]
        
        return test_cases
    
    def run_comprehensive_evaluation(self) -> List[TestResults]:
        """
        Run comprehensive evaluation on all test cases.
        """
        print("🚀 Starting Comprehensive NLP Pipeline Evaluation")
        print("="*80)
        
        results = []
        
        for i, test_case in enumerate(self.test_cases, 1):
            print(f"\n📋 Test Case {i}/{len(self.test_cases)}: {test_case.id}")
            print(f"Category: {test_case.category} | Domain: {test_case.domain} | Difficulty: {test_case.difficulty}")
            print(f"Text: {test_case.text[:100]}{'...' if len(test_case.text) > 100 else ''}")
            
            try:
                start_time = time.time()
                
                # Process the test case
                comprehensive_results = self.processor.process_comprehensive_example(test_case.text)
                
                processing_time = time.time() - start_time
                
                # Create test result
                test_result = TestResults(
                    test_case=test_case,
                    ner_results=comprehensive_results['ner_results'],
                    summarization_result=comprehensive_results['summarization_result'],
                    translation_result=comprehensive_results['translation_result'],
                    processing_time=processing_time,
                    success=True
                )
                
                results.append(test_result)
                
                # Display results
                self._display_test_results(test_result)
                
                print(f"✅ Test completed successfully in {processing_time:.2f} seconds")
                
            except Exception as e:
                print(f"❌ Test failed with error: {str(e)}")
                
                # Create failed test result
                test_result = TestResults(
                    test_case=test_case,
                    ner_results=[],
                    summarization_result=None,
                    translation_result=None,
                    processing_time=0,
                    success=False,
                    error_message=str(e)
                )
                
                results.append(test_result)
        
        self.results = results
        return results
    
    def _display_test_results(self, result: TestResults):
        """Display formatted results for a single test case"""
        print(f"\n{'─'*60}")
        print(f"RESULTS FOR: {result.test_case.id}")
        print(f"{'─'*60}")
        
        # NER Results
        print(f"\n🏷️  NAMED ENTITIES:")
        if result.ner_results:
            for ner in result.ner_results:
                print(f"  • {ner.entity} ({ner.label}) - Confidence: {ner.confidence:.3f}")
        else:
            print("  No entities detected")
        
        # Summarization Results
        if result.summarization_result:
            summ = result.summarization_result
            print(f"\n📝 SUMMARY:")
            print(f"  {summ.summary}")
            print(f"  Compression: {summ.compression_ratio:.2f} ({summ.original_length} → {summ.summary_length} words)")
        
        # Translation Results
        if result.translation_result:
            trans = result.translation_result
            print(f"\n🌐 TRANSLATION:")
            print(f"  {trans.translated_text}")
    
    def generate_evaluation_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report with metrics and analysis.
        """
        if not self.results:
            raise ValueError("No results available. Run evaluation first.")
        
        print("\n📊 GENERATING COMPREHENSIVE EVALUATION REPORT")
        print("="*80)
        
        # Basic statistics
        total_tests = len(self.results)
        successful_tests = sum(1 for r in self.results if r.success)
        failed_tests = total_tests - successful_tests
        
        # Processing time statistics
        processing_times = [r.processing_time for r in self.results if r.success]
        avg_processing_time = np.mean(processing_times) if processing_times else 0
        
        # Domain-wise analysis
        domain_stats = {}
        for result in self.results:
            if result.success:
                domain = result.test_case.domain
                if domain not in domain_stats:
                    domain_stats[domain] = {'count': 0, 'avg_time': 0, 'entities_found': 0}
                domain_stats[domain]['count'] += 1
                domain_stats[domain]['avg_time'] += result.processing_time
                domain_stats[domain]['entities_found'] += len(result.ner_results)
        
        # Calculate averages
        for domain in domain_stats:
            count = domain_stats[domain]['count']
            domain_stats[domain]['avg_time'] /= count
            domain_stats[domain]['avg_entities'] = domain_stats[domain]['entities_found'] / count
        
        # Difficulty-wise analysis
        difficulty_stats = {}
        for result in self.results:
            if result.success:
                difficulty = result.test_case.difficulty
                if difficulty not in difficulty_stats:
                    difficulty_stats[difficulty] = {'count': 0, 'avg_time': 0, 'success_rate': 0}
                difficulty_stats[difficulty]['count'] += 1
                difficulty_stats[difficulty]['avg_time'] += result.processing_time
        
        # Calculate averages and success rates
        for difficulty in difficulty_stats:
            count = difficulty_stats[difficulty]['count']
            difficulty_stats[difficulty]['avg_time'] /= count
            difficulty_stats[difficulty]['success_rate'] = count / total_tests
        
        # NER Performance Analysis
        ner_performance = {
            'total_entities_detected': sum(len(r.ner_results) for r in self.results if r.success),
            'avg_entities_per_text': np.mean([len(r.ner_results) for r in self.results if r.success]) if successful_tests > 0 else 0,
            'entity_types': {}
        }
        
        # Count entity types
        for result in self.results:
            if result.success:
                for ner in result.ner_results:
                    entity_type = ner.label
                    if entity_type not in ner_performance['entity_types']:
                        ner_performance['entity_types'][entity_type] = 0
                    ner_performance['entity_types'][entity_type] += 1
        
        # Summarization Performance Analysis
        summarization_performance = {
            'avg_compression_ratio': np.mean([r.summarization_result.compression_ratio for r in self.results if r.success and r.summarization_result]),
            'avg_summary_length': np.mean([r.summarization_result.summary_length for r in self.results if r.success and r.summarization_result]),
            'avg_original_length': np.mean([r.summarization_result.original_length for r in self.results if r.success and r.summarization_result])
        }
        
        # Create comprehensive report
        report = {
            'overview': {
                'total_tests': total_tests,
                'successful_tests': successful_tests,
                'failed_tests': failed_tests,
                'success_rate': successful_tests / total_tests if total_tests > 0 else 0,
                'avg_processing_time': avg_processing_time
            },
            'domain_analysis': domain_stats,
            'difficulty_analysis': difficulty_stats,
            'ner_performance': ner_performance,
            'summarization_performance': summarization_performance,
            'detailed_results': [asdict(r) for r in self.results]
        }
        
        # Save report to JSON
        with open('/Users/siv3sh/Desktop/cia3_LLM/Q1/evaluation_report.json', 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Display summary
        self._display_report_summary(report)
        
        return report
    
    def _display_report_summary(self, report: Dict[str, Any]):
        """Display summary of evaluation report"""
        print(f"\n📈 EVALUATION REPORT SUMMARY")
        print(f"{'='*50}")
        
        overview = report['overview']
        print(f"Total Tests: {overview['total_tests']}")
        print(f"Successful: {overview['successful_tests']}")
        print(f"Failed: {overview['failed_tests']}")
        print(f"Success Rate: {overview['success_rate']:.2%}")
        print(f"Average Processing Time: {overview['avg_processing_time']:.2f} seconds")
        
        print(f"\n🏷️  NER PERFORMANCE:")
        ner_perf = report['ner_performance']
        print(f"Total Entities Detected: {ner_perf['total_entities_detected']}")
        print(f"Average Entities per Text: {ner_perf['avg_entities_per_text']:.2f}")
        print(f"Entity Type Distribution:")
        for entity_type, count in ner_perf['entity_types'].items():
            print(f"  • {entity_type}: {count}")
        
        print(f"\n📝 SUMMARIZATION PERFORMANCE:")
        summ_perf = report['summarization_performance']
        print(f"Average Compression Ratio: {summ_perf['avg_compression_ratio']:.2f}")
        print(f"Average Summary Length: {summ_perf['avg_summary_length']:.1f} words")
        print(f"Average Original Length: {summ_perf['avg_original_length']:.1f} words")
        
        print(f"\n🌍 DOMAIN ANALYSIS:")
        for domain, stats in report['domain_analysis'].items():
            print(f"  • {domain}: {stats['count']} tests, avg time: {stats['avg_time']:.2f}s, avg entities: {stats['avg_entities']:.1f}")
        
        print(f"\n📊 DIFFICULTY ANALYSIS:")
        for difficulty, stats in report['difficulty_analysis'].items():
            print(f"  • {difficulty}: {stats['count']} tests, avg time: {stats['avg_time']:.2f}s, success rate: {stats['success_rate']:.2%}")
    
    def create_performance_visualizations(self):
        """Create visualizations for performance analysis"""
        if not self.results:
            raise ValueError("No results available. Run evaluation first.")
        
        print("\n📊 Creating Performance Visualizations...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('NLP Pipeline Performance Analysis', fontsize=16, fontweight='bold')
        
        # 1. Processing Time by Domain
        domain_times = {}
        for result in self.results:
            if result.success:
                domain = result.test_case.domain
                if domain not in domain_times:
                    domain_times[domain] = []
                domain_times[domain].append(result.processing_time)
        
        domains = list(domain_times.keys())
        times = [np.mean(domain_times[d]) for d in domains]
        
        axes[0, 0].bar(domains, times, color='skyblue')
        axes[0, 0].set_title('Average Processing Time by Domain')
        axes[0, 0].set_ylabel('Time (seconds)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Entity Detection by Domain
        domain_entities = {}
        for result in self.results:
            if result.success:
                domain = result.test_case.domain
                if domain not in domain_entities:
                    domain_entities[domain] = []
                domain_entities[domain].append(len(result.ner_results))
        
        domains = list(domain_entities.keys())
        entity_counts = [np.mean(domain_entities[d]) for d in domains]
        
        axes[0, 1].bar(domains, entity_counts, color='lightgreen')
        axes[0, 1].set_title('Average Entities Detected by Domain')
        axes[0, 1].set_ylabel('Number of Entities')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Compression Ratio Distribution
        compression_ratios = [r.summarization_result.compression_ratio for r in self.results 
                            if r.success and r.summarization_result]
        
        axes[0, 2].hist(compression_ratios, bins=10, color='lightcoral', alpha=0.7)
        axes[0, 2].set_title('Summarization Compression Ratio Distribution')
        axes[0, 2].set_xlabel('Compression Ratio')
        axes[0, 2].set_ylabel('Frequency')
        
        # 4. Processing Time vs Text Length
        text_lengths = [len(r.test_case.text.split()) for r in self.results if r.success]
        processing_times = [r.processing_time for r in self.results if r.success]
        
        axes[1, 0].scatter(text_lengths, processing_times, alpha=0.6, color='purple')
        axes[1, 0].set_title('Processing Time vs Text Length')
        axes[1, 0].set_xlabel('Text Length (words)')
        axes[1, 0].set_ylabel('Processing Time (seconds)')
        
        # 5. Success Rate by Difficulty
        difficulty_success = {}
        for result in self.results:
            difficulty = result.test_case.difficulty
            if difficulty not in difficulty_success:
                difficulty_success[difficulty] = {'total': 0, 'success': 0}
            difficulty_success[difficulty]['total'] += 1
            if result.success:
                difficulty_success[difficulty]['success'] += 1
        
        difficulties = list(difficulty_success.keys())
        success_rates = [difficulty_success[d]['success'] / difficulty_success[d]['total'] 
                        for d in difficulties]
        
        axes[1, 1].bar(difficulties, success_rates, color='gold')
        axes[1, 1].set_title('Success Rate by Difficulty')
        axes[1, 1].set_ylabel('Success Rate')
        axes[1, 1].set_ylim(0, 1)
        
        # 6. Entity Type Distribution
        entity_types = {}
        for result in self.results:
            if result.success:
                for ner in result.ner_results:
                    entity_type = ner.label
                    if entity_type not in entity_types:
                        entity_types[entity_type] = 0
                    entity_types[entity_type] += 1
        
        if entity_types:
            types = list(entity_types.keys())
            counts = list(entity_types.values())
            
            axes[1, 2].pie(counts, labels=types, autopct='%1.1f%%', startangle=90)
            axes[1, 2].set_title('Entity Type Distribution')
        
        plt.tight_layout()
        plt.savefig('/Users/siv3sh/Desktop/cia3_LLM/Q1/performance_analysis.png', 
                    dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✓ Performance visualizations created: performance_analysis.png")


def run_comprehensive_evaluation():
    """
    Main function to run comprehensive evaluation of NLP pipelines.
    """
    print("🚀 COMPREHENSIVE NLP PIPELINE EVALUATION")
    print("="*80)
    
    # Initialize evaluation framework
    evaluator = NLPEvaluationFramework()
    
    # Run evaluation
    results = evaluator.run_comprehensive_evaluation()
    
    # Generate report
    report = evaluator.generate_evaluation_report()
    
    # Create visualizations
    evaluator.create_performance_visualizations()
    
    print(f"\n{'='*80}")
    print("COMPREHENSIVE EVALUATION COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"✓ Processed {len(results)} test cases")
    print(f"✓ Generated evaluation report: evaluation_report.json")
    print(f"✓ Created performance visualizations: performance_analysis.png")
    
    return results, report


if __name__ == "__main__":
    # Run comprehensive evaluation
    results, report = run_comprehensive_evaluation()
