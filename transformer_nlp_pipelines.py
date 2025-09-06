"""
Transformer-based NLP Pipelines: NER, Summarization, and Machine Translation
================================================================================

This module implements three core NLP tasks using HuggingFace Transformers:
1. Named Entity Recognition (NER) - Identifying persons, organizations, and locations
2. Text Summarization - Generating abstractive summaries
3. Machine Translation - English to French translation
"""

import torch
from transformers import (
    pipeline, 
    AutoTokenizer, 
    AutoModelForTokenClassification,
    AutoModelForSeq2SeqLM,
    BartForConditionalGeneration,
    BartTokenizer,
    MarianMTModel,
    MarianTokenizer
)
import warnings
from typing import List, Dict, Any, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from dataclasses import dataclass

warnings.filterwarnings("ignore")

@dataclass
class NERResult:
    """Data class for NER results"""
    entity: str
    label: str
    confidence: float
    start: int
    end: int

@dataclass
class SummarizationResult:
    """Data class for summarization results"""
    summary: str
    original_length: int
    summary_length: int
    compression_ratio: float

@dataclass
class TranslationResult:
    """Data class for translation results"""
    source_text: str
    translated_text: str
    source_language: str
    target_language: str

class TransformerNLPProcessor:
    """
    Main class for handling transformer-based NLP tasks.
    
    This class encapsulates the preprocessing, model loading, and pipeline setup
    for three critical NLP applications using state-of-the-art transformer models.
    """
    
    def __init__(self, device: str = "auto"):
        """
        Initialize the NLP processor with automatic device detection.
        
        Args:
            device: Device to run models on ("auto", "cpu", "cuda")
        """
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing Transformer NLP Processor on device: {self.device}")
        
        # Initialize pipelines
        self.ner_pipeline = None
        self.summarization_pipeline = None
        self.translation_pipeline = None
        
        # Load models
        self._load_ner_model()
        self._load_summarization_model()
        self._load_translation_model()
    
    def _load_ner_model(self):
        """Load BERT-based NER model for entity recognition"""
        print("Loading NER model (BERT-based)...")
        model_name = "dbmdz/bert-large-cased-finetuned-conll03-english"
        
        try:
            self.ner_pipeline = pipeline(
                "ner",
                model=model_name,
                tokenizer=model_name,
                aggregation_strategy="simple",
                device=0 if self.device == "cuda" else -1
            )
            print(f"✓ NER model loaded successfully: {model_name}")
        except Exception as e:
            print(f"Error loading NER model: {e}")
            # Fallback to smaller model
            self.ner_pipeline = pipeline(
                "ner",
                model="dbmdz/bert-base-cased-finetuned-conll03-english",
                aggregation_strategy="simple",
                device=0 if self.device == "cuda" else -1
            )
            print("✓ Fallback NER model loaded")
    
    def _load_summarization_model(self):
        """Load BART model for abstractive summarization"""
        print("Loading Summarization model (BART)...")
        model_name = "facebook/bart-large-cnn"
        
        try:
            self.summarization_pipeline = pipeline(
                "summarization",
                model=model_name,
                tokenizer=model_name,
                device=0 if self.device == "cuda" else -1
            )
            print(f"✓ Summarization model loaded successfully: {model_name}")
        except Exception as e:
            print(f"Error loading summarization model: {e}")
            # Fallback to smaller model
            self.summarization_pipeline = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                device=0 if self.device == "cuda" else -1
            )
            print("✓ Fallback summarization model loaded")
    
    def _load_translation_model(self):
        """Load translation model for English to French translation"""
        print("Loading Translation model...")
        
        # Try different models in order of preference
        models_to_try = [
            ("Helsinki-NLP/opus-mt-en-fr", "English to French"),
            ("Helsinki-NLP/opus-mt-en-es", "English to Spanish"), 
            ("Helsinki-NLP/opus-mt-en-de", "English to German"),
            ("t5-small", "T5 Small"),
            ("facebook/m2m100_418M", "M2M100")
        ]
        
        for model_name, description in models_to_try:
            try:
                print(f"Trying {description} ({model_name})...")
                
                if model_name.startswith("t5"):
                    # T5 needs special handling
                    self.translation_pipeline = pipeline(
                        "text2text-generation",
                        model=model_name,
                        device=0 if self.device == "cuda" else -1
                    )
                    self.translation_model_type = "t5"
                else:
                    # MarianMT models
                    self.translation_pipeline = pipeline(
                        "translation",
                        model=model_name,
                        device=0 if self.device == "cuda" else -1
                    )
                    self.translation_model_type = "marian"
                
                self.translation_model_name = model_name
                print(f"✓ Translation model loaded successfully: {description}")
                return
                
            except Exception as e:
                print(f"Error loading {model_name}: {e}")
                continue
        
        print("❌ Could not load any translation model")
        self.translation_pipeline = None
        self.translation_model_type = None
        self.translation_model_name = None
    
    def extract_named_entities(self, text: str) -> List[NERResult]:
        """
        Extract named entities from text using transformer-based NER.
        
        Args:
            text: Input text for entity extraction
            
        Returns:
            List of NERResult objects containing entity information
        """
        if not self.ner_pipeline:
            raise ValueError("NER pipeline not initialized")
        
        print(f"\n🔍 Extracting entities from: '{text[:100]}{'...' if len(text) > 100 else ''}'")
        
        # Preprocessing: Basic text cleaning
        text = text.strip()
        
        # Run NER pipeline
        results = self.ner_pipeline(text)
        
        # Post-processing: Convert to structured format
        ner_results = []
        for result in results:
            ner_result = NERResult(
                entity=result['word'],
                label=result['entity_group'],
                confidence=result['score'],
                start=result['start'],
                end=result['end']
            )
            ner_results.append(ner_result)
        
        return ner_results
    
    def summarize_text(self, text: str, max_length: int = 150, min_length: int = 30) -> SummarizationResult:
        """
        Generate abstractive summary using transformer-based model.
        
        Args:
            text: Input text to summarize
            max_length: Maximum length of summary
            min_length: Minimum length of summary
            
        Returns:
            SummarizationResult object with summary and metrics
        """
        if not self.summarization_pipeline:
            raise ValueError("Summarization pipeline not initialized")
        
        print(f"\n📝 Summarizing text (length: {len(text)} characters)")
        
        # Preprocessing: Truncate if too long (BART has token limits)
        max_input_length = 1024
        if len(text.split()) > max_input_length:
            text = ' '.join(text.split()[:max_input_length])
            print(f"⚠️  Text truncated to {max_input_length} tokens")
        
        # Run summarization pipeline
        summary_result = self.summarization_pipeline(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )
        
        summary = summary_result[0]['summary_text']
        compression_ratio = len(summary.split()) / len(text.split())
        
        result = SummarizationResult(
            summary=summary,
            original_length=len(text.split()),
            summary_length=len(summary.split()),
            compression_ratio=compression_ratio
        )
        
        return result
    
    def translate_text(self, text: str, source_lang: str = "en", target_lang: str = "fr") -> TranslationResult:
        """
        Translate text from English to French using encoder-decoder model.
        
        Args:
            text: Input text to translate
            source_lang: Source language code
            target_lang: Target language code
            
        Returns:
            TranslationResult object with translation information
        """
        if not self.translation_pipeline:
            print("⚠️ Translation pipeline not available, returning original text")
            return TranslationResult(
                source_text=text,
                translated_text=text + " [Translation not available]",
                source_language=source_lang,
                target_language=target_lang
            )
        
        print(f"\n🌐 Translating from {source_lang} to {target_lang}")
        print(f"Using model: {getattr(self, 'translation_model_name', 'Unknown')}")
        
        # Preprocessing: Basic text cleaning
        text = text.strip()
        
        try:
            if hasattr(self, 'translation_model_type') and self.translation_model_type == "t5":
                # T5 model needs special prompt
                prompt = f"translate English to French: {text}"
                translation_result = self.translation_pipeline(prompt, max_length=100)
                translated_text = translation_result[0]['generated_text']
                # Remove the prompt from the result
                if "translate English to French:" in translated_text:
                    translated_text = translated_text.replace("translate English to French:", "").strip()
            else:
                # MarianMT or other translation models
                translation_result = self.translation_pipeline(text)
                translated_text = translation_result[0]['translation_text']
            
            result = TranslationResult(
                source_text=text,
                translated_text=translated_text,
                source_language=source_lang,
                target_language=target_lang
            )
            
            return result
        except Exception as e:
            print(f"⚠️ Translation failed: {e}")
            return TranslationResult(
                source_text=text,
                translated_text=text + " [Translation failed]",
                source_language=source_lang,
                target_language=target_lang
            )
    
    def process_comprehensive_example(self, text: str) -> Dict[str, Any]:
        """
        Process a single text through all three pipelines for comprehensive analysis.
        
        Args:
            text: Input text for comprehensive processing
            
        Returns:
            Dictionary containing all processing results
        """
        print(f"\n{'='*80}")
        print(f"COMPREHENSIVE NLP PROCESSING")
        print(f"{'='*80}")
        
        results = {
            'original_text': text,
            'ner_results': self.extract_named_entities(text),
            'summarization_result': self.summarize_text(text),
            'translation_result': self.translate_text(text)
        }
        
        return results
    
    def display_results(self, results: Dict[str, Any]):
        """Display formatted results from comprehensive processing"""
        print(f"\n{'='*80}")
        print(f"RESULTS SUMMARY")
        print(f"{'='*80}")
        
        # Original text
        print(f"\n📄 ORIGINAL TEXT:")
        print(f"{results['original_text']}")
        
        # NER Results
        print(f"\n🏷️  NAMED ENTITIES:")
        if results['ner_results']:
            for ner in results['ner_results']:
                print(f"  • {ner.entity} ({ner.label}) - Confidence: {ner.confidence:.3f}")
        else:
            print("  No entities detected")
        
        # Summarization Results
        summ = results['summarization_result']
        print(f"\n📝 SUMMARY:")
        print(f"  {summ.summary}")
        print(f"  Compression ratio: {summ.compression_ratio:.2f} ({summ.original_length} → {summ.summary_length} words)")
        
        # Translation Results
        trans = results['translation_result']
        print(f"\n🌐 TRANSLATION ({trans.source_language} → {trans.target_language}):")
        print(f"  {trans.translated_text}")


def demonstrate_diverse_examples():
    """
    Demonstrate the NLP pipelines with diverse input examples
    to show generalization capabilities.
    """
    print("🚀 INITIALIZING TRANSFORMER NLP DEMONSTRATION")
    print("="*80)
    
    # Initialize processor
    processor = TransformerNLPProcessor()
    
    # Diverse test cases
    test_cases = [
        {
            "name": "News Article",
            "text": """
            Apple Inc. announced yesterday that Tim Cook, the company's CEO, will be visiting 
            their new headquarters in Cupertino, California next week. The technology giant 
            plans to unveil new products during the event. Microsoft Corporation and Google 
            have also expressed interest in similar announcements. The event will be held at 
            the Steve Jobs Theater, named after the company's late co-founder.
            """
        },
        {
            "name": "Scientific Paper Abstract",
            "text": """
            This study investigates the application of transformer-based neural networks 
            in natural language processing tasks. We present a comprehensive analysis of 
            BERT, RoBERTa, and GPT models on various benchmarks including GLUE and SuperGLUE. 
            Our experiments demonstrate significant improvements over traditional RNN-based 
            approaches. The research was conducted at Stanford University and MIT, with 
            collaboration from researchers at Google DeepMind and OpenAI.
            """
        },
        {
            "name": "Business Report",
            "text": """
            Amazon.com Inc. reported record quarterly revenue of $125.6 billion, driven 
            by strong performance in their cloud computing division, Amazon Web Services. 
            CEO Andy Jassy attributed the success to increased demand from enterprise 
            customers worldwide. The company's headquarters in Seattle, Washington continues 
            to expand, with new offices opening in Austin, Texas and New York City. 
            Competitors like Microsoft Azure and Google Cloud are also experiencing growth.
            """
        },
        {
            "name": "Historical Text",
            "text": """
            The Renaissance period marked a significant transformation in European art and 
            culture. Leonardo da Vinci, Michelangelo, and Raphael emerged as prominent 
            artists during this era. The movement originated in Florence, Italy and spread 
            throughout Europe, influencing art, literature, and philosophy. The Medici family 
            played a crucial role in patronizing these artists and supporting cultural 
            development in the region.
            """
        },
        {
            "name": "Technical Documentation",
            "text": """
            The implementation of attention mechanisms in transformer architectures has 
            revolutionized natural language processing. The multi-head attention layer 
            allows models to focus on different parts of the input sequence simultaneously. 
            This innovation was introduced by Vaswani et al. in their seminal paper 
            "Attention Is All You Need" published in 2017. The research was conducted 
            at Google Brain and has since become the foundation for models like BERT, 
            GPT, and T5.
            """
        }
    ]
    
    # Process each test case
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*20} TEST CASE {i}: {test_case['name']} {'='*20}")
        
        results = processor.process_comprehensive_example(test_case['text'])
        processor.display_results(results)
        
        if i < len(test_cases):
            input("\nPress Enter to continue to next test case...")


if __name__ == "__main__":
    # Run demonstration
    demonstrate_diverse_examples()
    
    print(f"\n{'='*80}")
    print("DEMONSTRATION COMPLETED SUCCESSFULLY")
    print("="*80)
