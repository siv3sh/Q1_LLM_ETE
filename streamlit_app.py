"""
Streamlit UI for Transformer-Based NLP Applications
==================================================

Interactive web interface for NER, Text Summarization, and Machine Translation
using HuggingFace Transformers.


"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import json
from typing import List, Dict, Any
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Import our custom modules
try:
    from transformer_nlp_pipelines import TransformerNLPProcessor, NERResult, SummarizationResult, TranslationResult
    from test_cases_evaluation import NLPEvaluationFramework, TestCase
    from conceptual_explanations import ConceptualExplanations
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Transformer NLP Applications",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-container {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .error-message {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #f5c6cb;
    }
    .info-box {
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #bee5eb;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'evaluator' not in st.session_state:
    st.session_state.evaluator = None
if 'processing_history' not in st.session_state:
    st.session_state.processing_history = []

def initialize_processor():
    """Initialize the NLP processor with loading indicator"""
    if st.session_state.processor is None:
        # Show a fun warning about loading time
        with st.container():
            st.markdown("""
            <div style="background: linear-gradient(90deg, #ff6b6b, #4ecdc4, #45b7d1, #96ceb4, #feca57); 
                        padding: 15px; border-radius: 10px; margin: 10px 0; text-align: center;">
                <h3 style="color: white; margin: 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">
                    🚀 Please be patient! Our AI models are warming up...
                </h3>
                <p style="color: white; margin: 5px 0 0 0; font-size: 14px; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);">
                    ⏰ This might take 30-60 seconds (models are downloading their brain cells!)
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with st.spinner("🔄 Initializing Transformer NLP Applications..."):
            try:
                st.session_state.processor = TransformerNLPProcessor()
                
                # Check which applications are available
                available_apps = []
                if st.session_state.processor.ner_pipeline:
                    available_apps.append("NER")
                if st.session_state.processor.summarization_pipeline:
                    available_apps.append("Summarization")
                if st.session_state.processor.translation_pipeline:
                    available_apps.append("Translation")
                
                if available_apps:
                    st.success(f"✅ NLP Applications initialized successfully! Available: {', '.join(available_apps)}")
                else:
                    st.warning("⚠️ NLP Applications initialized but no modules are available")
                
                return True
            except Exception as e:
                st.error(f"❌ Error initializing applications: {str(e)}")
                return False
    return True

def display_ner_results(ner_results: List[NERResult]):
    """Display NER results in a formatted way"""
    if not ner_results:
        st.info("No named entities detected in the text.")
        return
    
    # Create DataFrame for better display
    ner_data = []
    for ner in ner_results:
        ner_data.append({
            'Entity': ner.entity,
            'Type': ner.label,
            'Confidence': f"{ner.confidence:.3f}",
            'Start': ner.start,
            'End': ner.end
        })
    
    df = pd.DataFrame(ner_data)
    
    # Display as table
    st.subheader("🏷️ Named Entities")
    st.dataframe(df, use_container_width=True)
    
    # Create visualization
    entity_types = df['Type'].value_counts()
    
    if len(entity_types) > 0:
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart for entity types
            fig_pie = px.pie(
                values=entity_types.values,
                names=entity_types.index,
                title="Entity Type Distribution",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Bar chart for entity counts
            fig_bar = px.bar(
                x=entity_types.index,
                y=entity_types.values,
                title="Entity Count by Type",
                color=entity_types.values,
                color_continuous_scale="Blues"
            )
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

def display_summarization_results(summ_result: SummarizationResult):
    """Display summarization results"""
    st.subheader("📝 Summary")
    
    # Summary text
    st.markdown(f"**Generated Summary:**")
    st.markdown(f"*{summ_result.summary}*")
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="Original Length",
            value=f"{summ_result.original_length} words"
        )
    
    with col2:
        st.metric(
            label="Summary Length", 
            value=f"{summ_result.summary_length} words"
        )
    
    with col3:
        st.metric(
            label="Compression Ratio",
            value=f"{summ_result.compression_ratio:.2f}"
        )
    
    # Compression visualization
    fig = go.Figure(data=[
        go.Bar(name='Original', x=['Length'], y=[summ_result.original_length], marker_color='lightblue'),
        go.Bar(name='Summary', x=['Length'], y=[summ_result.summary_length], marker_color='darkblue')
    ])
    fig.update_layout(
        title="Text Length Comparison",
        yaxis_title="Number of Words",
        barmode='group'
    )
    st.plotly_chart(fig, use_container_width=True)

def display_translation_results(trans_result: TranslationResult):
    """Display translation results"""
    st.subheader("🌐 Translation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Source Text (English):**")
        st.markdown(f"*{trans_result.source_text}*")
    
    with col2:
        st.markdown("**Translated Text (French):**")
        st.markdown(f"*{trans_result.translated_text}*")
    
    # Language pair info
    st.info(f"Translation: {trans_result.source_language.upper()} → {trans_result.target_language.upper()}")

def process_text_applications(text: str, show_ner: bool = True, show_summary: bool = True, show_translation: bool = True):
    """Process text through the NLP applications"""
    if not initialize_processor():
        return None
    
    processor = st.session_state.processor
    
    # Create progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    results = {}
    
    try:
        # NER Processing
        if show_ner:
            status_text.text("🔍 Extracting named entities...")
            progress_bar.progress(25)
            results['ner'] = processor.extract_named_entities(text)
        
        # Summarization Processing
        if show_summary:
            status_text.text("📝 Generating summary...")
            progress_bar.progress(50)
            results['summary'] = processor.summarize_text(text)
        
        # Translation Processing
        if show_translation:
            status_text.text("🌐 Translating text...")
            progress_bar.progress(75)
            results['translation'] = processor.translate_text(text)
        
        progress_bar.progress(100)
        status_text.text("✅ Processing completed!")
        
        # Store in history
        st.session_state.processing_history.append({
            'timestamp': time.time(),
            'text': text[:100] + "..." if len(text) > 100 else text,
            'results': results
        })
        
        return results
        
    except Exception as e:
        st.error(f"❌ Error during processing: {str(e)}")
        return None

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🤖 Transformer-Based NLP Applications</h1>', unsafe_allow_html=True)
    st.markdown("**NER • Text Summarization • Machine Translation**")
    
    # Fun loading notice for first-time users
    if st.session_state.processor is None:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 20px; border-radius: 15px; margin: 20px 0; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.1);">
            <h4 style="color: white; margin: 0 0 10px 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">
                🎯 Ready to explore AI-powered text processing?
            </h4>
            <p style="color: white; margin: 0; font-size: 16px; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);">
                💡 <strong>Pro Tip:</strong> First-time loading takes a moment as our models download their "intelligence"! 
                Grab a coffee ☕ and we'll be ready in no time!
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    
    # Fun sidebar message for first-time users
    if st.session_state.processor is None:
        st.sidebar.markdown("""
        <div style="background: linear-gradient(45deg, #ff9a9e 0%, #fecfef 50%, #fecfef 100%); 
                    padding: 15px; border-radius: 10px; margin: 10px 0; text-align: center;">
            <p style="color: #333; margin: 0; font-size: 14px; font-weight: bold;">
                🧠 AI Models Loading...<br>
                <span style="font-size: 12px; color: #666;">Please wait while we prepare the magic! ✨</span>
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Mode selection
    mode = st.sidebar.selectbox(
        "Select Mode",
        ["Interactive Demo", "Batch Evaluation", "Architecture Guide", "Viva Answers"]
    )
    
    if mode == "Interactive Demo":
        interactive_demo()
    elif mode == "Batch Evaluation":
        batch_evaluation()
    elif mode == "Architecture Guide":
        architecture_guide()
    elif mode == "Viva Answers":
        viva_answers()

def interactive_demo():
    """Interactive demonstration mode"""
    st.markdown('<h2 class="sub-header">🎭 Interactive Demonstration</h2>', unsafe_allow_html=True)
    
    # Text input options
    input_option = st.radio(
        "Choose input method:",
        ["Custom Text", "Sample Texts", "Upload File"]
    )
    
    text = ""
    
    if input_option == "Custom Text":
        text = st.text_area(
            "Enter your text:",
            height=150,
            placeholder="Enter text for NER, summarization, and translation..."
        )
    
    elif input_option == "Sample Texts":
        sample_texts = {
            "News Article": "Apple Inc. announced yesterday that Tim Cook, the company's CEO, will be visiting their new headquarters in Cupertino, California next week. The technology giant plans to unveil new products during the event.",
            "Scientific Paper": "Researchers at Harvard Medical School discovered a new protein mechanism that regulates cellular aging. Dr. Sarah Johnson and her team published their findings in Nature journal, revealing how telomerase activity can be modulated.",
            "Business Report": "Goldman Sachs reported a 15% increase in quarterly profits, reaching $3.2 billion. The investment bank's CEO David Solomon announced expansion plans for their London and Tokyo offices.",
            "Historical Text": "Julius Caesar crossed the Rubicon River in 49 BCE, defying the Roman Senate's orders. This act marked the beginning of the Roman Civil War, ultimately leading to Caesar's dictatorship."
        }
        
        selected_sample = st.selectbox("Select sample text:", list(sample_texts.keys()))
        text = sample_texts[selected_sample]
        st.text_area("Selected text:", value=text, height=100, disabled=True)
    
    elif input_option == "Upload File":
        uploaded_file = st.file_uploader("Upload a text file:", type=['txt'])
        if uploaded_file:
            text = str(uploaded_file.read(), "utf-8")
            st.text_area("File content:", value=text, height=150, disabled=True)
    
    # Application options
    st.markdown("### 🔧 Application Options")
    
    # Check which applications are available
    processor = st.session_state.processor
    ner_available = processor and processor.ner_pipeline
    summary_available = processor and processor.summarization_pipeline
    translation_available = processor and processor.translation_pipeline
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        run_ner = st.checkbox("Named Entity Recognition", value=ner_available, disabled=not ner_available)
        if not ner_available:
            st.caption("⚠️ NER module not available")
    
    with col2:
        run_summary = st.checkbox("Text Summarization", value=summary_available, disabled=not summary_available)
        if not summary_available:
            st.caption("⚠️ Summarization module not available")
    
    with col3:
        run_translation = st.checkbox("Machine Translation", value=translation_available, disabled=not translation_available)
        if not translation_available:
            st.caption("⚠️ Translation module not available")
    
    # Process button
    if st.button("🚀 Process Text", type="primary"):
        if text.strip():
            results = process_text_applications(text, run_ner, run_summary, run_translation)
            
            if results:
                st.markdown("---")
                
                # Display results
                if 'ner' in results:
                    display_ner_results(results['ner'])
                
                if 'summary' in results:
                    display_summarization_results(results['summary'])
                
                if 'translation' in results:
                    display_translation_results(results['translation'])
        else:
            st.warning("⚠️ Please enter some text to process.")
    
    # Processing history
    if st.session_state.processing_history:
        st.markdown("### 📚 Processing History")
        
        for i, entry in enumerate(reversed(st.session_state.processing_history[-5:])):  # Show last 5
            with st.expander(f"Entry {len(st.session_state.processing_history) - i}: {entry['text']}"):
                if 'ner' in entry['results']:
                    st.write("**NER Results:**", len(entry['results']['ner']), "entities")
                if 'summary' in entry['results']:
                    st.write("**Summary:**", entry['results']['summary'].summary[:100] + "...")
                if 'translation' in entry['results']:
                    st.write("**Translation:**", entry['results']['translation'].translated_text[:100] + "...")

def batch_evaluation():
    """Batch evaluation mode"""
    st.markdown('<h2 class="sub-header">📊 Batch Evaluation</h2>', unsafe_allow_html=True)
    
    if st.button("🔄 Initialize Evaluator"):
        with st.spinner("Initializing evaluation framework..."):
            try:
                st.session_state.evaluator = NLPEvaluationFramework()
                st.success("✅ Evaluator initialized successfully!")
            except Exception as e:
                st.error(f"❌ Error initializing evaluator: {str(e)}")
    
    if st.session_state.evaluator:
        st.markdown("### 🧪 Test Cases")
        
        # Show test case categories
        test_cases = st.session_state.evaluator.test_cases
        categories = list(set(tc.category for tc in test_cases))
        
        selected_category = st.selectbox("Select category:", ["All"] + categories)
        
        # Filter test cases
        if selected_category == "All":
            filtered_cases = test_cases
        else:
            filtered_cases = [tc for tc in test_cases if tc.category == selected_category]
        
        st.write(f"Found {len(filtered_cases)} test cases")
        
        # Show test cases
        for i, test_case in enumerate(filtered_cases[:5]):  # Show first 5
            with st.expander(f"{test_case.id}: {test_case.category} - {test_case.difficulty}"):
                st.write("**Text:**", test_case.text)
                st.write("**Domain:**", test_case.domain)
                st.write("**Expected Entities:**", test_case.expected_entities or "None specified")
        
        # Run evaluation
        if st.button("🚀 Run Evaluation", type="primary"):
            with st.spinner("Running comprehensive evaluation..."):
                try:
                    results = st.session_state.evaluator.run_comprehensive_evaluation()
                    report = st.session_state.evaluator.generate_evaluation_report()
                    
                    # Display summary
                    st.markdown("### 📈 Evaluation Results")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Tests", report['overview']['total_tests'])
                    with col2:
                        st.metric("Success Rate", f"{report['overview']['success_rate']:.1%}")
                    with col3:
                        st.metric("Avg Processing Time", f"{report['overview']['avg_processing_time']:.2f}s")
                    with col4:
                        st.metric("Total Entities", report['ner_performance']['total_entities_detected'])
                    
                    # Performance charts
                    st.markdown("### 📊 Performance Analysis")
                    
                    # Domain performance
                    domain_data = []
                    for domain, stats in report['domain_analysis'].items():
                        domain_data.append({
                            'Domain': domain,
                            'Tests': stats['count'],
                            'Avg Time': stats['avg_time'],
                            'Avg Entities': stats['avg_entities']
                        })
                    
                    if domain_data:
                        df_domain = pd.DataFrame(domain_data)
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            fig_domain = px.bar(
                                df_domain,
                                x='Domain',
                                y='Avg Time',
                                title='Average Processing Time by Domain',
                                color='Avg Time',
                                color_continuous_scale='Blues'
                            )
                            st.plotly_chart(fig_domain, use_container_width=True)
                        
                        with col2:
                            fig_entities = px.bar(
                                df_domain,
                                x='Domain',
                                y='Avg Entities',
                                title='Average Entities Detected by Domain',
                                color='Avg Entities',
                                color_continuous_scale='Greens'
                            )
                            st.plotly_chart(fig_entities, use_container_width=True)
                    
                    # Entity type distribution
                    if report['ner_performance']['entity_types']:
                        entity_types = report['ner_performance']['entity_types']
                        
                        fig_entity_types = px.pie(
                            values=list(entity_types.values()),
                            names=list(entity_types.keys()),
                            title='Entity Type Distribution'
                        )
                        st.plotly_chart(fig_entity_types, use_container_width=True)
                    
                    st.success("✅ Evaluation completed successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error during evaluation: {str(e)}")

def architecture_guide():
    """Architecture guide mode"""
    st.markdown('<h2 class="sub-header">🏗️ Transformer Architecture Guide</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Overview
    This guide explains the three main transformer architectures used in our NLP pipelines:
    """)
    
    # Architecture tabs
    tab1, tab2, tab3 = st.tabs(["Encoder-Only (BERT)", "Decoder-Only (GPT)", "Encoder-Decoder (BART/MarianMT)"])
    
    with tab1:
        st.markdown("""
        #### Encoder-Only Architecture (BERT for NER)
        
        **Use Case:** Named Entity Recognition, Text Classification
        
        **Key Features:**
        - Bidirectional context understanding
        - Self-attention mechanism
        - Pre-trained on masked language modeling
        
        **Architecture Flow:**
        ```
        Input Text → Token Embeddings → Positional Encoding → 
        Encoder Layers (Self-Attention + FFN) → Classification Head → NER Labels
        ```
        
        **Why BERT for NER:**
        - Bidirectional context captures entity boundaries better
        - Pre-trained representations reduce need for large labeled datasets
        - Self-attention handles long-range dependencies
        """)
        
        # BERT visualization placeholder
        st.info("📊 BERT architecture diagram would be displayed here")
    
    with tab2:
        st.markdown("""
        #### Decoder-Only Architecture (GPT for Generation)
        
        **Use Case:** Text Generation, Language Modeling
        
        **Key Features:**
        - Autoregressive generation
        - Causal (masked) self-attention
        - Pre-trained on next-token prediction
        
        **Architecture Flow:**
        ```
        Input Text → Token Embeddings → Positional Encoding → 
        Decoder Layers (Masked Self-Attention + FFN) → Language Model Head → Next Token
        ```
        
        **Why GPT for Generation:**
        - Autoregressive nature matches text generation process
        - Causal attention prevents information leakage
        - Large-scale pre-training on diverse text
        """)
        
        st.info("📊 GPT architecture diagram would be displayed here")
    
    with tab3:
        st.markdown("""
        #### Encoder-Decoder Architecture (BART/MarianMT)
        
        **Use Case:** Machine Translation, Summarization, Text-to-Text Generation
        
        **Key Features:**
        - Separate encoder and decoder stacks
        - Cross-attention between encoder and decoder
        - Bidirectional encoder, autoregressive decoder
        
        **Architecture Flow:**
        ```
        Source Text → Encoder → Cross-Attention → Decoder → Target Text
        ```
        
        **Why Encoder-Decoder for Translation/Summarization:**
        - Encoder captures source context bidirectionally
        - Decoder generates target sequence autoregressively
        - Cross-attention aligns source and target representations
        """)
        
        st.info("📊 Encoder-Decoder architecture diagram would be displayed here")
    
    # Attention mechanism explanation
    st.markdown("### 🔍 Attention Mechanisms")
    
    st.markdown("""
    **Self-Attention Formula:**
    ```
    Attention(Q,K,V) = softmax(QK^T/√d_k)V
    ```
    
    **Multi-Head Attention Benefits:**
    - Multiple attention heads capture different patterns
    - Parallel computation of attention mechanisms
    - Rich representation of relationships
    """)
    
    # Interactive attention visualization
    st.markdown("### 🎮 Interactive Attention Visualization")
    
    # Sample attention matrix
    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    attention_matrix = [
        [0.1, 0.2, 0.1, 0.1, 0.2, 0.3],
        [0.2, 0.1, 0.3, 0.1, 0.1, 0.2],
        [0.1, 0.3, 0.1, 0.2, 0.1, 0.2],
        [0.1, 0.1, 0.2, 0.1, 0.3, 0.2],
        [0.2, 0.1, 0.1, 0.3, 0.1, 0.2],
        [0.3, 0.2, 0.2, 0.2, 0.2, 0.1]
    ]
    
    fig = px.imshow(
        attention_matrix,
        x=tokens,
        y=tokens,
        color_continuous_scale='Blues',
        title='Attention Weights Heatmap'
    )
    fig.update_layout(
        xaxis_title="Key Tokens",
        yaxis_title="Query Tokens"
    )
    st.plotly_chart(fig, use_container_width=True)

def viva_answers():
    """Viva answers mode"""
    st.markdown('<h2 class="sub-header">🎓 Viva Answers & Conceptual Explanations</h2>', unsafe_allow_html=True)
    
    explanations = ConceptualExplanations()
    
    # Question tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "NER Advantages", 
        "Summarization Approaches", 
        "Translation Mechanisms", 
        "Transformer Benefits", 
        "Limitations & Improvements"
    ])
    
    with tab1:
        st.markdown(explanations.explain_ner_transformer_advantages())
    
    with tab2:
        st.markdown(explanations.explain_summarization_approaches())
    
    with tab3:
        st.markdown(explanations.explain_translation_mechanisms())
    
    with tab4:
        st.markdown(explanations.explain_transformer_advantages())
    
    with tab5:
        st.markdown(explanations.explain_limitations_and_improvements())
    
    # Key takeaways
    st.markdown("### 🎯 Key Takeaways for Viva")
    
    st.markdown("""
    #### Core Concepts to Remember:
    
    1. **Self-Attention**: Direct connections between all positions, enabling parallel computation and better long-range dependency modeling
    
    2. **Bidirectional Context**: Encoder-only models like BERT capture context from both directions, crucial for NER tasks
    
    3. **Encoder-Decoder Architecture**: Separate stacks for understanding source and generating target, with cross-attention for alignment
    
    4. **Transfer Learning**: Pre-training on large corpora followed by task-specific fine-tuning significantly improves performance
    
    5. **Multilingual Handling**: Language-specific tokens and cross-lingual transfer learning enable effective multilingual processing
    """)
    
    # Technical advantages summary
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### Technical Advantages:
        - **Parallelization**: Self-attention enables parallel computation unlike sequential RNNs
        - **Long-Range Dependencies**: O(1) path length between any two positions
        - **Contextual Understanding**: Rich representations capture semantic relationships
        - **Transfer Learning**: Pre-trained models reduce need for task-specific data
        """)
    
    with col2:
        st.markdown("""
        #### Current Challenges:
        - **Hallucination**: Generated content may be plausible but incorrect
        - **Bias**: Training data biases reflected in model outputs
        - **Computational Cost**: Quadratic complexity with sequence length
        - **Domain Adaptation**: Performance drops on out-of-distribution data
        """)

if __name__ == "__main__":
    main()
