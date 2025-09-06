# Streamlit Cloud Deployment Guide

## 🚀 Quick Deployment Steps

### 1. Prepare Your Repository
- All files are ready for deployment
- `streamlit_app.py` is the main entry point
- `requirements.txt` contains all dependencies

### 2. Deploy to Streamlit Cloud

1. **Push to GitHub/GitLab**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Transformer NLP Applications"
   git branch -M main
   git remote add origin [your-repo-url]
   git push -u origin main
   ```

2. **Connect to Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with your GitHub account
   - Click "New app"
   - Select your repository
   - Set main file path: `streamlit_app.py`
   - Click "Deploy"

### 3. Configuration

**App URL**: `https://share.streamlit.io/[username]/[repo-name]`

**Environment Variables** (if needed):
- None required for basic functionality

### 4. Features Available

✅ **Named Entity Recognition** - BERT-based entity extraction  
✅ **Text Summarization** - BART-based abstractive summarization  
✅ **Machine Translation** - T5-based English to French translation  
✅ **Interactive Demo** - Real-time text processing  
✅ **Batch Evaluation** - Comprehensive test cases  
✅ **Architecture Guide** - Transformer explanations  
✅ **Viva Answers** - Academic explanations  

### 5. Performance Notes

- **First Load**: 30-60 seconds (model downloading)
- **Subsequent Loads**: 5-10 seconds (cached models)
- **Memory Usage**: ~2GB RAM recommended
- **Processing Time**: 1-3 seconds per text

### 6. Troubleshooting

**Common Issues**:
- **SSL Errors**: Models will fallback to T5-small
- **Memory Issues**: Reduce batch size in code
- **Timeout**: Increase timeout in Streamlit Cloud settings

**Support**: Check the README.md for detailed documentation
