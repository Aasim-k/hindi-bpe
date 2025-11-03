# 🚀 Hindi BPE Tokenizer

A Byte Pair Encoding (BPE) tokenizer specifically designed for Hindi text, supporting mixed-language content (Hindi-English), numbers, and special characters. This tokenizer achieves **5000+ vocabulary size** and **3.0X+ compression ratio**.

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Training](#training)
- [Usage Examples](#usage-examples)
- [Training Logs](#training-logs)
- [Performance Metrics](#performance-metrics)
- [API Documentation](#api-documentation)
- [Web Interface](#web-interface)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

- ✅ **5000+ vocabulary tokens** - Comprehensive token coverage
- ✅ **3.0X+ compression ratio** - Efficient text compression
- ✅ **Hindi Devanagari script support** - Full Unicode Devanagari support
- ✅ **Mixed-language support** - Handles Hindi-English code-switching
- ✅ **Number support** - Both Hindi numerals (०-९) and Latin digits (0-9)
- ✅ **Fast training** - Optimized BPE algorithm with performance improvements
- ✅ **Web interface** - User-friendly Gradio-based UI
- ✅ **Round-trip encoding** - Lossless encode/decode functionality

## 📦 Installation

### Prerequisites

- Python 3.7+
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Packages

```
tqdm
regex
pyarrow
pandas
gradio
```

## 🚀 Quick Start

### 1. Train the Tokenizer

```bash
python main.py
```

This will:
- Load Hindi Wikipedia dataset
- Train BPE tokenizer with 4743 merges
- Save vocabulary to `hindi_bpe_vocab.model`
- Display training statistics

### 2. Use the Tokenizer

```python
from tokenizer import HindiTokenizer

# Load the trained tokenizer
tokenizer = HindiTokenizer()
tokenizer.load_bpe_vocab("hindi_bpe_vocab.model")

# Encode text
text = "मेरा भारत महान।"
token_ids = tokenizer.encode(text)
print(f"Token IDs: {token_ids}")

# Decode tokens
decoded_text = tokenizer.decode(token_ids)
print(f"Decoded: {decoded_text}")
```

### 3. Launch Web Interface

```
python app.py
```

Navigate to `http://localhost:7860` to use the interactive web interface.

## 📚 Usage Examples

### Basic Encoding/Decoding

```python
from tokenizer import HindiTokenizer

tokenizer = HindiTokenizer()
tokenizer.load_bpe_vocab("hindi_bpe_vocab.model")

# Example 1: Simple Hindi text
text1 = "मेरा भारत महान।"
tokens1 = tokenizer.encode(text1)
print(f"Text: {text1}")
print(f"Tokens: {tokens1}")
print(f"Decoded: {tokenizer.decode(tokens1)}")
# Output: Text == Decoded (True)

# Example 2: Mixed language
text2 = "मेरा भारत महान। Hello world! 12345"
tokens2 = tokenizer.encode(text2)
print(f"Tokens: {tokens2}")
print(f"Decoded: {tokenizer.decode(tokens2)}")

# Example 3: Numbers
text3 = "१२३४५ का गणितीय महत्व।"
tokens3 = tokenizer.encode(text3)
print(f"Tokens: {tokens3}")
```

### Tokenization Breakdown

```python
# Get initial tokenization chunks (before BPE)
chunks = tokenizer.tokenize_hindi("मेरा भारत महान।")
print(f"Chunks: {chunks}")
# Output: ['मेरा', ' ', 'भारत', ' ', 'महान', '।']

# Encode to final tokens (after BPE)
tokens = tokenizer.encode("मेरा भारत महान।")
print(f"Final tokens: {tokens}")
```

## 🎓 Training

### Training Process

The tokenizer is trained using Byte Pair Encoding (BPE) algorithm on Hindi Wikipedia data.

**Training Configuration:**
- Dataset: Hindi Wikipedia (Wikimedia)
- Vocabulary size: 5000 tokens
- Number of merges: 4743
- Base vocabulary: 256 bytes (0-255)
- Special tokens: 1 (`<|endoftext|>`)

### Training Command

```bash
python main.py
```

### Training Parameters

You can modify training parameters in `main.py`:

```python
perc = 5  # Percentage of dataset to use (5% = faster training)
max_chunks = 20  # Maximum chunks to process
VOCAB_SIZE = 5000  # Target vocabulary size (in tokenizer.py)
```

## 📊 Training Logs

### Example Training Output

```
Processing 4 chunks out of 82 total chunks (5% or max 20)
Processing chunk 1/4

Total text length: 5866286 characters
Target vocabulary size: 5000
Number of merges to perform: 4743

Original vocab size (base bytes): 256
Number of tokenized chunks: 1299688
Original token count (before BPE): 14,564,092
Limiting tokens from 1,299,688 to 100,000 for faster training
Adjusted token count: 1,124,556

Merging pairs: 100%|██████████| 4743/4743 [11:45<00:00, 6.72merge/s]

============================================================
COMPRESSION STATISTICS:
============================================================
Original token count (before BPE): 1,124,556
Compressed token count (after BPE): 146,650
Compression ratio: 7.67X
Compression requirement met (>= 3.0): True
============================================================

============================================================
VOCABULARY STATISTICS:
============================================================
Original vocab size (base bytes): 256
Number of merges performed: 4743
Special tokens count: 1
Final vocabulary size (calculated): 5000
Final vocabulary size (alternative calc): 5000
Target vocabulary size: 5000
Vocabulary size requirement met (5000+): True
============================================================

True  # Round-trip test passed
```

### Performance Metrics

- **Training Time**: ~11-12 minutes (on typical hardware)
- **Merge Speed**: ~6.72 merges/second
- **Compression Ratio**: 7.67X (exceeds 3.0X requirement)
- **Vocabulary Size**: 5000 tokens (meets 5000+ requirement)

## 🎯 Performance Metrics

### Compression Performance

| Metric | Value |
|-------|-------|
| Original tokens | 1,124,556 |
| Compressed tokens | 146,650 |
| **Compression ratio** | **7.67X** |
| Bytes per token | ~7.67 bytes/token |

### Vocabulary Metrics

| Component | Count |
|-----------|-------|
| Base bytes | 256 |
| BPE merges | 4,743 |
| Special tokens | 1 |
| **Total vocabulary** | **5,000** |

### Training Efficiency

| Metric | Value |
|--------|-------|
| Dataset processed | 5% (4 chunks) |
| Total chunks | 1,299,688 |
| Training time | ~11:45 minutes |
| Merge speed | 6.72 merges/sec |

## 🌐 Web Interface

The project includes a user-friendly Gradio web interface.

### Launching the Interface

```bash
python app.py
```

### Features

- **📝 Encode Tab**: Encode Hindi text to token IDs with statistics
- **🔓 Decode Tab**: Decode token IDs back to text
- **📊 Analysis Tab**: Detailed tokenization breakdown and analysis

### Web Interface Examples

The interface includes 10+ example texts:

1. Simple Hindi: "मेरा भारत महान।"
2. Questions: "आपका घर कितनी दूर है?"
3. Dates/Numbers: "स्वतंत्रता दिवस १५ अगस्त को मनाया जाता है।"
4. Long sentences
5. English text
6. Mixed language: "मेरा भारत महान। १२३४५॥ Tiger's dead..."
7. Greetings
8. Math/Numbers
9. Special characters (URLs, emails)

## 📁 Project Structure

```
Hindi-BPE-Tokenizer/
├── main.py                 # Training script
├── tokenizer.py            # Core tokenizer implementation
├── app.py                  # Gradio web interface
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── hindi_bpe_vocab.model   # Trained vocabulary (after training)
└── train-00001-of-00002.parquet  # Dataset file
```

### File Descriptions

- **`main.py`**: Script to train the BPE tokenizer on Hindi Wikipedia data
- **`tokenizer.py`**: Core `HindiTokenizer` class with BPE implementation
- **`app.py`**: Gradio web interface for interactive tokenization
- **`hindi_bpe_vocab.model`**: Saved vocabulary model (created after training)
- **`requirements.txt`**: Python package dependencies

## 🔧 Algorithm Details

### BPE Algorithm Flow

1. **Initial Tokenization**: Text is split into chunks using regex pattern
2. **Pair Counting**: Count all consecutive byte pairs across all chunks
3. **Finding Most Frequent Pair**: Select pair with highest count
4. **Merging**: Replace all occurrences of the pair with new token ID
5. **Repeat**: Perform merges until target vocabulary size reached

### Tokenization Pattern

The regex pattern handles:
- English contractions (`'s`, `'t`, `'re`, etc.)
- Unicode numbers (`\p{N}+`)
- Hindi Devanagari script (comprehensive Unicode ranges)
- Other Unicode letters (`\p{L}+`)
- Special characters
- Whitespace handling

### Optimization Features

- **Data Limiting**: Processes up to 100,000 chunks for faster training
- **Efficient Stats**: Uses `Counter` for fast pair counting
- **Smart Merging**: Only processes chunks containing the pair to merge
- **Progress Tracking**: Real-time progress bar with merge speed

## ✅ Requirements Checklist

The tokenizer meets all specified requirements:

- ✅ **5000+ tokens in vocabulary**: 5,000 tokens (256 base + 4,743 merges + 1 special)
- ✅ **3.0+ compression ratio**: Achieves 7.67X compression (exceeds requirement)

## 📄 License

This project is licensed under the MIT License.
