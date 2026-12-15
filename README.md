# Building a Small Language Model from Scratch

### Phase 1: Byte Pair Encoding (BPE) Tokenizer

This repository documents my journey of understanding and implementing the fundamental components behind a small Language Model from scratch.

The project is being developed in multiple phases, starting with text tokenization and gradually moving towards neural network architectures, model training, and text generation.

The goal is to understand how the components of a language model work internally by implementing them step by step.

---

## 🚀 Current Progress

### Phase 1 — BPE Tokenizer

**Status:** Completed  
**Completion Date:** December 2026

The first phase focuses on implementing a byte-level Byte Pair Encoding (BPE) tokenizer using Python.

The tokenizer learns frequently occurring adjacent byte pairs from training text and merges them into new tokens. It can encode text into token IDs and decode token IDs back into text.

### Features

- Train a tokenizer using custom text data.
- Initialize the vocabulary with 256 possible byte values.
- Identify frequently occurring adjacent token pairs.
- Merge frequent pairs to build new tokens.
- Encode text into token IDs.
- Decode token IDs back into text.
- Save and load learned merge rules using JSON.
- Interactive Streamlit interface to compare character count and token count.

---

## 🧠 How BPE Works

The tokenizer follows an iterative merging process:

1. **Initial Vocabulary:** Start with 256 possible byte values.
2. **Pre-tokenization:** Divide input text into word-like sequences, whitespace groups, and punctuation.
3. **Pair Counting:** Count the frequency of adjacent byte-token pairs.
4. **Merging:** Find and merge the most frequent pair.
5. **Vocabulary Expansion:** Assign a new token ID to each merged pair.
6. **Repeat:** Continue until the target vocabulary size is reached or no more pairs can be merged.

The learned merge rules are saved in `token.json` and can be loaded later for tokenization.

---

## 🛠️ Tech Stack

- **Python** — Core tokenizer implementation.
- **Streamlit** — Interactive user interface.
- **JSON** — Saving and loading tokenizer merge rules.
- **Regular Expressions** — Text pre-tokenization.

---

## 📂 Project Structure

```text
BPETokenizer/
│
├── app.py                 # Streamlit user interface
├── main_tokenizer.py      # BPE tokenizer implementation
├── training_token.py      # Tokenizer training script
├── training.txt           # Training text dataset
├── token.json             # Saved tokenizer merge rules
├── requirement.txt        # Python dependencies
└── README.md              # Project documentation
```

---

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/harshit-sati-7/BPETokenizer.git
```

### 2. Navigate to the project directory

```bash
cd BPETokenizer
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirement.txt
```

### 5. Train the tokenizer

```bash
python training_token.py
```

This reads the training text from `training.txt`, trains the tokenizer with a target vocabulary size of 500, and saves the learned merge rules in `token.json`.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

---

## 🖥️ Application Usage

1. Run the Streamlit application.
2. Enter text in the input area.
3. Click the **Tokenize** button.
4. View the character count and token count.

The tokenizer can also encode and decode text through its Python implementation.

---

## 🗺️ Project Roadmap

The project will gradually evolve from a tokenizer into a small language model.

- [x] **Phase 1:** BPE Tokenizer — Completed (December 2026).
- [ ] **Phase 2:** Dataset preparation and preprocessing.
- [ ] **Phase 3:** Token embeddings and positional encoding.
- [ ] **Phase 4:** Self-attention mechanism and Transformer architecture.
- [ ] **Phase 5:** Language model training.
- [ ] **Phase 6:** Text generation.

*The roadmap represents planned development. Features will be marked complete as they are implemented.*

---

## 📚 What I'm Learning

Through this project, I'm exploring:

- How text is represented as bytes and tokens.
- How Byte Pair Encoding builds a vocabulary.
- How token IDs represent text.
- How tokenization fits into the language model pipeline.
- How to implement and integrate individual components using Python.

---

## ⚠️ Current Limitations

This is an educational project and an early-stage implementation.

- The tokenizer currently uses a small custom training dataset.
- The training and merging logic is a basic implementation of BPE.
- The application currently displays character and token counts.
- No neural network or language model training has been implemented yet.

These components will be improved as the project progresses.

---

## 🎯 Long-Term Goal

My goal is to build a small Language Model from scratch while understanding the concepts behind its architecture, training process, and text generation.

This repository will evolve as I learn and implement each new component.

**Learning by building, one phase at a time.**
