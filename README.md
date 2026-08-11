# Joint Intent Classification + Slot Filling Small Language Model (SLM)

A lightweight, high-performance, fully offline joint NLU (Natural Language Understanding) model designed to act as the "brain" of a voice/text assistant.

## Features
- **Deterministic & Structured Output**: Unlike generative LLMs, this model always returns structured JSON conforming to the exact schema.
- **Offline & Private**: Runs fully on-device on CPU with zero network calls.
- **Small Footprint**: Only **7.1 MB** (unquantized model checkpoint) and **378 KB** vocabulary.
- **Near-Instant Inference**: Parses queries in under 5 milliseconds on a consumer CPU.
- **High Accuracy**:
  - **Intent Classification Accuracy**: **98.14%**
  - **Slot Filling F1-Score**: **92.16%**

---

## Architecture
```
Raw utterance (text)
        │
        ▼
┌─────────────────────┐
│  Preprocessing       │  lowercase, tokenize (regex)
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Embedding Layer     │  token IDs → dense vectors (128-dim)
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  BiGRU Encoder       │  2-layer Bidirectional GRU (128 hidden dim per direction,
│                      │  concatenated output 256-dim, dropout 0.3)
└─────────────────────┘
        │
        ├──────────────────────────┐
        ▼                          ▼
┌─────────────────┐      ┌──────────────────────┐
│  Intent Branch    │      │  Slot Branch          │
└─────────────────┘      └──────────────────────┘
        │                          │
        ▼                          ▼
┌─────────────────┐      ┌──────────────────────┐
│  FC → Softmax      │      │  FC → CRF layer       │
│  (7 intent classes)│      │  (72 BIO slot tags)   │
└─────────────────┘      └──────────────────────┘
        │                          │
        ▼                          ▼
   Predicted Intent          Predicted Slot Tags (BIO)
        │                          │
        └───────────┬──────────────┘
                     ▼
          ┌─────────────────────┐
          │  JSON Formatter       │  merge BIO spans → slot key-values
          └─────────────────────┘
                     ▼
      {"intent": "...", "slots": {...}}
```

- **Intent Representation**: Concatenated final layer forward and backward GRU hidden states.
- **Slot Representation**: The full sequence of BiGRU output states, projected to label space and optimized using a Conditional Random Field (CRF) layer via Viterbi decoding.
- **Joint Loss**:
  $$\text{Loss} = \text{Intent CE Loss} + \text{Slot CRF Negative Log-Likelihood Loss}$$

---

## Mapped Intents & Slots
We support the 7 standard intents from the SNIPS NLU dataset:
1. `PlayMusic`
2. `AddToPlaylist`
3. `GetWeather`
4. `BookRestaurant`
5. `RateBook`
6. `SearchCreativeWork`
7. `SearchScreeningEvent`

---

## How to Run

### 1. Installation
Install PyTorch and the other required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Interactive CLI Demo App
Run the local CLI to type sentences and see intent and slot JSON outputs in real-time:
```bash
python app/main.py
```
*(Query examples to try: "play a song by adele", "what's the weather in mumbai this weekend", "book a table for two at an italian place tomorrow at 8 pm")*

### 3. Run Single Inference
Run predictions directly from the command line:
```bash
python src/infer.py "play a song by adele"
```

### 4. Run Tests
Verify the span-merging and JSON-formatting logic using our test suite:
```bash
python tests/test_pipeline.py
```

---

## Repository Structure
```
slm-command-understanding/
├── data/
│   ├── processed/            # train, dev, and test splits (JSONL format)
│   └── prepare_data.py       # loads, tokenizes, and splits SNIPS data
├── src/
│   ├── vocab.py              # maps tokens, intents, and BIO tags to IDs
│   ├── preprocessing.py      # lowercase + regex tokenization
│   ├── dataset.py            # PyTorch Dataset and collate padding
│   ├── model.py              # Embedding + BiGRU + Intent FC + Slot CRF architecture
│   ├── train.py              # training loop, validation, and checkpointing
│   ├── infer.py              # runs Viterbi inference on raw utterances
│   └── json_formatter.py     # merges token spans based on BIO tags
├── app/
│   └── main.py               # interactive offline CLI demo app
├── models/
│   ├── model.pt              # best saved PyTorch checkpoint (7.1 MB)
│   └── vocab.json            # saved vocabulary maps (378 KB)
├── tests/
│   └── test_pipeline.py      # unit tests for span merging
├── requirements.txt          # package dependencies
└── README.md                 # documentation
```
