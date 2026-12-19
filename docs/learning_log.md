# BPETokenizer — Learning Log

## Date: 18 December 2026

### 1. Target Shifting

Target shifting is the process of creating an expected next-token sequence by shifting the original input sequence one position to the left.

For example:

```python
x = [10, 20, 30]
y = [20, 30, 40]
```

The model learns the following predictions:

- Given 10, predict 20.
- Given 10, 20, predict 30.
- Given 10, 20, 30, predict 40.

During training, predictions at each position are calculated in parallel. Causal masking ensures that a position cannot access future tokens.

### 2. Sliding Context Windows

Sliding windows generate multiple overlapping training examples from a longer token sequence.

For example:

```python
tokens = [10, 20, 30, 40, 50, 60, 70]
block_size = 3
```

The input windows are:

```text
[10, 20, 30]
[20, 30, 40]
[30, 40, 50]
[40, 50, 60]
```

Each window moves forward by one token.

For every input window, we create a corresponding target by shifting it one position.

For example:

```python
x = [10, 20, 30]
y = [20, 30, 40]
```

The sliding window is used during dataset preparation, whereas the model's predicted tokens are used during autoregressive generation.

### 3. Autoregressive Generation

Autoregressive generation is the process of using a model's predicted token as part of the input for generating subsequent tokens.

For a context window of size 3:

```text
Initial context: [10, 20, 30]
Predicted token: 40
Next context:    [20, 30, 40]
Predicted token: 50
Next context:    [30, 40, 50]
```

This process continues until the generation stopping condition is reached.

### 4. Batch Size

Batch size represents the number of sequences processed together during one training step.

For example:

```python
batch_size = 4
```

This means four training sequences are processed together.

### 5. Block Size

Block size represents the number of tokens in each input sequence or context window.

For example:

```python
block_size = 8
```

Each input sequence contains eight tokens.

### 6. Random Sampling

Random sampling is the process of selecting starting positions from the tokenized dataset to generate varied training contexts.

It helps us select different regions of the dataset in each batch.

The token order inside an individual context window is preserved. Random sampling does not shuffle the tokens themselves.

### 7. Introduction to PyTorch and Google Colab

We configured Google Colab to execute our PyTorch experiments using a cloud GPU.

GPU verification:

- GPU: NVIDIA Tesla T4
- PyTorch: 2.14.1+cu130
- CUDA availability: True
- GPU count: 1
- Matrix multiplication test: Successful

We also cloned our public GitHub repository into the Colab runtime.

### 8. Tensors

A tensor is an array-like data structure used by PyTorch for numerical computation.

Tensors can have different dimensions:

- 0D: Scalar
- 1D: Vector
- 2D: Matrix
- 3D and higher: Higher-dimensional tensors

PyTorch tensors can be stored in CPU memory or transferred to GPU memory.

### 9. Tokenizer to Tensor Conversion

We loaded the canonical tokenizer checkpoint:

```text
models/token_train.json
```

We used the same tokenizer to encode both the training and validation datasets.

Encoding verification:

```python
tok.decode(ids) == train_text
tok.decode(ids2) == validation_text
```

Both round-trip checks returned `True`.

Dataset results:

| Property | Training | Validation |
|---|---:|---:|
| Token count | 222427 | 24762 |
| Tensor shape | (222427,) | (24762,) |
| Data type | torch.int64 | torch.int64 |
| Maximum token ID | 499 | 499 |

We converted the Python token ID lists into PyTorch tensors using:

```python
torch.tensor(ids, dtype=torch.long)
```

The complete token sequences are currently kept in CPU memory. In the training pipeline, sampled batches will be transferred to GPU memory.

**Current milestone:** Tokenizer encoding and PyTorch tensor preparation completed and verified.




#  19/12/2026

## 1. Implementation of `get_batch()`

- Polished the difference between `batch_size` and `block_size`.
- Created two separate lists, `x_batch` and `y_batch`, for input and target sequences.
- Used `torch.randint()` to generate random starting positions from the training tensor.
- Used Python `for` loops to iterate over the randomly generated positions.
- Extracted input and target sequences using Python slicing and the sliding context window method.
- Used `.append()` to collect individual sequences.
- Used `torch.stack()` to combine the individual sequences into two-dimensional tensors.
- Returned the final input and target tensors from the function.

**Important concepts:**
- `batch_size` determines the number of sequences in a batch.
- `block_size` determines the number of tokens in each sequence.
- The target sequence is shifted one position to the right to enable next-token prediction.
- Each call to `get_batch()` generates a new randomly sampled batch.

## 2. Training vs. Inference

**Training:**
- Uses an input sequence (`x`) and its corresponding expected target sequence (`y`).
- The model's predictions are compared against the targets to calculate loss.
- The loss is used to improve the model parameters.

**Inference:**
- Uses an input prompt without providing the expected target sequence.
- The model predicts the next token.
- The predicted token can be appended to the existing context for autoregressive generation.

## 3. CPU and GPU Computation

- Understood the difference between CPU and GPU computation.
- Introduced `torch.cuda.is_available()` to check CUDA availability.
- Used `torch.device()` to select the computation device.
- Learned the `.to(device)` method to transfer tensors between CPU and GPU.
- Understood that `.to()` returns a tensor on the requested device and does not automatically modify the original tensor.
- Model parameters and input tensors must be on compatible devices for computation.

## 4. Linear Layers

- Introduced `torch.nn.Linear(in_features, out_features)`.
- Understood the role of input and output features.
- Learned that the output dimension changes while the batch dimension remains unchanged.
- Mathematically, a linear layer performs a transformation using weights and bias.

## 5. Token Embeddings

- Understood embeddings as learnable numerical representations of token IDs.
- Introduced `torch.nn.Embedding(vocab_size, embedding_dim)`.
- The embedding layer maintains a learnable matrix with shape:

  `(vocab_size, embedding_dim)`

- Each token ID is used to retrieve its corresponding embedding vector.
- The embedding dimension determines the number of numerical values representing each token.

**Dimension transformation:**

`(B, T) → (B, T, C)`

Where:
- B = Batch size
- T = Sequence length
- C = Embedding dimension

The embedding layer provides initial token representations. Contextual relationships are learned through subsequent Transformer layers.

## 6. Logits and Vocabulary-Sized Output

- Attention and other Transformer layers help produce contextual representations.
- The final linear output layer (`lm_head`) converts these representations into logits.
- The output layer produces one score for every possible vocabulary token at each sequence position.

Logits shape:

`(B, T, vocab_size)`

- Softmax converts logits into probabilities.
- `argmax` or sampling selects the next token.

## Next Session

1. Cross-entropy loss and its mathematical intuition.
2. Comparing predicted logits with target token IDs.
3. Understanding backpropagation.
4. Introduction to optimizers and parameter updates.
5. Connecting all these concepts to the complete training process.
