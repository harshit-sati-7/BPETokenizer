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