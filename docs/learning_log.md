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






**Date:** 20 December 2026  
**Session focus:** Softmax, Cross-Entropy Loss, PyTorch loss calculation, and batched tensor shapes.


## 1. Colab runtime reset and Git repository

**Synchronization reminder:** A notebook autosaved to Google Drive is not automatically pushed to GitHub. `git remote -v` shows the configured remote; `git fetch origin` refreshes remote-tracking information; `git status -sb` helps compare local and remote branch state and shows local changes. A remote being configured does not, by itself, prove that all notebook edits are committed and pushed.

## 2. Next-token prediction: where targets come from

A causal language model is trained to predict the next token from the tokens before it.

For a tokenized sequence such as:

```text
I love machine learning
```

an illustrative token-ID sequence might be:

```python
[15, 42, 87, 2]
```

A shifted training pair is then:

```python
input_ids  = [15, 42, 87]
target_ids = [42, 87, 2]
```

At each position, the model receives the input token context and is trained to predict the corresponding next token. The target IDs come from the original tokenized training text. They are not produced by Attention and are not selected by taking the model's highest-probability output.

### Prediction pipeline and data origins

1. The tokenizer converts training text into token IDs.
2. The training data pipeline creates shifted input and target sequences.
3. The model processes `input_ids` through embeddings and Transformer layers.
4. The final linear/output layer produces **logits**: one score per vocabulary token at each prediction position.
5. Softmax can turn those logits into probabilities for interpretation.
6. Cross-Entropy compares the model's logits with the target token IDs from the dataset.

Attention helps the model process relationships among input positions. It does **not** supply the correct target token.

## 3. Logits and Softmax

**Logits** are the raw, unnormalized scores produced by the model's final vocabulary projection (the final linear/output layer). They are not probabilities and are not restricted to the range `[-1, 1]`.

For logits `z`, Softmax produces a probability distribution:

\[
P_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
\]

Each probability is between 0 and 1, and the probabilities across a vocabulary row sum to 1.

### NumPy Softmax implementation

We implemented Softmax manually using:

- `np.exp()` to calculate exponentials.
- `np.sum()` to calculate their sum.
- Division by the sum to normalize the values.

### Numerical stability

Directly calculating `np.exp()` on very large logits can overflow. We therefore subtract the maximum logit before exponentiation:

\[
\operatorname{softmax}(z)_i = \operatorname{softmax}(z - \max(z))_i
\]

Subtracting the same constant from every logit leaves the Softmax probabilities unchanged because the common exponential factor cancels in the numerator and denominator. The largest shifted logit becomes zero, so its exponential is `1`; the other shifted values are non-positive.

For a 2D logits array where rows are prediction positions, we used row-wise maximum and sum operations. Adding a singleton dimension (for example, `max_values[:, np.newaxis]`) allows NumPy broadcasting to subtract or divide each row by its own scalar.

## 4. Cross-Entropy Loss for one prediction

The target ID identifies the correct next token according to the training dataset. We use that ID to select the model's probability for the correct token.

For one prediction:

\[
L = -\log(P_{\text{target}})
\]

Example: if the dataset says the correct token ID is `3`, and the model's probabilities are:

```python
probabilities = [0.15, 0.70, 0.10, 0.05]
target_id = 3
```

then the selected probability is `probabilities[3]`, which is `0.05`, and the loss is:

\[
L = -\ln(0.05) \approx 2.9957
\]

The highest-probability token does not become the correct answer. The target is determined by the training data, even when the model assigns a larger probability to a different token.



## 5. Cross-Entropy across multiple prediction positions with NumPy

We used three rows of illustrative logits, four vocabulary classes per row, and three target IDs:

```python
logits = np.array([
    [2.0, 1.0, 0.1, 0.5],
    [0.2, 0.3, 1.5, 0.1],
    [0.1, 0.2, 0.3, 2.0]
])

target_ids = np.array([0, 2, 3])
```

The logits were deliberately supplied as example inputs. They were not generated by a trained model.

After stable row-wise Softmax, we selected the probability for each row's target token. We used NumPy advanced indexing:

```python
row_indices = np.arange(len(target_ids))
correct_probs = softmax[row_indices, target_ids]
```

`np.arange(3)` produces `[0, 1, 2]`. Pairing those row indices with target IDs `[0, 2, 3]` selects `softmax[0, 0]`, `softmax[1, 2]`, and `softmax[2, 3]`.

Then:

```python
losses = -np.log(correct_probs)
avg_loss = np.mean(losses)
```

Verified output:

```text
Correct probabilities: [0.57452172 0.54935306 0.66775688]
Individual losses    : [0.55421737 0.59901394 0.40383113]
Average loss         : 0.5190208125598137
```

The mean is the arithmetic average of the individual position losses.

## 6. PyTorch `nn.CrossEntropyLoss`

We reproduced the same three-position example with PyTorch:

```python
import torch
import torch.nn as nn

logits_t = torch.tensor(logits, dtype=torch.float32)
targets_t = torch.tensor(target_ids, dtype=torch.long)

criterion = nn.CrossEntropyLoss()
loss = criterion(logits_t, targets_t)
print(loss.item())
```

Key API and data-type points:

- `torch.tensor(...)` creates a PyTorch tensor from the supplied data.
- `torch.float32` is appropriate for the decimal-valued logits.
- `torch.long` is the integer type expected for class-index targets in this use of `CrossEntropyLoss`.
- `nn.CrossEntropyLoss()` creates a loss-function object; calling it with logits and targets calculates the loss.
- `.item()` extracts the scalar value from a one-element tensor as a regular Python number.

**Important:** PyTorch `nn.CrossEntropyLoss` expects raw logits, not probabilities after Softmax. It combines the numerically stable LogSoftmax calculation with Negative Log-Likelihood Loss (NLLLoss). NLLLoss selects the log-probability belonging to the target class and applies the negative sign. With the default mean reduction, the individual losses are averaged.

The PyTorch result for the three-row example matched the NumPy result, up to floating-point precision: approximately `0.5190208`.

## 7. Batch size, sequence length, and vocabulary size

We introduced three dimensions used throughout language-model training:

- **Batch size (`B`):** Number of sequences processed together in one training batch.
- **Sequence length (`S`):** Number of token positions in each sequence.
- **Vocabulary size (`V`):** Number of token IDs/classes the model can predict.

For a batch of input token IDs and target IDs:

- Input shape: `[B, S]`
- Target shape: `[B, S]`
- Logits shape after the final vocabulary projection: `[B, S, V]`

For example, `B = 8`, `S = 128`, and `V = 5000` gives:

```text
input_ids: [8, 128]
targets:   [8, 128]
logits:   [8, 128, 5000]
```

The logits contain `8 × 128 × 5000 = 5,120,000` scalar scores. There are `8 × 128 = 1,024` prediction positions, each with 5,000 vocabulary scores.

## 8. Reshaping batched logits for Cross-Entropy

For the common 2D class-index form, PyTorch Cross-Entropy accepts logits shaped `[N, C]` and targets shaped `[N]`, where `N` is the number of observations and `C` is the number of classes.

Our language-model logits are naturally arranged as `[B, S, V]`, with vocabulary scores in the final dimension. One simple approach is to combine the batch and sequence dimensions:

```text
[B, S, V] -> [B*S, V]
[B, S]    -> [B*S]
```

For `B = 2`, `S = 3`, and `V = 4`:

```text
logits:          [2, 3, 4] -> [6, 4]
target_ids:      [2, 3]    -> [6]
```

We practised this using:

```python
lo_res = logits.reshape(6, 4)
tar_res = target_ids.reshape(6)

criterion = torch.nn.CrossEntropyLoss()
loss = criterion(lo_res, tar_res)
```

`reshape()` changes the dimensions used to view/organize the tensor values; it does not generate new predictions or change the values. The flattening order must preserve the alignment between each logits row and its corresponding target ID. The resulting loss is a scalar tensor with shape `[]`; `.item()` converts it to a Python number.

## 9. Important correction to the toy batch example

The earlier toy batch used this vocabulary mapping:

| Token ID | Token |
|---:|---|
| 0 | I |
| 1 | love |
| 2 | machine |
| 3 | learning |

The input batch was:

```python
input_ids = torch.tensor([
    [0, 1, 2],
    [1, 2, 0]
])
```

The second target row was initially written as `[2, 3, 1]`. That row is **not aligned** with the second input row under the vocabulary mapping above. For the input `[1, 2, 0]` ("love machine I"), the next-token targets should be `[2, 0, 1]` ("machine I love"), assuming the underlying full sequence is "love machine I love".

The corrected targets for this toy batch are therefore:

```python
target_ids = torch.tensor([
    [1, 2, 3],
    [2, 0, 1]
])
```

The previously reported average loss `0.49919644` was the correct PyTorch calculation for the logits and **originally supplied** target IDs, but that second target row did not represent the stated next-token shift. With the corrected target IDs and the same illustrative logits, the average loss is approximately `0.76586312`.

This correction matters conceptually: Cross-Entropy will calculate a number for any valid target IDs, but a meaningful next-token training loss requires every target to be aligned with the token position it is supposed to follow.





## Reflection

The central lesson from today is that the training dataset supplies the correct next-token IDs, while the model supplies logits. Softmax can turn logits into probabilities, and Cross-Entropy measures the probability assigned to the correct target. For batched language-model training, each sequence position is a prediction example; its logits must remain aligned with its target when dimensions are reshaped or flattened.




These notes describe the loss exercises I have completed. The logits in those exercises were manually supplied examples; I have not yet generated logits with my own Transformer model.



# Date — 21/12/2026

# 1. Generating Logits Using Real Data

Today, I implemented the first version of an embedding-only language model using PyTorch.

### 1.1 Creating the Model Class

Created a custom model class inheriting from `nn.Module` available through `torch.nn`.

Learned the purpose of:
- `nn.Module`: Base class for creating custom neural network models.
- `super().__init__()`: Initializes the parent `nn.Module` functionality.
- `__init__()`: Defines and registers the layers of the model.
- `forward()`: Defines the operations performed when an input is passed through the model.

### 1.2 Token Embedding

Initialized the token embedding layer using:

```python
nn.Embedding(
    num_embeddings=500,
    embedding_dim=256
)
```

Here:
- `500` represents the vocabulary size of my BPE tokenizer.
- `256` represents the embedding dimension assigned to each token.

The embedding layer converts integer token IDs into learnable dense vectors.

### 1.3 Positional Embedding

Initialized the positional embedding layer using:

```python
nn.Embedding(
    num_embeddings=128,
    embedding_dim=256
)
```

Here:
- `128` represents the maximum context length.
- `256` represents the embedding dimension.

The positional embedding dimension is the same as the token embedding dimension so that both representations can be added element-wise.

Generated position indices using `torch.arange()`.

Added positional embeddings to token embeddings using broadcasting.

### 1.4 Linear Layer

Initialized the output projection layer using:

```python
nn.Linear(
    in_features=256,
    out_features=500
)
```

Here:
- `256` is the input feature dimension.
- `500` is the vocabulary size.

The Linear layer projects the combined embeddings into vocabulary-sized logits.

### 1.5 Forward Pass

The operations performed inside the forward method are:

1. Receive input token IDs.
2. Extract batch size and sequence length.
3. Generate positional indices.
4. Look up token embeddings.
5. Look up positional embeddings.
6. Add both embeddings.
7. Pass the combined representation through the Linear layer.
8. Return logits.

The resulting tensor shape was:

```text
Input shape  : (4, 8)
Output shape : (4, 8, 500)
```

Interpretation:

- `4`: Number of sequences in the batch.
- `8`: Number of token positions in each sequence.
- `500`: Number of vocabulary scores generated at every position.

The output is a three-dimensional tensor containing raw scores called logits.

**Important limitation:** This model does not contain self-attention, so it cannot incorporate information from other token positions when producing each position's logits.

---

# 2. Calculating Cross-Entropy Loss

Previously, I calculated Cross-Entropy Loss using manually supplied logits.

Today, I calculated it using logits generated by my own model.

The `get_batch()` function provides two tensors:

- `x`: Input token IDs.
- `y`: Target token IDs representing the next tokens that the model should predict.

The shapes before reshaping were:

```text
Logits : (4, 8, 500)
Target : (4, 8)
```

For calculating Cross-Entropy Loss, I reshaped the tensors:

```text
Logits : (32, 500)
Target : (32,)
```

This is because each of the 32 token positions represents an individual vocabulary prediction.

Used PyTorch's `nn.CrossEntropyLoss()` to calculate the loss.

Cross-Entropy receives raw logits and target class IDs. It internally handles the log-softmax operation, so passing separately calculated Softmax probabilities is unnecessary.

An initial observed loss was:

```text
6.285892486572266
```

The initial loss is expected to be relatively high because the model parameters are randomly initialized and the model has not been trained.

The loss can vary between executions because of model initialization, sampled batches and parameter updates.

---

# 3. Backpropagation and Autograd

Learned that backpropagation is a general algorithm used in neural networks to calculate gradients of the loss with respect to trainable parameters.

It uses the chain rule from calculus.

The gradient represents how the loss changes when a particular model parameter changes.

Mathematically:

\[
\frac{\partial L}{\partial W}
\]

Where:
- `L` represents the loss.
- `W` represents a trainable model parameter.

### 3.1 Requires Grad

Learned about `requires_grad=True`.

It tells PyTorch's Autograd system to track operations involving a tensor so that gradients can be calculated.

PyTorch model layers such as `nn.Embedding` and `nn.Linear` have trainable parameters with `requires_grad=True` by default.

Input token IDs normally do not require gradients because they are discrete integer indices rather than trainable parameters.

### 3.2 Backward Function

Used:

```python
loss.backward()
```

This performs backpropagation.

It calculates gradients using the chain rule and stores them in the `.grad` attribute of the corresponding trainable parameters.

**Important:** `loss.backward()` does not update the model weights. It only calculates and stores gradients.



# 4. Introduction to Gradient Descent

Learned how gradients are used to update model parameters.

The basic gradient descent equation is:

\[
W_{\text{new}} =
W_{\text{old}} -
(\text{learning rate}\times\text{gradient})
\]

Here:
- `W_old`: Current parameter value.
- `W_new`: Updated parameter value.
- `Learning rate`: Controls the size of the update.
- `Gradient`: Indicates the direction in which the loss increases.

A positive gradient causes a basic gradient descent update to decrease the parameter, whereas a negative gradient causes it to increase.

The learning rate should neither be excessively large nor excessively small.

A large learning rate can cause overshooting or unstable updates, while a very small learning rate can make training slow.

---

# 5. Optimizers: SGD, Adam and AdamW

### 5.1 SGD

Stochastic Gradient Descent updates model parameters using gradients calculated from the current batch.

It follows the basic gradient descent equation.

### 5.2 Adam

Adam stands for Adaptive Moment Estimation.

It maintains two exponentially weighted estimates:

**First Moment:**

Tracks the exponentially weighted average of previous gradients.

It provides a momentum-like effect and reduces sensitivity to sudden changes in individual batch gradients.

**Second Moment:**

Tracks the exponentially weighted average of squared gradients.

It helps adapt the update magnitude for individual model parameters.

Adam uses these two estimates to calculate adaptive parameter updates.

### 5.3 AdamW

AdamW is closely related to Adam but handles weight decay differently.

Weight decay provides regularization by discouraging unnecessarily large parameter values.

AdamW applies weight decay separately from its adaptive gradient update. This is called decoupled weight decay.

Weight decay does not normalize all parameters into a fixed range.

For our Transformer project, AdamW will be the optimizer we use.

---

# 6. Initializing an AdamW Optimizer

Initialized the AdamW optimizer using PyTorch:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)
```

Arguments:

- `model.parameters()`: Provides all registered trainable model parameters.
- `lr=0.001`: Learning rate.
- `weight_decay=0.01`: Weight decay coefficient.

Learned that the optimizer should be initialized once and retained across training iterations because AdamW maintains internal moving-average information.

Recreating the optimizer every iteration would reset its internal state.

### 6.1 Three Important Optimizer Operations

**1. Zero Gradients**

```python
optimizer.zero_grad()
```

PyTorch accumulates gradients by default. This operation clears previous gradients before the next backward pass.

**2. Backpropagation**

```python
loss.backward()
```

Calculates the gradients of the current loss.

**3. Update Parameters**

```python
optimizer.step()
```

Uses the calculated gradients and optimizer state to update the model parameters.

The general order of one training iteration is:

```text
Get batch
    |
    v
optimizer.zero_grad()
    |
    v
Forward pass
    |
    v
Calculate Cross-Entropy Loss
    |
    v
loss.backward()
    |
    v
optimizer.step()
    |
    v
Updated model parameters
```

I successfully executed one optimizer update using my embedding-only model. Further experiments are needed to understand parameter changes, AdamW's internal state and loss fluctuations.

---




# Date: 22/12/2026
# Transformer Training and Evaluation

## 1. What is the role of an Optimizer?

An optimizer updates the model's weights and biases using the gradients calculated during backpropagation.

The basic Gradient Descent formula is:

\[
w_{new}=w_{old}-LearningRate\times Gradient
\]

- Gradient tells us how the loss changes when a parameter changes.
- Learning rate controls how much the parameter is updated.
- The optimizer uses gradients to update the model parameters.

In our project, we used **AdamW** as our optimizer.

Important:
- `loss.backward()` calculates gradients.
- `optimizer.step()` updates model parameters.
- One successful `optimizer.step()` means one optimizer update.

## 2. Training vs Validation

We divided our dataset into two parts:

- `tens1`: Training data.
- `tens2`: Validation data.

**Training:**

1. Get a batch from the training data.
2. Pass it through the Transformer to obtain logits.
3. Calculate the loss using CrossEntropyLoss.
4. Calculate gradients using backpropagation.
5. Update model parameters using AdamW.

**Validation:**

1. Get a batch from the validation data.
2. Pass it through the Transformer.
3. Calculate validation loss.
4. Do not calculate gradients or update model parameters.

We use validation to check whether the model is learning patterns that also work on unseen data.

### Our initial and final results

| Measurement | Initial loss | After 100 iterations |
|---|---:|---:|
| Training loss | 6.574 | 3.813 |
| Validation loss | 6.555 | 3.919 |

The reduction in both losses shows that our model learned useful patterns from the training data.

## 3. Iteration vs Epoch

**Iteration:**

One iteration means processing one training batch, calculating its loss and performing one optimizer update.

In our project:

- Batch size = 4
- Block size = 8
- Token positions per batch = 4 × 8 = 32
- One iteration = one optimizer update.

**Epoch:**

One epoch means going through the entire training dataset once.

For example, if a dataset contains 1,000 samples and the batch size is 100, then one epoch requires approximately 10 iterations.

Important: We use random batch sampling through `get_batch()`. Therefore, our current training loop does not guarantee that every training token is visited exactly once in an epoch.

## 4. Underfitting and Overfitting

### Underfitting

Underfitting happens when the model has not learned the important patterns in the training data.

As a result:
- Training loss is high.
- Validation loss is generally high.
- Model predictions are poor.

### Overfitting

Overfitting happens when the model learns patterns that are too specific to the training data and cannot generalize well to unseen data.

As a result:
- Training loss becomes low.
- Validation loss stops improving and may start increasing.
- The model performs well on training data but poorly on unseen data.

This means the model has not learned patterns that generalize effectively.

## 5. Techniques to Reduce Overfitting

1. **Dropout:** Randomly disables some neuron activations during training to reduce dependence on particular activations.
2. **Weight Decay:** Discourages excessively large model weights.
3. **More Training Data:** Helps the model learn from more diverse examples.
4. **Early Stopping:** Stops training when validation performance stops improving.
5. **Reducing Model Complexity:** A smaller model may reduce the risk of memorizing training data.

## 6. Implementation of Early Stopping

Early stopping prevents the model from continuing training when its validation performance is no longer improving.

We maintain three variables:

- `best_val_loss`: Stores the lowest validation loss observed so far.
- `patience_counter`: Counts consecutive evaluations without improvement.
- `patience`: Maximum number of consecutive unsuccessful evaluations allowed.

In our implementation:

1. We calculate training and validation loss after every 20 iterations.
2. If validation loss decreases, we update `best_val_loss`.
3. We save the model parameters using `torch.save()`.
4. If validation loss does not improve, we increase `patience_counter`.
5. When the counter reaches 5, we stop training.

Therefore, our model stops training after five consecutive evaluations without improvement.

## 7. Model Checkpointing

A checkpoint stores the model's parameters so that we can restore a previously saved version.

We used:

- `model.state_dict()`: Retrieves the model's parameters and registered buffers.
- `torch.save()`: Saves the checkpoint to a file.
- `torch.load()`: Loads the saved checkpoint.
- `model.load_state_dict()`: Restores the saved parameters into our existing model.

We save a checkpoint whenever validation loss reaches a new minimum.

After training stops, we load the best checkpoint instead of automatically using the parameters from the final iteration.

This ensures that we retain the best-performing model observed during training.

---


# Date- 23/12/2026

## 1. Autoregressive Text Generation

Implemented a basic `generate()` function for our language model.

### Concepts learned and implemented

- `model.eval()` to switch the model into evaluation mode.
- `torch.no_grad()` to disable gradient tracking during inference.
- Extracting last-position logits using sequence indexing.
- Temperature scaling to control the randomness of predictions.
- Applying Softmax to convert logits into probabilities.
- Using `torch.multinomial()` for probability-based token sampling.
- Using `torch.cat()` to append newly generated tokens to the existing input sequence.

### Autoregressive generation

Understood how a language model generates one token at a time. Each newly generated token is appended to the existing sequence and becomes part of the context for the next prediction.

Tested generation using an input sequence of four token IDs and generated five additional tokens.

Final sequence:

`[10, 20, 23, 42, 32, 260, 32, 73, 32]`

Verified the expected final tensor shape: `[1, 9]`.

Also studied the differences between:
- Greedy decoding and probability-based sampling.
- Logits and probabilities.
- Low and high temperature.
- Training mode and evaluation mode.

## 2. Started Implementing Single-Head Self-Attention

Reviewed the Transformer architecture theory already documented in `docs/transformer.md` and moved towards its PyTorch implementation.

### Understood model dimensions

Our planned model configuration:

| Parameter | Value |
|---|---:|
| Vocabulary size | 500 |
| Context length | 128 |
| Model dimension (`d_model`) | 256 |
| Number of attention heads | 4 |
| Dimension per head | 64 |

Understood why the model dimension is divided among four attention heads:

`256 / 4 = 64`

Also understood the meaning of batch size, sequence length and feature dimension in a three-dimensional tensor.

### Query, Key and Value projections

Implemented the initial `SingleHeadSelfAttention` class using `nn.Module`.

Created three independent learnable linear projection layers:

- Query projection: 256 → 64
- Key projection: 256 → 64
- Value projection: 256 → 64

Used `bias=False` for all three projections.

Implemented the `forward()` method to receive an input tensor and independently calculate Q, K and V.

### Tensor dimensions

Used a synthetic input tensor with the intended shape:

`X: [2, 8, 256]`

Expected projection outputs:

- Query: `[2, 8, 64]`
- Key: `[2, 8, 64]`
- Value: `[2, 8, 64]`

Understood that batch size and sequence length remain unchanged, while the feature dimension changes from 256 to 64.

## 3. Connection With NumPy

Reinforced the importance of tensor shape reasoning and connected our separate NumPy learning with Transformer implementation.

Previously studied mathematical concepts such as matrix multiplication, transpose, broadcasting and array dimensions will be used in the upcoming attention calculations.


# 24/12/2026

## 1. Single-Head Self-Attention

Implemented Single-Head Self-Attention using PyTorch and understood how Query, Key and Value projections work.

### Concepts learned

- **Query (Q):** Represents what information a token is looking for.
- **Key (K):** Represents the information against which a Query is compared.
- **Value (V):** Contains the information that gets collected based on attention weights.

Created three independent learnable linear projections using `nn.Linear()` with `bias=False`.

### Attention calculation pipeline

1. Generate Query, Key and Value projections.
2. Calculate attention scores through Query-Key matrix multiplication.
3. Scale the attention scores to prevent excessively large values.
4. Apply causal masking to prevent tokens from attending to future tokens.
5. Apply Softmax to convert scores into attention probabilities.
6. Multiply attention probabilities with Value vectors to obtain contextual representations.

### Causal masking

Learned to create a lower triangular Boolean mask using:

- `torch.ones()`
- `torch.tril()`
- `dtype=torch.bool`

Used `masked_fill()` to replace future-token attention scores with negative infinity.

Understood why masking must happen before Softmax: future positions should receive zero probability, while the remaining valid probabilities must sum to approximately one.

### Important PyTorch APIs

| API | Purpose |
|---|---|
| `nn.Linear()` | Learnable linear projection |
| `transpose()` | Swap two tensor dimensions |
| `torch.tril()` | Create a lower triangular matrix |
| `masked_fill()` | Replace selected tensor positions |
| `torch.softmax()` | Convert scores into probabilities |
| `torch.sum()` | Verify probability sums |

---

## 2. Multi-Head Self-Attention (MHSA)

Implemented Multi-Head Self-Attention with four parallel attention heads.

### Model configuration

| Parameter | Value |
|---|---:|
| Embedding dimension | 256 |
| Number of heads | 4 |
| Head dimension | 64 |
| Batch size | 32 |
| Sequence length | 64 |

Understood that each head uses independent learned Query, Key and Value projections.

Instead of executing four separate attention calculations manually, we organized the projected tensors into a four-dimensional structure and performed parallel operations using PyTorch tensor broadcasting and matrix multiplication.

### Step 1: Q, K and V projections

Each projection receives the complete 256-dimensional input embedding and produces 256 output features.

These 256 features are subsequently reorganized into four groups of 64 features.

### Step 2: Reshaping and transposing

Learned the purpose of `reshape()` and `transpose()`.

Reshaped the projected tensors to separate the four attention heads and then transposed the sequence and head dimensions.

This allowed each attention head to perform its calculations independently.

### Step 3: Parallel attention calculation

Performed scaled dot-product attention across all four heads simultaneously.

Applied causal masking using one shared Boolean mask of shape `[64, 64]`.

Understood broadcasting: PyTorch automatically applies this mask across all four heads and all 32 batch samples.

Applied Softmax along the last dimension so that each Query token distributes its attention across the available Key positions.

### Step 4: Multiplication with V

Multiplied the attention probabilities by the corresponding Value tensors.

Each head produced a contextual representation of 64 features for every token.

### Step 5: Concatenation

Reorganized the attention output using `transpose()` and `reshape()`.

Combined the four head outputs into one 256-dimensional representation per token.

Important distinction: because all four heads were already stored in a single tensor, `torch.cat()` was not required. Reshaping the final two dimensions performed the concatenation.

### Step 6: Output projection

Added a final learnable linear projection using `nn.Linear(d_model, d_model)`.

Understood that this projection learns how to combine information contributed by the different attention heads.

---

## 3. Tensor Dimension Recap

### Single-Head Self-Attention

| Operation | Input shape | Output shape |
|---|---|---|
| Input | — | `[32,64,256]` |
| Q, K, V projections | `[32,64,256]` | `[32,64,64]` |
| Q × K transpose | `[32,64,64]` | `[32,64,64]` |
| Scaling | `[32,64,64]` | `[32,64,64]` |
| Causal masking | `[32,64,64]` | `[32,64,64]` |
| Softmax | `[32,64,64]` | `[32,64,64]` |
| Attention × V | `[32,64,64]` | `[32,64,64]` |

### Multi-Head Self-Attention

| Operation | Input shape | Output shape |
|---|---|---|
| Input | — | `[32,64,256]` |
| Q, K, V projections | `[32,64,256]` | `[32,64,256]` |
| Reshape | `[32,64,256]` | `[32,64,4,64]` |
| Transpose | `[32,64,4,64]` | `[32,4,64,64]` |
| Q × K transpose | `[32,4,64,64]` | `[32,4,64,64]` |
| Scaling | `[32,4,64,64]` | `[32,4,64,64]` |
| Causal masking | `[32,4,64,64]` | `[32,4,64,64]` |
| Softmax | `[32,4,64,64]` | `[32,4,64,64]` |
| Attention × V | `[32,4,64,64]` | `[32,4,64,64]` |
| Transpose | `[32,4,64,64]` | `[32,64,4,64]` |
| Concatenation / reshape | `[32,64,4,64]` | `[32,64,256]` |
| Output projection | `[32,64,256]` | `[32,64,256]` |

---



## 5. Mathematical Formula Reference

### A. Single-Head Self-Attention

**Query, Key and Value projections:**

Q = XWQ

K = XWK

V = XWV

**Attention scores:**

Scores = QKᵀ

**Scaled attention scores:**

Scaled Scores = QKᵀ / √dk

**Causal masking:**

Future positions are assigned negative infinity.

**Attention probabilities:**

Attention Weights = Softmax(Scaled Scores + Mask)

**Final attention output:**

Output = Attention Weights × V

### B. Multi-Head Self-Attention

**Number of heads:**

Number of Heads = dmodel / head_dim

**Dimension per head:**

head_dim = dmodel / Number of Heads

**Q, K and V projections:**

Q = XWQ

K = XWK

V = XWV

**Splitting into multiple heads:**

[B, S, dmodel] → [B, S, H, dk]

**Rearranging head dimensions:**

[B, S, H, dk] → [B, H, S, dk]

**Parallel scaled attention:**

Attention = Softmax(QKᵀ / √dk + Mask) × V

**Concatenating head outputs:**

MultiHead = Concat(Head₁, Head₂, ..., HeadH)

**Output projection:**

MHSA Output = MultiHead × WO

### C. Current Model Configuration

B = 32

S = 64

dmodel = 256

H = 4

dk = 64

Combined dimension = 4 × 64 = 256




# 25/12/2026

 Changed the name of project from BPETokenizer to llm-from-scratch 
 created the ssh key to preserve the copyright of llm
 implemented the github token in the collab and updated the backup

 and most interesting --> Enjoyed Birthday and Christmas



 #26/12/2026



## 1. FeedForward Network (FFN)
Implemented the FeedForward Network using PyTorch.

Architecture:
- Linear layer: `C → 4C`
- GELU activation
- Linear layer: `4C → C`

### Concepts learned
- Why Transformers expand the embedding dimension before projecting it back.
- Why two consecutive Linear layers without an activation function are mathematically equivalent to one affine transformation.
- How GELU introduces non-linearity.
- Exact and approximate GELU mathematical formulations.
- How `nn.Linear` automatically operates on the last dimension of a tensor.

GELU formula:

\[
GELU(x)=x\Phi(x)
\]

Tensor transformation:

`(32, 64, 256) → (32, 64, 1024) → (32, 64, 256)`

## 3. Transformer Block
Implemented a Pre-LayerNorm Transformer Block by combining:
- Multi-Head Attention
- FeedForward Network
- Two LayerNorm layers
- Two residual connections


Important equations:

\[
X_1=X+MHA(LN_1(X))
\]

\[
Y=X_1+FFN(LN_2(X_1))
\]

## 4. Transformer Stack
Implemented a Transformer Stack using `nn.ModuleList`.

### Concepts learned
- Difference between Python lists, `nn.ModuleList` and `nn.Sequential`.
- Why PyTorch requires module registration for parameter tracking.
- How `append()` adds modules to an `nn.ModuleList`.
- How multiple independent Transformer Blocks execute sequentially.
- How the output of one Transformer Block becomes the input of the next.

Implemented a six-layer Transformer Stack.

Configuration:
- Number of layers: 6
- Head dimension: 64
- Model dimension: 256
- Number of attention heads: 4

Tensor dimensions remain `(B, T, 256)` throughout the stack.

## 5. GPT Model Integration
Integrated the Transformer Stack into the existing GPT model architecture.

The current architecture consists of:

1. Token Embeddings
2. Positional Embeddings
3. Transformer Stack containing six Transformer Blocks
4. Linear Language Model Output Head

### Important implementation details
- Reused the existing embedding layers instead of creating duplicates.
- Made vocabulary size, block size and embedding dimension configurable through constructor arguments.
- Corrected the Transformer Stack initialization to use the attention head dimension rather than the sequence length.
- Connected the Transformer Stack between the combined embeddings and the Linear output head.

Expected output shape for an input of `(4, 8)`:

`(4, 8, 500)`

The output represents vocabulary logits for every sequence position.

---



