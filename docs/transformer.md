# Transformer Fundamentals — Learning Log

**Date:** 17 December 2026  
**Project:** BPETokenizer / Small Language Model  
**Focus:** Understanding the main components of a decoder-only Transformer before implementing them in PyTorch.

> This is a learning log, not a claim that a complete Transformer has already been implemented. The dimensions below are the current proposed design values and may change during experiments.

## 1. Context Window

A context window is the maximum number of tokens the model processes together as its current context.

- A context length of `T = 128` means the model processes up to 128 token positions in one sequence.
- Training can calculate next-token predictions at multiple positions in parallel, using a causal mask so a position cannot access future tokens.
- During ordinary autoregressive generation, the model generates new tokens one at a time. The context window is not the same thing as the number of attention heads.

## 2. Token Representations and Positional Information

Token IDs are mapped to vectors called token embeddings. Positional information is also supplied so the model can use token order.

For the current proposed design:

- Sequence length: `T = 128`
- Model dimension: `d_model = 256`
- Input representation shape: `(128, 256)`

There are 128 token positions, and each position has a 256-dimensional representation.

A common conceptual expression is:

`input representation = token embedding + positional information`

The exact positional method (for example, learned positional embeddings or RoPE) is an implementation decision to make when building the model.

## 3. Causal Self-Attention

Self-attention lets each token combine information from other permitted token positions.

The input representation `X` is projected into Query, Key, and Value matrices using learned weights:

- `Q = X W_Q`
- `K = X W_K`
- `V = X W_V`

For the proposed dimensions, a single attention head uses:

- `X`: `(128, 256)`
- `W_Q`, `W_K`, `W_V`: `(256, 64)`
- `Q`, `K`, `V`: `(128, 64)`
- `K^T`: `(64, 128)`

`K^T` means the transpose of `K`; it does not mean raising K to a power.

The product `Q K^T` has shape `(128, 128)`. Each entry is a Query-Key dot product: one score for a query position against a key position.

The attention weights are **not** just `Q K^T`. The scores are scaled, the causal mask is applied, and Softmax is applied row-wise:

`A = softmax((Q K^T) / sqrt(d_k) + M)`

Here, `M` is the causal mask. It prevents a position from attending to future positions. `A` is the attention-weight matrix.

The head output is:

`HeadOutput = A V`

For one head, this has shape `(128, 64)`.

### Why attention has quadratic sequence-length cost

The score matrix contains `T × T` entries. Computing each dot product takes work proportional to the head dimension `d_k`, so the score calculation costs approximately:

`O(T^2 d_k)` per head.

Doubling `T` makes the score matrix four times as large. The full attention operation also includes the attention-weight-by-value multiplication, with comparable sequence-length scaling.

## 4. Multi-Head Attention

The proposed design uses:

- `d_model = 256`
- `number of heads = 4`
- `head dimension = 256 / 4 = 64`

Each head has its own learned Q, K, and V projections and computes attention independently. The heads operate in parallel on the same input sequence.

Their outputs are concatenated:

`4 × (128, 64) -> (128, 256)`

A final output projection mixes the concatenated head features and preserves the model dimension `(128, 256)`.

Attention heads are not assigned one future token each. Multiple heads are separate attention mechanisms that can learn different relationships.

## 5. Feed-Forward Network (FFN)

After attention, the FFN transforms each token position's representation independently. The same FFN weights are shared across all positions.

For the proposed design:

- Input: `(128, 256)`
- First linear layer: `256 -> 1024`
- Activation: GELU
- Second linear layer: `1024 -> 256`
- Output: `(128, 256)`

The 1024 intermediate width is an intentional architectural choice, not an automatic consequence of processing 128 tokens. It gives the position-wise network a wider hidden representation in which to perform nonlinear transformations.

The FFN projects back to 256 so that the model keeps a consistent `d_model` width across blocks and can use residual addition. The next Transformer block therefore receives `(128, 256)` again.

## 6. Residual (Skip) Connections

A residual connection adds a sublayer's input to that sublayer's output:

`y = x + F(x)`

The two tensors must have compatible shapes for element-wise addition.

Residual connections provide an identity path for information and gradients, helping optimization in deeper networks. They do not simply exist to make output values larger.

## 7. Layer Normalization

LayerNorm normalizes the features of each token separately. With an input of shape `(128, 256)` and `LayerNorm(256)`, it calculates a mean and variance across the 256 features for each token position, rather than using one shared mean and variance across all 128 tokens.

For one token vector `x`, the normalization is:

`x_norm = (x - mean(x)) / sqrt(var(x) + epsilon)`

Learnable scale and shift parameters are then applied:

`LayerNorm(x) = x_norm * gamma + beta`

The normalized shape remains `(128, 256)`. In PyTorch, `LayerNorm(256)` normalizes the final dimension.

## 8. Putting the Pre-LN Transformer Block Together

The current design is Pre-LayerNorm (Pre-LN): normalization happens before each sublayer.

Let `X` be the block input:

1. `X1 = X + MultiHeadAttention(LayerNorm1(X))`
2. `X2 = X1 + FFN(LayerNorm2(X1))`

The block output has the same shape as its input: `(128, 256)`.

Multiple blocks can be stacked because each block preserves the model dimension.

## 9. Current Proposed Configuration

| Setting | Proposed value |
|---|---:|
| Context length | 128 tokens |
| Model dimension (`d_model`) | 256 |
| Number of attention heads | 4 |
| Head dimension | 64 |
| FFN hidden dimension | 1024 |
| FFN activation | GELU |
| Block style | Pre-LayerNorm |

These are starting design values, not final or universally optimal settings. They should be validated against the available training data and laptop hardware.

## 10. Key Distinctions to Remember

- `Q K^T` produces attention scores; scaling, causal masking, and Softmax turn them into attention weights.
- The context window controls the number of token positions in a sequence; the number of heads controls how many attention mechanisms are used.
- Training can compute predictions at many positions in parallel; autoregressive generation normally produces one new token at a time.
- Attention mixes information across token positions; the FFN transforms each position independently.
- The FFN expands `256 -> 1024` temporarily and projects back `1024 -> 256`.
- Residual connections add compatible representations; LayerNorm normalizes features. They serve different purposes.

## 11. What I Have Not Implemented Yet

The topics above have been studied conceptually. They are not yet evidence of a working Transformer implementation.

Next implementation steps:

1. Prepare token sequences, context windows, input-target pairs, and batches.
2. Implement and test the model's embedding and positional-information components.
3. Implement causal self-attention and verify tensor shapes and masking.
4. Build multi-head attention, the FFN, residual connections, and LayerNorm.
5. Assemble a Transformer block and test its forward pass.
6. Add the language-model output head, loss, training loop, validation, and generation.

## Reflection

Today I focused on understanding how the main parts of a decoder-only Transformer fit together: context windows, causal attention, Q/K/V projections, attention weights, multi-head attention, the FFN, residual connections, and LayerNorm.

My main takeaway is that a Transformer block keeps a consistent model dimension while its sublayers perform different operations on the token representations. Attention exchanges information across positions; the FFN processes each position; residual connections preserve a direct path; and LayerNorm normalizes feature values.
