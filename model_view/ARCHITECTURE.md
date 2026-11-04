# TimesFM 2.5 (200M, PyTorch): how a forecast is computed

Public checkpoint `google/timesfm-2.5-200m-pytorch` (Apache-2.0). The source files in `/model/src/` are the
package's own code, for reading only (the model cannot be run in the kernel; see the rules).

## Shapes

- Input patch length 32, output patch length 128, quantile-head length 1,024, model width 1,280.
- 20 transformer layers, 16 attention heads of size 80, MLP width 1,280, no biases inside the layers.
- Outputs per step: 10 numbers, `[mean, q0.1, q0.2, ..., q0.9]`; index 5 (q0.5) is the point forecast.

## Pipeline for one series (all series in a batch are processed together)

1. **Padding.** The context is left-padded with zeros to the batch's `max_context` (the longest series in the
   batch rounded up to a multiple of 32) and a mask marks the padded positions. It is cut into patches of 32.
2. **Global standardisation** (`normalize_inputs`): the padded context is shifted and scaled by its mean and
   standard deviation (computed over the padded vector).
3. **Patch RevIN.** Running mean `mu_k` and standard deviation `sigma_k` of all real (unmasked) values in patches
   `1..k` are computed; patch `k` is normalised with `(x - mu_k) / sigma_k` (sigma below 1e-6 counts as 1); masked
   values are set to 0.
4. **Tokenizer** (`tokenizer.*`, a residual block): input = the 32 normalised values concatenated with the 32 mask
   bits (64 numbers); `output_layer(silu(hidden_layer(z))) + residual_layer(z)` maps it to 1,280.
5. **20 transformer layers** (`stacked_xf.<l>.*`, l = 0..19), each:
   - `a = post_attn_ln(attn(pre_attn_ln(h))) + h`
   - `h' = post_ff_ln(ff1(silu(ff0(pre_ff_ln(a))))) + a`
   - RMSNorm: `x / sqrt(mean(x^2) + 1e-6) * scale` (the `scale` vector multiplies directly).
   - Attention: fused `qkv_proj` (3,840 x 1,280: rows 0-1279 query, 1280-2559 key, 2560-3839 value, each 16 heads
     of 80), rotary position embeddings on the patch index (counted from the first real patch), RMSNorm on each
     query and key head (`query_ln`, `key_ln`), a learned per-dimension query scale
     (`per_dim_scale`: query * 1.442695 / sqrt(80) * softplus(per_dim_scale)), causal, padded patches masked,
     no further 1/sqrt(d) scaling, output projection `out` (1,280 x 1,280; input columns grouped by head,
     80 per head).
6. **Two output heads**, applied to every patch's output embedding; only the LAST patch's output is used for the
   forecast:
   - point head `output_projection_point.*`: residual block 1,280 -> 1,280 -> 1,280, read as 128 steps x 10;
   - quantile head `output_projection_quantiles.*`: residual block 1,280 -> 1,280 -> 10,240, read as
     1,024 steps x 10.
   Both are de-normalised with the last patch's running `mu`, `sigma`: `y = out * sigma + mu`.
7. **Flip invariance** (`force_flip_invariance`): steps 3-6 also run on `-x`; the forecast is
   `(f(x) - flip(f(-x))) / 2`, where `flip` reverses the order of the 9 quantiles. Every forecast is therefore the
   average of two forward passes.
8. **Quantiles** (`use_continuous_quantile_head`): for q != 0.5,
   `forecast_q = quantile_head_q - quantile_head_median + point_head_median`. The median and mean come from the
   point head.
9. **Quantile crossing fix**: quantiles below the median are capped at the next higher one, quantiles above it
   are raised to the next lower one.
10. Undo the global standardisation of step 2.
11. **Non-negativity** (`infer_is_positive`): if every context value is >= 0, the forecast is clipped at 0.

## What this means for yearly series

A horizon of 6 uses the first 6 of the 128 steps of the first output patch: there is no autoregressive decoding.
The M4 Yearly practice histories are 13 to 278 values long (median 29). A series of up to 32 values is ONE real
patch; up to 64 values is two. For most series the attention layers therefore see one or two real tokens.

## Tensor names (in `NAMES`)

```
tokenizer.{hidden_layer,output_layer,residual_layer}.{weight,bias}          not editable (input embedding)
stacked_xf.<l>.pre_attn_ln.scale, post_attn_ln.scale, pre_ff_ln.scale, post_ff_ln.scale      (1280)
stacked_xf.<l>.attn.qkv_proj.weight (3840, 1280), attn.out.weight (1280, 1280)
stacked_xf.<l>.attn.query_ln.scale, attn.key_ln.scale (80), attn.per_dim_scale.per_dim_scale (80)
stacked_xf.<l>.ff0.weight (1280, 1280), ff1.weight (1280, 1280)
output_projection_point.*, output_projection_quantiles.*                     not editable (output layer)
```
PyTorch `nn.Linear` weights are (out_features, in_features): `y = x @ W.T`.
