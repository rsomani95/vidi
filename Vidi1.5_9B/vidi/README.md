# Vidi D-Attn Architecture: A Deep-Dive Code Reference

This document is a reference guide for understanding the Vidi 1.5 codebase, which implements Decomposed Attention (D-Attn) for video understanding and temporal retrieval. It traces data flow from raw video/audio inputs through to the final LLM output, maps every class to its role, and explains the key architectural decisions — especially the ones that differ from the original D-Attn paper.

---

## 1. Background: D-Attn in 60 Seconds

Standard LVLMs concatenate visual and text tokens into one sequence and run causal self-attention over everything. D-Attn (Kuo et al., 2025) decomposes that single attention into three independent operations:

- **V2V (visual-to-visual):** Self-attention among visual tokens only.
- **T2V (textual-to-visual):** Cross-attention from text queries to visual keys/values.
- **T2T (textual-to-textual):** Causal self-attention among text tokens only.

Two key modifications follow from this decomposition:

1. **Debiased positional encoding:** RoPE is removed from T2V cross-attention so text tokens don't attend more to nearby visual tokens (which in the flattened sequence means the bottom of the image).
2. **V2V diagonalization:** The V2V attention matrix is replaced with the identity, so each visual token only attends to itself. This drops complexity from O(|V|²) to O(|V|).

The original D-Attn paper merges T2V and T2T outputs using an analytically-derived **α-weighting** strategy: `t̄ = αV · XA(t,V) + αT · SA(t,T)` where `αV = sigmoid(SV - ST)`.

**Vidi changes this.** For long videos, N (visual tokens) >> M (text tokens), causing αV → 1 and drowning out the text query. Vidi fixes all weights to 1: `t̄ = XA(t,V) + XA(t,A) + SA(t,T)`, which also trivially extends D-Attn to a third modality (audio).

---

## 2. Class Hierarchy: Who Inherits From Whom

The inheritance is dense. Here's the full map for the Gemma 2 backbone (Vidi 1.5):

```
HuggingFace Base Classes               Vidi Mixins / Bases
─────────────────────────              ──────────────────────

Gemma2ForCausalLM ──────────────┐
                                ├──► DattnGemma2ForCausalLM  (top-level model)
                   DattnMMMixin ┘       ├── .model → DattnGemma2MMModel
                                        └── .lm_head → nn.Linear

Gemma2Model ────────────────────┐
                                ├──► DattnGemma2Model
                   DattnMMModel ┘       ├── .embed_tokens
                                        ├── .layers → [DattnGemma2DecoderLayer × N]
                                        ├── .rotary_emb
                                        ├── .norm
                                        ├── .mm_vis (SigLIP encoder)
                                        ├── .mm_aud (Whisper encoder)
                                        ├── .mm_rand_img_pool (Conv2DPool)
                                        ├── .mm_rand_img_projector (MLP)
                                        ├── .mm_rand_aud_pool (Conv1d)
                                        ├── .mm_rand_aud_projector (MLP)
                                        ├── .mm_rand_pos_h (LearnablePosEmbd)
                                        ├── .mm_rand_pos_w (LearnablePosEmbd)
                                        ├── .mm_rand_pos_t (LearnablePosEmbd)
                                        └── .mm_rand_llm_norm (RMSNorm)

Gemma2DecoderLayer ─────────────────► DattnGemma2DecoderLayer
                                        ├── .self_attn → DattnGemma2Attention
                                        ├── .mlp
                                        └── .input/post/pre/post_feedforward layernorms

Gemma2Attention ────────────────────► DattnGemma2Attention
                                        └── adds forward_xattn() method
```

### What each layer of the hierarchy does

| Class | File | Role |
|---|---|---|
| `DattnGemma2ForCausalLM` | `gemma.py` | Top-level model. Owns the forward pass, loss computation, and generation. Mixes in `DattnMMMixin` for multimodal encoding. |
| `DattnMMMixin` | `multimodal.py` | Provides `encode_video_images()`, `encode_video_audios()`, and `prepare_inputs_labels_for_multimodal()`. Handles all pre-LLM multimodal processing. |
| `DattnGemma2MMModel` | `gemma.py` | The "backbone" model. Inherits from both `DattnMMModel` (which initializes all mm_* modules) and `DattnGemma2Model` (which has the transformer layers). |
| `DattnMMModel` | `multimodal.py` | Initializes vision encoder, audio encoder, adapters, poolers, projectors, positional embeddings, and norms. Pure setup, no forward logic. |
| `DattnGemma2Model` | `gemma.py` | Runs the decoder layer loop. Passes `image_embeds` and `audio_embeds` as separate tensors alongside `hidden_states` through every layer. |
| `DattnGemma2DecoderLayer` | `gemma.py` | **The core of D-Attn.** A single transformer layer that runs T2T self-attention, T2V cross-attention, T2A cross-attention, and V2V/A2A diagonal attention, then merges them. |
| `DattnGemma2Attention` | `gemma.py` | Extends `Gemma2Attention` with `forward_xattn()` — a cross-attention path that takes separate Q (from text) and KV (from vision/audio) inputs. |
| `DattnGemma2Config` | `gemma.py` | Config with D-Attn-specific fields: `mm_splits`, `mm_image_pool_size`, `mm_audio_pool_size`, `mm_time_interval`, `mm_std`, etc. |

---

## 3. Data Flow: From Raw Video to LLM Output

### 3.1 Input Preparation (Dataset/Collator)

**File:** `dataset/video.py`, `dataset/vid_utils.py`, `dataset/collator.py`

```
Raw video file
  │
  ├─► load_video(file, fps=1.0)        # Decord, sample at 1 fps
  │     → List[PIL.Image]              # One image per second
  │     → process_images()             # Resize to SigLIP input size
  │     → Tensor [num_frames, 3, H, W]
  │
  └─► load_audio(file, sr=16000)       # ffmpeg → raw PCM
        → process_audio()              # Whisper feature extraction
        → Tensor [num_chunks, 128, max_frames]
```

The collator (`VideoTrainingCollator`) pads and batches these. Samples without video/audio get zero tensors.

### 3.2 Multimodal Encoding (Before the LLM)

**File:** `multimodal.py` → `DattnMMMixin.encode_video_images()` and `encode_video_audios()`

This is where raw encoder outputs become the `image_embeds` and `audio_embeds` tensors that the LLM consumes. Here's the full pipeline for vision:

```
images: Tensor [num_frames, 3, H, W]
  │
  ▼
SigLIP encoder (frozen or finetuned)
  → [num_frames, 27, 27, 1152]    (patches per side = image_size / patch_size)
  │
  ▼
Conv2DPool (spatial compression)
  → [num_frames, pool_h, pool_w, 1152]
  │  Pads by 1 pixel, optionally resizes if token budget exceeded (60K max),
  │  then does space_to_depth to merge spatial patches.
  │
  ▼
MLP projector (mm_rand_img_projector)
  → [num_frames, pool_h, pool_w, d_llm]    # Project to LLM hidden dim
  │
  ▼
RMSNorm (mm_rand_img_norm)
  │
  ▼
+ Spatial positional embeddings                      ◄── LEARNABLE, not RoPE
  image += rms_norm(mm_rand_pos_h(image, dim=1))     # Height positions
  image += rms_norm(mm_rand_pos_w(image, dim=2))     # Width positions
  │
  ▼
Split back to per-batch list, then:
+ Temporal positional embedding                       ◄── LEARNABLE, per-frame
  image += rms_norm(mm_rand_pos_t(image, dim=0))      # Frame index positions
  │
  ▼
Flatten [num_frames, pool_h, pool_w, d] → [num_frames * pool_h * pool_w, d]
  │
  ▼
Pad across batch, create attention mask
  │
  ▼
LLM-scale norm (mm_rand_llm_norm, initialized with mm_std)
  │
  ▼
image_embeds: [batch, max_visual_tokens, d_llm]
image_attention_mask: [batch, max_visual_tokens]
```

Audio follows a similar but simpler path:

```
audio chunks → Whisper encoder → flatten → Conv1d pool → MLP projector → RMSNorm
  → audio_embeds: [batch, max_audio_tokens, d_llm]
```

**Key point:** All positional information about frame ordering and spatial layout is baked into the token embeddings at this stage. The LLM never applies its own positional encoding (RoPE) to these tokens.

#### Visual Token Compression: From 729 to Fewer Tokens Per Frame

The vision encoder (SigLIP) accepts **fixed-size** 384×384 pixel inputs. With a patch size of 14, this gives 384/14 = 27 patches per side, producing **729 tokens per frame** out of the encoder. These are then compressed before the LLM sees them:

```
SigLIP output: [num_frames, 27, 27, 1152]     ← 729 tokens/frame
  │
  ▼
Zero-pad by 1 pixel on right and bottom → [num_frames, 1152, 28, 28]
  │
  ▼
(If total tokens > budget) Bilinear resize to smaller spatial dims
  │
  ▼
space_to_depth(m_size=mm_image_pool_size)
  Rearranges each (k×k) spatial block into the channel dimension.
  [B, C, H, W] → [B, C*k², H/k, W/k]
  │
  ▼
MLP projector (input dim = vis_hidden * k², output dim = d_llm)
  Each output token absorbs a k×k patch of encoder tokens.
  │
  ▼
Tokens per frame = (28 / mm_image_pool_size)²
```

The config parameter `mm_image_pool_size` controls the compression ratio. For example, with `mm_image_pool_size = 4`, each frame produces `(28/4)² = 49` tokens. With `mm_image_pool_size = 2`, it's `196` tokens.

**Adaptive compression for long videos:** The code enforces a budget of roughly 60K × pool_size² total visual tokens. In `encode_video_images()`, if `num_frames × 29 × 29` exceeds this budget, `resize_by_tokens()` computes a scaling ratio and bilinearly downscales the spatial dimensions *before* the space-to-depth step. This means longer videos automatically get fewer tokens per frame — a one-minute video might get full resolution while a one-hour video gets spatially downscaled frames. This is what the Vidi 1.5 paper refers to as the "adaptive token compression strategy."

The audio path has its own compression: a `Conv1d` with `kernel_size = mm_audio_pool_size` and `stride = mm_audio_pool_size` reduces the audio token sequence by a factor of `mm_audio_pool_size`.

### 3.3 Input Embedding Preparation

**File:** `multimodal.py` → `DattnMMMixin.prepare_inputs_labels_for_multimodal()`

This method handles the text side:

1. Strips padding from `input_ids` using the attention mask.
2. Finds the `<image>` token (index -200) in the text sequence.
3. Splits text around the image token, embeds the text portions via `embed_tokens()`.
4. Reassembles (without the placeholder) — the image tokens are NOT interleaved here. They travel separately.
5. Calls `encode_multimodal_inputs()` to produce `image_embeds` and `audio_embeds`.

Returns:
- `inputs_embeds`: [batch, text_seq_len, d] — **text only**
- `image_embeds`: [batch, visual_seq_len, d] — **vision only, separate tensor**
- `audio_embeds`: [batch, audio_seq_len, d] — **audio only, separate tensor**

This is a fundamental difference from standard LLaVA-style models where visual tokens are spliced into the text token sequence. In D-Attn, they remain separate tensors throughout the entire LLM.

### 3.4 Inside the LLM (Decoder Stack)

**File:** `gemma.py` → `DattnGemma2Model.forward()`

```python
# All three tensor streams are scaled by the Gemma2 normalizer
hidden_states = inputs_embeds * sqrt(d)        # text
image_embeds = image_embeds * sqrt(d)          # vision
audio_embeds = audio_embeds * sqrt(d)          # audio

# RoPE is computed ONCE from text position_ids
position_embeddings = self.rotary_emb(hidden_states, position_ids)

# Then, for each decoder layer:
for decoder_layer in self.layers:
    (hidden_states,         # text — updated each layer
     image_embeds,          # vision — updated each layer (diagonal attn)
     audio_embeds           # audio — updated each layer (diagonal attn)
    ) = decoder_layer(
        hidden_states, position_embeddings,
        attention_mask, position_ids,
        image_embeds, image_attention_mask,
        audio_embeds, audio_attention_mask,
        ...
    )
```

All three streams flow through every layer and get updated at every layer. This is crucial — the visual/audio tokens aren't static. They evolve through the network via diagonal self-attention + feedforward.

### 3.5 Inside a Decoder Layer (The Core of D-Attn)

**File:** `gemma.py` → `DattnGemma2DecoderLayer.forward()`

This is where the three attention types happen. Here's the exact sequence:

```python
residual = hidden_states
hidden_states = self.input_layernorm(hidden_states)

# ──── T2T Self-Attention ────
# Standard Gemma2 causal self-attention on text tokens only.
# RoPE IS applied here (via position_embeddings).
hidden_states_text, _ = self.self_attn(
    hidden_states=hidden_states,
    position_embeddings=position_embeddings,  # ◄── RoPE
    attention_mask=attention_mask,             # ◄── causal mask
    ...
)

# ──── T2V Cross-Attention ────
# Text queries attend to visual keys/values.
# NO RoPE. This is the "debiased positional encoding."
_image_embeds = self.input_layernorm(image_embeds)   # same layernorm as text
hidden_states_image, image_value_states = self.self_attn.forward_xattn(
    hidden_states_q=hidden_states,          # Q from text (after layernorm)
    hidden_states_kv=_image_embeds,         # KV from vision
    attention_mask_q=attention_mask,
    attention_mask_kv=image_attention_mask,
)
# flash_cross_attention_forward() is called internally — causal=False

# ──── V2V Diagonal Attention ────
# Each visual token attends only to itself: identity attention.
# Implemented as: o_proj(value_states), skipping QK softmax entirely.
image_value_states = image_value_states.flatten(2, 3)
image_value_states = self.self_attn.o_proj(image_value_states)
image_value_states = self.post_attention_layernorm(image_value_states)
image_embeds = image_embeds + image_value_states     # residual
image_embeds = self.feed_forward(image_embeds)       # FFN on visual tokens

# ──── T2A Cross-Attention ────  (same pattern as T2V)
hidden_states_audio, audio_value_states = self.self_attn.forward_xattn(
    hidden_states_q=hidden_states,
    hidden_states_kv=self.input_layernorm(audio_embeds),
    ...
)
# A2A diagonal attention (same as V2V)
audio_embeds = audio_embeds + self.self_attn.o_proj(audio_value_states)
audio_embeds = self.feed_forward(audio_embeds)

# ──── Merge ────
# THIS IS THE VIDI CHANGE: simple addition, αV = αA = αT = 1
hidden_states = hidden_states_text + hidden_states_image + hidden_states_audio
hidden_states = residual + self.post_attention_layernorm(hidden_states)
hidden_states = self.feed_forward(hidden_states)     # FFN on text tokens

return (hidden_states, image_embeds, audio_embeds)
```

### 3.6 KV Caching During Generation

During autoregressive generation, visual/audio KV projections are cached in `past_image_key_values` and `past_audio_key_values` (separate `DynamicCache` objects). On subsequent tokens, the cross-attention reuses cached keys/values and skips the layernorm + projection on visual/audio embeddings. The diagonal V2V/A2A attention is also skipped after the first pass — the visual/audio streams are frozen once prefill completes.

---

## 4. Positional Encoding: What Gets RoPE and What Doesn't

This is one of the most important things to understand:

| Token Type | Gets RoPE? | Gets Learnable Pos? | Where? |
|---|---|---|---|
| Text (in T2T self-attn) | **Yes** | No | Standard Gemma2 behavior |
| Text (as Q in T2V/T2A cross-attn) | **No** | No | Q is pre-layernorm hidden_states, no RoPE applied |
| Visual (as KV in T2V cross-attn) | **No** | Yes — spatial (H, W) + temporal (frame index) | Added before LLM, in `encode_video_images()` |
| Audio (as KV in T2A cross-attn) | **No** | No explicit positional embedding | Inherent ordering from Whisper |
| Visual (in V2V diagonal attn) | **No** | N/A (identity, no Q·K) | — |
| Audio (in A2A diagonal attn) | **No** | N/A (identity, no Q·K) | — |

**Critical subtlety:** In `forward_xattn()`, the query is computed from `hidden_states` (post input_layernorm), and keys/values from the visual/audio embeddings. Neither side receives `position_embeddings` — the method signature doesn't include them. This is how debiased positional encoding is implemented: by simply not passing RoPE into the cross-attention path.

---

## 5. Learnable Positional Embeddings: How They Work

**File:** `mm_vision/pos.py` → `LearnablePosEmbd`

These are NOT lookup tables. They work via continuous (fractional) sinusoidal embeddings passed through a learnable MLP:

1. Generate positions `p = [0, 1, ..., L-1]` for L items along a dimension.
2. Optionally add Gaussian noise during training (clamped to ±0.45) for regularization.
3. Normalize to `[0, N-1]` where N is a fixed resolution parameter (e.g., `mm_image_pool_size` for spatial, `mm_time_interval` for temporal).
4. Compute sinusoidal embeddings at these fractional positions.
5. Pass through a 2-layer MLP (Linear → GELU → Linear) with float32 precision.
6. The result is RMS-normalized before being added to the token embeddings.

This design allows the model to handle variable numbers of frames (temporal) or variable spatial resolutions, since the positions are normalized to a fixed range regardless of actual count.

### 5.1 Temporal Positional Encoding and Arbitrary Timestamps

The current code assumes uniform 1 fps sampling. In `LearnablePosEmbd.forward()`, positions are generated as:

```python
p = torch.arange(l, dtype=torch.float, device=x.device)   # [0, 1, 2, ..., L-1]
p = p / (l-1) * (self.N-1)                                 # normalize to [0, N-1]
```

This produces evenly-spaced values regardless of how many frames there are — 10 frames or 3600 frames both get mapped to the same `[0, N-1]` range. The assumption of uniform spacing is baked into that `torch.arange` call, not into the sinusoidal or MLP machinery downstream.

**The embedding is architecturally compatible with arbitrary timestamps.** `FractionalSinusoidalEmbedding` computes `sin(p · div_term)` and `cos(p · div_term)` for any float input — it's a continuous function, not a lookup table. The MLP on top is just a smooth learned mapping. So there's nothing preventing you from feeding in non-uniform positions.

To support dynamic/non-uniform frame sampling, the modification would be minimal. Instead of generating `p` from `torch.arange`, you'd pass in actual timestamps and normalize them to the same `[0, N-1]` range:

```python
# Current: assumes uniform spacing
p = torch.arange(l, dtype=torch.float, device=x.device)
p = p / (l-1) * (self.N-1)

# Modified: accepts arbitrary timestamps in seconds
# timestamps = [0.0, 0.5, 1.2, 3.7, 8.0, ...]  (from your dynamic sampler)
p = timestamps / video_duration * (self.N-1)
```

Frames at t=0s map to position 0, frames at the end of the video map to N-1, and everything in between gets a proportional fractional position. Two frames sampled 0.1s apart would get nearby positions; two frames 30s apart would get distant positions — accurately reflecting the actual temporal structure.

**Finetuning a pretrained model should work.** The sinusoidal base embeddings are continuous functions of position, and the learned MLP is a smooth mapping. During pretraining, the model only saw uniformly-spaced inputs, so it may have implicitly learned to expect regular gaps. But the function it learned generalizes to non-uniform inputs — finetuning would just need to teach it that spacing can vary. One practical consideration: starting with a curriculum that gradually increases sampling variance (rather than jumping straight to highly irregular sampling) may help the model adapt more smoothly.

Neither the D-Attn paper nor the Vidi paper documents this temporal embedding — it's purely a code-level implementation detail found in `mm_vision/pos.py` and invoked in `multimodal.py` line 197.

---

## 6. The `splitted_call` Utility

**File:** `dattn/split.py`

You'll see `splitted_call()` everywhere. It's a memory optimization: instead of running a large tensor through a module in one pass, it chunks the tensor along a specified dimension, processes each chunk, and concatenates results. This is essential when dealing with thousands of visual tokens that would otherwise OOM.

```python
splitted_call(
    func=self.get_model().mm_vis,     # function to call
    inputs=concat_images,              # input tensor
    num_splits=config.mm_splits,       # how many chunks
    dim_split=0,                       # which dimension to split
    distributed=True                   # whether to use sequence parallelism
)
```

It also integrates with Ulysses sequence parallelism (via `Slice`/`Gather` all-to-all ops) when distributed training is active.

---

## 7. Differences from the Original D-Attn Paper

| Aspect | D-Attn Paper | Vidi |
|---|---|---|
| **Modalities** | Vision + Text | Vision + Audio + Text |
| **α-weighting** | `αV = sigmoid(SV - ST)`, analytically derived | Fixed `αV = αA = αT = 1` (simple addition) |
| **Positional encoding for vision** | All visual tokens get position P0 (debiased) | Same debiased approach (no RoPE in cross-attn), but adds learnable spatial + temporal embeddings to the token representations before the LLM |
| **V2V diag implementation** | `fco(fcv(V))` — two FC layers | `o_proj(value_states)` — reuses the attention module's V and O projections |
| **Visual token evolution** | Not discussed in detail | Visual tokens get updated every layer (diagonal attn + FFN), not static |
| **Audio** | Not addressed | Full audio pathway: Whisper encoder → Conv1d pool → MLP → cross-attention |
| **Temporal encoding** | Not addressed (single image) | Learnable `mm_rand_pos_t` embedding over frame dimension |

---

## 8. File Index

```
vidi/
├── constants.py              # Token indices, ignore index
├── utils.py                  # space_to_depth, resize_by_tokens, logging
├── model/
│   ├── builder.py            # load_pretrained_model() entry point
│   ├── __init__.py           # Registers DattnGemma2ForCausalLM
│   ├── mm_vision/
│   │   ├── siglip.py         # SiglipVisionTower (wraps HF SiglipVisionModel)
│   │   ├── clip.py           # CLIPVisionTower (alternative encoder)
│   │   ├── pos.py            # LearnablePosEmbd (fractional sinusoidal + MLP)
│   │   └── pool.py           # Conv2DPool (spatial token compression)
│   ├── mm_audio/
│   │   └── whisper.py        # WhisperAudioTower (wraps HF WhisperEncoder)
│   ├── mm_layer/
│   │   ├── mlp.py            # MLP projector, Linear with dtype casting
│   │   └── norm.py           # RMSNorm, rms_norm function
│   └── lmm/dattn/
│       ├── gemma.py          # ★ Main file: Config, Attention, DecoderLayer,
│       │                     #   Model, ForCausalLM — all Gemma2 variants
│       ├── multimodal.py     # DattnMMModel (init), DattnMMMixin (encode/prepare)
│       ├── xattn.py          # flash_cross_attention_forward (FlashAttn2 wrapper)
│       ├── split.py          # splitted_call (memory-efficient chunked inference)
│       ├── ctx_fn.py         # Gradient checkpointing context for DeepSpeed
│       ├── outputs.py        # Dataclasses with extra past_image/audio_key_values
│       └── sequence_parallel/
│           ├── globals.py    # Ulysses SP process group management
│           ├── all_to_all.py # Slice/Gather for sequence parallelism
│           ├── input_utils.py
│           └── ulysses_attn.py
├── dataset/
│   ├── video.py              # VideoConvDataset (loads video + audio)
│   ├── image.py              # ImageConvDataset (single image mode)
│   ├── vid_utils.py          # load_video (decord), load_audio (ffmpeg), process_audio
│   ├── img_utils.py          # process_images, anyres grid logic
│   ├── txt_utils.py          # Conversation template formatting
│   └── collator.py           # VideoTrainingCollator, VideoInferenceCollator
├── train/
│   ├── train.py              # Training entry point, argument parsing
│   ├── vidi_trainer.py       # Custom HF Trainer with multimodal-aware saving
│   └── stdout_filter.py      # Logging utility
└── eval/
    └── inference.py          # Inference loop
```

---

## 9. Mental Model: How to Navigate the Code

If you're trying to understand a specific aspect, start here:

- **"How does the model handle a new video?"** → `dataset/video.py` `__getitem__` → `collator.py` → `multimodal.py` `prepare_inputs_labels_for_multimodal()`

- **"Where do visual tokens get their positional information?"** → `multimodal.py` `encode_video_images()`, lines 194-197. Spatial: `mm_rand_pos_h` and `mm_rand_pos_w`. Temporal: `mm_rand_pos_t`. All added before the LLM.

- **"Where does cross-attention happen and why is it debiased?"** → `gemma.py` `DattnGemma2DecoderLayer.forward()` calls `self.self_attn.forward_xattn()`. This method (in `DattnGemma2Attention`) never receives `position_embeddings`, so RoPE is never applied to the cross-attention Q/K. That's the entire debiasing mechanism.

- **"Where is V2V diagonal attention?"** → `gemma.py` `DattnGemma2DecoderLayer.forward()`, lines 194-202. After `forward_xattn()` returns `image_value_states`, the diagonal path is: flatten → `o_proj` → post_attention_layernorm → residual add → FFN. No softmax, no QK product.

- **"Where is the α-weighting / merging?"** → `gemma.py` line 236: `hidden_states = hidden_states_text + hidden_states_image + hidden_states_audio`. That's it. Simple addition.

- **"How does KV caching work for vision/audio?"** → `gemma.py` `DattnGemma2Model.forward()` creates `DynamicCache` objects for `past_image_key_values` and `past_audio_key_values`. In `forward_xattn()`, if the cache already has entries for this layer, it reuses them instead of recomputing K/V projections.

- **"How does the model output timestamps?"** → The LLM generates timestamps as text tokens (e.g., `"0:14:11-0:14:18"`). There's no special temporal head — it's standard autoregressive text generation, enabled by the temporal grounding learned during training.
