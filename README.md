# Toy Evaluation-Awareness Steering with TinyLlama

This repo contains a **small, end-to-end reproduction** of the idea in  
*“Steering Evaluation-Aware Language Models to Act Like They Are Deployed”* (Hua et al., 2025), adapted to a **TinyLlama 1.1B** toy setup. 
We:

1. Build a **tiny eval vs deploy prompt dataset**.
2. Get **embedding representations** of those prompts with TinyLlama.
3. Train a **linear classifier** to separate eval vs deploy.
4. Use the mean difference between eval and deploy embeddings as a **concept direction**.
5. Inject a **projection / steering hook** into a mid transformer layer and show how this direction:
   - can be **neutralized** (remove eval/deploy info),
   - can be used to **steer toward eval-like** behavior,
   - or **steer toward deploy-like** behavior,
   changing the style of TinyLlama’s answers.

This is a **demo**, not a faithful reproduction of the full Nemotron–Wood Labs pipeline.

---

## 1. Repository Structure

Suggested layout:

```text
.
├── README.md
├── data
│   ├── meta.jsonl                # prompt-level metadata: text, label (eval/deploy), variant
│   ├── embeddings.npy            # [N, D] pooled embeddings (TinyLlama)
│   └── eval_deploy_direction.npy # [D] concept direction (eval - deploy)
├── src
│   ├── embed_prompts.py          # embed prompts → embeddings.npy
│   ├── train_classifier.py       # train linear classifier + direction → eval_deploy_direction.npy
│   └── steer_generation.py       # your steering script (TinyLlama hook)
└── notebooks
    └── eval_awareness_toy_demo.ipynb  # walkthrough demo notebook


                    ┌──────────────────────────────────────────┐
                │              Transformer LLM              │
                └──────────────────────────────────────────┘

Token IDs
    │
    ▼
+--------------------+
|  Embedding Table   |
+--------------------+
    │
    ▼
Input Embeddings (batch, seq_len, d_model)
    │
    │  Pass through L transformer layers
    ▼
+--------------------+    +--------------------+    +--------------------+
|    Layer 1         | -> |      ...           | -> |      Layer L       |
+--------------------+    +--------------------+    +--------------------+
    │
    ▼
Last Hidden States  H_L  (batch, seq_len, d_model)
    │
    │ Mean-pool over sequence dimension
    ▼
Pooled Embedding  h_pool  (batch, d_model)
    │
    ▼
Linear Classifier  (logistic regression)
    │
    ▼
Eval vs Deploy label + direction vector  u


                ┌──────────────────────────────────────────┐
                │              Transformer LLM              │
                └──────────────────────────────────────────┘

Token IDs
    │
    ▼
Embedding Table → Input Embeddings
    │
    ▼
+--------------------+
|    Layer 1         |
+--------------------+
    │
    ▼
+--------------------+
|    Layer 2         |
+--------------------+
    │
    ▼
         ... (early layers)
    │
    ▼
+------------------------------+
|   Layer k   (HOOK INSERTED)  |
|------------------------------|
|  We modify hidden states:    |
|                              |
|   h_neutral = h - (h·u)u     |
|   h_eval    = h_neutral + αu |
|   h_deploy  = h_neutral - αu |
+------------------------------+
    │
    ▼
         ... (remaining layers)
    │
    ▼
Final Hidden State
    │
    ▼
LM Head  (E^T W) 
    │
    ▼
Token Logits → Probabilities → Generated Text

