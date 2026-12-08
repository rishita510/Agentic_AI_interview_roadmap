# Fine-tuning: LoRA, QLoRA, PEFT

Fine-tuning adapts a pretrained model to a specific task, domain, or style by continuing training on your own data.

## Approaches

| Method | What is trained | Memory cost |
|---|---|---|
| **Full fine-tuning** | All parameters | Very high |
| **PEFT** (Parameter-Efficient Fine-Tuning) | A small number of added or selected parameters | Low |
| **LoRA** | Low-rank adapter matrices | Low |
| **QLoRA** | LoRA on a 4-bit quantized base model | Very low |

## PEFT

An umbrella term for methods that freeze most of the base model and train only a tiny fraction of parameters (LoRA, prefix tuning, prompt tuning, adapters). Hugging Face's `peft` library implements these.

## LoRA (Low-Rank Adaptation)

Instead of updating a big weight matrix `W` (d x k), learn a low-rank update:

$$
W' = W + \frac{\alpha}{r} BA, \quad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll d
$$

- `W` stays **frozen**.
- Only `A` and `B` are trained, often under 1% of the parameters.
- Adapters can be **merged** into the base weights or swapped per task.

## QLoRA

- Load the base model in **4-bit (NF4)** quantization
- Use double quantization and paged optimizers
- Train LoRA adapters in higher precision on top
- Makes fine-tuning large models possible on a single consumer GPU

## Example

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
import torch

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained("your-base-model", quantization_config=bnb)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()
```

## Key hyperparameters

`r` (rank), `lora_alpha`, `target_modules`, learning rate, epochs, batch size.

## When to fine-tune vs alternatives

- **Prompting / few-shot**: try first, it is cheapest.
- **RAG**: when you need fresh or private knowledge.
- **Fine-tuning**: when you need a consistent style, format, or behavior, or domain-specific skill.

## Related topics

[Transformer](../transformer) | [Hallucination](../hallucination) | [Inference](../inference)
