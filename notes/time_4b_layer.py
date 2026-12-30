"""CPU time of one Qwen3-4B-shaped decoder layer on one group of 50 passes, random weights; usage: time_4b_layer.py float32 50."""

import time, copy, sys, torch
from transformers import Qwen3Config, Qwen3ForCausalLM
torch.set_num_threads(2)
dtype = getattr(torch, sys.argv[1]); batch = int(sys.argv[2])
cfg = Qwen3Config(hidden_size=2560, intermediate_size=9728, num_attention_heads=32, num_key_value_heads=8,
                  head_dim=128, num_hidden_layers=1, vocab_size=1024, rope_theta=5e6, tie_word_embeddings=True)
m = Qwen3ForCausalLM(cfg).to(dtype).eval()
inner = m.model; inner.norm = torch.nn.Identity()
n, w, items = 230, 183, 50
torch.manual_seed(0)
with torch.inference_mode():
    head = torch.randn(1, n, 2560, dtype=dtype)
    tails = [torch.randn(min(batch, items - s), w, 2560, dtype=dtype) for s in range(0, items, batch)]
    inner(inputs_embeds=head[:, :8], use_cache=True)
    t = time.process_time()
    out = inner(inputs_embeds=head, use_cache=True); pre = out.past_key_values
    for h in tails:
        c = copy.deepcopy(pre); c.batch_repeat_interleave(h.shape[0])
        inner(inputs_embeds=h, past_key_values=c, use_cache=True)
    cpu = time.process_time() - t
per_pass = cpu * 36 / items
print(f"{sys.argv[1]} batch {batch}: one layer, one group of {items} passes (padded width {w}): {cpu:.1f} CPU-s; "
      f"x36 layers = {per_pass:.1f} CPU-s per pass; 400 passes = {per_pass*400/60:.0f} CPU-min")
