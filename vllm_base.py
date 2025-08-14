from prompts import prompts, prompt_length
from print_models import print_model_distribution
import time
import vllm
from typing import List

model = vllm.LLM(
    model="Qwen/Qwen3-32B",
    device="cuda:0",
    dtype="bfloat16",
)

start = time.time()

result: List[vllm.RequestOutput] = model.generate(prompts, sampling_params=vllm.SamplingParams(temperature=0.0, max_tokens=500))
print(result)

time_taken = time.time() - start

total_tokens = sum([len(r.outputs[0].token_ids) for r in result])
tokens_per_second = total_tokens / time_taken if time_taken > 0 else float('inf')

print("\n" + "-" * 30)
print("\n--- End-to-End Generation Performance ---")
print(f"Prompt length: {prompt_length()}")
print(f"Total tokens generated: {total_tokens}")
print(f"Total time (including prompt processing): {time_taken:.3f} s")
print(f"Tokens per second (end-to-end): {tokens_per_second:.2f} tokens/s")