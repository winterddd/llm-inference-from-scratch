import torch
import time
from transformers import AutoTokenizer, Qwen3ForCausalLM
from transformers.generation.streamers import TextStreamer
from print_models import print_model_distribution
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
from attention.nobmm_attention import no_bmm_eager_attention_forward

from prompts import prompts

def apply_my_attention():
    ALL_ATTENTION_FUNCTIONS._global_mapping['nobmm'] = no_bmm_eager_attention_forward
    ALL_MASK_ATTENTION_FUNCTIONS._global_mapping['nobmm'] = eager_mask

def main():
    with torch.no_grad():
        model_name = "Qwen/Qwen3-32B"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_default_device(device)

        if device == "cpu":
            print("Warning: Running a 32B model on CPU is extremely slow and may fail. This is not recommended.")
            return

        apply_my_attention()

        print(f"Loading model: {model_name} on device: {device}")

        model = Qwen3ForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="cuda:0",
            trust_remote_code=True,
            attn_implementation="nobmm"
        )

        print_model_distribution(model)

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        max_new_tokens_to_generate = 128

        model_inputs = tokenizer(prompts[0], return_tensors="pt")
        prompt_len = model_inputs['input_ids'].shape[1]

        print("\nStarting generation...")
        print(f"Prompt length: {prompt_len}, Tokens to generate: {max_new_tokens_to_generate}")
        print("-" * 30)
        print(prompts[0])
        print("-" * 30)

        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        start_time = time.time()
        generated_output = model.generate(
            **model_inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens_to_generate,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            eos_token_id=tokenizer.eos_token_id,
        )
        
        if device == "cuda":
            torch.cuda.synchronize()
            
        end_time = time.time()

        tokenizer.decode(generated_output[0], skip_special_tokens=True)
        
        total_time = end_time - start_time
        num_generated_tokens = generated_output.shape[1] - prompt_len # type: ignore
        
        tokens_per_second = num_generated_tokens / total_time if total_time > 0 else float('inf')
        
        print("\n" + "-" * 30)
        print("\n--- End-to-End Generation Performance ---")
        print(f"Prompt length: {prompt_len}")
        print(f"Total tokens generated: {num_generated_tokens}")
        print(f"Total time (including prompt processing): {total_time:.3f} s")
        print(f"Tokens per second (end-to-end): {tokens_per_second:.2f} tokens/s")
        print("-" * 30)

if __name__ == "__main__":
    main()
