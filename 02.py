import torch
import time
from transformers import AutoTokenizer, Qwen3ForCausalLM
from transformers.generation.streamers import TextStreamer
from print_models import print_model_distribution

from prompts import prompts

def main():
    with torch.no_grad():
        model_name = "Qwen/Qwen3-32B"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_default_device(device)

        if device == "cpu":
            print("Warning: Running a 32B model on CPU is extremely slow and may fail. This is not recommended.")
            return

        print(f"Loading model: {model_name} on device: {device}")

        model = Qwen3ForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="cuda:0",
            trust_remote_code=True,
            attn_implementation="eager"
        )

        print_model_distribution(model)

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        max_new_tokens_to_generate = 128

        start_time: float = time.time()
        num_generated_tokens = 0
        prompt_len = 0
        for prompt in prompts[:5]:
            model_inputs = tokenizer(prompt, return_tensors="pt")
            prompt_len += model_inputs['input_ids'].shape[1]

            print("\nStarting generation...")
            print(f"Prompt length: {model_inputs['input_ids'].shape[1]}, Tokens to generate: {max_new_tokens_to_generate}")
            print("-" * 30)
            print(prompt)
            print("-" * 30)
            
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

            tokenizer.decode(generated_output[0], skip_special_tokens=True)
            
            num_generated_tokens += generated_output.shape[1] - prompt_len # type: ignore

        if device == "cuda":
            torch.cuda.synchronize()
        end_time = time.time()
        total_time = end_time - start_time
        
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
