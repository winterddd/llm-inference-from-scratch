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
        max_new_tokens_to_generate = 128

        model_inputs = tokenizer(prompts[:5], return_tensors="pt", padding=True, padding_side='left')
        prompt_len = sum(len(seq) for seq in model_inputs['input_ids'])

        print("\nStarting generation...")
        print(f"Prompt length: {prompt_len}, Tokens to generate: {max_new_tokens_to_generate}")
        print("-" * 30)
        print(prompts[0])
        print("-" * 30)

        #streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        start_time = time.time()
        generated_output = model.generate(
            **model_inputs,
            #streamer=streamer,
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

        output = tokenizer.batch_decode(generated_output, skip_special_tokens=True)
        print("\n--- Generated Texts (Batch) ---")
        for i, text in enumerate(output):
            print(f"--- Response {i+1} ---")
            print(text.strip())
            print("-" * 20)
        
        total_time = end_time - start_time
        num_generated_tokens = sum(len(gen_seq) for gen_seq in generated_output) - prompt_len # type: ignore
        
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
