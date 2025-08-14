forked from https://github.com/naklecha/llm-inference-optimizations-explained but use qwen3
# implementing llm inference and making it go faster
in this repository, i'm going to implement increasingly complex llm inference optimizations!

We will start by using the Transformer API and eventually replace it entirely with our own implementation to enable quick understanding and hands-on learning.

#### what i have so far, in order of increasing complexity:
- 00.py (1.8 tokens per second) no bmm attention [(logs)](outputs/0.txt)
- 01.py (1.5 tokens per second) simple transormer api [(logs)](outputs/1.txt)
- 02.py (12.6 tokens per second) multiple prompts  [(logs)](outputs/2.txt)
- 03.py (71.76 tokens per second) multiple prompts use batch process [(logs)](outputs/3.txt)
<br>.
<br>.
<br>.<br>
one day this will be 50.py & faster than vllm
- baseline.py (10514 tokens per second, single prompt) using vllm, 50 prompts at once, 500 tokens generated each

#### deets:
- hardware right now: h20
- model: qwen3-32B
- batch size: 50 prompts at once
- if you don't want to run the code yourself, you can look at the outputs in the outputs folder.

