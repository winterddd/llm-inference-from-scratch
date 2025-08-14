from typing import Callable, Optional
import torch
import torch.nn as nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, apply_rotary_pos_emb
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.cache_utils import Cache
from transformers.integrations.eager_paged import repeat_kv

# hidden_states (B, S, D)
# input_shape = hidden_states.shape[:-1] (B, S)
# hidden_shape = (*input_shape, -1, self.head_dim) (B, S, -1, HD)
# query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2) (B, S, HN(D/HD), HD) -> (B, HN, S, HD)
# key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
# value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
def no_bmm_eager_attention_forward(
    module: Qwen3Attention,
    query: torch.Tensor, # (B, HN, S, HD)
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):

    key_states = repeat_kv(key, module.num_key_value_groups) # (B, HN, S, HD)
    value_states = repeat_kv(value, module.num_key_value_groups) # (B, HN, S, HD)

    bsz, num_q_heads, q_len, head_dim = query.shape

    all_head_outputs = []
    all_head_weights = []

    if attention_mask is not None: 
        att_mask_squeeze = attention_mask.squeeze(dim=1)
        
    for i in range(num_q_heads):
        query_head = query[:, i, :, :]         # shape: (B, S_q, HD)
        key_head = key_states[:, i, :, :]   # shape:  (B, S_kv, HD)
        value_head = value_states[:, i, :, :] # shape: (B, S_kv, HD)

        # (B, S_q, HD) @ (B, S_kv, HD) -> (B, S_q, S_kv)
        attn_weights_head = torch.matmul(query_head, key_head.transpose(-1, -2)) * scaling

        if attention_mask is not None: # (B, HN, S_q, S_kv)
            causal_mask_head = att_mask_squeeze[:, :, : key_head.shape[-2]] # type: ignore # key_head.shape[-2] (B, S_q, S_kv)
            attn_weights_head = attn_weights_head + causal_mask_head

        attn_weights_head = nn.functional.softmax(attn_weights_head, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights_head = nn.functional.dropout(attn_weights_head, p=dropout, training=module.training)

        # (B, S_q, S_kv) @ (B, S_kv, D) -> (B, S_q, D)
        attn_output_head = torch.matmul(attn_weights_head, value_head)
        
        all_head_outputs.append(attn_output_head)
        all_head_weights.append(attn_weights_head)

    # (B, S_q, D) -> (B, S_q, 1, D)
    attn_output = torch.stack(all_head_outputs, dim=2)# .to(target_device) # shape: (B, S_q, H, D)
    
    attn_weights = torch.stack(all_head_weights, dim=1)# .to(target_device) # shape: (bsz, num_q_heads, q_len, kv_len)

    return attn_output, attn_weights
