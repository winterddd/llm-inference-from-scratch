
def print_model_distribution(model):
    """

    Args:
        model (nn.Module): The model to inspect.
    """
    print("\n" + "="*80)
    print("           Model Distribution: Device Placement and Memory Footprint           ")
    print("="*80)
    
    total_memory_per_device = {}
    
    for name, module in model.named_modules():
        params = list(module.parameters(recurse=False))
        is_leaf_with_params = len(params) > 0
        is_container = not is_leaf_with_params and len(list(module.children())) > 0

        if is_container:
            continue

        device = "N/A"
        memory_footprint_mb = 0.0
        
        if is_leaf_with_params:
            device = params[0].device
            
            total_params = 0
            for param in params:
                param_mem = param.numel() * param.element_size()
                memory_footprint_mb += param_mem / (1024 * 1024)
                total_params += param.numel()

            if device not in total_memory_per_device:
                total_memory_per_device[device] = 0
            total_memory_per_device[device] += memory_footprint_mb
            
        elif len(list(module.children())) == 0:
            device = "N/A (No parameters)"
        
        indent = "  " * name.count('.')
        print(f"{indent}Module: {name:<50} | Device: {str(device):<25} | Memory: {memory_footprint_mb:>10.2f} MB")

    print("-" * 80)
    
    print("           Total Memory Footprint per Device (Model Weights Only)            ")
    total_model_memory = 0
    for device, total_mem in sorted(total_memory_per_device.items(), key=lambda item: str(item[0])):
        print(f"Device: {str(device):<25} | Total Memory: {total_mem:>10.2f} MB ({total_mem/1024:.2f} GB)")
        total_model_memory += total_mem
        
    print("-" * 80)
    print(f"Total Model Weights Memory: {total_model_memory:>10.2f} MB ({total_model_memory/1024:.2f} GB)")
    print("="*80 + "\n")
