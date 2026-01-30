"""
Activation Patching for IOI Circuit Analysis

This module implements activation patching to identify which attention heads
are responsible for the Indirect Object Identification task.

1. Run model on clean prompt (correct IOI sentence)
2. Run model on corrupted prompt (subject name changed)
3. Patch activations from clean run into corrupted run
4. Measure logit difference recovery
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from tqdm import tqdm
import json

from transformer_lens import HookedTransformer
from transformer_lens.utils import get_act_name

from src.ioi import IOIExample, get_ioi_baseline_prompts, get_token_id


def run_activation_patching_analysis(
    model: HookedTransformer,
    example: IOIExample,
    component_filter: Optional[str] = None,
) -> Dict:
    """Performs activation patching on a single IOI instance to find causal heads.
    
    This function implements "denoising" patching. We start with a corrupted 
    run (wrong answer) and patch in activations from a clean run (correct answer) 
    to see which specific component restores the correct logit.

    Args:
        model: The HookedTransformer to analyze.
        example: An IOIExample containing clean/corrupted prompts and answers.
        component_filter: Optional string to filter which hook points to patch.
    
    Returns:
        A dictionary mapping head names (e.g., 'L9H6') to recovery metrics:
        - patched_logit_diff: New difference after intervention.
        - recovery: Absolute logit difference improvement.
        - normalized_recovery: Fraction of baseline difference restored (0 to 1).
    """
    # Get clean and corrupted runs
    clean_tokens = model.to_tokens(example.clean_prompt)
    corrupted_tokens = model.to_tokens(example.corrupted_prompt)
    
    # Get clean and corrupted logits
    clean_logits = model(clean_tokens, return_type="logits")
    corrupted_logits = model(corrupted_tokens, return_type="logits")
    
    # Get token IDs for answers
    correct_token = get_token_id(model, example.correct_answer)
    incorrect_token = get_token_id(model, example.incorrect_answer)
    
    # Compute baseline logit differences
    clean_logit_diff = (
        clean_logits[0, -1, int(correct_token)] - 
        clean_logits[0, -1, int(incorrect_token)]
    ).item()
    
    corrupted_logit_diff = (
        corrupted_logits[0, -1, int(correct_token)] - 
        corrupted_logits[0, -1, int(incorrect_token)]
    ).item()
    
    results = {
        "clean_logit_diff": clean_logit_diff,
        "corrupted_logit_diff": corrupted_logit_diff,
        "heads": {},
        "mlps": {},
    }
    
    # Cache clean activations
    clean_cache = {}
    model.run_with_cache(
        clean_tokens,
        names_filter=lambda name: "hook" in name,
        return_type=None,
        fwd_hooks=[],
    )
    
    # Actually get the cache
    _, clean_cache = model.run_with_cache(
        clean_tokens,
        names_filter=lambda name: "attn.hook_result" in name or "mlp.hook_post" in name,
    )
    
    # Function to patch activation
    def make_patch_hook(clean_activation):
        def patch_hook(activation, hook):
            # Patch the activation from clean to corrupted
            activation[:] = clean_activation
            return activation
        return patch_hook
    
    # Test each attention head
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    
    for layer in range(n_layers):
        for head in range(n_heads):
            # Get the hook name for this head
            hook_name = get_act_name("result", layer)
            
            # Get clean activation for this head
            clean_activation = clean_cache[hook_name][:, :, head, :].clone()
            
            # Run with patching
            def head_patch_hook(activation, hook):
                activation[:, :, head, :] = clean_activation
                return activation
            
            patched_logits = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(hook_name, head_patch_hook)],
                return_type="logits",
            )
            
            # Compute patched logit difference
            patched_logit_diff = (
                patched_logits[0, -1, int(correct_token)] - 
                patched_logits[0, -1, int(incorrect_token)]
            ).item()
            
            # Compute recovery
            recovery = patched_logit_diff - corrupted_logit_diff
            normalized_recovery = recovery / (clean_logit_diff - corrupted_logit_diff)
            
            results["heads"][f"L{layer}H{head}"] = {
                "patched_logit_diff": patched_logit_diff,
                "recovery": recovery,
                "normalized_recovery": normalized_recovery,
            }
    
    # Test each MLP layer
    for layer in range(n_layers):
        hook_name = get_act_name("mlp_out", layer)
        
        # Get clean activation
        clean_activation = clean_cache[get_act_name("post", layer)].clone()
        
        def mlp_patch_hook(activation, hook):
            # For MLP, we need to patch the post-activation
            activation[:] = clean_cache[get_act_name("post", layer)]
            return activation
        
        # Actually patch at mlp_out
        clean_mlp_out = clean_cache[get_act_name("post", layer)].clone()
        
        def mlp_out_patch_hook(activation, hook):
            # Calculate what the MLP output should be
            # This is more complex - let's use a simpler approach
            # Just patch the mlp_out directly
            mlp_out_clean = model.blocks[layer].mlp(clean_cache[get_act_name("normalized", layer)])
            activation[:] = mlp_out_clean
            return activation
        
        # Simpler approach: patch at the residual stream after MLP
        try:
            patched_logits = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(hook_name, mlp_out_patch_hook)],
                return_type="logits",
            )
            
            patched_logit_diff = (
                patched_logits[0, -1, int(correct_token)] - 
                patched_logits[0, -1, int(incorrect_token)]
            ).item()
            
            recovery = patched_logit_diff - corrupted_logit_diff
            normalized_recovery = recovery / (clean_logit_diff - corrupted_logit_diff)
            
            results["mlps"][f"L{layer}"] = {
                "patched_logit_diff": patched_logit_diff,
                "recovery": recovery,
                "normalized_recovery": normalized_recovery,
            }
        except Exception as e:
            print(f"Error patching MLP layer {layer}: {e}")
    
    return results


def run_activation_patching_batch(
    model: HookedTransformer,
    examples: List[IOIExample],
    verbose: bool = True,
) -> Dict:
    """Runs patching analysis over a dataset of examples and aggregates results.

    This ensures that the identified circuits are not artifacts of a single
    prompt but are robust across different names and sentence templates.

    Args:
        model: The HookedTransformer to analyze.
        examples: A list of IOIExample objects.
        verbose: If True, displays a progress bar.
    
    Returns:
        An aggregated dictionary containing mean recovery and standard deviations
        for all attention heads and MLPs.
    """
    all_results = []
    
    iterator = tqdm(examples) if verbose else examples
    
    for example in iterator:
        try:
            result = run_activation_patching_analysis(model, example)
            all_results.append(result)
            
            # Clear cache to save memory
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"Error processing example: {e}")
            continue
    
    # Aggregate results
    aggregated = aggregate_patching_results(all_results)
    
    return aggregated


def aggregate_patching_results(results: List[Dict]) -> Dict:
    """
    Aggregate patching results across multiple examples.
    
    Args:
        results: List of results from run_activation_patching_analysis
    
    Returns:
        Aggregated statistics
    """
    if not results:
        return {}
    
    # Get all head keys
    head_keys = list(results[0]["heads"].keys())
    
    aggregated = {
        "heads": {},
        "mlps": {},
        "mean_clean_logit_diff": np.mean([r["clean_logit_diff"] for r in results]),
        "mean_corrupted_logit_diff": np.mean([r["corrupted_logit_diff"] for r in results]),
    }
    
    # Aggregate head results
    for head_key in head_keys:
        recoveries = [r["heads"][head_key]["recovery"] for r in results if head_key in r["heads"]]
        normalized_recoveries = [r["heads"][head_key]["normalized_recovery"] for r in results if head_key in r["heads"]]
        
        aggregated["heads"][head_key] = {
            "mean_recovery": np.mean(recoveries),
            "std_recovery": np.std(recoveries),
            "mean_normalized_recovery": np.mean(normalized_recoveries),
            "std_normalized_recovery": np.std(normalized_recoveries),
        }
    
    # Aggregate MLP results if present
    if results[0].get("mlps"):
        mlp_keys = list(results[0]["mlps"].keys())
        for mlp_key in mlp_keys:
            recoveries = [r["mlps"][mlp_key]["recovery"] for r in results if mlp_key in r["mlps"]]
            normalized_recoveries = [r["mlps"][mlp_key]["normalized_recovery"] for r in results if mlp_key in r["mlps"]]
            
            aggregated["mlps"][mlp_key] = {
                "mean_recovery": np.mean(recoveries),
                "std_recovery": np.std(recoveries),
                "mean_normalized_recovery": np.mean(normalized_recoveries),
                "std_normalized_recovery": np.std(normalized_recoveries),
            }
    
    return aggregated


def get_top_heads(
    aggregated_results: Dict,
    n_top: int = 10,
    by_normalized: bool = True,
) -> List[Tuple[str, float]]:
    """
    Get the top heads by recovery.
    
    Args:
        aggregated_results: Results from aggregate_patching_results
        n_top: Number of top heads to return
        by_normalized: Whether to use normalized recovery
    
    Returns:
        List of (head_name, recovery) tuples
    """
    if not aggregated_results or "heads" not in aggregated_results:
        print("Warning: No heads data found in results")
        return []
    
    heads = aggregated_results["heads"]
    
    if not heads:
        print("Warning: Empty heads data")
        return []
    
    if by_normalized:
        key = "mean_normalized_recovery"
    else:
        key = "mean_recovery"
    
    # Sort by recovery
    sorted_heads = sorted(
        [(name, data[key]) for name, data in heads.items()],
        key=lambda x: x[1],
        reverse=True
    )
    
    return sorted_heads[:n_top]


def save_patching_results(results: Dict, filepath: str):
    """Save patching results to JSON file."""
    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    serializable_results = convert_to_serializable(results)
    
    with open(filepath, "w") as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"Results saved to {filepath}")


def load_patching_results(filepath: str) -> Dict:
    """Load patching results from JSON file."""
    with open(filepath, "r") as f:
        results = json.load(f)
    return results


if __name__ == "__main__":
    print("Testing activation patching module...")
    
    # This would require loading a model, which we'll do in the experiment scripts
    print("Module loaded successfully. Run experiments/gpt2.py for full analysis.")
