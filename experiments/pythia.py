"""
Test IOI in Pythia-410m

This script tests whether the IOI circuit exists in the Pythia-410m architecture.

"""

import torch
import numpy as np
import json
from pathlib import Path
import sys
import wandb

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformer_lens import HookedTransformer
from transformer_lens.utils import get_act_name
from src.ioi import get_ioi_baseline_prompts, generate_ioi_prompts, get_token_id
from src.patch import (
    run_activation_patching_batch,
    get_top_heads,
    save_patching_results,
    aggregate_patching_results,
)
from src.lens import (
    create_logit_lens_comparison,
    save_logit_lens_visualization,
)
from src.viz import log_plot_to_wandb


def setup_model(dtype=torch.float16):
    """
    Load Pythia-410m model
    """

    print(f"Loading Pythia-410m model with dtype {dtype}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = HookedTransformer.from_pretrained(
        "pythia-410m",
        device=device,
        dtype=dtype,
    )
    
    # Enable attention result caching
    model.cfg.use_attn_result = True
    
    print(f"Model loaded: {model.cfg.model_name}")
    print(f"Parameters: {model.cfg.n_params / 1e6:.1f}M")
    print(f"Layers: {model.cfg.n_layers}")
    print(f"Heads per layer: {model.cfg.n_heads}")
    
    return model


def patch_single_example(model, example):
    """
    Patch a single example
    """

    clean_tokens = model.to_tokens(example.clean_prompt)
    corrupted_tokens = model.to_tokens(example.corrupted_prompt)
    
    clean_logits = model(clean_tokens, return_type="logits")
    corrupted_logits = model(corrupted_tokens, return_type="logits")
    
    correct_id = get_token_id(model, example.correct_answer)
    incorrect_id = get_token_id(model, example.incorrect_answer)
    
    # Compute baseline
    clean_logit_diff = (
        clean_logits[0, -1, int(correct_id)] - clean_logits[0, -1, int(incorrect_id)]
    ).item()
    
    corrupted_logit_diff = (
        corrupted_logits[0, -1, int(correct_id)] - corrupted_logits[0, -1, int(incorrect_id)]
    ).item()
    
    result = {
        "clean_logit_diff": clean_logit_diff,
        "corrupted_logit_diff": corrupted_logit_diff,
        "heads": {},
    }
    
    # Cache clean activations
    _, clean_cache = model.run_with_cache(clean_tokens)
    
    # Only iterate through attention heads
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            hook_name = get_act_name("result", layer)

            
            clean_activation = clean_cache[hook_name][:, :, head, :].clone()
            
            def make_patch_hook(clean_act):
                def patch_hook(activation, hook):
                    activation[:, :, head, :] = clean_act
                    return activation
                return patch_hook
            
            patched_logits = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(hook_name, make_patch_hook(clean_activation))],
                return_type="logits",
            )
            
            patched_logit_diff = (
                patched_logits[0, -1, int(correct_id)] - patched_logits[0, -1, int(incorrect_id)]
            ).item()
            
            recovery = patched_logit_diff - corrupted_logit_diff
            normalized_recovery = recovery / (clean_logit_diff - corrupted_logit_diff + 1e-8)
            
            result["heads"][f"L{layer}H{head}"] = {
                "patched_logit_diff": patched_logit_diff,
                "recovery": recovery,
                "normalized_recovery": normalized_recovery,
            }
            
            # Memory cleanup
            del patched_logits
            
    del clean_cache
    del clean_logits
    del corrupted_logits
    
    return result


def run_activation_patching_experiment(model, n_examples=10):
    """
    Run activation patching on Pythia-410m
    """

    print("\n" + "="*60)
    print("STEP 2: Activation Patching Analysis (Pythia-410m)")
    print("="*60)
    
    # Get examples
    baseline_examples = get_ioi_baseline_prompts()
    random_examples = generate_ioi_prompts(n_prompts=n_examples-5, seed=42)
    all_examples = baseline_examples + random_examples
    
    print(f"\nTesting {len(all_examples)} IOI examples...")
    
    all_results = []
    
    for idx, example in enumerate(all_examples):
        print(f"\nProcessing example {idx+1}/{len(all_examples)}...")
        try:
            result = patch_single_example(model, example)
            all_results.append(result)
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            continue

    if not all_results:
        print("No results collected.")
        return {}

    results = aggregate_patching_results(all_results)
    
    # Save results
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    save_patching_results(results, output_dir / "pythia410m_patching_results.json")
    
    # Print results
    print("\n" + "-"*60)
    print("TOP NAME MOVER HEADS (Pythia-410m):")
    print("-"*60)
    
    top_heads = get_top_heads(results, n_top=15, by_normalized=True)
    for head_name, recovery in top_heads:
        print(f"  {head_name}: {recovery:.4f}")
    
    return results


def compare_with_gpt2(pythia_results):
    """
    Compare Pythia results with GPT-2 results
    """
    
    print("\n" + "="*60)
    print("COMPARISON: GPT-2 Small vs Pythia-410m")
    print("="*60)
    
    gpt2_results_path = Path("results/gpt2_patching_results.json")
    
    if not gpt2_results_path.exists():
        print("\nGPT-2 results not found. Run step1 first.")
        return
    
    with open(gpt2_results_path) as f:
        gpt2_results = json.load(f)
    
    print("\nGPT-2 Small Top Heads:")
    gpt2_top = get_top_heads(gpt2_results, n_top=5, by_normalized=True)
    for head, recovery in gpt2_top:
        print(f"  {head}: {recovery:.4f}")
    
    print("\nPythia-410m Top Heads:")
    pythia_top = get_top_heads(pythia_results, n_top=5, by_normalized=True)
    for head, recovery in pythia_top:
        print(f"  {head}: {recovery:.4f}")


def main():
    # Initialize W&B
    wandb.init(
        project="mech-inter-ioi",
        name="pythia-410m-validation",
        config={
            "model": "pythia-410m",
            "n_examples": 8,
        }
    )
    
    print("="*60)
    print("STEP 2: IOI Circuit in Pythia-410m")
    print("="*60)
    
    model = setup_model(dtype=torch.float16)
    
    try:
        results = run_activation_patching_experiment(model, n_examples=8)
        
        # Log summary metrics to wandb
        wandb.log({
            "mean_clean_logit_diff": results["mean_clean_logit_diff"],
            "mean_corrupted_logit_diff": results["mean_corrupted_logit_diff"],
        })
        
        # Logit lens (on 2 examples)
        print("\nRunning Logit Lens...")
        examples = get_ioi_baseline_prompts()
        output_dir = Path("visualizations")
        output_dir.mkdir(exist_ok=True)
        for idx, example in enumerate(examples[:2]):
            try:
                fig = create_logit_lens_comparison(model, example)
                save_path = output_dir / f"pythia410m_logit_lens_ex{idx+1}.html"
                save_logit_lens_visualization(fig, str(save_path))
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Logit Lens Error: {e}")

        compare_with_gpt2(results)
        
    finally:
        wandb.finish()

    print("\nDone!")


if __name__ == "__main__":
    main()
