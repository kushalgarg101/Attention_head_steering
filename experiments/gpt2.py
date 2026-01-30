"""GPT-2 Small IOI Reproduction.

This script identifies the causal attention heads responsible for the 
Indirect Object Identification (IOI) task in GPT-2 Small using 
activation patching and logit lens analysis.

Key components targeted:
- Heads responsible for IOI task
- S-Inhibition Heads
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
    get_top_heads,
    save_patching_results,
)
from src.lens import (
    compute_logit_lens,
    create_token_probability_evolution,
    create_logit_lens_comparison,
    save_logit_lens_visualization,
)
from src.viz import (
    create_attention_pattern_heatmap,
    create_head_importance_barchart,
    create_token_annotation_chart,
    create_patching_recovery_heatmap,
    create_comprehensive_dashboard,
    log_plot_to_wandb,
)


def setup_model(dtype=torch.float16):
    """
    Load GPT-2 Small model
    """

    print(f"Loading GPT-2 Small model with dtype {dtype}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = HookedTransformer.from_pretrained(
        "gpt2-small",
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


def run_activation_patching_experiment(model, n_examples=20):
    """
    Run activation patching to identify IOI circuit heads
    """
    
    print("\n" + "="*60)
    print("STEP 1: Activation Patching Analysis")
    print("="*60)
    
    # Get baseline prompts
    baseline_examples = get_ioi_baseline_prompts()
    
    # Generate additional random prompts
    random_examples = generate_ioi_prompts(n_prompts=n_examples-5, seed=42)
    
    all_examples = baseline_examples + random_examples
    
    print(f"\nTesting {len(all_examples)} IOI examples...")
    
    # Run activation patching
    results = run_activation_patching_simplified(model, all_examples)
    
    # Save results
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    
    save_patching_results(results, output_dir / "gpt2_patching_results.json")
    
    # Print top heads
    print("\n" + "-"*60)
    print("TOP NAME MOVER HEADS (Positive Recovery):")
    print("-"*60)
    
    top_heads = get_top_heads(results, n_top=15, by_normalized=True)
    for head_name, recovery in top_heads:
        layer = int(head_name.split("H")[0][1:])
        head = int(head_name.split("H")[1])
        print(f"  {head_name}: {recovery:.4f}")
    
    # Identify heads that suppress wrong answer
    print("\n" + "-"*60)
    print("NEGATIVE NAME MOVER HEADS (Negative Recovery):")
    print("-"*60)
    
    all_heads = [(name, data["mean_normalized_recovery"]) 
                 for name, data in results["heads"].items()]
    negative_heads = sorted(all_heads, key=lambda x: x[1])[:10]
    
    for head_name, recovery in negative_heads:
        print(f"  {head_name}: {recovery:.4f}")
    
    return results


def run_activation_patching(model, examples):
    """
    activation patching
    """

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    
    all_results = []
    
    for idx, example in enumerate(examples):
        print(f"\nProcessing example {idx+1}/{len(examples)}...")
        print(f"  Clean: {example.clean_prompt[:60]}...")
        
        try:
            result = patch_single_example(model, example)
            all_results.append(result)
            
            # Clear cache
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not all_results:
        print("Warning: No results were successfully computed!")
        return {"heads": {}, "mean_clean_logit_diff": 0, "mean_corrupted_logit_diff": 0}
    
    # Aggregate results
    from src.patch import aggregate_patching_results
    aggregated = aggregate_patching_results(all_results)
    
    return aggregated


def patch_single_example(model, example):
    """
    Patch a single example
    """
    
    # Get tokens
    clean_tokens = model.to_tokens(example.clean_prompt)
    corrupted_tokens = model.to_tokens(example.corrupted_prompt)
    
    # Get logits
    clean_logits = model(clean_tokens, return_type="logits")
    corrupted_logits = model(corrupted_tokens, return_type="logits")
    
    # Get token IDs - handle multi-token names
    correct_id = get_token_id(model, example.correct_answer)
    incorrect_id = get_token_id(model, example.incorrect_answer)
    
    # Compute baseline logit differences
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
    
    # Test each head
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            hook_name = get_act_name("result", layer)
            
            # Get clean activation for this head
            clean_activation = clean_cache[hook_name][:, :, head, :].clone()
            
            # Create patch hook
            def make_patch_hook(clean_act):
                def patch_hook(activation, hook):
                    activation[:, :, head, :] = clean_act
                    return activation
                return patch_hook
            
            # Run with patching
            patched_logits = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(hook_name, make_patch_hook(clean_activation))],
                return_type="logits",
            )
            
            # Compute recovery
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
    
    return result


def run_logit_lens_experiment(model, patching_results):
    """
    logit lens visualization
    """
    print("\n" + "="*60)
    print("STEP 2: Enhanced Visualizations")
    print("="*60)
    
    # Get baseline examples
    examples = get_ioi_baseline_prompts()
    
    output_dir = Path("visualizations")
    output_dir.mkdir(exist_ok=True)
    
    for idx, example in enumerate(examples[:2]):  # First 2 examples
        print(f"\nProcessing example {idx+1}: {example.clean_prompt[:50]}...")
        
        try:
            # 1. Token annotation chart
            print("  Creating token annotation chart...")
            fig_tokens = create_token_annotation_chart(model, example)
            fig_tokens.write_html(str(output_dir / f"gpt2_tokens_ex{idx+1}.html"))
            log_plot_to_wandb(fig_tokens, f"tokens/tokens_ex{idx+1}")
            
            # 2. Logit lens comparison
            print("  Creating logit lens comparison...")
            fig = create_logit_lens_comparison(model, example)
            save_path = output_dir / f"gpt2_logit_lens_ex{idx+1}.html"
            save_logit_lens_visualization(fig, str(save_path))
            log_plot_to_wandb(fig, f"logit_lens/comparison_ex{idx+1}")
            
            # 3. Token probability evolution
            print("  Creating token probability evolution...")
            logit_data = compute_logit_lens(model, example.clean_prompt)
            fig2 = create_token_probability_evolution(
                logit_data, 
                example.correct_answer, 
                model,
                title=f"Example {idx+1}: Correct Answer"
            )
            save_path2 = output_dir / f"gpt2_token_evolution_ex{idx+1}.html"
            save_logit_lens_visualization(fig2, str(save_path2))
            log_plot_to_wandb(fig2, f"logit_lens/evolution_ex{idx+1}")
            
            # 4. Attention pattern for top head
            if patching_results and "heads" in patching_results:
                head_scores = {name: data["mean_normalized_recovery"] 
                              for name, data in patching_results["heads"].items()}
                top_head = max(head_scores.items(), key=lambda x: x[1])
                head_name = top_head[0]
                layer = int(head_name.split("H")[0][1:])
                head = int(head_name.split("H")[1])
                
                print(f"  Creating attention pattern for {head_name}...")
                fig_attn = create_attention_pattern_heatmap(
                    model, example, layer, head,
                    title=f"Attention Pattern: {head_name} (Top Name Mover)"
                )
                fig_attn.write_html(str(output_dir / f"gpt2_attention_{head_name}_ex{idx+1}.html"))
                log_plot_to_wandb(fig_attn, f"attention/pattern_{head_name}_ex{idx+1}")
            
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 5. Head importance bar chart
    print("\nCreating head importance chart...")
    try:
        if patching_results and "heads" in patching_results:
            head_scores = {name: data["mean_normalized_recovery"] 
                          for name, data in patching_results["heads"].items()}
            fig_importance = create_head_importance_barchart(
                head_scores, 
                title="IOI Head Importance (GPT-2 Small)",
                top_n=20
            )
            fig_importance.write_html(str(output_dir / "gpt2_head_importance.html"))
            log_plot_to_wandb(fig_importance, "patching/head_importance")
    except Exception as e:
        print(f"  Error creating importance chart: {e}")
    
    # 6. Patching recovery heatmap
    print("Creating patching recovery heatmap...")
    try:
        if patching_results:
            fig_recovery = create_patching_recovery_heatmap(
                patching_results,
                title="Activation Patching Recovery (GPT-2 Small)"
            )
            fig_recovery.write_html(str(output_dir / "gpt2_patching_recovery.html"))
            log_plot_to_wandb(fig_recovery, "patching/recovery_heatmap")
    except Exception as e:
        print(f"  Error creating recovery heatmap: {e}")
    
    print(f"\nVisualizations saved to {output_dir}/")
    print("\nGenerated files:")
    print("  - gpt2_tokens_ex*.html: Token-level analysis with annotations")
    print("  - gpt2_logit_lens_ex*.html: Logit lens heatmaps")
    print("  - gpt2_token_evolution_ex*.html: Token probability evolution")
    print("  - gpt2_attention_*.html: Attention pattern heatmaps")
    print("  - gpt2_head_importance.html: Head importance bar chart")
    print("  - gpt2_patching_recovery.html: Patching recovery heatmap")


def verify_ioi_circuit(results):

    print("\n" + "="*60)
    print("VERIFICATION: Expected IOI Circuit Heads")
    print("="*60)
    
    # Expected name mover heads from the paper
    expected_name_movers = ["L9H6", "L9H9", "L10H0"]
    expected_negative = ["L10H7", "L11H0", "L11H10"]
    
    print("\nExpected Name Mover Heads:", expected_name_movers)
    print("Expected Negative Name Movers:", expected_negative)
    
    print("\nActual Top Heads Found:")
    top_heads = get_top_heads(results, n_top=10, by_normalized=True)
    for head_name, recovery in top_heads:
        marker = " ✓" if head_name in expected_name_movers else ""
        print(f"  {head_name}: {recovery:.4f}{marker}")
    
    # Check if expected heads are in top results
    found_name_movers = [h for h, _ in top_heads if h in expected_name_movers]
    print(f"\nFound {len(found_name_movers)}/{len(expected_name_movers)} expected name movers in top 10")
    
    if len(found_name_movers) >= 2:
        print("✓ IOI circuit successfully identified!")
    else:
        print("⚠ Some expected heads not found - may need more examples or different prompts")


def main():
    # Initialize W&B
    wandb.init(
        project="mech-inter-ioi",
        name="gpt2-small-reproduction",
        config={
            "model": "gpt2-small",
            "n_examples": 15,
        }
    )
    
    print("="*60)
    print("STEP 1: IOI Circuit Discovery on GPT-2 Small")
    print("="*60)
    print("\nThis experiment reproduces the IOI paper findings by:")
    print("1. Running activation patching to identify name-moving heads")
    print("2. Creating Logit Lens visualizations")
    print("3. Verifying the expected circuit components")
    
    # Setup
    model = setup_model(dtype=torch.float16)
    
    # Run experiments
    try:
        # Activation patching
        patching_results = run_activation_patching_experiment(model, n_examples=15)
        
        # Log summary metrics to wandb
        wandb.log({
            "mean_clean_logit_diff": patching_results["mean_clean_logit_diff"],
            "mean_corrupted_logit_diff": patching_results["mean_corrupted_logit_diff"],
        })
        
        # Verification
        verify_ioi_circuit(patching_results)
        
        # Logit lens
        run_logit_lens_experiment(model, patching_results)
        
        print("\n" + "="*60)
        print("STEP 1 COMPLETE!")
        print("="*60)
        print("\nResults saved to:")
        print("  - results/gpt2_patching_results.json")
        print("  - visualizations/gpt2_logit_lens_*.html")
        
    except Exception as e:
        print(f"\nError during experiment: {e}")
        import traceback
        traceback.print_exc()
    finally:
        wandb.finish()
    
    print("\nDone!")


if __name__ == "__main__":
    main()
