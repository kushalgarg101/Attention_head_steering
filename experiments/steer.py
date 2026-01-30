"""
Activation Steering on Pythia-410m

This script implements activation steering to manually flip the prediction of Pythia-410m.
It extracts a steering vector from IOI examples and injects it to control the output.
"""

import torch
import numpy as np
from pathlib import Path
import sys
import wandb

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformer_lens import HookedTransformer
from src.ioi import get_ioi_baseline_prompts, generate_ioi_prompts
from src.steer import (
    extract_steering_vector,
    test_steering_effectiveness,
    create_steering_visualization,
    flip_prediction_example,
    find_optimal_steering_layer,
)
from src.lens import save_logit_lens_visualization
from src.viz import log_plot_to_wandb


def setup_model(dtype=torch.float16):
    """
    Load Pythia-410m model with specified dtype.
    """

    print(f"Loading Pythia-410m model with dtype {dtype}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = HookedTransformer.from_pretrained(
        "pythia-410m",
        device=device,
        dtype=dtype,
    )
    
    print(f"Model loaded: {model.cfg.model_name}")
    print(f"Parameters: {model.cfg.n_params / 1e6:.1f}M")
    
    return model


def demonstrate_steering_single_example(model):
    """
    Demonstrate steering on a single clear example.
    """

    print("\n" + "="*60)
    print("DEMONSTRATION: Flipping a Single Prediction")
    print("="*60)
    
    # Get a clear example
    examples = get_ioi_baseline_prompts()
    example = examples[0]  # John and Mary
    
    print(f"\nExample: {example.clean_prompt}")
    print(f"Correct answer: {example.correct_answer}")
    print(f"We will try to flip to: {example.incorrect_answer}")
    
    # Run steering
    # For Pythia, layers are different than GPT-2.
    result = flip_prediction_example(model, example, layer=None, verbose=True)
    
    return result


def test_steering_across_layers(model):
    """
    Test steering effectiveness at different layers.
    """

    print("\n" + "="*60)
    print("EXPERIMENT: Steering Across All Layers")
    print("="*60)
    
    examples = get_ioi_baseline_prompts()[:3]
    
    print(f"\nTesting {len(examples)} examples across all layers...")
    
    # Search for optimal layer
    best_layer, layer_results = find_optimal_steering_layer(
        model, 
        examples,
        test_scale=2.0
    )
    
    print(f"\nOptimal layer for steering: {best_layer}")
    
    # Sort by flip magnitude
    sorted_layers = sorted(
        layer_results.items(),
        key=lambda x: x[1]["flip_magnitude"],
        reverse=True
    )
    
    print("\nTop 5 Most Effective Layers:")
    for layer, data in sorted_layers[:5]:
        print(f"  Layer {layer}: flip magnitude = {data['flip_magnitude']:.4f}")
    
    return best_layer, layer_results


def comprehensive_steering_analysis(model, best_layer):
    """
    Run comprehensive steering analysis at the optimal layer.
    """

    print("\n" + "="*60)
    print(f"COMPREHENSIVE ANALYSIS: Steering at Layer {best_layer}")
    print("="*60)
    
    # Generate more examples
    examples = get_ioi_baseline_prompts() + generate_ioi_prompts(n_prompts=10, seed=42)
    
    print(f"\nExtracting steering vector from {len(examples)} examples...")
    
    steering_vector = extract_steering_vector(model, examples, best_layer)
    
    print(f"Steering vector norm: {steering_vector.norm().item():.4f}")
    
    # Test at different scales
    print("\nTesting steering at different scales...")
    scales = np.linspace(-5, 5, 21).tolist()
    
    steering_results = test_steering_effectiveness(
        model,
        examples,
        steering_vector,
        best_layer,
        scales=scales
    )
    
    # Print results
    print("\n" + "-"*60)
    print("Steering Results (Avg):")
    print("-"*60)
    print(f"{'Scale':>8} | {'Logit Diff':>12} | {'P(Correct)':>12} | {'P(Incorrect)':>14}")
    print("-"*60)
    
    for i, scale in enumerate(steering_results["scales"]):

        if i % 2 == 0:
            logit_diff = steering_results["logit_diffs"][i]
            correct_prob = steering_results["correct_probs"][i]
            incorrect_prob = steering_results["incorrect_probs"][i]
            print(f"{scale:>8.2f} | {logit_diff:>12.4f} | {correct_prob:>12.4f} | {incorrect_prob:>14.4f}")
    
    return steering_results


def visualize_steering_results(steering_results, model_name="pythia410m"):
    """
    Create visualization of steering results.
    """

    print("\n" + "="*60)
    print("CREATING VISUALIZATIONS")
    print("="*60)
    
    output_dir = Path("visualizations")
    output_dir.mkdir(exist_ok=True)
    
    fig = create_steering_visualization(
        steering_results,
        title=f"Activation Steering: {model_name.upper()}"
    )
    
    save_path = output_dir / f"{model_name}_steering_results.html"
    save_logit_lens_visualization(fig, str(save_path))
    log_plot_to_wandb(fig, "steering/results_sweep")
    
    print(f"Visualization saved to {save_path}")


def main():
    # Initialize W&B
    wandb.init(
        project="mech-inter-ioi",
        name="pythia-410m-steering",
        config={
            "model": "pythia-410m",
            "task": "activation-steering",
        }
    )
    
    print("="*60)
    print("STEP 3: Activation Steering on Pythia-410m")
    print("="*60)
    
    model = setup_model(dtype=torch.float16)
    
    try:
        # Demonstrate on single example
        demonstrate_steering_single_example(model)
        
        # Find best layer
        best_layer, layer_results = test_steering_across_layers(model)
        
        # Comprehensive analysis
        steering_results = comprehensive_steering_analysis(model, best_layer)
        
        # Visualize
        visualize_steering_results(steering_results, "pythia410m")
        
        print("\n" + "="*60)
        print("STEP 3 COMPLETE!")
        
    finally:
        wandb.finish()
    
    print("\nDone!")


if __name__ == "__main__":
    main()
