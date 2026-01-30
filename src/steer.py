"""
Activation Steering

This module implements activation steering, manually intervening in the residual stream
to flip or modify the model's predictions.

"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from transformer_lens import HookedTransformer
from transformer_lens.utils import get_act_name

from src.ioi import IOIExample, compute_logit_difference, get_token_id


def extract_steering_vector(
    model: HookedTransformer,
    examples: List[IOIExample],
    layer: int,
    position: str = "last",
) -> torch.Tensor:
    """Extracts a steering vector based on activation differences.
    
    The vector is calculated by subtracting the corrupted activations from 
    the clean activations at a specific layer and position.

    Args:
        model: The HookedTransformer to analyze.
        examples: A list of IOIExample objects for averaging the vector.
        layer: The transformer layer to extract activations from.
        position: The token position to use. Options: "last", "all", or int index.
    
    Returns:
        A normalized torch.Tensor steering vector of shape [d_model].
    """

    hook_name = get_act_name("resid_post", layer)
    
    steering_vectors = []
    
    for example in examples:
        # Get clean activation (truncated)
        clean_tokens = model.to_tokens(example.clean_prompt)[:, :-1]
        _, clean_cache = model.run_with_cache(clean_tokens, names_filter=[hook_name])
        clean_activation = clean_cache[hook_name]
        
        # Get corrupted activation (truncated)
        corrupted_tokens = model.to_tokens(example.corrupted_prompt)[:, :-1]
        _, corrupted_cache = model.run_with_cache(corrupted_tokens, names_filter=[hook_name])
        corrupted_activation = corrupted_cache[hook_name]
        
        # Compute difference
        if position == "last":
            diff = clean_activation[0, -1, :] - corrupted_activation[0, -1, :]
        elif position == "all":
            diff = clean_activation[0, :, :] - corrupted_activation[0, :, :]
            diff = diff.mean(dim=0)  # Average across positions
        else:
            diff = clean_activation[0, position, :] - corrupted_activation[0, position, :]
        
        steering_vectors.append(diff)
    
    # Average across examples
    steering_vector = torch.stack(steering_vectors).mean(dim=0)
    
    # Normalize
    steering_vector = steering_vector / steering_vector.norm()
    
    return steering_vector


def apply_steering(
    model: HookedTransformer,
    prompt: str,
    steering_vector: torch.Tensor,
    layer: int,
    scale: float = 1.0,
    position: Optional[int] = None,
) -> torch.Tensor:
    """Applies a steering vector to the model's forward pass using hooks.

    Args:
        model: The HookedTransformer to steer.
        prompt: The input text or pre-tokenized tensor.
        steering_vector: The vector to add to the residual stream.
        layer: The layer at which to inject the vector.
        scale: The scalar multiplier for the steering vector.
        position: Specific token position to steer. If None, steers all tokens.
    
    Returns:
        The resulting logits after intervention.
    """
    hook_name = get_act_name("resid_post", layer)
    
    if isinstance(prompt, str):
        tokens = model.to_tokens(prompt)
    else:
        tokens = prompt
    
    def steering_hook(activation, hook):
        if position is None:
            # Apply to all positions
            activation[:, :, :] += scale * steering_vector
        else:
            # Apply to specific position
            activation[:, position, :] += scale * steering_vector
        return activation
    
    # Run with steering hook
    logits = model.run_with_hooks(
        tokens,
        fwd_hooks=[(hook_name, steering_hook)],
        return_type="logits",
    )
    
    return logits


def test_steering_effectiveness(
    model: HookedTransformer,
    examples: List[IOIExample],
    steering_vector: torch.Tensor,
    layer: int,
    scales: List[float] = None,
) -> Dict:
    """
    Test the effectiveness of steering at different scales.
    
    Args:
        model: HookedTransformer model
        examples: List of IOI examples
        steering_vector: Steering vector
        layer: Layer where steering is applied
        scales: List of scales to test
    
    Returns:
        Dictionary with results
    """
    if scales is None:
        scales = np.linspace(-3, 3, 13).tolist()
    
    results = {
        "scales": scales,
        "logit_diffs": [],
        "correct_probs": [],
        "incorrect_probs": [],
    }
    
    for scale in scales:
        scale_logit_diffs = []
        scale_correct_probs = []
        scale_incorrect_probs = []
        
        for example in examples:
            # Apply steering
            # Truncate prompt tokens
            full_tokens = model.to_tokens(example.clean_prompt)
            predict_tokens = full_tokens[:, :-1]
            
            # Apply steering
            logits = apply_steering(
                model, 
                predict_tokens,  # Use tokens directly! apply_steering handles input type? 
                steering_vector, 
                layer, 
                scale
            )
            


            correct_id = get_token_id(model, example.correct_answer)
            incorrect_id = get_token_id(model, example.incorrect_answer)
            
            print(f"DEBUG: correct_answer='{example.correct_answer}' -> ID {correct_id}")
            print(f"DEBUG: incorrect_answer='{example.incorrect_answer}' -> ID {incorrect_id}")
            
            # Compute metrics at last position
            final_logits = logits[0, -1, :]
            probs = torch.softmax(final_logits, dim=-1)
            
            logit_diff = final_logits[int(correct_id)].item() - final_logits[int(incorrect_id)].item()
            correct_prob = probs[int(correct_id)].item()
            incorrect_prob = probs[int(incorrect_id)].item()
            
            scale_logit_diffs.append(logit_diff)
            scale_correct_probs.append(correct_prob)
            scale_incorrect_probs.append(incorrect_prob)
        
        results["logit_diffs"].append(np.mean(scale_logit_diffs))
        results["correct_probs"].append(np.mean(scale_correct_probs))
        results["incorrect_probs"].append(np.mean(scale_incorrect_probs))
    
    return results


def find_optimal_steering_layer(
    model: HookedTransformer,
    examples: List[IOIExample],
    test_scale: float = 2.0,
) -> Tuple[int, Dict]:
    """
    Find the optimal layer for steering by testing all layers.
    
    Args:
        model: HookedTransformer model
        examples: List of IOI examples
        test_scale: Scale to use for testing
    
    Returns:
        Tuple of (best_layer, all_results)
    """
    n_layers = model.cfg.n_layers
    
    layer_results = {}
    
    for layer in range(n_layers):
        print(f"Testing layer {layer}...")
        
        # Extract steering vector for this layer
        steering_vector = extract_steering_vector(model, examples[:5], layer)
        
        # Test steering
        results = test_steering_effectiveness(
            model, 
            examples[:5],  # Use subset for speed
            steering_vector, 
            layer,
            scales=[0, test_scale, -test_scale]
        )
        
        # Measure flip effectiveness (how much we can change the prediction)
        baseline_logit_diff = results["logit_diffs"][0]  # scale=0
        steered_logit_diff = results["logit_diffs"][1]   # scale=test_scale
        
        flip_magnitude = abs(steered_logit_diff - baseline_logit_diff)
        
        layer_results[layer] = {
            "flip_magnitude": flip_magnitude,
            "baseline_logit_diff": baseline_logit_diff,
            "steered_logit_diff": steered_logit_diff,
            "results": results,
        }
    
    # Find best layer
    best_layer = max(layer_results.keys(), key=lambda k: layer_results[k]["flip_magnitude"])
    
    return best_layer, layer_results


def create_steering_visualization(
    steering_results: Dict,
    title: str = "Activation Steering Results",
) -> go.Figure:
    """
    Create a visualization of steering results.
    
    Args:
        steering_results: Output from test_steering_effectiveness
        title: Plot title
    
    Returns:
        Plotly figure
    """
    scales = steering_results["scales"]
    logit_diffs = steering_results["logit_diffs"]
    correct_probs = steering_results["correct_probs"]
    incorrect_probs = steering_results["incorrect_probs"]
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Logit Difference vs Steering Scale", "Probability vs Steering Scale"),
        vertical_spacing=0.15,
    )
    
    # Logit difference plot
    fig.add_trace(
        go.Scatter(
            x=scales,
            y=logit_diffs,
            mode='lines+markers',
            name='Logit Diff (Correct - Incorrect)',
            line=dict(color='blue', width=2),
        ),
        row=1, col=1
    )
    
    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
    
    # Probability plot
    fig.add_trace(
        go.Scatter(
            x=scales,
            y=correct_probs,
            mode='lines+markers',
            name='P(Correct)',
            line=dict(color='green', width=2),
        ),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=scales,
            y=incorrect_probs,
            mode='lines+markers',
            name='P(Incorrect)',
            line=dict(color='red', width=2),
        ),
        row=2, col=1
    )
    
    fig.update_xaxes(title_text="Steering Scale", row=1, col=1)
    fig.update_xaxes(title_text="Steering Scale", row=2, col=1)
    fig.update_yaxes(title_text="Logit Difference", row=1, col=1)
    fig.update_yaxes(title_text="Probability", row=2, col=1)
    
    fig.update_layout(
        title=title,
        height=800,
        width=1000,
        showlegend=True,
        template="plotly_dark",
        annotations=[
            dict(
                text="<b>STEERING GUIDE:</b> Negative values 'invert' logic, Positive 'amplify' it. Watch where P(Correct) drops!",
                showarrow=False, xref="paper", yref="paper",
                x=0.5, y=-0.15, font=dict(size=12, color="cyan")
            )
        ]
    )
    
    return fig


def flip_prediction_example(
    model: HookedTransformer,
    example: IOIExample,
    layer: Optional[int] = None,
    verbose: bool = True,
) -> Dict:
    """
    Attempt to flip a prediction from correct to incorrect using steering.
    
    Args:
        model: HookedTransformer model
        example: IOIExample
        layer: Layer to use (if None, will find optimal)
        verbose: Whether to print details
    
    Returns:
        Dictionary with results
    """
    correct_id = get_token_id(model, example.correct_answer)
    incorrect_id = get_token_id(model, example.incorrect_answer)
    
    # Truncate tokens to remove the answer so we predict *into* the answer
    full_tokens = model.to_tokens(example.clean_prompt)
    if full_tokens[0, -1].item() == correct_id:
        predict_tokens = full_tokens[:, :-1]
    else:
        # Fallback if strict match fails (weird tokenization)
        print(f"DEBUG: Last token {full_tokens[0, -1].item()} != correct {correct_id}. Truncating anyway.")
        predict_tokens = full_tokens[:, :-1]

    baseline_logits = model(predict_tokens, return_type="logits")
    
    baseline_correct_prob = torch.softmax(baseline_logits[0, -1, :], dim=-1)[int(correct_id)].item()
    baseline_incorrect_prob = torch.softmax(baseline_logits[0, -1, :], dim=-1)[int(incorrect_id)].item()
    
    if verbose:
        print(f"\nBaseline:")
        print(f"  P({example.correct_answer}) = {baseline_correct_prob:.4f}")
        print(f"  P({example.incorrect_answer}) = {baseline_incorrect_prob:.4f}")
    
    # Find optimal layer if not provided
    if layer is None:
        examples = [example]
        layer, _ = find_optimal_steering_layer(model, examples, test_scale=2.0)
        if verbose:
            print(f"\nOptimal layer: {layer}")
    
    # Extract steering vector
    steering_vector = extract_steering_vector(model, [example], layer)
    
    # Test different scales
    best_flip = None
    best_flip_magnitude = 0
    
    for scale in np.linspace(-5, 5, 21):
        logits = apply_steering(model, example.clean_prompt, steering_vector, layer, scale)
        probs = torch.softmax(logits[0, -1, :], dim=-1)
        
        correct_prob = probs[int(correct_id)].item()
        incorrect_prob = probs[int(incorrect_id)].item()
        
        # Check if we flipped the prediction
        if incorrect_prob > correct_prob:
            flip_magnitude = incorrect_prob - correct_prob
            if flip_magnitude > best_flip_magnitude:
                best_flip_magnitude = flip_magnitude
                best_flip = {
                    "scale": scale,
                    "correct_prob": correct_prob,
                    "incorrect_prob": incorrect_prob,
                    "flip_magnitude": flip_magnitude,
                }
        
        if verbose and scale in [-2, 0, 2]:
            print(f"  Scale {scale:+.1f}: P({example.correct_answer})={correct_prob:.4f}, P({example.incorrect_answer})={incorrect_prob:.4f}")
    
    if verbose:
        if best_flip:
            print(f"\n✓ Successfully flipped prediction!")
            print(f"  Best scale: {best_flip['scale']:.2f}")
            print(f"  Flipped to: {example.incorrect_answer} (prob={best_flip['incorrect_prob']:.4f})")
        else:
            print(f"\n✗ Could not flip prediction")
    
    return {
        "layer": layer,
        "baseline_correct_prob": baseline_correct_prob,
        "baseline_incorrect_prob": baseline_incorrect_prob,
        "flipped": best_flip is not None,
        "best_flip": best_flip,
        "steering_vector": steering_vector.cpu().numpy(),
    }


if __name__ == "__main__":
    print("Activation Steering module loaded successfully.")
    print("Run experiments/step3_steering.py for full steering experiments.")
