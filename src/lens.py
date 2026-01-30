"""
Logit Lens Visualization

The Logit Lens projects hidden states at any layer directly to the vocabulary space,
allowing us to visualize "what the model is thinking" at each layer.

This helps understand how information flows through the network.
"""

import torch
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import List, Dict, Optional, Tuple
import json
import wandb

from transformer_lens import HookedTransformer
from transformer_lens.utils import get_act_name

from src.ioi import IOIExample, get_token_id


def compute_logit_lens(
    model: HookedTransformer,
    prompt: str,
    target_tokens: Optional[List[str]] = None,
) -> Dict:
    """Computes the logit lens by projecting residual streams to vocab space.
    
    This technique allows us to see how the model's prediction evolves 
    at each layer by pretending the processing stops early and is 
    projected through the unembedding matrix (W_U).

    Args:
        model: The HookedTransformer model.
        prompt: The input sentence string.
        target_tokens: Optional list of tokens to track across layers.
    
    Returns:
        A dictionary containing:
        - tokens: List of string tokens.
        - logits_by_layer: Logit tensors for each layer.
        - probs_by_layer: Probability tensors for each layer.
        - n_layers: Number of transformer layers.
    """
    tokens = model.to_tokens(prompt)
    token_strs = model.to_str_tokens(prompt)
    
    n_layers = model.cfg.n_layers
    n_tokens = tokens.shape[1]
    
    # Storage for results
    logits_by_layer = []
    probs_by_layer = []
    
    # Get the unembedding matrix
    W_U = model.W_U  # Shape: [d_model, vocab_size]
    b_U = model.b_U
    
    # Hook function to capture residual stream
    residual_stream = {}
    
    def capture_hook(name):
        def hook_fn(activation, hook):
            residual_stream[name] = activation.detach()
            return activation
        return hook_fn
    
    # Run model and capture residual stream at each layer
    hook_names = [get_act_name("resid_post", layer) for layer in range(n_layers)]
    # Also capture the initial embedding
    hook_names.append("hook_embed")
    
    hooks = [(name, capture_hook(name)) for name in hook_names]
    
    with model.hooks(fwd_hooks=hooks):
        _ = model(tokens)
    
    # Also get final output logits
    final_logits = model(tokens, return_type="logits")
    
    # Compute logit lens for each layer
    # Include embedding layer (layer -1) and final output (layer n_layers)
    all_layers = [-1] + list(range(n_layers)) + [n_layers]
    
    for layer in all_layers:
        if layer == -1:
            # Embedding layer
            residual = residual_stream["hook_embed"]
        elif layer == n_layers:
            # Final output (already computed)
            logits = final_logits[0, :, :]
            probs = torch.softmax(logits, dim=-1)
            logits_by_layer.append(logits.detach().cpu().numpy())
            probs_by_layer.append(probs.detach().cpu().numpy())
            continue
        else:
            # Intermediate layer
            residual = residual_stream[get_act_name("resid_post", layer)]
        
        # Apply layer norm if the model uses it
        if model.cfg.normalization_type == "LN":
            # Apply final layer norm
            residual = model.ln_final(residual)
        
        # Project to vocab space: residual @ W_U + b_U
        logits = torch.matmul(residual, W_U) + b_U
        logits = logits[0, :, :]  # Remove batch dimension
        
        # Compute probabilities
        probs = torch.softmax(logits, dim=-1)
        
        logits_by_layer.append(logits.detach().cpu().numpy())
        probs_by_layer.append(probs.detach().cpu().numpy())
    
    return {
        "tokens": token_strs,
        "token_ids": tokens[0].cpu().numpy().tolist(),
        "logits_by_layer": logits_by_layer,
        "probs_by_layer": probs_by_layer,
        "n_layers": n_layers,
        "n_tokens": n_tokens,
    }


def create_logit_lens_heatmap(
    logit_lens_data: Dict,
    target_tokens: List[str],
    title: str = "Logit Lens Heatmap",
    use_probabilities: bool = True,
) -> go.Figure:
    """
    Create a heatmap showing logit/probability evolution across layers.
    
    Args:
        logit_lens_data: Output from compute_logit_lens
        target_tokens: Tokens to visualize
        title: Plot title
        use_probabilities: If True, show probabilities; else show logits
    
    Returns:
        figure
    """
    tokens = logit_lens_data["tokens"]
    n_layers = logit_lens_data["n_layers"]
    
    # Get data for target tokens
    data_matrix = []
    y_labels = []
    
    # Convert target tokens to IDs
    if use_probabilities:
        data_source = logit_lens_data["probs_by_layer"]
        zmin, zmax = 0, 1
        colorscale = "Viridis"
        colorbar_title = "Probability"
    else:
        data_source = logit_lens_data["logits_by_layer"]
        zmin, zmax = None, None
        colorscale = "RdBu"
        colorbar_title = "Logit"
    
    # Create figure
    fig = go.Figure()
    
    # heatmap
    # Shape: [n_layers+2, n_tokens]
    z_data = np.array(data_source)
    
    fig.add_trace(go.Heatmap(
        z=z_data.max(axis=2),  # Max probability at each (layer, position)
        x=[f"{i}: {t}" for i, t in enumerate(tokens)],
        y=[f"Layer {i-1}" if i > 0 else "Embedding" for i in range(n_layers + 2)],
        colorscale=colorscale,
        zmin=zmin,
        zmax=zmax,
        colorbar=dict(title=colorbar_title),
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Token Index & String (Who the model is predicting)",
        yaxis_title="Processing Layer (Informational depth)",
        width=1200,
        height=600,
        template="plotly_dark",
        annotations=[
            dict(
                text="<b>Interpretation:</b> Bright yellow spots show high confidence at a specific token position/layer.",
                showarrow=False, xref="paper", yref="paper",
                x=0.5, y=1.1, font=dict(size=12, color="white")
            )
        ]
    )
    
    return fig


def create_token_probability_evolution(
    logit_lens_data: Dict,
    target_token: str,
    model: HookedTransformer,
    title: str = "Token Probability Evolution",
) -> go.Figure:
    """
    line plot showing how a specific token's probability evolves across layers.
    
    Args:
        logit_lens_data: Output from compute_logit_lens
        target_token: Token to track
        model: HookedTransformer model (for tokenization)
        title: Plot title
    
    Returns:
        Plotly figure
    """
    tokens = logit_lens_data["tokens"]
    probs_by_layer = logit_lens_data["probs_by_layer"]
    n_layers = logit_lens_data["n_layers"]
    
    # Get token ID
    target_token_id = model.to_single_token(target_token)
    
    # Extract probabilities for this token at each layer and position
    n_tokens = len(tokens)
    n_layers_total = len(probs_by_layer)
    
    # Create data for heatmap
    z_data = np.zeros((n_layers_total, n_tokens))
    
    for layer_idx in range(n_layers_total):
        for pos_idx in range(n_tokens):
            z_data[layer_idx, pos_idx] = probs_by_layer[layer_idx][pos_idx, int(target_token_id)]
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=[f"{i}: {t}" for i, t in enumerate(tokens)],
        y=[f"Layer {i-1}" if i > 0 else "Embedding" for i in range(n_layers_total)],
        colorscale="Viridis",
        zmin=0,
        zmax=1,
        colorbar=dict(title=f"P({target_token})"),
    ))
    
    fig.update_layout(
        title=f"{title}: Token '{target_token}'",
        xaxis_title="Position",
        yaxis_title="Layer",
        width=1200,
        height=600,
    )
    
    return fig


def create_logit_lens_comparison(
    model: HookedTransformer,
    example: IOIExample,
) -> go.Figure:
    """
    Create a comparison of logit lens between clean and corrupted prompts.
    
    Args:
        model: HookedTransformer model
        example: IOIExample
    
    Returns:
        figure
    """
    # Compute logit lens for both prompts
    clean_data = compute_logit_lens(model, example.clean_prompt)
    corrupted_data = compute_logit_lens(model, example.corrupted_prompt)
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            f"Clean: P({example.correct_answer})",
            f"Clean: P({example.incorrect_answer})",
            f"Corrupted: P({example.correct_answer})",
            f"Corrupted: P({example.incorrect_answer})",
        ),
        vertical_spacing=0.15,
    )
    
    # Get token IDs - handle multi-token names
    correct_id = get_token_id(model, example.correct_answer)
    incorrect_id = get_token_id(model, example.incorrect_answer)
    
    # Add traces for each subplot
    datasets = [
        (clean_data, correct_id, 1, 1),
        (clean_data, incorrect_id, 1, 2),
        (corrupted_data, correct_id, 2, 1),
        (corrupted_data, incorrect_id, 2, 2),
    ]
    
    for data, token_id, row, col in datasets:
        probs_by_layer = data["probs_by_layer"]
        tokens = data["tokens"]
        n_layers_total = len(probs_by_layer)
        n_tokens = len(tokens)
        
        z_data = np.zeros((n_layers_total, n_tokens))
        for layer_idx in range(n_layers_total):
            for pos_idx in range(n_tokens):
                z_data[layer_idx, pos_idx] = probs_by_layer[layer_idx][pos_idx, int(token_id)]
        
        fig.add_trace(
            go.Heatmap(
                z=z_data,
                x=[f"{i}" for i in range(n_tokens)],
                y=[f"L{i-1}" for i in range(n_layers_total)],
                colorscale="Viridis",
                zmin=0,
                zmax=1,
                showscale=(col == 2),
            ),
            row=row, col=col
        )
    
    # Add token labels as annotations and descriptive help
    token_labels = " | ".join([f"{i}:{t}" for i, t in enumerate(clean_data["tokens"])])
    fig.update_layout(
        title=f"Logit Lens Comparison: When model decides on '{example.correct_answer}'",
        width=1400,
        height=900,
        xaxis_title="Token Index",
        yaxis_title="Layer (L-1 is Embeddings)",
        template="plotly_dark",
        annotations=[
            dict(
                text=f"Sentence Tokens: {token_labels}",
                showarrow=False, xref="paper", yref="paper",
                x=0.5, y=-0.08, font=dict(size=14)
            ),
            dict(
                text="<b>STUDY HINT:</b> Look for the layer where the last token turns YELLOW. This is where the Name Mover heads contribute most.",
                showarrow=False, xref="paper", yref="paper",
                x=0.5, y=1.05, font=dict(size=12, color="yellow")
            )
        ]
    )
    
    # Update axes for each subplot
    fig.update_xaxes(title_text="Token Pos", row=2, col=1)
    fig.update_xaxes(title_text="Token Pos", row=2, col=2)
    fig.update_yaxes(title_text="Model Layer", row=1, col=1)
    fig.update_yaxes(title_text="Model Layer", row=2, col=1)
    
    return fig


def analyze_information_flow(
    model: HookedTransformer,
    example: IOIExample,
) -> Dict:
    """
    Analyze how information flows through the model for an IOI example.
    
    Returns:
        Dictionary with analysis results
    """
    clean_data = compute_logit_lens(model, example.clean_prompt)
    corrupted_data = compute_logit_lens(model, example.corrupted_prompt)
    
    correct_id = get_token_id(model, example.correct_answer)
    incorrect_id = get_token_id(model, example.incorrect_answer)
    
    # Analyze at final position
    final_pos = clean_data["n_tokens"] - 1
    
    clean_probs_correct = [layer[final_pos, int(correct_id)] for layer in clean_data["probs_by_layer"]]
    clean_probs_incorrect = [layer[final_pos, int(incorrect_id)] for layer in clean_data["probs_by_layer"]]
    
    corrupted_probs_correct = [layer[final_pos, int(correct_id)] for layer in corrupted_data["probs_by_layer"]]
    corrupted_probs_incorrect = [layer[final_pos, int(incorrect_id)] for layer in corrupted_data["probs_by_layer"]]
    
    return {
        "clean_probs_correct": clean_probs_correct,
        "clean_probs_incorrect": clean_probs_incorrect,
        "corrupted_probs_correct": corrupted_probs_correct,
        "corrupted_probs_incorrect": corrupted_probs_incorrect,
        "layers": list(range(-1, clean_data["n_layers"] + 1)),
    }


def save_logit_lens_visualization(
    fig: go.Figure,
    filepath: str,
):
    """Save figure to HTML file and log to W&B."""
    fig.write_html(filepath)
    print(f"Visualization saved to {filepath}")
    
    if wandb.run is not None:
        name = filepath.split("\\")[-1].replace(".html", "")
        wandb.log({f"logit_lens/{name}": wandb.Html(fig.to_html())})


if __name__ == "__main__":
    print("Logit Lens module loaded successfully.")
    print("Run experiments for full visualization.")
