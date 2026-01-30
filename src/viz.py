"""
Visualizations for IOI Circuit Analysis

- Attention pattern heatmaps
- Circuit diagram visualizations
- head importance charts
- Token-level analysis with annotations
"""

import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from typing import Dict, List, Optional, Tuple
import json
import wandb

from transformer_lens import HookedTransformer
from transformer_lens.utils import get_act_name

from src.ioi import IOIExample


def create_attention_pattern_heatmap(
    model: HookedTransformer,
    example: IOIExample,
    layer: int,
    head: int,
    title: Optional[str] = None,
) -> go.Figure:
    """Generates an interactive heatmap of attention patterns for a specific head.
    
    This visualizes which 'Key' tokens a 'Query' token is attending to, 
    highlighting the flow of information in the IOI circuit.

    Args:
        model: The HookedTransformer model.
        example: The IOIExample used to generate the prompt and labels.
        layer: The layer index to visualize.
        head: The attention head index within the layer.
        title: Optional custom title for the plot.
    
    Returns:
        A Figure containing the attention heatmap.
    """
    tokens = model.to_tokens(example.clean_prompt)
    token_strs = model.to_str_tokens(example.clean_prompt)
    
    # Get attention pattern
    _, cache = model.run_with_cache(tokens)
    
    hook_name = get_act_name("pattern", layer)
    attention_pattern = cache[hook_name][0, head, :, :].cpu().numpy()
    
    # Create labels
    labels = [f"{i}:{t}" for i, t in enumerate(token_strs)]
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=attention_pattern,
        x=labels,
        y=labels,
        colorscale="Blues",
        zmin=0,
        zmax=1,
        colorbar=dict(title="Attention Weight"),
        hovertemplate="From: %{y}<br>To: %{x}<br>Weight: %{z:.4f}<extra></extra>",
    ))
    
    if title is None:
        title = f"Attention Pattern: Layer {layer}, Head {head}"
    
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=16),
        ),
        xaxis=dict(
            title="Key (Attended To)",
            tickangle=45,
            tickfont=dict(size=10),
        ),
        yaxis=dict(
            title="Query (Attending From)",
            tickfont=dict(size=10),
            autorange="reversed",
        ),
        width=900,
        height=800,
        template="plotly_white",
    )
    
    # Add annotations for important positions
    # Find "to" position and name positions
    to_positions = [i for i, t in enumerate(token_strs) if "to" in str(t).lower()]
    name_positions = []
    for i, t in enumerate(token_strs):
        if example.subject_name in t or example.object_name in t:
            name_positions.append(i)
    
    # Add shapes to highlight important areas
    shapes = []
    for pos in to_positions:
        shapes.append(dict(
            type="rect",
            x0=pos-0.5, x1=pos+0.5,
            y0=-0.5, y1=len(token_strs)-0.5,
            line=dict(color="red", width=2),
            fillcolor="rgba(255,0,0,0.1)",
        ))
    
    fig.update_layout(
        shapes=shapes,
        xaxis_title="Tokens Being Attended To (Keys) - Vertical lines on names show focus",
        yaxis_title="Tokens Attending (Queries)",
        template="plotly_dark"
    )
    
    return fig


def create_circuit_diagram(
    model: HookedTransformer,
    example: IOIExample,
    important_heads: List[Tuple[int, int, float]],
) -> go.Figure:
    """
    Create a circuit diagram showing the flow of information.
    
    Args:
        model: HookedTransformer model
        example: IOIExample
        important_heads: List of (layer, head, importance_score) tuples
    
    Returns:
        Plotly figure with circuit diagram
    """
    n_layers = model.cfg.n_layers
    
    # Create node positions
    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []
    
    # Add layer labels
    for layer in range(n_layers):
        for head in range(model.cfg.n_heads):
            node_x.append(head)
            node_y.append(layer)
            
            # Check if this head is in important heads
            importance = 0
            for l, h, imp in important_heads:
                if l == layer and h == head:
                    importance = imp
                    break
            
            node_text.append(f"L{layer}H{head}")
            node_color.append(importance)
            node_size.append(20 + importance * 30)
    
    # Create figure
    fig = go.Figure()
    
    # Add nodes
    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        marker=dict(
            size=node_size,
            color=node_color,
            colorscale="RdYlGn",
            colorbar=dict(title="Importance"),
            showscale=True,
            line=dict(width=1, color="black"),
        ),
        text=node_text,
        textposition="middle center",
        textfont=dict(size=8),
        hovertemplate="%{text}<br>Importance: %{marker.color:.4f}<extra></extra>",
    ))
    
    # Add layer labels
    for layer in range(n_layers):
        fig.add_annotation(
            x=-1,
            y=layer,
            text=f"Layer {layer}",
            showarrow=False,
            font=dict(size=12, color="gray"),
        )
    
    fig.update_layout(
        title=dict(
            text=f"IOI Circuit Diagram<br><sub>{example.clean_prompt[:60]}...</sub>",
            font=dict(size=16),
        ),
        xaxis=dict(
            title="Head",
            tickmode="linear",
            tick0=0,
            dtick=1,
            range=[-2, model.cfg.n_heads],
        ),
        yaxis=dict(
            title="Layer",
            tickmode="linear",
            tick0=0,
            dtick=1,
            autorange="reversed",
        ),
        width=1000,
        height=800,
        template="plotly_white",
        showlegend=False,
    )
    
    return fig


def create_head_importance_barchart(
    head_scores: Dict[str, float],
    title: str = "Head Importance for IOI Task",
    top_n: int = 20,
) -> go.Figure:
    """
    Create a bar chart showing head importance scores.
    
    Args:
        head_scores: Dictionary mapping head names to scores
        title: Chart title
        top_n: Number of top heads to show
    
    Returns:
        Plotly figure
    """
    # Sort by absolute importance
    sorted_heads = sorted(
        head_scores.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:top_n]
    
    names = [h[0] for h in sorted_heads]
    scores = [h[1] for h in sorted_heads]
    colors = ["green" if s > 0 else "red" for s in scores]
    
    fig = go.Figure(data=go.Bar(
        x=names,
        y=scores,
        marker_color=colors,
        text=[f"{s:.3f}" for s in scores],
        textposition="outside",
        hovertemplate="%{x}<br>Score: %{y:.4f}<extra></extra>",
    ))
    
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=16),
        ),
        xaxis=dict(
            title="Head",
            tickangle=45,
        ),
        yaxis=dict(
            title="Importance Score",
            zeroline=True,
            zerolinewidth=2,
            zerolinecolor="black",
        ),
        width=1000,
        height=600,
        template="plotly_white",
        showlegend=False,
    )
    
    # Add annotation explaining colors
    fig.add_annotation(
        x=0.02,
        y=0.98,
        xref="paper",
        yref="paper",
        text="<b>GUIDE:</b> Green = 'Name Movers' (Important) | Red = 'S-Inhibitors' (Negative Creators)",
        showarrow=False,
        font=dict(size=12, color="white"),
        bgcolor="rgba(0,0,0,0.5)",
        bordercolor="gray",
        borderwidth=1,
        align="left",
    )
    
    return fig


def create_token_annotation_chart(
    model: HookedTransformer,
    example: IOIExample,
) -> go.Figure:
    """
    Create a chart showing token-level annotations for the IOI prompt.
    
    Args:
        model: HookedTransformer model
        example: IOIExample
    
    Returns:
        Plotly figure
    """
    tokens = model.to_str_tokens(example.clean_prompt)
    
    # Create annotations for each token
    annotations = []
    colors = []
    
    for i, token in enumerate(tokens):
        token_clean = str(token).strip()
        
        if example.subject_name in token_clean:
            annotations.append(f"Subject ({example.subject_name})")
            colors.append("#FF6B6B")  # Red
        elif example.object_name in token_clean:
            annotations.append(f"Object ({example.object_name})")
            colors.append("#4ECDC4")  # Teal
        elif "to" in token_clean.lower():
            annotations.append("Preposition 'to'")
            colors.append("#FFE66D")  # Yellow
        elif any(verb in token_clean.lower() for verb in ["gave", "giv", "handed", "sent"]):
            annotations.append("Verb (transfer)")
            colors.append("#95E1D3")  # Light green
        else:
            annotations.append("")
            colors.append("#F7F7F7")  # Light gray
    
    # Create figure
    fig = go.Figure()
    
    # Add tokens as bars
    fig.add_trace(go.Bar(
        x=list(range(len(tokens))),
        y=[1] * len(tokens),
        marker_color=colors,
        text=tokens,
        textposition="inside",
        textfont=dict(size=10),
        hovertemplate="Token: %{text}<br>Position: %{x}<br>Role: %{customdata}<extra></extra>",
        customdata=annotations,
        showlegend=False,
    ))
    
    # Add annotations above bars
    for i, (token, annotation) in enumerate(zip(tokens, annotations)):
        if annotation:
            fig.add_annotation(
                x=i,
                y=1.1,
                text=annotation,
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=2,
                arrowcolor="black",
                font=dict(size=9),
                bgcolor="white",
                bordercolor="black",
                borderwidth=1,
            )
    
    fig.update_layout(
        title=dict(
            text=f"Token-Level Analysis: {example.clean_prompt[:50]}...",
            font=dict(size=14),
        ),
        xaxis=dict(
            title="Position",
            tickmode="linear",
            tick0=0,
            dtick=1,
            ticktext=[f"{i}" for i in range(len(tokens))],
            tickvals=list(range(len(tokens))),
        ),
        yaxis=dict(
            visible=False,
            range=[0, 2],
        ),
        width=max(800, len(tokens) * 50),
        height=400,
        template="plotly_white",
        bargap=0.1,
    )
    
    # Add legend
    legend_items = [
        ("Subject (repeated name)", "#FF6B6B"),
        ("Object (answer)", "#4ECDC4"),
        ("Preposition 'to'", "#FFE66D"),
        ("Transfer verb", "#95E1D3"),
    ]
    
    for i, (label, color) in enumerate(legend_items):
        fig.add_trace(go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(size=15, color=color),
            name=label,
        ))
    
    fig.update_layout(showlegend=True, legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
    
    return fig


def create_patching_recovery_heatmap(
    results: Dict,
    title: str = "Activation Patching Recovery",
) -> go.Figure:
    """
    Create a heatmap showing recovery scores for all heads.
    
    Args:
        results: Results from activation patching
        title: Chart title
    
    Returns:
        Plotly figure
    """
    # Extract head scores
    heads_data = results.get("heads", {})
    
    # Organize by layer and head
    layer_head_scores = {}
    max_layer = 0
    max_head = 0
    
    for head_name, data in heads_data.items():
        layer = int(head_name.split("H")[0][1:])
        head = int(head_name.split("H")[1])
        score = data.get("mean_normalized_recovery", 0)
        
        if layer not in layer_head_scores:
            layer_head_scores[layer] = {}
        layer_head_scores[layer][head] = score
        
        max_layer = max(max_layer, layer)
        max_head = max(max_head, head)
    
    # Create matrix
    z_data = np.zeros((max_layer + 1, max_head + 1))
    for layer in range(max_layer + 1):
        for head in range(max_head + 1):
            z_data[layer, head] = layer_head_scores.get(layer, {}).get(head, 0)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=[f"H{i}" for i in range(max_head + 1)],
        y=[f"L{i}" for i in range(max_layer + 1)],
        colorscale="RdBu",
        zmid=0,
        zmin=-1,
        zmax=1,
        colorbar=dict(title="Recovery Score"),
        hovertemplate="%{y}%{x}<br>Recovery: %{z:.4f}<extra></extra>",
    ))
    
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=16),
        ),
        xaxis=dict(title="Head"),
        yaxis=dict(title="Layer", autorange="reversed"),
        width=800,
        height=600,
        template="plotly_white",
    )
    
    # Add annotations for top heads
    flat_scores = [(layer, head, z_data[layer, head]) 
                   for layer in range(max_layer + 1) 
                   for head in range(max_head + 1)]
    top_heads = sorted(flat_scores, key=lambda x: abs(x[2]), reverse=True)[:5]
    
    for layer, head, score in top_heads:
        fig.add_annotation(
            x=head,
            y=layer,
            text=f"{score:.2f}",
            showarrow=False,
            font=dict(size=8, color="white" if abs(score) > 0.5 else "black"),
        )
    
    return fig


def create_comprehensive_dashboard(
    model: HookedTransformer,
    example: IOIExample,
    patching_results: Dict,
    output_path: str,
):
    """
    Create a comprehensive HTML dashboard with all visualizations.
    
    Args:
        model: HookedTransformer model
        example: IOIExample
        patching_results: Results from activation patching
        output_path: Path to save HTML file
    """
    from plotly.offline import plot
    
    # Get top heads
    head_scores = {name: data["mean_normalized_recovery"] 
                   for name, data in patching_results.get("heads", {}).items()}
    top_heads = sorted(head_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
    
    # Create subplots
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Token-Level Analysis",
            "Head Importance (Top 15)",
            "Patching Recovery Heatmap",
            f"Attention Pattern: {top_heads[0][0] if top_heads else 'N/A'}",
            "Circuit Diagram",
            "",
        ),
        specs=[
            [{"type": "bar"}, {"type": "bar"}],
            [{"type": "heatmap"}, {"type": "heatmap"}],
            [{"type": "scatter"}, {"type": "scatter"}],
        ],
        vertical_spacing=0.1,
        horizontal_spacing=0.1,
    )
    
    # Create figures
    token_fig = create_token_annotation_chart(model, example)
    importance_fig = create_head_importance_barchart(head_scores, top_n=15)
    recovery_fig = create_patching_recovery_heatmap(patching_results)
    
    # Save as separate files
    token_fig.write_html(output_path.replace(".html", "_tokens.html"))
    importance_fig.write_html(output_path.replace(".html", "_importance.html"))
    recovery_fig.write_html(output_path.replace(".html", "_recovery.html"))
    
    # Create attention pattern for top head
    if top_heads:
        head_name = top_heads[0][0]
        layer = int(head_name.split("H")[0][1:])
        head = int(head_name.split("H")[1])
        attn_fig = create_attention_pattern_heatmap(model, example, layer, head)
        attn_fig.write_html(output_path.replace(".html", f"_attention_{head_name}.html"))
    
    print(f"Dashboard components saved to:")
    print(f"  - {output_path.replace('.html', '_tokens.html')}")
    print(f"  - {output_path.replace('.html', '_importance.html')}")
    print(f"  - {output_path.replace('.html', '_recovery.html')}")
    if top_heads:
        print(f"  - {output_path.replace('.html', f'_attention_{top_heads[0][0]}.html')}")


def log_plot_to_wandb(fig: go.Figure, name: str):
    """Log a plotly figure to W&B."""
    if wandb.run is not None:
        wandb.log({name: wandb.Html(fig.to_html())})


if __name__ == "__main__":
    print("Visualization module loaded. Run experiments to generate visualizations.")
