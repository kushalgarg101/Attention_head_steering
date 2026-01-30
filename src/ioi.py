"""
IOI Dataset Generation

This module generates prompts for the Indirect Object Identification (IOI) task.
Based on the IOI paper by Wang et al. (2022).
"""

import random
from dataclasses import dataclass
from typing import List, Tuple, Optional
import torch


@dataclass
class IOIExample:
    """A single IOI example with clean and corrupted versions.
    
    Attributes:
        clean_prompt: The naturally phrased prompt (e.g., "John and Mary...")
        corrupted_prompt: The prompt with names flipped or changed to break the logic.
        correct_answer: The name that should be predicted (Indirect Object).
        incorrect_answer: The name that would be a grammatical error (Subject).
        subject_name: The name that appears twice (potential source of confusion).
        object_name: The name targeted as the indirect object.
    """
    clean_prompt: str
    corrupted_prompt: str
    correct_answer: str
    incorrect_answer: str
    subject_name: str
    object_name: str
    
    def get_clean_tokens(self, model) -> torch.Tensor:
        """Tokenizes the clean prompt into model-specific IDs.
        
        Args:
            model: HookedTransformer instance.
            
        Returns:
            torch.Tensor of shape [1, sequence_length].
        """
        return model.to_tokens(self.clean_prompt)
    
    def get_corrupted_tokens(self, model) -> torch.Tensor:
        """Tokenizes the corrupted prompt into model-specific IDs.
        
        Args:
            model: HookedTransformer instance.
            
        Returns:
            torch.Tensor of shape [1, sequence_length].
        """
        return model.to_tokens(self.corrupted_prompt)


def get_token_id(model, name):
    """
    Helper to get token ID that handles spacing quirks across different tokenizers.
    Prioritizes the spaced version of the name as it's most common in IOI prompts.
    """
    # Try with space first (most likely for next token)
    try:
        tokens = model.to_tokens(" " + name, prepend_bos=False)[0]
        if len(tokens) == 1:
            return tokens[0].item()
    except:
        pass
    
    # Try to_single_token (might be no space or specific tokenizer behavior)
    try:
        return model.to_single_token(name)
    except:
        pass

    # Fallback: without space
    tokens = model.to_tokens(name, prepend_bos=False)[0]
    if len(tokens) == 1:
        return tokens[0].item()
    return tokens[-1].item()


# Common English names for generating IOI prompts
# Only using names that are single tokens in GPT-2 tokenizer
NAMES = [
    "John", "Mary", "James", "Robert", "Michael", "David", "William", "Richard",
    "Joseph", "Thomas", "Charles", "Daniel", "Matthew", "Anthony", "Mark", "Donald",
    "Steven", "Paul", "Andrew", "Joshua", "Kenneth", "Kevin", "Brian", "George",
    "Edward", "Ronald", "Timothy", "Jason", "Jeffrey", "Ryan", "Jacob", "Gary",
    "Nicholas", "Eric", "Jonathan", "Stephen", "Larry", "Justin", "Scott", "Brandon",
    "Benjamin", "Samuel", "Gregory", "Frank", "Alexander", "Raymond", "Patrick", "Jack",
    "Henry", "Kyle", "Adam", "Arthur", "Carl", "Louis", "Jesse", "Dylan",
    "Bryan", "Alan", "Juan", "Wayne", "Roy", "Ralph", "Randy", "Harry"
]

# IOI template types
TEMPLATES = [
    # Template 0: Standard IOI
    {
        "clean": "When {name1} and {name2} went to the {place}, {name1} gave a {object} to {name2}",
        "corrupted": "When {name1} and {name2} went to the {place}, {name3} gave a {object} to {name2}",
    },
    # Template 1: After clause
    {
        "clean": "After {name1} and {name2} {action}, {name1} gave a {object} to {name2}",
        "corrupted": "After {name1} and {name2} {action}, {name3} gave a {object} to {name2}",
    },
    # Template 2: While clause
    {
        "clean": "While {name1} and {name2} were at the {place}, {name1} gave a {object} to {name2}",
        "corrupted": "While {name1} and {name2} were at the {place}, {name3} gave a {object} to {name2}",
    },
    # Template 3: Different verb
    {
        "clean": "When {name1} and {name2} met at the {place}, {name1} handed a {object} to {name2}",
        "corrupted": "When {name1} and {name2} met at the {place}, {name3} handed a {object} to {name2}",
    },
    # Template 4: Sent to
    {
        "clean": "{name1} sent a {object} to {name2} because {name1} wanted to be kind",
        "corrupted": "{name1} sent a {object} to {name2} because {name3} wanted to be kind",
    },
]

PLACES = [
    "store", "park", "restaurant", "library", "hospital", "school", "office",
    "mall", "cinema", "beach", "mountain", "river", "forest", "city", "town"
]

OBJECTS = [
    "bottle of milk", "book", "gift", "letter", "package", "flower", "cake",
    "coffee", "tea", "sandwich", "pizza", "ball", "toy", "picture", "key"
]

ACTIONS = [
    "finished dinner", "arrived at the party", "completed their work",
    "met for lunch", "got to the station", "reached the destination",
    "entered the room", "started the meeting"
]


def generate_ioi_prompts(
    n_prompts: int = 100,
    seed: Optional[int] = None,
    template_indices: Optional[List[int]] = None
) -> List[IOIExample]:
    """
    Generate IOI prompts.
    
    Args:
        n_prompts: Number of prompts to generate
        seed: Random seed for reproducibility
        template_indices: Which templates to use (default: all)
    
    Returns:
        List of IOIExample objects
    """
    if seed is not None:
        random.seed(seed)
    
    if template_indices is None:
        template_indices = list(range(len(TEMPLATES)))
    
    examples = []
    
    for i in range(n_prompts):
        # Select random template
        template_idx = random.choice(template_indices)
        template = TEMPLATES[template_idx]
        
        # Select random names (ensure they're different)
        name1, name2, name3 = random.sample(NAMES, 3)
        
        # Select random place, object, action
        place = random.choice(PLACES)
        obj = random.choice(OBJECTS)
        action = random.choice(ACTIONS)
        
        # Format prompts
        clean_prompt = template["clean"].format(
            name1=name1,
            name2=name2,
            name3=name3,
            place=place,
            object=obj,
            action=action
        )
        
        corrupted_prompt = template["corrupted"].format(
            name1=name1,
            name2=name2,
            name3=name3,
            place=place,
            object=obj,
            action=action
        )
        
        # Create example
        example = IOIExample(
            clean_prompt=clean_prompt,
            corrupted_prompt=corrupted_prompt,
            correct_answer=name2,  # The indirect object
            incorrect_answer=name1,  # The subject
            subject_name=name1,
            object_name=name2
        )
        
        examples.append(example)
    
    return examples


def get_ioi_baseline_prompts() -> List[IOIExample]:
    """
    Get a set of standard baseline IOI prompts for testing.
    These are the classic examples from the IOI paper.
    Using only single-token names for GPT-2 compatibility.
    """
    baseline_examples = [
        IOIExample(
            clean_prompt="When John and Mary went to the store, John gave a bottle of milk to Mary",
            corrupted_prompt="When John and Mary went to the store, Bob gave a bottle of milk to Mary",
            correct_answer="Mary",
            incorrect_answer="John",
            subject_name="John",
            object_name="Mary"
        ),
        IOIExample(
            clean_prompt="When James and Robert went to the park, James gave a ball to Robert",
            corrupted_prompt="When James and Robert went to the park, David gave a ball to Robert",
            correct_answer="Robert",
            incorrect_answer="James",
            subject_name="James",
            object_name="Robert"
        ),
        IOIExample(
            clean_prompt="After John and David finished dinner, John handed the salt to David",
            corrupted_prompt="After John and David finished dinner, Mike handed the salt to David",
            correct_answer="David",
            incorrect_answer="John",
            subject_name="John",
            object_name="David"
        ),
        IOIExample(
            clean_prompt="While David and Mary were at the library, David gave a book to Mary",
            corrupted_prompt="While David and Mary were at the library, James gave a book to Mary",
            correct_answer="Mary",
            incorrect_answer="David",
            subject_name="David",
            object_name="Mary"
        ),
        IOIExample(
            clean_prompt="When Michael and Mary met at the restaurant, Michael gave a gift to Mary",
            corrupted_prompt="When Michael and Mary met at the restaurant, Robert gave a gift to Mary",
            correct_answer="Mary",
            incorrect_answer="Michael",
            subject_name="Michael",
            object_name="Mary"
        ),
    ]
    
    return baseline_examples


def compute_logit_difference(
    model,
    example: IOIExample,
    use_corrupted: bool = False
) -> float:
    """
    Compute the logit difference between correct and incorrect answers.
    
    Args:
        model: HookedTransformer model
        example: IOIExample
        use_corrupted: Whether to use the corrupted prompt
    
    Returns:
        Logit difference (logit(correct) - logit(incorrect))
    """
    prompt = example.corrupted_prompt if use_corrupted else example.clean_prompt
    tokens = model.to_tokens(prompt)
    
    # Get logits at the last position
    logits = model(tokens, return_type="logits")[0, -1, :]
    
    # Get token IDs for answers
    correct_token = get_token_id(model, example.correct_answer)
    incorrect_token = get_token_id(model, example.incorrect_answer)
    
    # Compute logit difference
    logit_diff = logits[int(correct_token)].item() - logits[int(incorrect_token)].item()
    
    return logit_diff


def get_answer_probs(
    model,
    example: IOIExample,
    use_corrupted: bool = False
) -> Tuple[float, float]:
    """
    Get probabilities for correct and incorrect answers.
    
    Returns:
        Tuple of (correct_prob, incorrect_prob)
    """
    prompt = example.corrupted_prompt if use_corrupted else example.clean_prompt
    tokens = model.to_tokens(prompt)
    
    # Get logits at the last position
    logits = model(tokens, return_type="logits")[0, -1, :]
    
    # Convert to probabilities
    probs = torch.softmax(logits, dim=-1)
    
    # Get token IDs for answers
    correct_token = get_token_id(model, example.correct_answer)
    incorrect_token = get_token_id(model, example.incorrect_answer)
    
    correct_prob = probs[int(correct_token)].item()
    incorrect_prob = probs[int(incorrect_token)].item()
    
    return correct_prob, incorrect_prob


if __name__ == "__main__":
    # Test the dataset generation
    print("Testing IOI dataset generation...")
    
    # Generate baseline prompts
    baseline = get_ioi_baseline_prompts()
    print(f"\nGenerated {len(baseline)} baseline prompts:")
    for i, ex in enumerate(baseline):
        print(f"\nExample {i+1}:")
        print(f"  Clean: {ex.clean_prompt}")
        print(f"  Corrupted: {ex.corrupted_prompt}")
        print(f"  Correct answer: {ex.correct_answer}")
        print(f"  Incorrect answer: {ex.incorrect_answer}")
    
    # Generate random prompts
    random_prompts = generate_ioi_prompts(n_prompts=5, seed=42)
    print(f"\n\nGenerated {len(random_prompts)} random prompts:")
    for i, ex in enumerate(random_prompts):
        print(f"\nExample {i+1}:")
        print(f"  Clean: {ex.clean_prompt}")
        print(f"  Corrupted: {ex.corrupted_prompt}")
