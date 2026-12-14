from typing import List
import numpy as np


def select_last_layer(all_current_layer_ids: List[int]) -> List[int]:
    """
    Selects only the newest layer for training, freezing all older layers.
    Mimics a boosting paradigm where the new component addresses remaining errors.
    """
    if not all_current_layer_ids:
        return []
    
    train_ids = [all_current_layer_ids[-1]]
    print(f"Selected {train_ids} out of {all_current_layer_ids} (last layer only)", flush=True)
    return train_ids


def select_last_k_layers(all_current_layer_ids: List[int], k: int) -> List[int]:
    """
    Selects a deterministic, contiguous block of the `k` most recent layers.

    This strategy operates on the principle that the most recently added layers
    require the most adaptation, as they were introduced to correct the latest
    model errors. Older layers are treated as more stable and are frozen.

    The result is always a contiguous set containing the `k` layers with the
    highest IDs.

    Args:
        all_current_layer_ids: A sorted list of all unique layer IDs currently in the model.
        k: The number of most recent layers to select for training.
           - If `k` is greater than the total number of layers, all layers are selected.
           - If `k` is zero or negative, an empty list is returned.

    Returns:
        A sorted list of the `k` most recent layer IDs to be trained.
    """
    if not all_current_layer_ids:
        return []

    num_total_layers = len(all_current_layer_ids)
    
    # Handle non-positive k by returning an empty list
    if k <= 0:
        return []

    # Slicing from a negative index that is out of bounds automatically
    # handles the case where k >= num_total_layers by returning the whole list.
    # e.g., my_list[-10:] on a 5-element list returns all 5 elements.
    start_index = num_total_layers - k
    train_ids = all_current_layer_ids[start_index:]

    print(f"Selected {train_ids} out of {all_current_layer_ids} (last {k} layers)", flush=True)
    return train_ids


def select_prob_chain_layers(all_current_layer_ids: List[int], prob: float) -> List[int]:
    """
    Selects a contiguous block of the most recent layers probabilistically.

    This strategy always includes the single newest layer. It then iterates backward
    through the older layers, creating a "chain". Each layer in the sequence is
    included with a probability of `prob`. The process stops as soon as a layer
    is *not* selected, breaking the chain.

    The result is always a contiguous set of layers (e.g., `[17, 18, 19]`) whose
    length is determined stochastically. A higher `prob` leads to longer chains
    on average.

    Args:
        all_current_layer_ids: A sorted list of all unique layer IDs currently in the model.
        prob: The probability (0.0 to 1.0) of including each subsequent older layer in the chain.

    Returns:
        A sorted list of layer IDs to be trained.
    """
    if not all_current_layer_ids:
        return []

    train_ids = [all_current_layer_ids[-1]]

    # Probabilistically build a contiguous chain of older layers to train
    currently_in_chain = True
    # Iterate from the second newest layer backward to the oldest
    for i in range(len(all_current_layer_ids) - 2, -1, -1):
        if currently_in_chain:
            if np.random.rand() < prob:
                train_ids.append(all_current_layer_ids[i])
            else:
                # The first time a layer is not selected, the chain is broken.
                currently_in_chain = False
        else:
            break # Optimization: no need to check further once the chain is broken.

    train_ids.sort()
    print(f"Selected {train_ids} out of {all_current_layer_ids} (prob chain with p={prob})", flush=True)
    return train_ids


def select_prob_independent_layers(all_current_layer_ids: List[int], base_prob: float, decay: float) -> List[int]:
    """
    Selects a potentially non-contiguous set of layers via independent trials.

    This strategy always includes the single newest layer. For every other older
    layer, it performs an independent probabilistic check ("coin flip") to
    determine its inclusion.

    The probability for each layer is calculated based on its age, allowing for a
    recency bias:
      `prob(layer) = base_prob * (decay ** age)`
    where `age=0` for the second-newest layer.

    Unlike `select_prob_chain_layers`, this method can produce sparse,
    non-contiguous sets (e.g., `[15, 18, 19]`) because the selection for each
    layer is independent of the others.

    Args:
        all_current_layer_ids: A sorted list of all unique layer IDs currently in the model.
        base_prob: The baseline probability (0.0 to 1.0) for including the second-newest layer.
        decay: The multiplicative factor (0.0 to 1.0) applied to the probability for
               each step back in age. A decay of 1.0 means all older layers share
               the `base_prob`.

    Returns:
        A sorted list of layer IDs to be trained.
    """
    num_total_layers = len(all_current_layer_ids)
    if num_total_layers == 0:
        return []

    train_ids = {all_current_layer_ids[-1]}

    # Iterate through all older layers, performing an independent check for each.
    for i in range(num_total_layers - 2, -1, -1):
        layer_id = all_current_layer_ids[i]
        age = (num_total_layers - 2) - i
        
        prob_for_layer = base_prob * (decay ** age)
        
        if np.random.rand() < prob_for_layer:
            train_ids.add(layer_id)
            
    sorted_train_ids = sorted(list(train_ids))
    print(f"Selected {sorted_train_ids} out of {all_current_layer_ids} (independent prob with p0={base_prob}, decay={decay})", flush=True)
    return sorted_train_ids