import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from copy import deepcopy
from collections import defaultdict # Added for stratified sampling
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR # Add scheduler import

# --- Add imports --- 
import torchtext
import torchtext.datasets
from torch.utils.data import Subset
from collections import Counter
# --- End Add imports --- 

class FedAvgStrategy:
    def __init__(self, model, clients, device):
        """
        Initialize FedAvg strategy.
        
        Args:
            model: Global model to be optimized
            clients: List of clients
            device: Device for computation
        """
        self.model = model
        self.clients = clients
        self.device = device
        self.P_y = {}  # Global label distribution
        
    def select_clients(self, num_clients):
        """
        Randomly select clients for training.
        
        Args:
            num_clients: Number of clients to select
            
        Returns:
            selected_clients: List of selected clients
        """
        return random.sample(self.clients, min(num_clients, len(self.clients)))
    
    def aggregate(self, client_updates):
        """
        Aggregate updates from clients using weighted average based on data size (n_k).
        
        Args:
            client_updates: List of dictionaries, each containing 'state_dict' and 'client'.
            
        Returns:
            global_state: Aggregated state dict
        """
        # Check if model is DataParallel and handle accordingly
        is_data_parallel = isinstance(self.model, nn.DataParallel)
        
        # Create a deep copy of the first client's state
        global_state = {}
        
        # Initialize with zeros based on the global model's state dict keys
        if not client_updates:
            return self.model.state_dict() # Return current model if no updates

        # Use global model keys for initialization
        global_model_state = self.model.state_dict()
        for key in global_model_state.keys():
            # No need to check for 'module.' prefix here, use the canonical key
            global_state[key] = torch.zeros_like(global_model_state[key])
        
        # Calculate weights (based on data size n_k for FedAvg)
        total_samples = 0
        client_weights = []
        for update in client_updates:
            client = update['client']
            _, n_k = client.compute_local_label_distribution()
            client_weights.append(n_k)
            total_samples += n_k

        if total_samples > 0:
            normalized_weights = [w / total_samples for w in client_weights]
        else:
            normalized_weights = [1.0 / len(client_updates) for _ in client_updates]

        # Sum the updates with weights
        for i, update in enumerate(client_updates):
            state_dict = update['state_dict']
            weight = normalized_weights[i]
            for key in state_dict.keys():
                if is_data_parallel and not key.startswith('module.'):
                    global_key = 'module.' + key
                else:
                    global_key = key
                    
                # Ensure tensors are on the same device
                if state_dict[key].device != global_state[global_key].device:
                    state_dict[key] = state_dict[key].to(global_state[global_key].device)
                    
                # Check if key exists in global_state (it should based on initialization)
                if global_key in global_state:
                    if global_state[global_key].is_floating_point():
                        global_state[global_key] += weight * state_dict[key]
                    # else:
                    #    # Optionally, handle non-float tensors differently, e.g., sum 'num_batches_tracked'
                    #    # For now, we simply skip non-float tensors for averaging
                    #    pass 
                else:
                    # This case should ideally not happen if initialization is correct
                    # Handle potential key mismatches if necessary (e.g., for DataParallel)
                    print(f"Warning: Key {global_key} not found during FedAvg aggregation.")

        
        return global_state

class FedProxStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, mu=0.01): # Added mu hyperparameter
        """
        Initialize FedProx strategy.
        
        Args:
            model: Global model to be optimized
            clients: List of clients
            device: Device for computation
            mu: Proximal term coefficient (default 0.01)
        """
        super(FedProxStrategy, self).__init__(model, clients, device)
        self.mu = mu # Store mu
        
    def local_update(self, client, global_model, local_epochs, lr):
        """
        Perform local update with proximal term.
        
        Args:
            client: Client to update
            global_model: Global model state_dict (use state_dict for FedProx loss calculation)
            local_epochs: Number of local epochs
            lr: Learning rate
            
        Returns:
            local_state: Updated model state dict
        """
        # FedProx requires the global model's parameters for the proximal loss term
        return client.local_update(global_model.state_dict(), self.mu, local_epochs, lr) # Pass state_dict and mu

class MOONStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, mu=1.0, temperature=0.5): # Added MOON hyperparameters
        """
        Initialize MOON strategy.
        
        Args:
            model: Global model to be optimized
            clients: List of clients
            device: Device for computation
            mu: Contrastive loss weight (default 1.0)
            temperature: Temperature parameter for contrastive loss (default 0.5)
        """
        super(MOONStrategy, self).__init__(model, clients, device)
        self.mu = mu
        self.temperature = temperature
        # MOON requires storing previous global models and local models per client
        self.previous_global_model_state = None
        self.client_previous_local_models = {client.client_id: None for client in clients}

    def local_update(self, client, global_model, local_epochs, lr):
        """
        Perform local update for MOON.
        Requires the previous global model and the client's previous local model.
        
        Args:
            client: Client to update
            global_model: Current global model object
            local_epochs: Number of local epochs
            lr: Learning rate
            
        Returns:
            local_state: Updated model state dict
        """
        prev_global_state = self.previous_global_model_state
        prev_local_state = self.client_previous_local_models.get(client.client_id, None)

        # Perform MOON local update
        # Note: The client's local_update needs to be adapted to accept these additional model states
        # and implement the MOON contrastive loss.
        local_state = client.local_update_moon(
            global_model, 
            prev_global_state, 
            prev_local_state, 
            self.mu, 
            self.temperature, 
            local_epochs, 
            lr
        )
        
        # Update the client's previous local model state for the next round
        # Important: Need to clone or deepcopy to avoid issues with model state changing
        self.client_previous_local_models[client.client_id] = deepcopy(local_state) # Or better: state from model *before* returning

        return local_state

    def aggregate(self, client_updates):
        """
        Standard FedAvg aggregation for MOON, but also update the previous global model state.
        
        Args:
            client_updates: List of dictionaries, each containing 'state_dict' and 'client'.
            
        Returns:
            global_state: Aggregated state dict
        """
        # Store the current global model state *before* aggregation for the next round's local updates
        self.previous_global_model_state = deepcopy(self.model.state_dict()) 

        # Perform standard FedAvg aggregation
        return super().aggregate(client_updates)


class FedBalanceStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, 
                 alpha=0.5, gamma=1.0, n_min=1, delta=1e-6, 
                 epsilon=1e-6, l2_reg=1e-5,
                 max_weight_clip=10.0,
                 adaptive_gamma=False,
                 initial_gamma=None,
                 final_gamma=None,
                 gamma_decay_rounds=300,
                 decay_type='cosine',
                 auto_adjust_gamma=False): # Added adaptive gamma parameters
        """
        Initialize FedBalance strategy.
        
        Args:
            model: Global model to be optimized
            clients: List of clients
            device: Device for computation
            alpha: Aggregation weight balancing parameter 
                   higher alpha = more importance to diverse clients (Eq. 7)
            gamma: UCB exploration parameter (controlling MAB exploration)
            n_min: Minimum number of samples per class for client selection
            delta: Stability parameter for diversity calculation (Eq. 8)
            epsilon: Stability parameter for loss reweighting (Eq. 9)
            l2_reg: L2 regularization strength
            max_weight_clip: Maximum weight value for clipping
            adaptive_gamma: Whether to use adaptive gamma scheduling
            initial_gamma: Starting gamma value (only used if adaptive_gamma=True)
            final_gamma: Target gamma value (only used if adaptive_gamma=True)
            gamma_decay_rounds: Number of rounds over which to decay gamma
            decay_type: Type of decay schedule ('linear', 'exponential', 'cosine')
            auto_adjust_gamma: Whether to automatically adjust gamma based on improvement
        """
        super(FedBalanceStrategy, self).__init__(model, clients, device)
        
        self.alpha = alpha
        self.gamma = gamma
        self.n_min = n_min
        self.delta = delta  
        self.epsilon = epsilon
        self.l2_reg = l2_reg
        self.max_weight_clip = max_weight_clip
        
        # Adaptive gamma parameters
        self.adaptive_gamma = adaptive_gamma
        self.initial_gamma = initial_gamma if initial_gamma is not None else gamma
        self.final_gamma = final_gamma if final_gamma is not None else gamma * 0.3 # Default to 30% of gamma
        self.gamma_decay_rounds = gamma_decay_rounds
        self.decay_type = decay_type
        self.auto_adjust_gamma = auto_adjust_gamma
        
        # Initialize current gamma and tracking variables
        self.current_gamma = self.initial_gamma if self.adaptive_gamma else self.gamma
        self.current_round = 0
        self.test_accuracies = []
        self.test_losses = []
        self.last_gamma_change_round = 0
        self.last_gamma_change_direction = None
        self.total_rounds = 1000  # Default assumption
                
        # Initialize UCB variables for client selection
        self.ucb_rewards = {client.client_id: 0.0 for client in clients}
        self.visit_counts = {client.client_id: 0 for client in clients}
        self.total_visits = 0
        
        # Initialize global label distribution
        self.P_y = self.compute_global_label_distribution()
        
        # For reward tracking
        self.previous_val_loss = None

    def adjust_gamma_based_on_progress(self, current_accuracy=None, current_loss=None):
        """
        Automatically adjust gamma based on training progress.
        
        Args:
            current_accuracy: Current test accuracy (as percentage)
            current_loss: Current test loss
            
        Returns:
            Updated gamma value
        """
        # If not using auto adjustment, update based on decay schedule
        if not self.auto_adjust_gamma:
            return self.update_gamma_by_schedule()
        
        # Store metrics for tracking
        if current_accuracy is not None:
            self.test_accuracies.append(current_accuracy)
        if current_loss is not None:
            self.test_losses.append(current_loss)
            
        # Configure window size based on total rounds (2% of total rounds, min 5, max 20)
        window_size = min(20, max(5, int(self.total_rounds * 0.02)))
        
        # Not enough history yet
        if len(self.test_accuracies) <= window_size:
            return self.update_gamma_by_schedule()
        
        # Calculate improvement rate over window (using accuracy if available, else loss)
        if len(self.test_accuracies) >= window_size:
            recent_metrics = self.test_accuracies[-window_size:]
            improvement_rate = recent_metrics[-1] - recent_metrics[0]
            # Scale threshold based on current accuracy (harder to improve at higher accuracy)
            stagnation_threshold = 0.1 * (1.0 - min(0.9, recent_metrics[-1] / 100.0))
        elif len(self.test_losses) >= window_size:
            recent_metrics = self.test_losses[-window_size:]
            improvement_rate = recent_metrics[0] - recent_metrics[-1]  # Reversed for loss
            stagnation_threshold = 0.001 * (1.0 + recent_metrics[-1])
        else:
            return self.update_gamma_by_schedule()
        
        # Check if improvement has stalled
        if improvement_rate < stagnation_threshold:
            # Early rounds (0-30%): Balance exploration and exploitation
            if self.current_round <= self.total_rounds * 0.3:
                if self.current_gamma > 1.0:
                    self.current_gamma *= 0.8  # Reduce by 20% if already high
                else:
                    self.current_gamma *= 1.3  # Increase by 30% if low
                    
            # Middle rounds (30-70%): Focus on reducing gamma, occasionally increase
            elif self.current_round <= self.total_rounds * 0.7:
                # Check if we recently decreased gamma without improvement
                if (self.last_gamma_change_round > self.current_round - window_size and 
                   self.last_gamma_change_direction == 'decrease'):
                    # Try increasing to "shake up" client selection
                    self.current_gamma *= 1.5  # Increase by 50%
                    self.last_gamma_change_direction = 'increase'
                else:
                    self.current_gamma *= 0.8  # Reduce by 20%
                    self.last_gamma_change_direction = 'decrease'
                    
            # Late rounds (70-100%): Exploit aggressively
            else:
                self.current_gamma *= 0.7  # Reduce by 30%
                self.current_gamma = max(0.1, self.current_gamma)  # Floor at 0.1
                
            # Record this gamma change
            self.last_gamma_change_round = self.current_round
            print(f"Round {self.current_round}: Adjusting gamma to {self.current_gamma:.3f} due to stalled improvement")
        
        # Ensure gamma stays in reasonable bounds
        self.current_gamma = max(0.1, min(3.0, self.current_gamma))
        
        return self.current_gamma

    def update_gamma_by_schedule(self):
        """
        Update gamma based on the selected decay schedule.
        
        Returns:
            Updated gamma value
        """
        if not self.adaptive_gamma:
            return self.gamma
            
        # Calculate progress fraction (0 to 1)
        progress = min(1.0, self.current_round / self.gamma_decay_rounds)
        
        # Apply selected decay schedule
        if self.decay_type == 'linear':
            # Linear decay: gamma = initial_gamma - (initial_gamma - final_gamma) * progress
            self.current_gamma = self.initial_gamma - (self.initial_gamma - self.final_gamma) * progress
            
        elif self.decay_type == 'exponential':
            # Exponential decay: gamma = initial_gamma * (final_gamma/initial_gamma)^progress
            decay_rate = (self.final_gamma / self.initial_gamma) ** (1.0 / self.gamma_decay_rounds)
            self.current_gamma = self.initial_gamma * (decay_rate ** self.current_round)
            
        elif self.decay_type == 'cosine':
            # Cosine decay: gamma = final_gamma + 0.5 * (initial_gamma - final_gamma) * (1 + cos(π * progress))
            import math
            self.current_gamma = self.final_gamma + 0.5 * (self.initial_gamma - self.final_gamma) * (1 + math.cos(math.pi * progress))
        else:
            # Default: no decay, use original gamma
            self.current_gamma = self.gamma
            
        return self.current_gamma

    def compute_global_label_distribution(self):
        """
        Compute the global label distribution (p_c) across all clients.
        p_c = N_c / N
        
        Returns:
            P_y: Global label distribution as probability {label: probability}
        """
        global_label_counts = defaultdict(int)
        total_samples = 0
        
        for client in self.clients:
            label_counts, client_samples = client.compute_local_label_distribution()
            for label, count in label_counts.items():
                global_label_counts[label] += count
            total_samples += client_samples
        
        # Normalize to probability
        P_y = {}
        if total_samples > 0:
            # Ensure all potential labels are included, even if count is 0 initially
            # Infer all possible labels from the counts seen
            all_possible_labels = set(global_label_counts.keys())
            # If we know the total number of classes beforehand, we should use that range.
            # Example: If dataset has 10 classes (0-9), ensure P_y covers all.
            # This depends on how label info is available. Assuming we infer from data seen:
            for label in all_possible_labels:
                 P_y[label] = global_label_counts[label] / total_samples
        else:
            P_y = {}
            
        # Store internally and return
        self.P_y = P_y
        return P_y
    
    def select_clients(self, num_clients):
        """
        Select clients using multi-round stratified sampling with UCB (Section 4.1).
        Uses an adaptive approach:
        1. First selects complete rounds across all classes (best client per class, 2nd best, etc.)
        2. For remaining slots, selects best clients by global UCB ranking regardless of class
        
        Args:
            num_clients: Target number of clients to select
            
        Returns:
            selected_clients: List of selected client objects
        """
        # Increment round counter and update gamma
        self.current_round += 1
        if self.adaptive_gamma or self.auto_adjust_gamma:
            self.update_gamma_by_schedule()
            gamma_to_use = self.current_gamma
        else:
            gamma_to_use = self.gamma
            
        if not self.clients:
            return []
            
        selected_clients_set = set()
        clients_by_class = defaultdict(list)
        all_classes = set()

        # 1. Identify eligible clients per class (>= n_min samples)
        eligible_clients_all = set()  # Track all eligible clients
        for client in self.clients:
            label_counts, _ = client.compute_local_label_distribution()
            has_eligible_class = False
            for label, count in label_counts.items():
                all_classes.add(label)
                if count >= self.n_min:
                    clients_by_class[label].append(client)
                    has_eligible_class = True
            if has_eligible_class:
                eligible_clients_all.add(client)
                    
        # 2. Calculate UCB scores for all clients using current gamma value
        log_total_visits = np.log(max(1, self.total_visits))
        client_ucb_scores = {}
        
        for client in self.clients:
            client_id = client.client_id
            visits = self.visit_counts[client_id]
            
            if visits == 0:
                # Use a large finite number instead of float('inf') for better sorting
                score = 1e9 # Assign a large score instead of infinity
            else:
                avg_reward = self.ucb_rewards[client_id] / visits
                exploration_term = gamma_to_use * np.sqrt(log_total_visits / visits)  # Use adaptive gamma
                score = avg_reward + exploration_term
                
            client_ucb_scores[client_id] = score
                
        # 3. Sort clients by UCB score within each class
        clients_by_class_sorted = {}
        for class_label, clients_list in clients_by_class.items():
            # Sort clients in descending order of UCB score
            clients_by_class_sorted[class_label] = sorted(
                clients_list, 
                key=lambda c: client_ucb_scores[c.client_id],
                reverse=True
            )
        
        # 4. Adapt selection based on target count and available classes
        num_classes = len(all_classes)
        # Determine how many complete rounds we can do
        if num_classes > 0:
            complete_rounds = num_clients // num_classes
        else:
            complete_rounds = 0
            
        # Select complete rounds first (balanced by class)
        for round_idx in range(complete_rounds):
            for class_label in sorted(list(all_classes)):
                sorted_clients = clients_by_class_sorted.get(class_label, [])
                if round_idx < len(sorted_clients):
                    selected_clients_set.add(sorted_clients[round_idx])
        
        # 5. Handle remaining slots (if any) by selecting best remaining clients by UCB score
        remaining_slots = num_clients - len(selected_clients_set)
        if remaining_slots > 0:
            # Get all eligible clients not already selected
            remaining_clients = list(eligible_clients_all - selected_clients_set)
            
            # Sort remaining clients by UCB score (highest to lowest)
            remaining_clients_sorted = sorted(
                remaining_clients,
                key=lambda c: client_ucb_scores[c.client_id],
                reverse=True
            )
            
            # Take the top remaining clients based on UCB score
            num_to_add = min(remaining_slots, len(remaining_clients_sorted))
            for i in range(num_to_add):
                selected_clients_set.add(remaining_clients_sorted[i])
                
        # If we still don't have enough clients (very unlikely), fallback to random selection
        if len(selected_clients_set) < num_clients:
            remaining_clients = list(set(self.clients) - selected_clients_set)
            num_to_add = num_clients - len(selected_clients_set)
            
            if num_to_add > 0 and remaining_clients:
                num_add_actual = min(num_to_add, len(remaining_clients))
                randomly_added_clients = random.sample(remaining_clients, num_add_actual)
                selected_clients_set.update(randomly_added_clients)
        
        # 6. Update visit counts and total visits
        selected_clients_list = list(selected_clients_set)
        for client in selected_clients_list:
            self.visit_counts[client.client_id] += 1
        self.total_visits += len(selected_clients_list)
        
        # Print current gamma if adaptive
        if (self.adaptive_gamma or self.auto_adjust_gamma) and self.current_round % 10 == 0:
            print(f"Round {self.current_round}: Using gamma = {self.current_gamma:.3f}")
        
        return selected_clients_list

    def update_ucb_rewards(self, selected_clients, current_val_loss):
        """
        Update UCB rewards based on global validation loss reduction.
        This should be called externally from the main training loop after aggregation
        and evaluation of the new global model.
        
        Args:
            selected_clients: List of clients selected in the round that just finished.
            current_val_loss: Validation loss of the global model AFTER the aggregation.
        """
        if self.previous_val_loss is None:
            # First round or no previous loss available, assign default reward (e.g., 0 or small positive value)
            # Manuscript doesn't specify initialization, let's use 0.
            reward = 0.0
        else:
            # Reward = Loss Reduction (ensure non-negative)
            reward = max(0.0, self.previous_val_loss - current_val_loss) 

        # Update cumulative reward R_k for selected clients
        for client in selected_clients:
            if client.client_id in self.ucb_rewards:
                 self.ucb_rewards[client.client_id] += reward
        else:
                 # Should not happen if initialized correctly, but handle defensively
                 self.ucb_rewards[client.client_id] = reward

        # Store current loss for the next round's calculation
        self.previous_val_loss = current_val_loss
        
        # If using auto-adjust, update gamma based on progress
        if self.auto_adjust_gamma:
            self.adjust_gamma_based_on_progress(current_loss=current_val_loss)

    def aggregate(self, client_updates):
        """
        Aggregate updates using FedBalance's dual-weighting mechanism (Eq. 7, 8).
        Weights: w_k^t = alpha * d_k^t + (1 - alpha) * (n_k / N)
        Applies the aggregated *delta* to the current global model state.
        
        Args:
            client_updates: List of dictionaries, each containing 'local_delta' and 'client'.
            
        Returns:
            new_state: Aggregated state dict
        """
        if not client_updates:
             return self.model.state_dict() # Return current model if no updates

        # Filter out updates where local_delta is None (indicating an error during local training)
        valid_updates = [upd for upd in client_updates if upd.get('local_delta') is not None]
        if not valid_updates:
            print("Warning (FedBalance Aggregate): No valid client updates with 'local_delta' found. Returning current model state.")
            return self.model.state_dict()

        selected_clients = [update['client'] for update in valid_updates]
        client_deltas = [update['local_delta'] for update in valid_updates]

        # Calculate total N (across all clients, not just selected) for n_k/N term
        N = sum(client.compute_local_label_distribution()[1] for client in self.clients)
        if N == 0: N = 1 # Avoid division by zero

        # Calculate client data sizes (n_k) and local class counts (n_{k,c})
        client_info = {}
        total_samples_selected = 0
        for client in selected_clients:
            label_counts, n_k = client.compute_local_label_distribution()
            client_info[client.client_id] = {'n_k': n_k, 'label_counts': label_counts}
            total_samples_selected += n_k

        # Calculate total class counts N_c^t for the selected set S_t
        N_c_t = defaultdict(int)
        for client in selected_clients:
            for label, count in client_info[client.client_id]['label_counts'].items():
                N_c_t[label] += count
                
        # Calculate diversity measure d_k^t for each client (Eq. 8)
        diversity_measures = {}
        for client in selected_clients:
            client_id = client.client_id
            n_k_c = client_info[client_id]['label_counts']
            
            diversity = 0.0
            for label, count in n_k_c.items():
                denominator = max(N_c_t.get(label, 0), self.delta)
                diversity += count / denominator
                
            diversity_measures[client_id] = diversity
            
        # Calculate the unnormalized dual-weight w_k^t for each client (Eq. 7)
        unnormalized_weights = {}
        total_weight = 0.0
        for client in selected_clients:
            client_id = client.client_id
            n_k = client_info[client_id]['n_k']
            d_k = diversity_measures[client_id]
            weight = (self.alpha * d_k) + ((1 - self.alpha) * (n_k / N))
            unnormalized_weights[client_id] = weight
            total_weight += weight
            
        # Normalize weights: w_k^t_normalized = w_k^t / sum(w_j^t)
        normalized_weights = {}
        if total_weight > 0:
            for client_id, weight in unnormalized_weights.items():
                normalized_weights[client_id] = weight / total_weight
        else:
            num_selected = len(selected_clients)
            if num_selected > 0:
                fallback_weight = 1.0 / num_selected
                for client_id in unnormalized_weights.keys():
                    normalized_weights[client_id] = fallback_weight
            
        # --- AGGREGATION USING DELTAS --- 
        is_data_parallel = isinstance(self.model, nn.DataParallel)
        current_state = deepcopy(self.model.state_dict())
        aggregated_delta = {key: torch.zeros_like(param) for key, param in current_state.items()}
        param_keys = {name for name, _ in self.model.named_parameters()}
        
        for i, update_dict in enumerate(valid_updates): # Use valid_updates
            client_id = update_dict['client'].client_id
            local_delta = update_dict['local_delta'] # Already checked this exists
            weight = normalized_weights.get(client_id, 0.0)

            if weight == 0.0: continue

            for key in local_delta.keys():
                if is_data_parallel and not key.startswith('module.'):
                    global_key = 'module.' + key
                else:
                    global_key = key
                
                check_key = global_key[len('module.'):] if is_data_parallel and global_key.startswith('module.') else global_key
                if check_key in param_keys and global_key in aggregated_delta:
                    target_device = aggregated_delta[global_key].device
                    target_dtype = aggregated_delta[global_key].dtype
                    source_tensor = local_delta[key].to(target_device)
                    aggregated_delta[global_key] += weight * source_tensor.to(target_dtype)
        
        new_state = {}
        for key, param in current_state.items():
            check_key = key[len('module.'):] if is_data_parallel and key.startswith('module.') else key
            if check_key in param_keys:
                delta_to_apply = aggregated_delta[key].to(param.device)
                new_state[key] = param - delta_to_apply # Apply delta
            else:
                new_state[key] = param # Keep buffers

        return new_state

    # Removed evaluate_model, check_early_stopping, get_best_model_state as they are not
    # part of the core FedBalance algorithm in Algorithm 1, but rather part of the training loop/evaluation.
    # Removed centralized_fine_tune as it's a post-processing step.

    def local_update(self, client, global_model, local_epochs, lr):
        local_model = deepcopy(global_model).to(self.device)
        local_model.train()
        criterion = nn.CrossEntropyLoss()

        # --- Determine Dataset Type --- 
        is_ag_news = False
        is_covertype = False
        try:
            import torchtext
            import torchvision
            original_dataset = client.dataset.dataset if isinstance(client.dataset, Subset) else client.dataset
            dataset_type_name = type(original_dataset).__name__
            if dataset_type_name == 'AG_NEWS':
                 is_ag_news = True
            elif 'Covertype' in dataset_type_name or isinstance(original_dataset, torchvision.datasets.INaturalist):
                 is_covertype = True
        except ImportError:
             print("Warning: torchtext/torchvision module not found for optimizer selection. Defaulting to SGD.")
        except Exception as e:
             print(f"Warning: Could not determine dataset type via type name check. Defaulting to SGD. Error: {e}")

        # --- Optimizer Selection --- 
        if is_ag_news or is_covertype:
            optimizer = torch.optim.AdamW(local_model.parameters(), lr=lr, weight_decay=self.l2_reg)
            optimizer_name = "AdamW"
        else:
            optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, weight_decay=self.l2_reg)
            optimizer_name = "SGD"

        # --- Scheduler Setup --- 
        scheduler = None
        if optimizer_name == "AdamW":
            try:
                total_steps = len(client.dataloader) * local_epochs
            except TypeError:
                print(f"Warning: Client {client.client_id} dataloader length unknown. Estimating T_max for scheduler.")
                try:
                     dataset_len = len(client.dataset)
                     batch_size = client.dataloader.batch_size if hasattr(client.dataloader, 'batch_size') else 32
                     steps_per_epoch = max(1, dataset_len // batch_size)
                     total_steps = steps_per_epoch * local_epochs
                except:
                     total_steps = 100
            scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr*0.01)

        # --- Training Loop --- 
        local_delta_accumulator = {name: torch.zeros_like(param) for name, param in local_model.named_parameters()}
        local_steps = 0
        try:
            # --- Determine num_classes --- 
            num_classes = -1 # Initialize
            try:
                if hasattr(global_model, 'fc') and hasattr(global_model.fc, 'out_features'): num_classes = global_model.fc.out_features
                elif hasattr(global_model, 'classifier') and isinstance(global_model.classifier, nn.Linear): num_classes = global_model.classifier.out_features
                elif hasattr(global_model, 'linear') and isinstance(global_model.linear, nn.Linear): num_classes = global_model.linear.out_features
                elif hasattr(global_model, 'fc4') and hasattr(global_model.fc4, 'out_features'): num_classes = global_model.fc4.out_features
                else:
                    # Fallback requires loading data, do it carefully
                    pass # Defer fallback if needed
            except Exception as e:
                 print(f"Error determining num_classes initially for client {client.client_id}: {e}. Will try fallback.")

            if num_classes == -1: # Try fallback if initial checks failed
                 try:
                     print("Warning (FedBalance): Inferring num_classes from sample output.")
                     sample_batch = next(iter(client.dataloader))
                     if isinstance(sample_batch, (list, tuple)) and len(sample_batch) == 3:
                         _, sample_data_tensor, sample_offsets = sample_batch
                         sample_data_tensor = sample_data_tensor.to(self.device)
                         sample_offsets = sample_offsets.to(self.device)
                         with torch.no_grad(): sample_output = local_model(sample_data_tensor, sample_offsets)
                     elif isinstance(sample_batch, (list, tuple)) and len(sample_batch) == 2:
                         sample_data_tensor, _ = sample_batch
                         with torch.no_grad(): sample_output = local_model(sample_data_tensor.to(self.device))
                     else:
                         raise TypeError("Unknown batch type for num_class inference")
                     num_classes = sample_output.shape[-1]
                 except Exception as e:
                     print(f"Fallback Error determining num_classes for client {client.client_id}: {e}. Defaulting.")
                     num_classes = 4 if is_ag_news else (7 if is_covertype else 10)

            # --- Check DataLoader --- 
            if len(client.dataloader.dataset) == 0:
                print(f"Warning: Client {client.client_id} has empty dataset. Skipping.")
                return {'client': client, 'local_delta': None, 'local_steps': 0}
            if len(client.dataloader) == 0:
                print(f"Warning: Client {client.client_id} dataloader is empty. Skipping.")
                return {'client': client, 'local_delta': None, 'local_steps': 0}

            # --- Epochs --- 
            for epoch in range(local_epochs):
                for batch_idx, batch_data in enumerate(client.dataloader):
                    # --- Batch Handling --- 
                    is_text_batch = isinstance(batch_data, (list, tuple)) and len(batch_data) == 3
                    if is_text_batch:
                        target, data, offsets = batch_data
                        data, target = data.to(self.device), target.to(self.device)
                        offsets = offsets.to(self.device)
                    elif isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
                        data, target = batch_data
                        data, target = data.to(self.device), target.to(self.device)
                        offsets = None
                    else:
                        print(f"Warning (FedBalance): Skipping unexpected batch format: {type(batch_data)}")
                        continue
                    if data.numel() == 0 or target.numel() == 0: continue

                    # --- Forward Pass --- 
                    optimizer.zero_grad()
                    if is_text_batch:
                        output = local_model(data, offsets)
                    else:
                        output = local_model(data)

                    # --- Loss Calculation --- 
                    batch_class_counts = Counter(target.cpu().numpy())
                    class_weights = torch.zeros(num_classes, device=self.device)
                    total_samples_in_batch = target.numel()
                    if total_samples_in_batch == 0: continue
                    for c in range(num_classes):
                        count = batch_class_counts.get(c, 0)
                        weight = 1.0 / (count + self.epsilon)
                        class_weights[c] = weight
                    try:
                        weighted_criterion = nn.CrossEntropyLoss(weight=class_weights)
                        loss = weighted_criterion(output, target)
                    except Exception as loss_e:
                        print(f"Error calculating weighted loss for client {client.client_id}: {loss_e}")
                        loss = criterion(output, target)

                    # --- Backward Pass & Step --- 
                    loss.backward()
                    if self.max_weight_clip is not None: torch.nn.utils.clip_grad_norm_(local_model.parameters(), self.max_weight_clip)
                    optimizer.step()
                    if scheduler is not None: scheduler.step()
                    local_steps += 1

            # --- Calculate Delta --- 
            with torch.no_grad():
                for name, param in local_model.named_parameters():
                    if param.requires_grad: # Only calculate delta for trainable parameters
                       global_param = global_model.state_dict()[name].to(self.device)
                       local_param = param.to(self.device)
                       local_delta_accumulator[name] = global_param - local_param

        except Exception as e:
            print(f"Error during FedBalance local update for client {client.client_id}: {e}")
            import traceback
            traceback.print_exc()
            return {'client': client, 'local_delta': None, 'local_steps': 0}

        return {'client': client, 'local_delta': local_delta_accumulator, 'local_steps': local_steps}

class FedNovaStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, momentum=0.9):
        """
        Initialize FedNova strategy.
        
        Args:
            model: Global model to be optimized
            clients: List of clients
            device: Device for computation
            momentum: Momentum parameter for optimizer (if using SGD)
        """
        super(FedNovaStrategy, self).__init__(model, clients, device)
        self.momentum = momentum
    
    def local_update(self, client, global_model, local_epochs, lr):
        """
        Perform local update for FedNova. Returns state_dict and normalization term (tau).
        
        Args:
            client: Client to update
            global_model: Global model object
            local_epochs: Number of local epochs
            lr: Learning rate
            
        Returns:
            dict: {'state_dict': Updated local model state dict, 'norm_term': Effective number of steps (tau_k)}
        """
        # Create a deep copy of the global model
        local_model = deepcopy(global_model)
        local_model.to(self.device)
        local_model.train()
        
        # Optimizer (e.g., SGD with momentum)
        optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, momentum=self.momentum)
        criterion = nn.CrossEntropyLoss()
        
        # Track number of optimization steps (local iterations)
        num_steps = 0
        initial_state = deepcopy(global_model.state_dict()) # Store initial state for delta calculation
        
        for epoch in range(local_epochs):
            # --- Modify dataloader iteration --- 
            for batch_data in client.dataloader:
                # Check batch structure
                is_text_batch = isinstance(batch_data, (list, tuple)) and len(batch_data) == 3
                
                if is_text_batch:
                    # AG News: (target, data, offsets)
                    target, data, offsets = batch_data
                    data, target = data.to(self.device), target.to(self.device)
                    offsets = offsets.to(self.device)
                elif isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
                    # Standard: (data, target)
                    data, target = batch_data
                    data, target = data.to(self.device), target.to(self.device)
                    offsets = None # No offsets for standard data
                else:
                    print(f"Warning (FedNova): Skipping unexpected batch format: {type(batch_data)}")
                    continue

                # Check for empty tensors
                if data.numel() == 0 or target.numel() == 0:
                    continue
                # --- End modification --- 
                
                optimizer.zero_grad()
                # --- Modify model call based on batch type --- 
                if is_text_batch:
                    output = local_model(data, offsets)
                else:
                    output = local_model(data)
                # --- End modification --- 
                
                loss = criterion(output, target) # Standard CE loss
                loss.backward()
                optimizer.step()
                num_steps += 1 # Count number of gradient steps
        
        # FedNova requires tau_k, the effective number of local steps.
        # In the simplest case (fixed epochs, full batches), tau_k = num_steps.
        # If using variable steps or mini-batches, the calculation might be different.
        # Assuming num_steps is the correct tau_k here.
        tau_k = num_steps

        # Calculate the local model *change* (delta) for FedNova aggregation
        local_delta = {}
        final_state = local_model.state_dict()
        for key in final_state:
             # Ensure devices match for subtraction
             initial_param = initial_state[key].to(final_state[key].device)
             local_delta[key] = initial_param - final_state[key] # Note: paper uses theta_t - theta_{t+1}, so initial - final

        # Return the delta and the normalization term tau_k
        return {
            'local_delta': local_delta, 
            'norm_term': tau_k,
            'client': client # Include client for potential use in aggregation (e.g. getting n_k)
        }
    
    def aggregate(self, client_updates):
        """
        Aggregate updates using FedNova's normalized averaging.
        Aggregates local *changes* (deltas) normalized by local steps.
        
        Args:
            client_updates: List of dictionaries from local_update, containing 
                           'local_delta', 'norm_term' (tau_k), and 'client'.
            
        Returns:
            global_state: New global state dict after applying aggregated update.
        """
        if not client_updates:
            return self.model.state_dict()

        # Check if model is DataParallel
        is_data_parallel = isinstance(self.model, nn.DataParallel)
        
        # Calculate total effective steps for normalization (sum of tau_k * n_k / N ? Check paper)
        # FedNova paper (Eq. 4): Aggregation weight p_k = n_k / N
        # Update rule (Eq. 5): theta_{t+1} = theta_t - sum( p_k * delta_k / tau_k ) / sum( p_k / tau_k ) * sum(p_j * tau_j) NO
        # Update rule (Eq. 6): theta_{t+1} = theta_t - sum( p_k * delta_k / tau_k ) * ( sum(p_j*tau_j) / sum(p_k/tau_k) ) NO
        # Correct Update Rule (From paper text/Alg 1): theta_{t+1} = theta_t - sum(p_k * delta_k) / sum(p_k * tau_k)
        # Let's implement this version: sum( (n_k/N) * delta_k ) / sum( (n_k/N) * tau_k )
        
        total_n_k = sum(client.compute_local_label_distribution()[1] for client in self.clients)
        if total_n_k == 0: total_n_k = 1 # Avoid division by zero

        # Calculate sum( p_k * tau_k ) for the denominator
        denominator_sum = 0.0
        client_weights_pk = {}
        for update in client_updates:
            client = update['client']
            tau_k = update['norm_term']
            _, n_k = client.compute_local_label_distribution()
            p_k = n_k / total_n_k
            client_weights_pk[client.client_id] = p_k
            if tau_k > 0: # Ensure tau_k is positive
                 denominator_sum += p_k * tau_k

        # Initialize aggregated delta update
        aggregated_delta = {}
        first_delta = client_updates[0]['local_delta']
        for key in first_delta.keys():
            if is_data_parallel and not key.startswith('module.'):
                global_key = 'module.' + key
            else:
                global_key = key
            aggregated_delta[global_key] = torch.zeros_like(first_delta[key])

        # Sum weighted local deltas: sum( p_k * delta_k )
        for update in client_updates:
            client = update['client']
            local_delta = update['local_delta']
            p_k = client_weights_pk.get(client.client_id, 0.0)

            if p_k == 0.0: continue

            for key in local_delta.keys():
                if is_data_parallel and not key.startswith('module.'):
                    global_key = 'module.' + key
                else:
                    global_key = key
                    
                # Ensure tensors are on the same device
                if local_delta[key].device != aggregated_delta[global_key].device:
                    local_delta[key] = local_delta[key].to(aggregated_delta[global_key].device)
                    
                if global_key in aggregated_delta:
                    aggregated_delta[global_key] += p_k * local_delta[key]
                else:
                    print(f"Warning: Key {global_key} not found during FedNova aggregation.")

        # Apply the aggregated update to the current global model state
        current_global_state = self.model.state_dict()
        new_global_state = {}

        # Normalize the aggregated delta by the denominator
        if denominator_sum > 0:
            for key in aggregated_delta:
                 aggregated_delta[key] /= denominator_sum
        # else: aggregated_delta remains zero if denominator is zero

        # Apply update: theta_{t+1} = theta_t - aggregated_update
        for key in current_global_state:
             # Ensure devices match for subtraction
             delta_param = aggregated_delta.get(key, torch.zeros_like(current_global_state[key])).to(current_global_state[key].device)
             new_global_state[key] = current_global_state[key] - delta_param
        
        return new_global_state

# Fed-CO2 Implementation
class FedCO2Strategy(FedAvgStrategy):
    def __init__(self, model, clients, device, lambda_co2=1.0):
        """
        Initialize Fed-CO2 strategy.
        
        Args:
            model: Global model (online model)
            clients: List of clients
            device: Device for computation
            lambda_co2: Weighting factor for the cooperation loss term
        """
        super(FedCO2Strategy, self).__init__(model, clients, device)
        self.lambda_co2 = lambda_co2
        # Store offline models for each client (initialized as a copy of the initial global model)
        self.offline_models = {client.client_id: deepcopy(model).to(device) for client in clients}
        print(f"FedCO2: Initialized offline models for {len(self.offline_models)} clients.")

    def local_update(self, client, global_model, local_epochs, lr):
        """
        Perform local update for Fed-CO2.
        Trains the online model using standard loss + cooperation loss with the offline model.
        Updates the offline model using only the standard loss.
        
        Args:
            client: Client to update
            global_model: Current global model object (online model)
            local_epochs: Number of local epochs
            lr: Learning rate
            
        Returns:
            dict: {'state_dict': Updated state dict of the online model, 'client': client object}
        """
        # Get the client's offline model
        if client.client_id not in self.offline_models:
            # Initialize if missing (e.g., if clients change dynamically, though not typical for FedCO2)
            self.offline_models[client.client_id] = deepcopy(self.model).to(self.device)
            print(f"FedCO2: Initialized missing offline model for client {client.client_id}")
            
        offline_model = self.offline_models[client.client_id]
        offline_model.train()
        offline_model.to(self.device) # Ensure offline model is on the correct device

        # Create a copy of the global model to train as the online model locally
        online_model = deepcopy(global_model)
        online_model.train()
        online_model.to(self.device) # Ensure online model is on the correct device

        # Optimizers for both models
        optimizer_online = torch.optim.Adam(online_model.parameters(), lr=lr)
        optimizer_offline = torch.optim.Adam(offline_model.parameters(), lr=lr)

        criterion = nn.CrossEntropyLoss()
        # KL Divergence loss expects log-probabilities as input and probabilities as target.
        cooperation_criterion = nn.KLDivLoss(reduction='batchmean', log_target=False) # Target (offline) is probabilities

        # print(f"Client {client.client_id}: Starting Fed-CO2 local update.")
        for epoch in range(local_epochs):
            for data, target in client.dataloader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Detect sequence data first to consistently apply the same logic throughout
                is_sequence = False
                
                # --- Update Offline Model ---
                optimizer_offline.zero_grad()
                offline_output = offline_model(data)
                
                # Check if this is sequence data (e.g., Shakespeare dataset)
                is_sequence = len(offline_output.shape) == 3 or len(data.shape) == 2
                
                # Store sequence shape info for consistent reshaping
                seq_vocab_size = None
                if is_sequence:
                    seq_vocab_size = offline_output.size(-1)
                    batch_size = offline_output.size(0)
                    seq_len = offline_output.size(1)
                    
                    # Reshape for loss calculation
                    offline_output = offline_output.view(-1, seq_vocab_size)
                    offline_target = target.view(-1)
                else:
                    offline_target = target
                
                loss_offline = criterion(offline_output, offline_target)
                loss_offline.backward()
                optimizer_offline.step()

                # --- Update Online Model ---
                # When working with sequence data, we need to carefully handle the shapes
                optimizer_online.zero_grad()
                online_output = online_model(data)
                
                # Ensure consistent reshaping for online model
                if is_sequence and seq_vocab_size is not None:
                    online_output_flat = online_output.view(-1, seq_vocab_size)
                    online_target = target.view(-1)
                else:
                    online_output_flat = online_output
                    online_target = target
                
                # Calculate CE loss with properly shaped tensors
                loss_online_ce = criterion(online_output_flat, online_target)
                
                # Re-evaluate offline model for cooperation loss
                with torch.no_grad():
                    offline_output_coop = offline_model(data).detach()
                
                # Process cooperation loss with properly shaped tensors
                if is_sequence and seq_vocab_size is not None:
                    # Ensure both tensors have the same shape before KL div
                    log_online_probs = F.log_softmax(online_output_flat, dim=1)
                    
                    # Make sure offline_output_coop is also properly reshaped
                    offline_output_coop_flat = offline_output_coop.view(-1, seq_vocab_size)
                    offline_probs = F.softmax(offline_output_coop_flat, dim=1)
                else:
                    log_online_probs = F.log_softmax(online_output, dim=1)
                    offline_probs = F.softmax(offline_output_coop, dim=1)
                
                loss_cooperation = cooperation_criterion(log_online_probs, offline_probs)
                
                # Combined loss for the online model
                total_loss_online = loss_online_ce + self.lambda_co2 * loss_cooperation
                total_loss_online.backward()
                optimizer_online.step()

        # Update the stored offline model state with the newly trained one
        self.offline_models[client.client_id].load_state_dict(offline_model.state_dict())

        # Return only the state dict of the updated online model
        return {'state_dict': online_model.state_dict(), 'client': client}

    # Fed-CO2 uses standard FedAvg aggregation, so inherits aggregate from FedAvgStrategy.

# FedFed Implementation - Placeholder, Needs VAE logic
class FedFedStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, vae_model=None, lambda_fd=1.0, sensitive_ratio=0.5):
        """
        Initialize FedFed strategy. (Placeholder Implementation)
        Requires a separate VAE model and logic for feature partitioning/combination.
        
        Args:
            model: Global model for the main task
            clients: List of clients
            device: Device for computation
            vae_model: Pre-trained or initialized VAE model for feature distillation
            lambda_fd: Weighting factor for potential feature distillation loss
            sensitive_ratio: Placeholder for determining the split between sensitive/robust features
        """
        super(FedFedStrategy, self).__init__(model, clients, device)
        self.lambda_fd = lambda_fd
        self.sensitive_ratio = sensitive_ratio 
        
        self.vae_model = vae_model 
        if self.vae_model:
            self.vae_model.to(self.device)
            self.vae_model.eval() 
            print("FedFed: VAE model provided and set to eval mode.")
        else:
            print("FedFed: WARNING - No VAE model provided. Feature distillation cannot occur.")
            
        self.shared_sensitive_features = None # Placeholder for aggregated sensitive features
        print("FedFed: Strategy initialized (Placeholder).")

    def partition_features(self, data):
        """ Placeholder: Returns all data as robust """
        if not self.vae_model:
            return data, None 
        # --- Add actual VAE-based partitioning logic here ---
        # print("FedFed partition_features: Using placeholder logic.")
        robust_features = data 
        sensitive_features = None 
        return robust_features, sensitive_features

    def combine_features(self, local_robust_features, shared_sensitive_features):
        """ Placeholder: Returns local robust features """
        if shared_sensitive_features is None:
            return local_robust_features
        # --- Add actual feature combination logic here ---
        print("FedFed combine_features: Using placeholder logic.")
        combined_features = local_robust_features 
        return combined_features

    def local_update(self, client, global_model, local_epochs, lr):
        """
        Perform local update for FedFed (Placeholder).
        """
        local_model = deepcopy(global_model)
        local_model.train()
        local_model.to(self.device)
        optimizer = torch.optim.Adam(local_model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        client_sensitive_features = [] # Placeholder

        # print(f"Client {client.client_id}: Starting FedFed local update (Placeholder).")
        for epoch in range(local_epochs):
            # --- Modify dataloader iteration --- 
            for batch_data in client.dataloader:
                # Check batch structure
                is_text_batch = isinstance(batch_data, (list, tuple)) and len(batch_data) == 3
                
                if is_text_batch:
                    # AG News: (target, data, offsets)
                    target, data, offsets = batch_data
                    data, target = data.to(self.device), target.to(self.device)
                    offsets = offsets.to(self.device)
                elif isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
                    # Standard: (data, target)
                    data, target = batch_data
                    data, target = data.to(self.device), target.to(self.device)
                    offsets = None # No offsets for standard data
                else:
                    print(f"Warning (FedFed): Skipping unexpected batch format: {type(batch_data)}")
                    continue

                # Check for empty tensors
                if data.numel() == 0 or target.numel() == 0:
                    continue
                # --- End modification --- 

                # 1. Partition features (Placeholder - Passes original data)
                robust_features, sensitive_features = self.partition_features(data)
                if sensitive_features is not None:
                    # Need mechanism to handle sensitive features (e.g., send to server)
                     # client_sensitive_features.append(sensitive_features.cpu()) 
                     pass

                # 2. Combine features (Placeholder - needs shared features from server)
                current_shared_features = self.shared_sensitive_features # Placeholder
                combined_data = self.combine_features(robust_features, current_shared_features) # Still uses potentially partitioned data

                # 3. Train main model
                optimizer.zero_grad()
                # --- Modify model call based on batch type --- 
                if is_text_batch:
                    # Use original data/offsets for model if partitioning is placeholder
                    output = local_model(data, offsets) 
                else:
                    # Use combined_data if partitioning/combination logic is implemented
                    # output = local_model(combined_data) 
                    output = local_model(data) # Use original data if combine is placeholder
                # --- End modification --- 
                
                # Check if this is sequence data (e.g., Shakespeare dataset)
                is_sequence = len(output.shape) == 3 # Updated check
                if is_sequence:
                    # Handle sequence data by reshaping
                    current_vocab_size = output.size(-1)
                    output_flat = output.view(-1, current_vocab_size)  # Shape: (batch*seq_len, vocab_size)
                    target_flat = target.view(-1)  # Shape: (batch*seq_len)
                else:
                    output_flat = output
                    target_flat = target
                
                loss = criterion(output_flat, target_flat)

                # Optional: Add feature distillation loss if VAE is used
                # loss += self.lambda_fd * calculate_fd_loss(...) 
                
                loss.backward()
                optimizer.step()

            # print(f"Client {client.client_id}: Epoch {epoch+1}/{local_epochs} completed (Placeholder).")

        # Aggregate collected sensitive features (Placeholder)
        aggregated_sensitive = None # Replace with actual aggregation if implemented
            
        # print(f"Client {client.client_id}: Local update finished (Placeholder).")
        # Return model update and sensitive features (as None in placeholder)
        return {'state_dict': local_model.state_dict(), 'sensitive_features': aggregated_sensitive, 'client': client}


    def aggregate(self, client_updates):
        """
        Aggregate model updates and potentially shared sensitive features (Placeholder).
        
        Args:
            client_updates: List of dictionaries from local_update.
            
        Returns:
            global_state: Aggregated state dict for the main model
        """
        print("FedFed: Starting aggregation (Placeholder).")
        # Separate model states and sensitive features
        model_states_with_client = [{'state_dict': update['state_dict'], 'client': update['client']} for update in client_updates]
        # sensitive_features_list = [update['sensitive_features'] for update in client_updates if update.get('sensitive_features') is not None]

        # 1. Aggregate model states (standard FedAvg)
        global_state = super().aggregate(model_states_with_client) 
        print("FedFed: Aggregated model states (using FedAvg).")

        # 2. Aggregate sensitive features (Placeholder)
        # if sensitive_features_list:
        #     # --- Add logic to aggregate sensitive features ---
        #     # self.shared_sensitive_features = aggregate_logic(sensitive_features_list)
        #     print("FedFed: Sensitive feature aggregation placeholder executed.")
        # else:
        #     print("FedFed: No sensitive features received for aggregation.")
            
        return global_state 