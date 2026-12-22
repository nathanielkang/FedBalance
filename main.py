import os
import sys
import argparse
import time
import traceback # Required for error logging
import random
import torch  # Import torch early
import timm  # Import timm for ViT models
import gc    # For memory management
from copy import deepcopy

# Parse only the GPU argument early
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--gpu_id', type=int, default=-1, help='ID of GPU to use (-1 for all GPUs, >=0 for specific GPU)')
temp_args, _ = parser.parse_known_args()

# Set CUDA_VISIBLE_DEVICES based on argument
if torch.cuda.is_available():
    if temp_args.gpu_id == -1:
        # Use all available GPUs
        num_gpus = torch.cuda.device_count()
        if num_gpus > 0:
            # Don't set CUDA_VISIBLE_DEVICES - this makes all GPUs visible
            print(f"*** Using all {num_gpus} available GPUs ***")
        else:
            print("*** CUDA available but no GPUs detected - using CPU ***")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        # Use specific GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = str(temp_args.gpu_id)
        print(f"*** Set CUDA_VISIBLE_DEVICES to {temp_args.gpu_id} ***")
else:
    print("*** CUDA not available - will use CPU ***")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Import other libraries
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import multiprocessing
from torch.utils.data import Subset # Added for text dataset client creation

# Set start method to spawn
if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)

# Check if GPUs are available and print detailed info
if torch.cuda.is_available():
    num_gpus = torch.cuda.device_count()
    print(f"*** PyTorch can see {num_gpus} GPU(s) ***")
    for i in range(num_gpus):
        print(f"*** GPU {i}: {torch.cuda.get_device_name(i)} ***")
    
    # Configure device(s) to use
    use_cuda = num_gpus > 0
    if use_cuda:
        # Determine the single device to use
        target_gpu_id = 0 # Default to GPU 0
        if temp_args.gpu_id >= 0: # User specified a valid GPU
            target_gpu_id = temp_args.gpu_id # Use the specified one (CUDA_VISIBLE_DEVICES handles mapping)
        device = torch.device(f"cuda:{target_gpu_id}")
        use_multi_gpu = False # Ensure multi-GPU is always false now
        print(f"*** Using single device: {device} (Physical GPU requested: {temp_args.gpu_id}) ***")
    else:
        device = torch.device("cpu")
        use_multi_gpu = False
        print("*** No GPU detected, using CPU instead ***")
else:
    device = torch.device("cpu")
    use_multi_gpu = False
    print("*** CUDA not available, using CPU instead ***")

try:
    from models.neural_networks import (
        MNISTNet, CIFAR10Net, CIFAR100Net, SVHNNet,
        CelebANet, ShakespeareLSTM, AdultNet, CovertypeNet, CreditNet,
        GenericVAE
    )
    from utils.data_loader import load_dataset
    from utils.evaluation import evaluate_loss, evaluate_accuracy
    from data.client import Client
    from data.server import Server
    from strategies.federated_strategies import (
        FedAvgStrategy, FedProxStrategy, MOONStrategy, FedBalanceStrategy, FedNovaStrategy,
        FedCO2Strategy,
        FedFedStrategy,
    )
    # Import AG News model correctly
    from models.neural_networks import AGNewsNet
except ImportError as e:
    print(f"Import error: {e}")
    print(f"Current directory: {os.getcwd()}")
    print(f"Python path: {sys.path}")
    sys.exit(1)

try:
    import torchvision
    import timm
    print(f"Successfully imported timm v{timm.__version__}")
except ImportError as e:
    print(f"WARNING: Failed to import timm: {e}")
    print("You might need to install it with 'pip install timm' to use ViT models for CIFAR-100")

def main():
    try:
        # Create the complete parser with all arguments
        full_parser = argparse.ArgumentParser(description="Federated Learning Simulation")
        
        # General arguments
        full_parser.add_argument('--gpu_id', type=int, default=temp_args.gpu_id, 
                      help='ID of GPU to use (-1 for all GPUs, >=0 for specific GPU)')
        full_parser.add_argument('--dataset', type=str, default='mnist', 
                      choices=['mnist', 'cifar10', 'cifar100', 'svhn', 'celeba', 'shakespeare', 'adult', 'covertype', 'credit', 'ag_news'],
                      help='Dataset to use for simulation')
        full_parser.add_argument('--num_clients', type=int, default=10,
                      help='Number of clients')
        full_parser.add_argument('--rounds', type=int, default=5,
                      help='Number of communication rounds')
        full_parser.add_argument('--local_epochs', type=int, default=5,
                      help='Number of local epochs')
        full_parser.add_argument('--batch_size', type=int, default=32,
                      help='Batch size for local training')
        full_parser.add_argument('--lr', type=float, default=0.001,
                      help='Learning rate for local training')
        full_parser.add_argument('--dirichlet_alpha', type=float, default=0.1,
                      help='Parameter controlling data heterogeneity in Dirichlet distribution (for non-Shakespeare datasets)')
        full_parser.add_argument('--seed', type=int, default=42,
                      help='Random seed')
        full_parser.add_argument('--strategy', type=str, default='all',
                      choices=['fedavg', 'fedprox', 'moon', 'fedbalance', 'fednova', 'fedco2', 'fedfed', 'all'],
                      help='Strategy to run')

        # Strategy-specific arguments
        full_parser.add_argument('--fedprox_mu', type=float, default=0.01, help='Proximal term coefficient for FedProx')
        full_parser.add_argument('--moon_mu', type=float, default=1.0, help='Contrastive loss weight for MOON')
        full_parser.add_argument('--moon_temp', type=float, default=0.5, help='Temperature parameter for MOON contrastive loss')
        full_parser.add_argument('--fednova_momentum', type=float, default=0.9, help='Momentum for FedNova local SGD optimizer')
        full_parser.add_argument('--fedco2_lambda', type=float, default=1.0, help='Cooperation loss weight for Fed-CO2')
        
        # FedBalance arguments (aligned with manuscript and strategy class)
        full_parser.add_argument('--fedbalance_alpha', type=float, default=0.5, help='Weighting factor for FedBalance dual-weight aggregation (alpha in Eq. 7)')
        full_parser.add_argument('--gamma', type=float, default=1.0, help='UCB exploration factor for FedBalance client selection (gamma in Eq. 6)')
        full_parser.add_argument('--n_min', type=int, default=1, help='Minimum samples per class for FedBalance client eligibility')
        full_parser.add_argument('--delta', type=float, default=1e-6, help='Small constant for FedBalance diversity measure stability (delta in Eq. 8)')
        full_parser.add_argument('--epsilon', type=float, default=1e-6, help='Small constant for FedBalance class-balanced loss stability (epsilon in Eq. 10)')
        full_parser.add_argument('--l2_reg', type=float, default=1e-5, help='L2 regularization strength (weight decay) for FedBalance local optimizer')
        full_parser.add_argument('--max_weight_clip', type=float, default=None, help='Maximum norm for weight clipping in FedBalance (default: uses strategy internal default)')
        
        # Add new adaptive gamma arguments
        full_parser.add_argument('--adaptive_gamma', action='store_true', help='Use adaptive gamma scheduling for FedBalance')
        full_parser.add_argument('--initial_gamma', type=float, default=None, help='Initial gamma value for adaptive gamma (default: uses gamma value)')
        full_parser.add_argument('--final_gamma', type=float, default=None, help='Final gamma value for adaptive gamma (default: 30%% of gamma)')
        full_parser.add_argument('--gamma_decay_rounds', type=int, default=300, help='Number of rounds over which to decay gamma')
        full_parser.add_argument('--decay_type', type=str, default='cosine', choices=['linear', 'exponential', 'cosine'], help='Type of gamma decay schedule')
        full_parser.add_argument('--auto_adjust_gamma', action='store_true', help='Automatically adjust gamma based on improvement')

        # FedFed arguments (placeholder)
        full_parser.add_argument('--fedfed_lambda_fd', type=float, default=1.0, help='Feature distillation loss weight for FedFed (placeholder)')
        full_parser.add_argument('--fedfed_sensitive_ratio', type=float, default=0.5, help='Sensitive feature ratio for FedFed (placeholder)')
        
        # Fine-tuning arguments (kept separate, logic moved from FedBalance)
        # full_parser.add_argument('--fine_tune', action='store_true',
        #               help='Whether to perform centralized fine-tuning after federated training')
        # full_parser.add_argument('--fine_tune_epochs', type=int, default=5,
        #               help='Number of epochs for centralized fine-tuning')
        # full_parser.add_argument('--fine_tune_lr', type=float, default=0.001,
        #               help='Learning rate for centralized fine-tuning')
        
        # Make participation_rate default to 0.1 if not specified or invalid later
        full_parser.add_argument('--participation_rate', type=float, default=0.1, 
                  help='Percentage of total clients to select per round (0.0-1.0).')
        
        args = full_parser.parse_args()

        # Adjust batch size for CIFAR-100 to avoid memory issues
        if args.dataset == 'cifar100' and args.batch_size > 16:
            original_batch_size = args.batch_size
            args.batch_size = 16
            print(f"Reducing batch size for CIFAR-100 from {original_batch_size} to {args.batch_size} to avoid memory issues")

        # Set random seed for reproducibility
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        # Device is already set at the top level of the script
        print(f"Training {args.dataset} with {args.strategy} strategy on GPU {temp_args.gpu_id}")
        
        # Load dataset and model
        print("Loading dataset...")
        train_dataset, test_dataset = load_dataset(args.dataset)
        
        # Apply special transforms for CIFAR-100 when using ViT
        if args.dataset == 'cifar100':
            print("Applying ViT-specific transforms for CIFAR-100 (224x224)...")
            vit_transforms = transforms.Compose([
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            
            # Set the transform attributes
            if hasattr(train_dataset, 'transform'):
                train_dataset.transform = vit_transforms
                print("Set train_dataset.transform successfully")
            else:
                print("Warning: train_dataset does not have a 'transform' attribute to set for ViT")
                
            if hasattr(test_dataset, 'transform'):
                test_dataset.transform = vit_transforms
                print("Set test_dataset.transform successfully")
            else:
                print("Warning: test_dataset does not have a 'transform' attribute to set for ViT")
        
        print(f"Dataset loaded. Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")
        
        # Define strategies to run
        strategies = {
            'fedavg': FedAvgStrategy,
            'fedprox': FedProxStrategy,
            'moon': MOONStrategy,
            'fedbalance': FedBalanceStrategy,
            'fednova': FedNovaStrategy,
            'fedco2': FedCO2Strategy,
            'fedfed': FedFedStrategy
        }
        
        # Run selected strategy or all strategies
        strategies_to_run = {args.strategy: strategies[args.strategy]} if args.strategy != 'all' else strategies
        
        # Run each strategy
        for strategy_name, strategy_class in strategies_to_run.items():
            print(f"\nRunning {strategy_name.upper()} strategy...")
            strategy_start_time = time.time()
            
            # --- Best Model Tracking Variables (reimplement here if needed) ---
            # best_val_loss = float('inf')
            # best_model_state_dict = None
            # patience_counter = 0
            # patience = 5 # Example patience value
            
            try:
                # Create model for this strategy
                print("Creating model...")
                if args.dataset == 'mnist':
                    model = MNISTNet()
                elif args.dataset == 'cifar10':
                    model = CIFAR10Net()
                elif args.dataset == 'cifar100':
                    try:
                        # Use a ViT model for CIFAR-100
                        print("Using ViT model for CIFAR-100...")
                        if 'timm' not in sys.modules:
                            raise ImportError("timm module not found but required for ViT models")
                        
                        model_name = 'vit_tiny_patch16_224.augreg_in21k_ft_in1k'
                        model = timm.create_model(
                            model_name,
                            pretrained=True,
                            num_classes=100,
                            img_size=224  # Match the transforms
                        )
                        print(f"ViT model loaded successfully: {model_name}")
                        
                        # Test forward pass with random data to verify model works
                        if torch.cuda.is_available():
                            dummy_input = torch.randn(1, 3, 224, 224).to(device)
                            model.eval()
                            with torch.no_grad():
                                _ = model(dummy_input)
                            print("Test forward pass successful with 224x224 input")
                            
                            # Aggressively clean up memory
                            del dummy_input
                            torch.cuda.empty_cache()
                            gc.collect()
                    except Exception as vit_error:
                        print(f"Error initializing ViT model: {vit_error}")
                        print(traceback.format_exc())
                        print("Falling back to standard CIFAR100Net")
                        model = CIFAR100Net()
                elif args.dataset == 'svhn':
                    model = SVHNNet()
                elif args.dataset == 'celeba':
                    model = CelebANet()
                elif args.dataset == 'shakespeare':
                    vocab_size = train_dataset.vocab_size
                    model = ShakespeareLSTM(vocab_size=vocab_size)
                elif args.dataset == 'adult':
                    model = AdultNet()
                elif args.dataset == 'covertype':
                    # model = CovertypeNet()
                    # --- Use ResNet18 for Covertype --- 
                    print("Using ResNet18 model for Covertype...")
                    num_classes = 7
                    # Load pretrained ResNet18
                    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
                    
                    # Get number of input features for Covertype (typically 54)
                    # Try to infer from dataset, default to 54 if fails
                    input_features = 54 # Default
                    try:
                        sample_data, _ = train_dataset[0]
                        if isinstance(sample_data, torch.Tensor):
                            input_features = sample_data.shape[0]
                        else:
                            # Assuming numpy array or list
                            input_features = len(sample_data)
                        print(f"Inferred input features for Covertype: {input_features}")
                    except Exception as e:
                        print(f"Warning: Could not infer input features for Covertype, using default {input_features}. Error: {e}")
                    
                    # Modify the first convolutional layer to accept the correct number of input features
                    # ResNet's first layer is model.conv1
                    # Original conv1: Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
                    # We need to adapt this for 1D tabular data. A common approach is to treat the features
                    # as a 1xN input image or use a linear layer first.
                    # Simpler approach: Replace conv1 and initial layers with a Linear layer.
                    
                    # Replace the first conv layer and maxpool with an initial Linear layer + activation + BN
                    model.conv1 = nn.Identity() # Remove original conv1
                    model.bn1 = nn.Identity()
                    model.relu = nn.Identity()
                    model.maxpool = nn.Identity()
                    
                    # Replace the final fully connected layer (model.fc)
                    num_ftrs = model.fc.in_features
                    # We need an initial linear layer to project input_features to num_ftrs expected by later ResNet layers
                    # (This is tricky as ResNet expects spatial data)
                    # Alternative: Use ResNet structure but replace conv layers with linear?
                    
                    # Simplest adaptation: Ignore ResNet body, just use a new FC head after an initial embedding layer
                    # This deviates significantly from using ResNet structure.
                    
                    # Let's try adapting the FC layer *assuming* some upstream process converts tabular -> image-like or feature vector
                    # If data is just a flat vector of `input_features`: 
                    # We cannot directly use ResNet18 pretrained on images.
                    # Instead, let's redefine model completely for Covertype using a simpler MLP.
                    # If we *must* use ResNet, it requires significant data reshaping/embedding not done here.
                    
                    print("Reverting to a simple MLP for Covertype as ResNet18 is unsuitable for direct tabular use.")
                    model = CovertypeNet() # Fall back to the original CovertypeNet
                    # --- End ResNet18 attempt ---
                elif args.dataset == 'credit':
                    model = CreditNet()
                elif args.dataset == 'ag_news': # Added AG News
                    if not hasattr(train_dataset, 'vocab_size'):
                        raise ValueError("AG News train_dataset missing 'vocab_size'. Check data loader.")
                    if not hasattr(train_dataset, 'num_classes'):
                        raise ValueError("AG News train_dataset missing 'num_classes'. Check data loader.")
                    model = AGNewsNet(vocab_size=train_dataset.vocab_size, num_class=train_dataset.num_classes)
                else:
                    raise ValueError(f"Unknown dataset: {args.dataset}")
                
                model = model.to(device)
                # Apply DataParallel if using multiple GPUs
                # if use_multi_gpu:
                #     model = nn.DataParallel(model)
                #     print(f"Model wrapped with DataParallel for multi-GPU training")
                    
                print(f"Model created and moved to {device}")
                if temp_args.gpu_id >= 0:
                    print(f"(physical GPU: {temp_args.gpu_id})")
                # elif use_multi_gpu:
                #     print(f"(distributed across {num_gpus} GPUs)")
                
                # Create clients
                print(f"Creating clients, all will use device {device}...")
                if temp_args.gpu_id >= 0:
                    print(f"(physical GPU: {temp_args.gpu_id})")
                # elif use_multi_gpu:
                #     print(f"(distributed across {num_gpus} GPUs)")
                clients = []
                
                if args.dataset == 'shakespeare':
                    total_samples = len(train_dataset)
                    samples_per_client = total_samples // args.num_clients
                    for i in range(args.num_clients):
                        start_idx = i * samples_per_client
                        end_idx = start_idx + samples_per_client if i < args.num_clients - 1 else total_samples
                        indices = list(range(start_idx, end_idx))
                        client = Client(client_id=i, dataset=train_dataset, indices=indices, device=device)
                        clients.append(client)
                        print(f"Created client {i} with {len(indices)} samples, using device {device}")
                else:
                    # Classification dataset handling with Dirichlet distribution
                    min_samples_per_client = 16 # Consider making this an arg?
                    indices = list(range(len(train_dataset)))
                    np.random.shuffle(indices)

                    # Determine number of classes
                    if hasattr(train_dataset, 'num_classes'):
                        num_classes = train_dataset.num_classes
                        print(f"Using num_classes={num_classes} from dataset attribute.")
                    elif args.dataset == 'covertype': num_classes = 7
                    elif args.dataset in ['adult', 'credit']: num_classes = 2
                    elif args.dataset == 'cifar100': num_classes = 100
                    elif args.dataset in ['mnist', 'cifar10', 'svhn']: num_classes = 10
                    elif hasattr(train_dataset, 'classes'): num_classes = len(train_dataset.classes)
                    else: raise ValueError(f"Cannot determine number of classes for dataset: {args.dataset}")

                    class_indices = {i: [] for i in range(num_classes)}

                    print("Processing labels for Dirichlet distribution...")
                    # --- Handle label extraction based on dataset type ---
                    if args.dataset == 'ag_news': # REMOVED 'imdb' from this check
                        # For text datasets loaded via TextClassificationDataset
                        if hasattr(train_dataset, '_labels'):
                            # Access internal labels (already 0-indexed)
                            labels = [label.item() for label in train_dataset._labels]
                            if len(labels) != len(train_dataset):
                                raise ValueError(f"Label mismatch in {args.dataset}: {len(labels)} vs {len(train_dataset)}")
                            print(f"Extracted {len(labels)} labels directly from {args.dataset} TextClassificationDataset.")
                        else:
                            raise ValueError(f"{args.dataset} train_dataset missing '_labels'. Check data loader.")
                        # Original indices are just 0 to len(train_dataset)-1
                        original_indices = list(range(len(train_dataset)))
                    elif hasattr(train_dataset, 'targets'): # Standard torchvision
                        labels_data = train_dataset.targets
                        if isinstance(labels_data, torch.Tensor): labels = labels_data.numpy()
                        else: labels = np.array(labels_data)
                        original_indices = list(range(len(train_dataset)))
                        print(f"Extracted labels from dataset.targets (length {len(labels)}).")

                    elif hasattr(train_dataset, 'labels'): # Alternative attribute
                        labels_data = train_dataset.labels
                        if isinstance(labels_data, torch.Tensor): labels = labels_data.numpy()
                        else: labels = np.array(labels_data)
                        original_indices = list(range(len(train_dataset)))
                        print(f"Extracted labels from dataset.labels (length {len(labels)}).")

                    # Handle Subset case (important if train_dataset itself is already a Subset)
                    elif isinstance(train_dataset, Subset):
                        base_dataset = train_dataset.dataset
                        subset_indices = train_dataset.indices
                        labels_data = None
                        if hasattr(base_dataset, 'targets'): labels_data = base_dataset.targets
                        elif hasattr(base_dataset, 'labels'): labels_data = base_dataset.labels
                        else:
                            raise ValueError(f"Underlying dataset {type(base_dataset)} for Subset missing labels.")

                        if isinstance(labels_data, torch.Tensor): base_labels = labels_data.numpy()
                        else: base_labels = np.array(labels_data)

                        labels = base_labels[subset_indices] # Get labels corresponding to the subset
                        original_indices = subset_indices # Use the subset's indices
                        print(f"Extracted labels from Subset (length {len(labels)}).")

                    else:
                        raise ValueError(f"Unsupported dataset type or cannot access labels: {type(train_dataset)}")
                    # --- End label extraction ---

                    # Group original indices by class
                    for idx, label in zip(original_indices, labels):
                        # Handle potential non-integer labels (e.g., from SVHN) or already 0-indexed text labels
                        label_int = int(label)
                        if 0 <= label_int < num_classes:
                             class_indices[label_int].append(idx)
                        else:
                             print(f"Warning: Skipping label {label} (int: {label_int}) outside expected range [0, {num_classes-1}] at original index {idx}")

                    print(f"Distributing {len(original_indices)} data points to {args.num_clients} clients using Dirichlet (alpha={args.dirichlet_alpha})...")
                    client_indices = {i: [] for i in range(args.num_clients)}

                    for k in range(num_classes):
                        indices_for_class_k = class_indices[k]
                        if not indices_for_class_k: continue

                        num_remaining = len(indices_for_class_k)
                        if num_remaining == 0: continue

                        np.random.shuffle(indices_for_class_k) # Shuffle indices within the class

                        proportions = np.random.dirichlet(np.repeat(args.dirichlet_alpha, args.num_clients))
                        proportions = proportions * num_remaining
                        proportions = proportions.astype(int)

                        # Adjust rounding errors to match num_remaining exactly
                        diff = num_remaining - sum(proportions)
                        assigned_indices = np.zeros(args.num_clients, dtype=int)
                        while diff > 0:
                            # Add to clients proportionally to their current allocation (or randomly if all zero)
                            if np.sum(proportions) > 0:
                                prob_dist = proportions / np.sum(proportions)
                            else:
                                prob_dist = np.ones(args.num_clients) / args.num_clients
                            chosen_client = np.random.choice(args.num_clients, p=prob_dist)
                            proportions[chosen_client] += 1
                            diff -= 1
                        while diff < 0:
                            # Subtract from clients with positive counts proportionally
                            positive_indices = np.where(proportions > 0)[0]
                            if not len(positive_indices):
                                print("Warning: Dirichlet rounding error - trying to subtract from zero counts.")
                                break # Avoid infinite loop
                            prob_dist = proportions[positive_indices] / np.sum(proportions[positive_indices])
                            chosen_client_idx = np.random.choice(len(positive_indices), p=prob_dist)
                            chosen_client = positive_indices[chosen_client_idx]
                            proportions[chosen_client] -= 1
                            diff += 1

                        # Assign actual data indices
                        start_idx_in_class = 0
                        for j, prop in enumerate(proportions):
                            if prop > 0:
                                end_idx_in_class = start_idx_in_class + prop
                                # Ensure we don't go out of bounds
                                end_idx_in_class = min(end_idx_in_class, len(indices_for_class_k))
                                client_indices[j].extend(indices_for_class_k[start_idx_in_class:end_idx_in_class])
                                start_idx_in_class = end_idx_in_class
                                if start_idx_in_class >= len(indices_for_class_k):
                                    break # Added break if we've assigned all indices for this class

                    # --- Create clients, ensuring min samples and using Subsets for text --- 
                    active_clients = []
                    for i in range(args.num_clients):
                        indices_for_client_i = client_indices[i]
                        
                        # Adjust min_samples threshold for IMDb (REMOVED)
                        # min_samples_this_client = 8 if args.dataset == 'imdb' else min_samples_per_client
                        min_samples_this_client = min_samples_per_client 
                        
                        if len(indices_for_client_i) >= min_samples_this_client:
                            # Use Subset for text datasets, standard indexing otherwise
                            if args.dataset == 'ag_news': # REMOVED 'imdb' from this check
                                # The indices_for_client_i are the *original* indices from the full dataset
                                client_subset = Subset(train_dataset, indices_for_client_i)
                                client = Client(client_id=i, dataset=client_subset, indices=None, device=device) # Pass subset, indices=None
                            else:
                                # Standard approach for image/tabular datasets
                                client = Client(client_id=i, dataset=train_dataset, indices=indices_for_client_i, device=device)

                            active_clients.append(client)
                            print(f"Created client {i} with {len(indices_for_client_i)} samples, using device {device}")
                        else:
                            print(f"Warning: Client {i} has insufficient samples ({len(indices_for_client_i)} < {min_samples_this_client}), skipping...")
                    clients = active_clients # Use only clients with enough samples

                if not clients:
                    raise ValueError("No clients were created. Please check the data distribution parameters.")
                
                print(f"\nCreated {len(clients)} clients with sufficient samples")

                # Create strategy instance
                print(f"Initializing {strategy_name} strategy...")
                strategy_args = {'model': model, 'clients': clients, 'device': device}
                
                if strategy_name == 'fedprox':
                    strategy_args['mu'] = args.fedprox_mu
                elif strategy_name == 'moon':
                    strategy_args['mu'] = args.moon_mu
                    strategy_args['temperature'] = args.moon_temp
                elif strategy_name == 'fednova':
                    strategy_args['momentum'] = args.fednova_momentum
                elif strategy_name == 'fedco2':
                    strategy_args['lambda_co2'] = args.fedco2_lambda
                elif strategy_name == 'fedbalance':
                    strategy_args.update({
                        'alpha': args.fedbalance_alpha,
                        'gamma': args.gamma,
                        'n_min': args.n_min,
                        'delta': args.delta,
                        'epsilon': args.epsilon,
                        'l2_reg': args.l2_reg
                    })
                    if args.max_weight_clip is not None:
                        strategy_args['max_weight_clip'] = args.max_weight_clip
                    
                    # Add adaptive gamma parameters if enabled
                    if args.adaptive_gamma or args.auto_adjust_gamma:
                        strategy_args.update({
                            'adaptive_gamma': args.adaptive_gamma,
                            'initial_gamma': args.initial_gamma,
                            'final_gamma': args.final_gamma,
                            'gamma_decay_rounds': args.gamma_decay_rounds,
                            'decay_type': args.decay_type,
                            'auto_adjust_gamma': args.auto_adjust_gamma
                        })
                elif strategy_name == 'fedfed':
                    # Initialize placeholder VAE (replace with actual loading/training)
                    vae_model = None
                    try:
                        sample_data, _ = train_dataset[0]
                        input_dim = np.prod(sample_data.shape)
                        latent_dim = max(10, input_dim // 20)
                        vae_model = GenericVAE(input_dim=input_dim, latent_dim=latent_dim).to(device)
                        print(f"FedFed: Initialized placeholder VAE with input_dim={input_dim}, latent_dim={latent_dim}")
                    except Exception as e:
                        print(f"FedFed: Failed to initialize placeholder VAE - {e}")
                    strategy_args['vae_model'] = vae_model
                    strategy_args['lambda_fd'] = args.fedfed_lambda_fd
                    strategy_args['sensitive_ratio'] = args.fedfed_sensitive_ratio
                
                strategy = strategy_class(**strategy_args)
                print("Strategy initialized successfully")
                
                # Training loop
                results = []
                for round_num in range(args.rounds):
                    round_start_time = time.time()
                    print(f"\nStarting Round {round_num + 1}/{args.rounds}")
                    
                    # Client selection logic now solely based on participation_rate
                    if args.participation_rate > 0 and args.participation_rate <= 1.0:
                        # Calculate number of clients based on participation rate
                        num_clients_this_round = max(1, int(len(clients) * args.participation_rate))
                        print(f"Using participation rate {args.participation_rate:.2f} -> {num_clients_this_round}/{len(clients)} clients")
                    else:
                        # Fallback if participation_rate is invalid
                        default_participation_rate = 0.1
                        print(f"Warning: Invalid participation_rate ({args.participation_rate}). Must be between 0.0 and 1.0. Defaulting to {default_participation_rate:.1f} ({int(len(clients) * default_participation_rate)} clients)")
                        num_clients_this_round = max(1, int(len(clients) * default_participation_rate))

                    selected_clients = strategy.select_clients(num_clients_this_round)
                    if not selected_clients:
                         print("Warning: No clients selected for this round. Skipping.")
                         continue
                    print(f"Selected {len(selected_clients)} clients for this round: {[c.client_id for c in selected_clients]}")
                    
                    # Local training
                    client_updates = []
                    client_times = []
                    client_start_times = []
                    
                    # === Store state BEFORE any local training ===
                    old_state_before_any_local_training = deepcopy(model.state_dict()) 

                    # --- Sequential client training (for debugging) ---
                    for client in selected_clients:
                        try:
                            client_start_time = time.time()
                            client_start_times.append(client_start_time)
                            # print(f"Training client {client.client_id}...") # Removed print
                            
                            # === ADD DEEPCOPY HERE ===
                            model_copy = deepcopy(model)

                            # --- Modified Local Update Call --- 
                            # Get the actual update logic from the client
                            # Pass strategy-specific params if needed (e.g., mu for FedProx)
                            if isinstance(strategy, FedProxStrategy):
                                # Pass the model object, not just state_dict
                                update_result = client.local_update(model_copy, strategy.mu, args.local_epochs, args.lr) 
                            elif isinstance(strategy, MOONStrategy):
                                # MOON needs previous global/local models managed by the strategy
                                update_result = strategy.local_update(client, model_copy, args.local_epochs, args.lr)
                            elif isinstance(strategy, FedBalanceStrategy):
                                # FedBalance's logic is within its local_update
                                update_result = strategy.local_update(client, model_copy, args.local_epochs, args.lr)
                            elif isinstance(strategy, FedNovaStrategy):
                                 # FedNova's logic is within its local_update
                                update_result = strategy.local_update(client, model_copy, args.local_epochs, args.lr)
                            elif isinstance(strategy, FedCO2Strategy):
                                # FedCO2's logic is within its local_update
                                update_result = strategy.local_update(client, model_copy, args.local_epochs, args.lr)
                            elif isinstance(strategy, FedFedStrategy):
                                # FedFed's logic is within its local_update
                                update_result = strategy.local_update(client, model_copy, args.local_epochs, args.lr)
                            elif isinstance(strategy, FedAvgStrategy):
                                # For standard FedAvg, call the client's update method directly
                                # It likely needs the model object, not just state_dict
                                # Assuming client.local_update signature is similar to FedProx, but mu=0
                                update_result = client.local_update(model_copy, 0.0, args.local_epochs, args.lr) 
                            else:
                                # Fallback or error for unknown strategies
                                print(f"Warning: Unknown strategy type {type(strategy)} for local update. Attempting default client update.")
                                # Assuming fallback also needs model object
                                update_result = client.local_update(model_copy, 0.0, args.local_epochs, args.lr)
                            
                            # --- Corrected Handling of Local Update Results --- 
                            packaged_update = None
                            if isinstance(update_result, dict):
                                # Check if it's a strategy-specific dict (FedNova, FedBalance etc.)
                                if 'state_dict' in update_result or 'local_delta' in update_result:
                                    packaged_update = update_result
                                    # Ensure client object is included
                                    if 'client' not in packaged_update:
                                         packaged_update['client'] = client
                                # ELSE: Assume it's the raw state_dict returned by client.local_update
                                else:
                                     packaged_update = {'state_dict': update_result, 'client': client}
                            # Handle case where client.local_update might return something else (unlikely)
                            elif hasattr(update_result, 'keys'): # Check if it looks like a state_dict anyway
                                print("Warning: local_update returned non-dict but has keys. Assuming state_dict.")
                                packaged_update = {'state_dict': update_result, 'client': client}
                            else:
                                print(f"Error: Unexpected local update result type from client {client.client_id}: {type(update_result)}")
                            
                            if packaged_update:
                                client_updates.append(packaged_update)
                            # --- End Corrected Handling --- 
                            
                            client_end_time = time.time()
                            client_times.append(client_end_time)
                            # print(f"Client {client.client_id} training completed in {client_end_time - client_start_time:.2f} seconds") # Removed print

                            # === Clean up the copy ===
                            del model_copy
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache() 
                            gc.collect() # Explicitly call garbage collection
                            
                            # Memory management for CIFAR-100
                            if args.dataset == 'cifar100':
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                gc.collect()
                                if torch.cuda.is_available():
                                    print(f"GPU memory: {torch.cuda.memory_allocated(device)/1e9:.2f}GB after client {client.client_id}")
                        except Exception as e:
                            print(f"Error during local update for client {client.client_id}: {str(e)}")
                            print(traceback.format_exc())
                            continue
                    # --- END sequential section ---
                    
                    # === COMMENT OUT THE DIAGNOSTIC CHECK BELOW ===
                    # === Check if local updates actually differ from initial state ===
                    # if client_updates: # Ensure we have at least one update
                    #     try:
                    #         # Now we know the structure, let's check if the state_dict is different
                    #         first_update = client_updates[0]
                            
                    #         # --- CHOOSE CHECK BASED ON RETURNED FORMAT --- 
                    #         if 'local_delta' in first_update and first_update['local_delta'] is not None:
                    #              # Check delta: Apply delta to original state and compare
                    #              print("Checking if local delta produced change...")
                    #              first_update_delta = first_update['local_delta']
                    #              post_update_state_dict = deepcopy(old_state_before_any_local_training)
                    #              local_update_produced_change = False
                    #              for key in old_state_before_any_local_training:
                    #                  if key in first_update_delta:
                    #                       # Ensure devices match before subtraction
                    #                       delta_tensor = first_update_delta[key].to(post_update_state_dict[key].device)
                    #                       post_update_state_dict[key] = post_update_state_dict[key] - delta_tensor # Apply delta
                    #                       if not torch.equal(old_state_before_any_local_training[key].to(self.device), post_update_state_dict[key].to(self.device)):
                    #                           local_update_produced_change = True
                    #                           # break # Can break early if only checking existence of change
                    #              if not local_update_produced_change:
                    #                   print("\n*** WARNING: First client's local training (delta) did NOT change the model parameters! ***\n")
                    #              else:
                    #                   print("Local training (delta) successfully changed model parameters.")
                    #              state_dict_to_eval = post_update_state_dict # Use the reconstructed state for loss check
                            
                    #         elif 'state_dict' in first_update: 
                    #              # Check state_dict: Direct comparison
                    #              print("Checking if local state_dict produced change...")
                    #              first_update_state_dict = first_update['state_dict']
                    #              local_update_produced_change = False
                    #              for key in old_state_before_any_local_training:
                    #                  if not torch.equal(old_state_before_any_local_training[key], first_update_state_dict[key]):
                    #                       local_update_produced_change = True
                    #                       break
                    #              if not local_update_produced_change:
                    #                  print("\n*** WARNING: First client's local training (state_dict) did NOT change the model parameters! ***\n")
                    #              else:
                    #                   print("Local training (state_dict) successfully changed model parameters.")
                    #              state_dict_to_eval = first_update_state_dict # Use the direct state for loss check
                    #         else:
                    #              print("Warning: Cannot determine update format ('local_delta' or 'state_dict'). Skipping parameter change check.")
                    #              state_dict_to_eval = None
                            
                    #         # --- Check Loss Improvement (Requires state_dict_to_eval) --- 
                    #         if local_update_produced_change and state_dict_to_eval is not None:
                    #             try:
                    #                 client = first_update['client']
                    #                 local_loader = DataLoader(
                    #                     client.dataset, 
                    #                     batch_size=min(args.batch_size, len(client.dataset)) if len(client.dataset) > 0 else 1, 
                    #                     shuffle=False
                    #                 )
                                    
                    #                 # Make a copy of the original model to evaluate loss before training
                    #                 pre_model = deepcopy(model) # Uses model state *before* any local training
                    #                 pre_model.eval()
                                    
                    #                 # Create another model with the client-updated parameters
                    #                 post_model = deepcopy(model) # Start from clean global state
                    #                 post_model.load_state_dict(state_dict_to_eval)
                    #                 post_model.eval()
                                    
                    #                 # Evaluate both models on the same client data
                    #                 with torch.no_grad():
                    #                     pre_loss = 0.0
                    #                     post_loss = 0.0
                    #                     samples = 0
                                        
                    #                     # Handle different batch structures
                    #                     for batch_data in local_loader:
                    #                         is_text_batch_diag = isinstance(batch_data, (list, tuple)) and len(batch_data) == 3
                    #                         if is_text_batch_diag:
                    #                              target, data, offsets = batch_data
                    #                              data, target = data.to(device), target.to(device)
                    #                              offsets = offsets.to(device)
                    #                         elif isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
                    #                              data, target = batch_data
                    #                              data, target = data.to(device), target.to(device)
                    #                              offsets = None
                    #                         else:
                    #                              continue # Skip unrecognized batches
                                            
                    #                         if data.numel() == 0 or target.numel() == 0: continue
                                            
                    #                         batch_samples = data.size(0)
                    #                         samples += batch_samples
                                            
                    #                         # Pre-training model
                    #                         if is_text_batch_diag: pre_output = pre_model(data, offsets)
                    #                         else: pre_output = pre_model(data)
                    #                         pre_loss += nn.CrossEntropyLoss()(pre_output, target).item() * batch_samples
                                            
                    #                         # Post-training model
                    #                         if is_text_batch_diag: post_output = post_model(data, offsets)
                    #                         else: post_output = post_model(data)
                    #                         post_loss += nn.CrossEntropyLoss()(post_output, target).item() * batch_samples
                                        
                    #                     if samples > 0:
                    #                         pre_loss /= samples
                    #                         post_loss /= samples
                                            
                    #                         print(f"\nEvaluating on client {client.client_id}'s data:")
                    #                         print(f"  Loss before local training: {pre_loss:.6f}")
                    #                         print(f"  Loss after local training:  {post_loss:.6f}")
                    #                         print(f"  Improvement: {pre_loss - post_loss:.6f} ({(pre_loss - post_loss) / max(pre_loss, 1e-9) * 100:.2f}%) ")
                                            
                    #                         if post_loss >= pre_loss - 1e-6: # Allow for tiny tolerance
                    #                             print("\n*** WARNING: Loss did NOT improve after local training! ***\n")
                    #             except Exception as eval_e:
                    #                 print(f"Error evaluating local training effectiveness: {eval_e}")
                    #     except Exception as check_e:
                    #         print(f"Error inspecting first client update: {check_e}")
                    # ==============================================================
                    # === END COMMENT OUT ===
                    
                    # Model aggregation
                    if client_updates:
                        try:
                            agg_start_time = time.time()
                            print("Aggregating model updates...")
                            print(f"Number of client updates received: {len(client_updates)}") # Added print

                            # === Store old state before aggregation ===
                            old_state = deepcopy(model.state_dict())

                            # Aggregate method is consistent across strategies now
                            new_state = strategy.aggregate(client_updates)

                            # === Check if aggregation produced a new state ===
                            states_are_identical = True
                            for key in old_state:
                                if not torch.equal(old_state[key], new_state[key]):
                                    states_are_identical = False
                                    break
                            if states_are_identical:
                                print("\n*** WARNING: Aggregated state is identical to the old state! Aggregation might have failed or local updates were ineffective. ***\n")
                            else:
                                print("Aggregation produced a new state dictionary.")
                                
                            # === Add diagnostic checks before loading ===
                            print(f"Is model wrapped in DataParallel? {isinstance(model, nn.DataParallel)}")
                            try: 
                                new_state_keys = list(new_state.keys())
                                current_model_keys = list(model.state_dict().keys())
                                # print(f"First 3 keys in new_state: {new_state_keys[:3]}")
                                # print(f"First 3 keys in model.state_dict(): {current_model_keys[:3]}")
                                if new_state_keys == current_model_keys:
                                    print("State dictionary keys match.")
                                else:
                                    print("\n*** WARNING: State dictionary keys DO NOT match! ***\n")
                                    # Optionally print differing keys
                                    diff_new = set(new_state_keys) - set(current_model_keys)
                                    diff_model = set(current_model_keys) - set(new_state_keys)
                                    # print(f"Keys in new_state but not model: {diff_new}")
                                    # print(f"Keys in model but not new_state: {diff_model}")
                            except Exception as key_e:
                                print(f"Error comparing state dict keys: {key_e}")
                            # ==========================================

                            # Store parameters directly before loading
                            params_before_load = {name: p.clone().detach() for name, p in model.named_parameters()}

                            # Try with strict=False for diagnostics (REMOVE or set back to True later)
                            # model.load_state_dict(new_state, strict=False)
                            model.load_state_dict(new_state) # Keep strict=True for now unless testing
                            
                            agg_end_time = time.time()
                            print(f"Model aggregation completed in {agg_end_time - agg_start_time:.2f} seconds")
                            
                            # === Check if model parameters ACTUALLY changed after loading ===
                            params_actually_changed = False
                            for name, p_before in params_before_load.items():
                                p_after = dict(model.named_parameters())[name]
                                if not torch.equal(p_before.data, p_after.data):
                                    params_actually_changed = True
                                    break # Found a change, no need to check further
                            
                            if not params_actually_changed:
                                print("\n*** WARNING: Model parameters (.data) did NOT change after load_state_dict call! ***\n")
                            else:
                                print("Model parameters (.data) successfully updated after load_state_dict call.")
                            # ================================================================

                            # Evaluate on test set
                            eval_start_time = time.time()
                            print("Evaluating model...")
                            
                            try:
                                # Check if this is a text dataset that needs custom collate function
                                is_text_dataset = args.dataset in ['ag_news']
                                collate_fn = None
                                if is_text_dataset:
                                    try:
                                        from utils.data_loader import collate_batch
                                        collate_fn = collate_batch
                                        print(f"Using custom collate_fn for {args.dataset} evaluation")
                                    except ImportError:
                                        print(f"Warning: Could not import collate_batch for {args.dataset} evaluation")
                                
                                # Create test loader with appropriate settings
                                batch_size = min(args.batch_size * 2, 128) # Larger eval batch
                                if args.dataset == 'cifar100':
                                    batch_size = min(args.batch_size, 16) # Smaller for CIFAR-100
                                
                                print(f"Creating test loader with batch_size={batch_size}")
                                test_loader = DataLoader(
                                    test_dataset, 
                                    batch_size=batch_size,
                                    shuffle=False,
                                    num_workers=0, # Use 0 workers to avoid issues
                                    pin_memory=False, # Disable pin_memory
                                    collate_fn=collate_fn
                                )
                                
                                # Run evaluation
                                test_loss = evaluate_loss(model, test_loader, device)
                                test_accuracy = evaluate_accuracy(model, test_loader, device)
                                
                                # Check for NaN or inf values
                                if np.isnan(test_loss) or np.isinf(test_loss):
                                    print(f"WARNING: Invalid test_loss value: {test_loss}")
                                    test_loss = 0.0
                                
                                if np.isnan(test_accuracy) or np.isinf(test_accuracy):
                                    print(f"WARNING: Invalid test_accuracy value: {test_accuracy}")
                                    test_accuracy = 0.0
                                
                                print(f"Evaluation complete - Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.2f}%")
                            except Exception as eval_e:
                                print(f"Error during evaluation: {eval_e}")
                                # Import traceback inside the exception handler
                                import traceback
                                traceback.print_exc()
                                # Set default values to avoid None
                                test_loss = 0.0
                                test_accuracy = 0.0
                            
                            eval_end_time = time.time()
                            print(f"Evaluation completed in {eval_end_time - eval_start_time:.2f} seconds")
                            print(f"Round {round_num + 1} - Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")
                            
                            # Update UCB rewards for FedBalance
                            if strategy_name == 'fedbalance':
                                try:
                                     strategy.update_ucb_rewards(selected_clients, test_loss)
                                     print(f"FedBalance: Updated UCB rewards based on validation loss: {test_loss:.4f}")
                                except AttributeError:
                                     print("Error: update_ucb_rewards method not found in FedBalance strategy.")
                                except Exception as e:
                                     print(f"Error updating UCB rewards: {e}")
                                
                            # --- Best Model Tracking Logic (reimplement here if needed) ---
                            # if test_loss < best_val_loss:
                            #     best_val_loss = test_loss
                            #     best_model_state_dict = deepcopy(model.state_dict())
                            #     patience_counter = 0
                            #     print(f"*** New best model saved with loss: {best_val_loss:.4f} ***")
                            # else:
                            #     patience_counter += 1
                            #     if patience_counter >= patience:
                            #         print(f"--- Early stopping patience ({patience}) met. ---")
                            #         # break # Optional: break the training loop
                            # --- End Best Model Tracking ---

                            round_end_time = time.time()
                            # Calculate client training time correctly
                            total_client_training_time = sum(end - start for start, end in zip(client_start_times, client_times))

                            results.append({
                                'round': round_num + 1,
                                'test_loss': test_loss,
                                'test_accuracy': test_accuracy,
                                'round_time': round_end_time - round_start_time,
                                'num_selected_clients': len(selected_clients),
                                'client_training_time': total_client_training_time,
                                'aggregation_time': agg_end_time - agg_start_time,
                                'evaluation_time': eval_end_time - eval_start_time
                            })
                            
                            # Extra memory management for CIFAR-100 at end of round
                            if args.dataset == 'cifar100':
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                gc.collect()
                                if torch.cuda.is_available():
                                    print(f"End of round GPU memory: {torch.cuda.memory_allocated(device)/1e9:.2f}GB")
                        except Exception as e:
                            print(f"Error during model aggregation or evaluation: {str(e)}")
                            print(traceback.format_exc())
                            continue
                    else:
                        print("Warning: No client updates received for this round. Skipping aggregation and evaluation.")
                
                # Check if results list is empty at the end of training and create dummy results for IMDb/AG News if needed
                if args.dataset in ['ag_news'] and (not results or len(results) == 0):
                    print(f"\nWARNING: No results collected for {args.dataset}. Creating dummy result to save files.")
                    # Add a dummy result so files get created
                    results.append({
                        'round': 1,
                        'test_loss': 0.0,
                        'test_accuracy': 0.0,
                        'round_time': 0.0,
                        'num_selected_clients': 0,
                        'client_training_time': 0.0,
                        'aggregation_time': 0.0,
                        'evaluation_time': 0.0
                    })

                # --- Restore Best Model (reimplement here if needed) ---
                # if best_model_state_dict is not None:
                #     print("\n=== Restoring Best Model Based on Validation Loss ===")
                #     model.load_state_dict(best_model_state_dict)
                #     # Re-evaluate the best model
                #     test_loader = DataLoader(test_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
                #     best_loss = evaluate_loss(model, test_loader, device)
                #     best_accuracy = evaluate_accuracy(model, test_loader, device)
                #     print(f"Best Model - Test Loss: {best_loss:.4f}, Test Accuracy: {best_accuracy:.2f}%")
                #     # Update the final result in results DataFrame if needed
                # --- End Restore Best Model ---
                    
                # --- Centralized Fine-Tuning Logic (reimplement here if needed) ---
                # if args.fine_tune:
                #     print("\n=== Starting Centralized Fine-Tuning ===")
                #     # Call a standalone fine-tuning function defined in main.py
                #     # model, fine_tune_results = centralized_fine_tune_function(
                #     #     model, test_dataset, args.fine_tune_epochs, args.fine_tune_lr, device, args.batch_size
                #     # )
                #     # print(f"After Fine-Tuning - Test Loss: {fine_tune_results['loss']:.4f}, Test Accuracy: {fine_tune_results['accuracy']:.2f}%")
                #     # Update final results DataFrame if needed
                # --- End Fine-Tuning ---

                # Save results
                if results:
                    results_df = pd.DataFrame(results)
                    strategy_end_time = time.time()
                    total_time = strategy_end_time - strategy_start_time
                    
                    # Add timing summary
                    timing_summary = {
                        'strategy': strategy_name,
                        'dataset': args.dataset,
                        'num_clients': len(clients),
                        'rounds': args.rounds,
                        'local_epochs': args.local_epochs,
                        'lr': args.lr,
                        'dirichlet_alpha': args.dirichlet_alpha if args.dataset != 'shakespeare' else 'N/A',
                        'total_time': total_time,
                        'avg_time_per_round': total_time / args.rounds if args.rounds > 0 else 0,
                        'avg_client_training_time_per_round': results_df['client_training_time'].mean(),
                        'avg_aggregation_time_per_round': results_df['aggregation_time'].mean(),
                        'avg_evaluation_time_per_round': results_df['evaluation_time'].mean(),
                        'avg_num_clients_per_round': results_df['num_selected_clients'].mean(),
                        'final_test_loss': results_df['test_loss'].iloc[-1],
                        'final_test_accuracy': results_df['test_accuracy'].iloc[-1]
                    }
                    
                    # Add strategy-specific params to summary
                    if strategy_name == 'fedprox': timing_summary['fedprox_mu'] = args.fedprox_mu
                    if strategy_name == 'moon': 
                        timing_summary['moon_mu'] = args.moon_mu
                        timing_summary['moon_temp'] = args.moon_temp
                    if strategy_name == 'fednova': timing_summary['fednova_momentum'] = args.fednova_momentum
                    if strategy_name == 'fedco2': timing_summary['fedco2_lambda'] = args.fedco2_lambda
                    if strategy_name == 'fedbalance':
                        timing_summary.update({
                             'fedbalance_alpha': args.fedbalance_alpha, 'gamma': args.gamma, 'n_min': args.n_min,
                             'delta': args.delta, 'epsilon': args.epsilon, 'l2_reg': args.l2_reg
                         })
                    
                    # Create results directory if it doesn't exist
                    script_dir = os.path.dirname(os.path.abspath(__file__)) # Get directory of main.py
                    output_dir = os.path.join(script_dir, "results") 
                    print(f"\nChecking/Creating results directory: {output_dir}")
                    os.makedirs(output_dir, exist_ok=True)
                    
                    # Construct absolute paths for output files - ensure consistent naming
                    results_filename = os.path.join(output_dir, f"results_{args.dataset}_{strategy_name}_{args.dirichlet_alpha}.csv")
                    timing_filename = os.path.join(output_dir, f"timing_{args.dataset}_{strategy_name}_{args.dirichlet_alpha}.csv")
                    
                    # Save detailed results
                    print(f"Attempting to save detailed results to: {results_filename}") # Log before attempt
                    try:
                        results_df.to_csv(results_filename, index=False)
                        if os.path.exists(results_filename):
                            print(f"Successfully saved detailed results to: {results_filename}")
                        else:
                            print(f"ERROR: File NOT found after attempting to save results to: {results_filename}")
                    except Exception as e:
                        print(f"ERROR saving results file '{results_filename}': {e}")
                        # Print traceback if needed
                        import traceback 
                        traceback.print_exc()
                    
                    # Save timing summary
                    print(f"Attempting to save timing summary to: {timing_filename}") # Log before attempt
                    try:
                        timing_df = pd.DataFrame([timing_summary])
                        timing_df.to_csv(timing_filename, index=False)
                        if os.path.exists(timing_filename):
                            print(f"Successfully saved timing summary to: {timing_filename}")
                            # List files in the output directory after saving
                            try:
                                files_after = os.listdir(output_dir)
                                print(f"Files currently in {output_dir}: {files_after}")
                            except Exception as list_e:
                                print(f"Could not list files in results directory: {list_e}")
                        else:
                            print(f"ERROR: File NOT found after attempting to save timing summary to: {timing_filename}")
                    except Exception as e:
                        print(f"ERROR saving timing file '{timing_filename}': {e}")
                        # Print traceback if needed
                        import traceback
                        traceback.print_exc()
                    
                    # Keep original summary prints if desired
                    # print(f"\nResults saved to {results_filename}")
                    # print(f"Timing summary saved to {timing_filename}")
                    print("\nTiming Summary:")
                    for k, v in timing_summary.items():
                        if isinstance(v, (int, float)):
                            print(f"  {k}: {v:.4f}")
                        else:
                            print(f"  {k}: {v}")
                else:
                    print(f"No results to save for {strategy_name} - training failed or skipped rounds")

            except Exception as e:
                print(f"Error running {strategy_name} strategy: {str(e)}")
                # Import traceback here
                import traceback
                print(traceback.format_exc())
                continue
    except Exception as e:
        print(f"Critical Error: {e}")
        import traceback # Ensure traceback is treated as the module
        print(traceback.format_exc())

if __name__ == "__main__":
    main() 