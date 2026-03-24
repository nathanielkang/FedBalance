import torch
import torch.nn.functional as F
import numpy as np
from torch.nn.utils import parameters_to_vector

# Import the collate function to use with text datasets
try:
    from utils.data_loader import collate_batch
except ImportError:
    collate_batch = None
    print("Warning: collate_batch not imported in evaluation.py. Text datasets might not evaluate correctly.")

def evaluate_loss(model, dataloader, device):
    """Evaluate the loss on a validation/test dataloader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    batch_count = 0
    
    # Check dataset type
    dataset = dataloader.dataset
    is_potentially_text = hasattr(dataset, 'vocab_size')
    
    print(f"Starting evaluate_loss - dataloader has {len(dataloader)} batches")
    
    # --- Add check if dataloader is empty --- 
    try:
        first_batch = next(iter(dataloader))
        print(f"  Eval_loss: Successfully retrieved first batch. Type: {type(first_batch)}, Len: {len(first_batch) if isinstance(first_batch, (list, tuple)) else 'N/A'}")
        # Reset iterator if needed, though usually not necessary for evaluation
    except StopIteration:
        print("  CRITICAL: Dataloader is empty! No batches to evaluate.")
        return 0.0 # Return 0 loss if no data
    except Exception as e:
        print(f"  CRITICAL: Error retrieving first batch from dataloader: {e}")
        import traceback
        traceback.print_exc()
        return 0.0 # Return 0 loss on error
    # --- End check --- 
    
    with torch.no_grad():
        for batch_idx, data_batch in enumerate(dataloader):
            print(f"Eval_loss: Processing batch {batch_idx}")
            batch_count += 1
            try:
                # --- SIMPLIFIED Data Handling with Debug Prints ---
                print(f"  Eval_loss batch {batch_idx}: Raw data_batch type: {type(data_batch)}")
                if isinstance(data_batch, (list, tuple)):
                    print(f"  Eval_loss batch {batch_idx}: Raw data_batch length: {len(data_batch)}")
                
                # Attempt to unpack standard case first
                if isinstance(data_batch, (list, tuple)) and len(data_batch) == 2:
                    print(f"  Eval_loss batch {batch_idx}: Assuming standard (data, target) format.")
                    data, target = data_batch
                    print(f"  Eval_loss batch {batch_idx}: Unpacked. Data type: {type(data)}, Target type: {type(target)}")
                    is_text_batch = False
                # Attempt to unpack text case 
                elif isinstance(data_batch, (list, tuple)) and len(data_batch) == 3:
                    print(f"  Eval_loss batch {batch_idx}: Assuming text (target, data, offsets) format.")
                    target, data, offsets = data_batch # Note the order change here
                    print(f"  Eval_loss batch {batch_idx}: Unpacked. Data type: {type(data)}, Target type: {type(target)}, Offsets type: {type(offsets)}")
                    is_text_batch = True
                else:
                    print(f"  Eval_loss batch {batch_idx}: Unexpected data_batch format. Skipping.")
                    continue

                # Check for empty tensors immediately after unpacking
                if data.numel() == 0 or target.numel() == 0:
                    print(f"  Eval_loss batch {batch_idx}: Skipping empty tensors after unpacking.")
                    continue
                
                # Move to device
                print(f"  Eval_loss batch {batch_idx}: Moving data and target to device: {device}")
            data, target = data.to(device), target.to(device)
                if is_text_batch:
                    offsets = offsets.to(device)
                # --- END SIMPLIFIED Data Handling --- 
                
                # --- Model Forward Pass --- 
                print(f"  Eval_loss batch {batch_idx}: Shapes before model - data={data.shape}, target={target.shape}")
                if is_text_batch:
                    output = model(data, offsets)
                else:
                output = model(data)
                output_flat = output
                target_flat = target
                print(f"  Eval_loss batch {batch_idx}: Output shape before flatten: {output.shape}")
                
                if len(output.shape) == 3:
                    current_vocab_size = output.size(-1)
                    output_flat = output.view(-1, current_vocab_size)
                    target_flat = target.view(-1)
                    print(f"  Eval_loss batch {batch_idx}: Shapes after flatten - output_flat={output_flat.shape}, target_flat={target_flat.shape}")
                
                # Verify tensors are not empty before loss calculation
                if output_flat.numel() == 0 or target_flat.numel() == 0:
                    print(f"  Eval_loss batch {batch_idx}: Skipping empty tensors")
                    continue
                
                print(f"  Eval_loss batch {batch_idx}: Calculating loss...")
                loss = F.cross_entropy(output_flat, target_flat, reduction='sum')
                batch_loss = loss.item()
                batch_size = target_flat.numel()
                print(f"  Eval_loss batch {batch_idx}: Batch loss={batch_loss:.4f}, Batch size={batch_size}")
                # --- End added prints --- 
                
                # Check for invalid loss
                if np.isnan(batch_loss) or np.isinf(batch_loss):
                    print(f"Warning: Batch {batch_idx} produced invalid loss: {batch_loss}")
                    continue
                
                # Update totals
                total_loss += batch_loss
                total_samples += batch_size
                
                if batch_idx == 0:  # Print diagnostic info for first batch only
                    print(f"Eval diag: data shape {data.shape}, target shape {target.shape}, device {device}")
                    print(f"Eval diag: output shape {output.shape}, loss {loss.item()}")
                    
            except Exception as e:
                print(f"--- ERROR in evaluate_loss batch {batch_idx} ---")
                import traceback
                traceback.print_exc()
                raise e
    
    # Calculate average loss
    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    print(f"Eval complete: total_loss={total_loss:.2f}, total_samples={total_samples}, avg_loss={avg_loss:.4f}")
    return avg_loss

def evaluate_accuracy(model, dataloader, device):
    """Evaluate the accuracy on a validation/test dataloader."""
    model.eval()
    correct = 0
    total = 0
    batch_count = 0
    
    # Check dataset type
    dataset = dataloader.dataset
    is_potentially_text = hasattr(dataset, 'vocab_size')
    
    print(f"Starting evaluate_accuracy - dataloader has {len(dataloader)} batches")
    
    # --- Add check if dataloader is empty --- 
    try:
        first_batch = next(iter(dataloader))
        print(f"  Eval_acc: Successfully retrieved first batch. Type: {type(first_batch)}, Len: {len(first_batch) if isinstance(first_batch, (list, tuple)) else 'N/A'}")
        # Reset iterator if needed
    except StopIteration:
        print("  CRITICAL: Dataloader is empty! No batches to evaluate.")
        return 0.0 # Return 0 accuracy if no data
    except Exception as e:
        print(f"  CRITICAL: Error retrieving first batch from dataloader: {e}")
        import traceback
        traceback.print_exc()
        return 0.0 # Return 0 accuracy on error
    # --- End check --- 
    
    with torch.no_grad():
        for batch_idx, data_batch in enumerate(dataloader):
            print(f"Eval_acc: Processing batch {batch_idx}")
            batch_count += 1
            try:
                # --- SIMPLIFIED Data Handling with Debug Prints ---
                print(f"  Eval_acc batch {batch_idx}: Raw data_batch type: {type(data_batch)}")
                if isinstance(data_batch, (list, tuple)):
                    print(f"  Eval_acc batch {batch_idx}: Raw data_batch length: {len(data_batch)}")

                # Attempt to unpack standard case first
                if isinstance(data_batch, (list, tuple)) and len(data_batch) == 2:
                    print(f"  Eval_acc batch {batch_idx}: Assuming standard (data, target) format.")
                    data, target = data_batch
                    print(f"  Eval_acc batch {batch_idx}: Unpacked. Data type: {type(data)}, Target type: {type(target)}")
                    is_text_batch = False
                # Attempt to unpack text case 
                elif isinstance(data_batch, (list, tuple)) and len(data_batch) == 3:
                    print(f"  Eval_acc batch {batch_idx}: Assuming text (target, data, offsets) format.")
                    target, data, offsets = data_batch # Note the order change here
                    print(f"  Eval_acc batch {batch_idx}: Unpacked. Data type: {type(data)}, Target type: {type(target)}, Offsets type: {type(offsets)}")
                    is_text_batch = True
                else:
                    print(f"  Eval_acc batch {batch_idx}: Unexpected data_batch format. Skipping.")
                    continue

                # Check for empty tensors immediately after unpacking
                if data.numel() == 0 or target.numel() == 0:
                    print(f"  Eval_acc batch {batch_idx}: Skipping empty tensors after unpacking.")
                    continue
                
                # Move to device
                print(f"  Eval_acc batch {batch_idx}: Moving data and target to device: {device}")
            data, target = data.to(device), target.to(device)
                if is_text_batch:
                    offsets = offsets.to(device)
                # --- END SIMPLIFIED Data Handling --- 
                
                # --- Model Forward Pass --- 
                print(f"  Eval_acc batch {batch_idx}: Shapes before model - data={data.shape}, target={target.shape}")
                if is_text_batch:
                    output = model(data, offsets)
                else:
                output = model(data)
                output_flat = output
                target_flat = target
                print(f"  Eval_acc batch {batch_idx}: Output shape before flatten: {output.shape}")
                
                if len(output.shape) == 3:
                    current_vocab_size = output.size(-1)
                    output_flat = output.view(-1, current_vocab_size)
                    target_flat = target.view(-1)
                    print(f"  Eval_acc batch {batch_idx}: Shapes after flatten - output_flat={output_flat.shape}, target_flat={target_flat.shape}")
                
                # Verify tensors are not empty before accuracy calculation
                if output_flat.numel() == 0 or target_flat.numel() == 0:
                    print(f"  Eval_acc batch {batch_idx}: Skipping empty tensors")
                    continue
                
                print(f"  Eval_acc batch {batch_idx}: Calculating accuracy...")
                _, predicted = torch.max(output_flat.data, 1)
                batch_correct = (predicted == target_flat).sum().item()
                batch_total = target_flat.size(0)
                print(f"  Eval_acc batch {batch_idx}: Correct={batch_correct}, Total={batch_total}")
                # --- End added prints --- 
                
                # Update totals
                    correct += batch_correct
                total += batch_total
                    
                    if batch_idx == 0:
                    print(f"Acc eval diag: First batch correct {batch_correct}/{batch_total}")
                    
            except Exception as e:
                print(f"--- ERROR in evaluate_accuracy batch {batch_idx} ---")
                import traceback
                traceback.print_exc()
                raise e
    
    # Calculate accuracy
    accuracy = 100.0 * correct / total if total > 0 else 0.0
    print(f"Accuracy eval complete: correct={correct}, total={total}, accuracy={accuracy:.2f}%")
    return accuracy

def parameter_distance(model_a, model_b):
    """Calculate Euclidean distance between parameters of two models."""
    distance = 0.0
    params_a = dict(model_a.named_parameters())
    params_b = dict(model_b.named_parameters())
    
    for name, param_a in params_a.items():
        if name in params_b:
            param_b = params_b[name]
            distance += torch.norm(param_a - param_b).item() ** 2
            
    return distance ** 0.5

def early_stopping(val_losses, patience=5, delta=0):
    """Determine if training should stop early based on validation loss.
    Returns True if should stop, False otherwise.
    """
    if len(val_losses) < patience + 1:
        return False
    
    # Get the best (lowest) loss seen so far
    best_loss = min(val_losses[:-patience])
    
    # Check if validation loss hasn't improved for 'patience' epochs
    for i in range(-patience, 0):
        # If any loss in patience window is better than best loss minus delta, return False
        if val_losses[i] < best_loss - delta:
            return False
    
    # If we get here, loss hasn't improved for patience epochs
    return True

def create_lr_scheduler(optimizer, mode='step', **kwargs):
    """
    Create a learning rate scheduler for the optimizer.
    
    Args:
        optimizer: PyTorch optimizer
        mode: Scheduler type ('step', 'cosine', 'plateau', 'exponential')
        **kwargs: Additional arguments specific to each scheduler type
            - step: step_size (epochs per decay), gamma (decay factor)
            - cosine: T_max (max iterations), eta_min (min lr)
            - plateau: factor (decay factor), patience (epochs to wait), threshold
            - exponential: gamma (decay factor)
            
    Returns:
        scheduler: PyTorch learning rate scheduler
    """
    if mode == 'step':
        step_size = kwargs.get('step_size', 10)
        gamma = kwargs.get('gamma', 0.1)
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    elif mode == 'cosine':
        T_max = kwargs.get('T_max', 100)
        eta_min = kwargs.get('eta_min', 0)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
    
    elif mode == 'plateau':
        factor = kwargs.get('factor', 0.1)
        patience = kwargs.get('patience', 10)
        threshold = kwargs.get('threshold', 1e-4)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=factor, patience=patience, threshold=threshold
        )
    
    elif mode == 'exponential':
        gamma = kwargs.get('gamma', 0.95)
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    
    else:
        raise ValueError(f"Unknown scheduler mode: {mode}")

def warmup_learning_rate(epoch, warmup_epochs, base_lr):
    """
    Calculate learning rate with linear warmup.
    
    Args:
        epoch: Current epoch number
        warmup_epochs: Number of epochs for warmup
        base_lr: Target learning rate after warmup
        
    Returns:
        lr: Learning rate for the current epoch
    """
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    else:
        return base_lr

def model_size(model):
    """Calculate the total number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())

def model_memory_usage(model):
    """Calculate the memory usage of a model in MB."""
    mem_params = sum([p.numel() * p.element_size() for p in model.parameters()])
    mem_bufs = sum([b.numel() * b.element_size() for b in model.buffers()])
    total_mem_bytes = mem_params + mem_bufs
    return total_mem_bytes / (1024**2) 