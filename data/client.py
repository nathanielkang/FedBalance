import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from copy import deepcopy
import copy
import numpy as np

class Client:
    def __init__(self, client_id, dataset, indices=None, device=None):
        """
        Initialize a client for federated learning.
        
        Args:
            client_id: Unique identifier for the client
            dataset: The dataset to use for training
            indices: The indices of the dataset to use for this client
            device: The device to use for computation
        """
        self.client_id = client_id
        self.device = device if device is not None else torch.device('cpu')
        
        try:
            if indices is not None:
                self.dataset = Subset(dataset, indices)
                self.indices = indices
            else:
                self.dataset = dataset
                self.indices = list(range(len(dataset)))
            
            print(f"Client {client_id} initialized with {len(self.dataset)} samples")
            
            # Create dataloader
            self.dataloader = DataLoader(
                self.dataset,
                batch_size=32,
                shuffle=True,
                num_workers=0,  # Avoid multiprocessing issues
                pin_memory=(self.device.type == 'cuda')
            )
            print(f"Client {client_id} dataloader created successfully")
            
        except Exception as e:
            print(f"Error initializing client {client_id}: {str(e)}")
            self.dataset = None
            self.dataloader = None
            self.indices = []
    
    def compute_local_label_distribution(self):
        """
        Compute the distribution of labels in the client's dataset.
        
        Returns:
            label_counts: Dictionary mapping labels to counts
            total_samples: Total number of samples
        """
        try:
            if self.dataset is None:
                return {}, 0
                
            label_counts = {}
            total_samples = len(self.dataset)
            
            for idx in range(len(self.dataset)):
                # Get label - handling both Subset and regular dataset
                if isinstance(self.dataset, Subset):
                    _, label = self.dataset.dataset[self.dataset.indices[idx]]
                else:
                    _, label = self.dataset[idx]
                
                if isinstance(label, torch.Tensor):
                    label = label.item()
                
                # Count the label
                if label not in label_counts:
                    label_counts[label] = 0
                label_counts[label] += 1
            
            return label_counts, total_samples
            
        except Exception as e:
            print(f"Error computing label distribution for client {self.client_id}: {str(e)}")
            return {}, 0
    
    def update_model(self, model):
        """
        Update the client's model with a new model.
        
        Args:
            model: The new model
            
        Returns:
            model: A copy of the model with client's parameters
        """
        try:
            self.model = model.to(self.device)
            return deepcopy(model)
        except Exception as e:
            print(f"Error updating model for client {self.client_id}: {str(e)}")
            return model
    
    def local_update(self, model, P_y=None, num_epochs=5, lr=0.001, epsilon=1e-6, strategy='fedavg'):
        """
        Perform local update on the client's model.
        
        Args:
            model: The global model to update from
            P_y: Global label distribution (for FedBalance)
            num_epochs: Number of local epochs to train for
            lr: Learning rate
            epsilon: Small constant for numerical stability
            strategy: The strategy to use ('fedavg', 'fedbalance', 'fedprox', 'moon')
            
        Returns:
            local_model.state_dict(): The updated model parameters
        """
        try:
            self.model = model.to(self.device)
            optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
            
            self.model.train()
            for epoch in range(num_epochs):
                for batch_idx, (data, target) in enumerate(self.dataloader):
                    data, target = data.to(self.device), target.to(self.device)
                    optimizer.zero_grad()
                    
                    # Handle sequence data (for Shakespeare dataset)
                    if len(data.shape) == 2:
                        output = self.model(data)
                        output = output.view(-1, output.size(-1))
                        target = target.view(-1)
                    else:
                        output = self.model(data)
                    
                    loss = torch.nn.CrossEntropyLoss()(output, target)
                    loss.backward()
                    optimizer.step()
                
            # Return model state dict
            return self.model.state_dict()
        
        except Exception as e:
            print(f"Error during local update for client {self.client_id}: {str(e)}")
            return model.state_dict()  # Return original model if error 