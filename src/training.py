import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.modules import loss
from torch.optim import Optimizer
import os
from typing import Optional, Tuple, Dict, Any

def train(
    model: nn.Module, 
    lossFun: loss, 
    optimizer: Optimizer, 
    num_epochs: int, 
    loader: DataLoader, 
    device: str,
    save_path: Optional[str] = None,
    patience: Optional[int] = None,
    min_delta: float = 0.001,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray]:

    
    # Initialize tracking arrays
    train_losses = np.zeros(num_epochs)
    train_accuracy = np.zeros(num_epochs)
    
    # Best model tracking
    best_train_loss = float('inf')
    epochs_without_improvement = 0
    
    model.to(device)
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        batch_loss = []
        batch_acc = []
        
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            
            optimizer.zero_grad()
            y_pred, _ = model(X)
            
            loss_val = lossFun(y_pred, y)
            loss_val.backward()
            optimizer.step()
            
            batch_loss.append(loss_val.item())
            
            with torch.no_grad():
                acc = (torch.argmax(y_pred, dim=1) == y).float().mean().item()
                batch_acc.append(acc)
        
        train_losses[epoch] = np.mean(batch_loss)
        train_accuracy[epoch] = np.mean(batch_acc)
        
        # Check for improvement
        improved = train_losses[epoch] < (best_train_loss - min_delta)
        
        if improved:
            best_train_loss = train_losses[epoch]
            epochs_without_improvement = 0
            
            # Save the best model
            if save_path is not None:
                save_model_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    loss=train_losses[epoch],
                    accuracy=train_accuracy[epoch],
                    save_path=save_path
                )
                if verbose:
                    print(f"Model saved to {save_path}")
        else:
            epochs_without_improvement += 1
        
        # Print progress
        if verbose:
            train_info = f'Epoch {epoch+1}/{num_epochs} | Loss: {train_losses[epoch]:.4f} | Accuracy: {train_accuracy[epoch]:.4f}'
            if improved:
                train_info += " | ✓ Best"
            print(train_info)
        
        # Early stopping
        if patience is not None and epochs_without_improvement >= patience:
            if verbose:
                print(f"Early stopping triggered after {patience} epochs without improvement")
            # Trim arrays to actual number of epochs
            train_losses = train_losses[:epoch+1]
            train_accuracy = train_accuracy[:epoch+1]
            break
    
    return train_losses, train_accuracy


def save_model_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    loss: float,
    accuracy: float,
    save_path: str
) -> None:
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
    }
    
    torch.save(checkpoint, save_path)


def load_model_checkpoint(
    model: nn.Module,
    optimizer: Optional[Optimizer],
    checkpoint_path: str,
    device: str
) -> Dict[str, Any]:

    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    model.to(device)
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'loss': checkpoint.get('loss', 0),
        'accuracy': checkpoint.get('accuracy', 0)
    }



"""
# Basic usage with model saving
train_losses, train_acc = train(
    model=my_model,
    lossFun=nn.CrossEntropyLoss(),
    optimizer=torch.optim.Adam(my_model.parameters()),
    num_epochs=100,
    loader=train_loader,
    device='cuda',
    save_path='models/best_model.pth',
    patience=10  # Early stopping
)

# Load the best model later
checkpoint_info = load_model_checkpoint(
    model=my_model,
    optimizer=optimizer,
    checkpoint_path='models/best_model.pth',
    device='cuda'
)
print(f"Loaded model from epoch {checkpoint_info['epoch']} with accuracy {checkpoint_info['accuracy']:.4f}")
"""