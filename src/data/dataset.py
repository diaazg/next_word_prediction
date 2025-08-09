
from tokenizers import Tokenizer
import tensorflow as tf
import torch
import numpy as np
from torch.utils.data import  DataLoader , TensorDataset , Dataset

# ---------- OOP Approach ----------

class LanguageModelDataset(Dataset):
    def __init__(self, input_sequences: list, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer.get_vocab())  # Already added [PAD] and [UNK]
        
        # Split features (X) and labels (y)
        self.X = input_sequences[:, :-1]  # All tokens except last
        self.y = input_sequences[:, -1]   # Last token (prediction target)
        
        # Convert to PyTorch tensors
        self.X_tensor = torch.from_numpy(self.X).long()
        self.y_tensor = torch.from_numpy(self.y).long()
        
    def __len__(self):
        return len(self.X_tensor)
    
    def __getitem__(self, idx):
        return self.X_tensor[idx], self.y_tensor[idx]
    
    def get_dataloader(self, batch_size=128, shuffle=True):
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle)









# ---------- Functional Approach ----------

def create_dataset(input_sequences: list, tokenizer: Tokenizer,batch_size):

    vocab_size = len(tokenizer.get_vocab()) # Already added [PAD] and [UNK]

    X, y = input_sequences[:,:-1],input_sequences[:,-1]

    y = tf.keras.utils.to_categorical(y, num_classes=vocab_size)
    
    # Convert to tensor
    X_tensor = torch.from_numpy(X).long()
    y_tensor = torch.from_numpy(np.argmax(y, axis=1)).long()  # Next-word indices (cross-entropy expects class indices, not one-hot)


    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return dataloader
