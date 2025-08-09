import numpy as np
import torch

def load_glove_to_dict(glove_path):
    glove_dict = {}
    with open(glove_path, 'r', encoding='utf8') as f:
        for line in f:
            values = line.strip().split()
            word = values[0]
            vector = np.array(values[1:], dtype=np.float32)
            glove_dict[word] = vector
    return glove_dict



def create_embedding_matrix(tokenizer, glove_path, embedding_dim=100):
    
    glove_dict = load_glove_to_dict(glove_path)


    vocab_size = tokenizer.get_vocab_size()
    
    embedding_matrix = np.random.normal(
        scale=0.6,
        size=(vocab_size, embedding_dim)
    )
    
    # Optional: zero vectors for special tokens if you have them
    embedding_matrix[0] = np.zeros(embedding_dim)  # [UNK]
    embedding_matrix[1] = np.zeros(embedding_dim)  # [PAD]
    
    for word, idx in tokenizer.get_vocab().items():
        if idx in [0, 1]:  # Skip special tokens
            continue
        
        # Case 1: exact word
        if word in glove_dict:
            embedding_matrix[idx] = glove_dict[word]
        
        # Case 2: lowercase
        elif word.lower() in glove_dict:
            embedding_matrix[idx] = glove_dict[word.lower()]
        
        # Case 3: BPE subword like "##ing"
        elif "##" in word:
            base_word = word.replace("##", "")
            if base_word in glove_dict:
                embedding_matrix[idx] = glove_dict[base_word]
                
    return torch.FloatTensor(embedding_matrix)



