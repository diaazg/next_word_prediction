from tokenizers import Tokenizer
from keras.preprocessing.sequence import pad_sequences
import torch



def generate_text(seed_text, model, tokenizer, max_sequence_len, num_words, device):
    current_sequence = seed_text.lower().split()
    hidden = None
    
    for _ in range(num_words):
        # 1. Prepare input (last max_sequence_len tokens)
        input_tokens = current_sequence[-max_sequence_len:]  # Sliding window
        token_ids = [tokenizer.token_to_id(tok) for tok in input_tokens]
        
        # 2. Pad if needed (should only happen in first few steps)
        if len(token_ids) < max_sequence_len:
            token_ids = [tokenizer.token_to_id("[PAD]")] * (max_sequence_len - len(token_ids)) + token_ids
        
        # 3. Convert to tensor
        input_tensor = torch.tensor([token_ids], device=device)  # Shape: [1, max_sequence_len]
        
        # 4. Predict next word
        model.eval()
        with torch.no_grad():
            output, hidden = model(input_tensor, hidden)
            next_id = torch.argmax(output).item()
        
        # 5. Update sequence
        next_word = tokenizer.id_to_token(next_id)
        current_sequence.append(next_word)
    
    return ' '.join(current_sequence)   
