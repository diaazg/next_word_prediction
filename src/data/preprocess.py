import pandas as pd
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from keras.preprocessing.sequence import pad_sequences

def create_text_corpus (csv_file_path):

    raw_df = pd.read_csv(csv_file_path)
    title_raw = raw_df['title']
    subtitle_raw = raw_df['subtitle']

    title_raw = title_raw.apply(lambda x: x.replace(u'\xa0',u' '))
    title_raw = title_raw.apply(lambda x: x.replace('\u200a',' '))
    subtitle_raw = subtitle_raw[subtitle_raw.notnull()]

    corpus = pd.concat([title_raw, subtitle_raw], ignore_index=True)

    corpus_df = pd.DataFrame(corpus, columns=['text'])
    corpus_df['text'] = corpus_df['text'].apply(lambda x: x.lower())


    return corpus_df


def train_tokenizer(corpus_df,output_csv_file=None):

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        special_tokens=["[UNK]", "[PAD]"], 
        vocab_size=30000             
    )

    tokenizer.train_from_iterator(corpus_df["text"].tolist(), trainer)
    corpus_df["bpe_tokens"] = corpus_df["text"].apply(lambda x: tokenizer.encode(x).tokens)
    corpus_df["bpe_ids"] = corpus_df["text"].apply(
        lambda x: tokenizer.encode(x).ids
    )

    if output_csv_file is not None:
        corpus_df.to_csv(output_csv_file)

    

    return corpus_df, tokenizer


def create_sequence(corpus_df: pd.DataFrame,tokenizer: Tokenizer):

    input_sequences = []
    tokenized_sentences = corpus_df['bpe_ids'].tolist()

    for sentence in tokenized_sentences:
    
        for i in range(1, len(sentence)):
            n_gram_sequence = sentence[:i+2] 
            input_sequences.append(n_gram_sequence)

    max_sequence_len = max([len(x) for x in input_sequences])
    input_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre', value=tokenizer.token_to_id("[PAD]")) 


    return input_sequences


def preprocess (csv_file_path, output_csv_file=None):

    corpus_df = create_text_corpus(csv_file_path)
    corpus_df, tokenizer = train_tokenizer(corpus_df, output_csv_file)
    input_sequences = create_sequence(corpus_df, tokenizer)

    return input_sequences, tokenizer

