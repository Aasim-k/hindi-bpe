import pyarrow.parquet as pq
from tokenizer import HindiTokenizer, VOCAB_SIZE

num_merges = VOCAB_SIZE - 257

# Read data from Parquet files
files = ['train-00001-of-00002.parquet']
columns_to_read = ['text']
texts = ''
init_tokens = []
perc = 5
max_chunks = 20
for f in files:
    df = pq.ParquetFile(f)
    num_chunks_to_process = min(int(perc * 0.01 * df.num_row_groups), max_chunks)
    print(f"Processing {num_chunks_to_process} chunks out of {df.num_row_groups} total chunks ({perc}% or max {max_chunks})")
    for i in range(0, num_chunks_to_process):
        df_chunk = df.read_row_group(i, columns=columns_to_read).to_pandas()
        if (i + 1) % 5 == 0 or i == 0:  # Only print every 5th chunk to reduce output
            print(f"Processing chunk {i + 1}/{num_chunks_to_process}")
        # Use 'text' column directly instead of to_string() for better data quality
        chunk_text = ' '.join(df_chunk['text'].astype(str).tolist())
        texts += chunk_text + '\n'


print(f"\nTotal text length: {len(texts)} characters")
print(f"Target vocabulary size: {VOCAB_SIZE}")
print(f"Number of merges to perform: {num_merges}")

tokenizer = HindiTokenizer()
print(f"\nOriginal vocab size (base bytes): {len(tokenizer.vocab)}")
tokenizer.learn_bpe_vocab(texts, num_merges=num_merges)

# Print vocabulary statistics
print(f"\n{'='*60}")
print("VOCABULARY STATISTICS:")
print(f"{'='*60}")
print(f"Original vocab size (base bytes): 256")
print(f"Number of merges performed: {len(tokenizer.merges)}")
print(f"Special tokens count: {len(tokenizer.special_tokens)}")
# Final vocab size = base bytes (256) + merges + special tokens
# Note: len(tokenizer.vocab) includes base bytes + merges, but special tokens need to be added
final_vocab_size = len(tokenizer.vocab) + len(tokenizer.special_tokens)
# Alternative calculation: 256 + len(merges) + len(special_tokens)
final_vocab_size_alt = 256 + len(tokenizer.merges) + len(tokenizer.special_tokens)
print(f"Final vocabulary size (calculated): {final_vocab_size}")
print(f"Final vocabulary size (alternative calc): {final_vocab_size_alt}")
print(f"Target vocabulary size: {VOCAB_SIZE}")
print(f"Vocabulary size requirement met (5000+): {final_vocab_size >= 5000}")
print(f"{'='*60}\n")

# Save the learned vocabulary
tokenizer.save_bpe_vocab("hindi_bpe_vocab.model")
