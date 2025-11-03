import gradio as gr
from tokenizer import HindiTokenizer

# Load the tokenizer
try:
    tokenizer = HindiTokenizer()
    tokenizer.load_bpe_vocab("hindi_bpe_vocab.model")
    TOKENIZER_LOADED = True
except Exception as e:
    print(f"Warning: Could not load tokenizer: {e}")
    TOKENIZER_LOADED = False


def encode_text_with_stats(hindi_text):
    """
    Encodes the given Hindi text into token IDs and provides detailed statistics.
    """
    if not TOKENIZER_LOADED:
        return "Error: Tokenizer not loaded. Please train the tokenizer first.", "0", "0", "0", "0"

    if not hindi_text or hindi_text.strip() == "":
        return "Please enter some text", "0", "0", "0", "0"

    try:
        # Get token IDs
        token_ids = tokenizer.encode(hindi_text)

        # Calculate statistics
        text_byte_length = len(hindi_text.encode('utf-8'))
        text_char_length = len(hindi_text)
        token_count = len(token_ids)

        # Compression ratio (bytes per token)
        if token_count > 0:
            compression_ratio = text_byte_length / token_count
            bytes_per_token = f"{compression_ratio:.2f}"
        else:
            bytes_per_token = "0"

        # Format token IDs for display
        token_ids_str = str(token_ids)
        if len(token_ids_str) > 500:
            token_ids_str = token_ids_str[:500] + f"... (showing first 500 chars, total {len(token_ids)} tokens)"

        return (
            token_ids_str,
            str(token_count),
            str(text_byte_length),
            str(text_char_length),
            bytes_per_token
        )
    except Exception as e:
        return f"Error: {str(e)}", "0", "0", "0", "0"


def decode_tokens(token_ids_str):
    """
    Decodes the given token IDs into Hindi text.
    """
    if not TOKENIZER_LOADED:
        return "Error: Tokenizer not loaded. Please train the tokenizer first."

    if not token_ids_str or token_ids_str.strip() == "":
        return "Please enter token IDs"

    try:
        # Parse token IDs - handle multiple formats
        token_ids_str = token_ids_str.strip()

        # Remove brackets if present
        if token_ids_str.startswith('[') and token_ids_str.endswith(']'):
            token_ids_str = token_ids_str[1:-1]

        # Split by comma and convert to integers
        token_ids = [int(x.strip()) for x in token_ids_str.split(',') if x.strip()]

        if not token_ids:
            return "Error: No valid token IDs found"

        # Decode
        decoded_text = tokenizer.decode(token_ids)
        return decoded_text
    except ValueError as e:
        return f"Error: Invalid token IDs format. Please use comma-separated integers.\nDetails: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


def analyze_text(hindi_text):
    """
    Provides detailed analysis of the text including tokenization breakdown.
    """
    if not TOKENIZER_LOADED:
        return "Error: Tokenizer not loaded."

    if not hindi_text or hindi_text.strip() == "":
        return "Please enter some text"

    try:
        # Encode the text
        token_ids = tokenizer.encode(hindi_text)

        # Get tokenized chunks (before BPE encoding)
        chunks = tokenizer.tokenize_hindi(hindi_text)

        # Build analysis report
        report = []
        report.append("=" * 60)
        report.append("TEXT ANALYSIS")
        report.append("=" * 60)
        report.append(f"\nOriginal Text:")
        report.append(f'"{hindi_text}"')
        report.append(f"\nText Length: {len(hindi_text)} characters")
        report.append(f"Text Size: {len(hindi_text.encode('utf-8'))} bytes")

        report.append(f"\n{'=' * 60}")
        report.append("TOKENIZATION BREAKDOWN")
        report.append("=" * 60)
        report.append(f"Number of chunks (before BPE): {len(chunks)}")
        report.append(f"Number of tokens (after BPE): {len(token_ids)}")

        report.append(f"\n{'=' * 60}")
        report.append("CHUNKS (Initial Tokenization):")
        report.append("=" * 60)
        for i, chunk in enumerate(chunks[:20], 1):  # Show first 20 chunks
            chunk_bytes = len(chunk.encode('utf-8'))
            report.append(f"{i:3d}. '{chunk[:50]}{'...' if len(chunk) > 50 else ''}' ({chunk_bytes} bytes)")
        if len(chunks) > 20:
            report.append(f"... and {len(chunks) - 20} more chunks")

        report.append(f"\n{'=' * 60}")
        report.append("FINAL TOKENS (After BPE):")
        report.append("=" * 60)
        report.append(f"Token IDs: {token_ids}")

        if token_ids:
            report.append(f"\nCompression:")
            report.append(f"  - Original bytes: {len(hindi_text.encode('utf-8'))}")
            report.append(f"  - Token count: {len(token_ids)}")
            report.append(f"  - Bytes per token: {len(hindi_text.encode('utf-8')) / len(token_ids):.2f}")
            report.append(f"  - Compression ratio: {len(hindi_text.encode('utf-8')) / len(token_ids):.2f}X")

        # Verify round-trip
        decoded = tokenizer.decode(token_ids)
        report.append(f"\n{'=' * 60}")
        report.append("ROUND-TRIP VERIFICATION:")
        report.append("=" * 60)
        report.append(f"Original == Decoded: {hindi_text == decoded}")
        if hindi_text != decoded:
            report.append(f"Original: '{hindi_text}'")
            report.append(f"Decoded:  '{decoded}'")

        return "\n".join(report)
    except Exception as e:
        return f"Error: {str(e)}"


# Gradio interface
with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("""
    # 🚀 Hindi BPE Tokenizer - Encoder & Decoder

    This application uses a Byte Pair Encoding (BPE) tokenizer trained on Hindi text data.
    - **Encode**: Convert Hindi text into token IDs
    - **Decode**: Convert token IDs back to Hindi text
    - **Analyze**: Get detailed tokenization breakdown and statistics

    **Vocabulary Size**: 5000+ tokens | **Compression**: 3.0X+
    """)

    with gr.Tabs():
        # Tab 1: Encoding
        with gr.Tab("📝 Encode Text"):
            with gr.Row():
                with gr.Column(scale=2):
                    hindi_text_input = gr.Textbox(
                        label="Enter Hindi Text",
                        placeholder="Type or paste your Hindi text here...",
                        lines=5,
                        info="Supports Hindi, English, and mixed-language text"
                    )

                    with gr.Row():
                        encode_button = gr.Button("🔍 Encode", variant="primary", size="lg")
                        clear_encode = gr.Button("🗑️ Clear", size="lg")

                    # Examples for encoding
                    gr.Markdown("### 💡 Example Texts")
                    encode_examples = gr.Examples(
                        examples=[
                            ["नमस्ते"],
                            ["शुभ प्रभात"],
                            ["नमस्ते! कैसे हैं आप? मैं ठीक हूँ।"],
                            ["गणितीय संक्रियाएँ जैसे १२३४५ + ६७८९० = ? करना सीखें।"],
                            ["यह एक बहुत लंबा वाक्य है जो टोकनाइज़ेशन को चुनौती देता है और दिखाता है कि BPE कैसे काम करता है।"]
                        ],
                        inputs=[hindi_text_input],
                        label="Click any example to try it"
                    )

                with gr.Column(scale=1):
                    gr.Markdown("### 📊 Encoding Results")
                    token_ids_output = gr.Textbox(
                        label="Token IDs",
                        interactive=False,
                        lines=5,
                        info="List of token IDs after BPE encoding"
                    )

                    with gr.Group():
                        gr.Markdown("**Statistics:**")
                        token_count_output = gr.Textbox(label="Token Count", interactive=False)
                        text_bytes_output = gr.Textbox(label="Text Size (bytes)", interactive=False)
                        text_chars_output = gr.Textbox(label="Text Length (chars)", interactive=False)
                        compression_output = gr.Textbox(label="Bytes per Token", interactive=False)

        # Tab 2: Decoding
        with gr.Tab("🔓 Decode Tokens"):
            with gr.Row():
                with gr.Column(scale=1):
                    token_ids_input = gr.Textbox(
                        label="Enter Token IDs",
                        placeholder="Enter comma-separated token IDs, e.g., 256, 149, 259, 302",
                        lines=5,
                        info="Format: comma-separated numbers or Python list format [1, 2, 3]"
                    )

                    with gr.Row():
                        decode_button = gr.Button("🔓 Decode", variant="primary", size="lg")
                        clear_decode = gr.Button("🗑️ Clear", size="lg")

                    # Examples for decoding
                    gr.Markdown("### 💡 Example Token IDs")
                    decode_examples = gr.Examples(
                        examples=[
                            ["270, 283, 504, 263"],
                            ["345, 1774, 3388, 341, 32"],
                            ["272, 681, 972, 454, 493, 3005, 1695, 63"],
                        ],
                        inputs=[token_ids_input],
                        label="Click any example to try it"
                    )

                with gr.Column(scale=1):
                    gr.Markdown("### 📝 Decoded Text")
                    decoded_text_output = gr.Textbox(
                        label="Decoded Hindi Text",
                        interactive=False,
                        lines=10,
                        info="Text reconstructed from token IDs"
                    )

        # Tab 3: Analysis
        with gr.Tab("📊 Text Analysis"):
            with gr.Column():
                analyze_text_input = gr.Textbox(
                    label="Enter Text for Analysis",
                    placeholder="Enter text to see detailed tokenization breakdown...",
                    lines=5
                )

                with gr.Row():
                    analyze_button = gr.Button("🔍 Analyze", variant="primary", size="lg")
                    clear_analyze = gr.Button("🗑️ Clear", size="lg")

                analyze_output = gr.Textbox(
                    label="Detailed Analysis Report",
                    interactive=False,
                    lines=25,
                    max_lines=30
                )

                # Examples for analysis
                gr.Markdown("### 💡 Example Texts for Analysis")
                analyze_examples = gr.Examples(
                    examples=[
                        ["मेरा भारत महान। १२३४५॥ Tiger's dead. I'VE killed it!"],
                        ["यह एक बहुत लंबा वाक्य है जो टोकनाइज़ेशन को चुनौती देता है।"],
                        ["Hello मेरा world! 12345 भारत"],
                    ],
                    inputs=[analyze_text_input],
                    label="Click any example to analyze it"
                )

    # Event handlers
    encode_button.click(
        encode_text_with_stats,
        inputs=[hindi_text_input],
        outputs=[token_ids_output, token_count_output, text_bytes_output, text_chars_output, compression_output]
    )

    clear_encode.click(
        lambda: ("", "", "", "", "", ""),
        outputs=[hindi_text_input, token_ids_output, token_count_output, text_bytes_output, text_chars_output,
                 compression_output]
    )

    decode_button.click(
        decode_tokens,
        inputs=[token_ids_input],
        outputs=[decoded_text_output]
    )

    clear_decode.click(
        lambda: ("", ""),
        outputs=[token_ids_input, decoded_text_output]
    )

    analyze_button.click(
        analyze_text,
        inputs=[analyze_text_input],
        outputs=[analyze_output]
    )

    clear_analyze.click(
        lambda: ("", ""),
        outputs=[analyze_text_input, analyze_output]
    )

    # Footer
    gr.Markdown("""
    ---
    ### ℹ️ About
    - **BPE Algorithm**: Byte Pair Encoding for efficient subword tokenization
    - **Vocabulary**: 5000+ tokens trained on Hindi Wikipedia data
    - **Compression**: Achieves 3.0X+ compression ratio
    - **Features**: Supports Hindi, English, mixed-language, and code-switched text
    """)

if __name__ == "__main__":
    app.launch()
