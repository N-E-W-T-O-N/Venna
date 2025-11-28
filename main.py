# Make sure cuda based torch is loaded as this will preload cuda dlls for onnxruntime
import torch
from snac import SNAC
import onnxruntime_genai as og
import time

# onnxruntime.preload_dlls(directory="D:\\Cuda\\12\\bin")

import soundfile as sf

# Initialize SNAC decoder
snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()

if torch.cuda.is_available():
    snac_model = snac_model.cuda()
else:
    snac_model = snac_model.cpu()

# Control token IDs (fixed for Veena)
START_OF_SPEECH_TOKEN = 128257
END_OF_SPEECH_TOKEN = 128258
START_OF_HUMAN_TOKEN = 128259
END_OF_HUMAN_TOKEN = 128260
START_OF_AI_TOKEN = 128261
END_OF_AI_TOKEN = 128262
AUDIO_CODE_BASE_OFFSET = 128266


def download_model(save_path: str = "model") -> None:
    """
    Download and save the ONNX model from Hugging Face Hub
    """
    from huggingface_hub import snapshot_download

    snapshot_download("Prince-1/Veena-Onnx", local_dir=save_path)

    print(f"Model downloaded to: {save_path}")


def decode_snac_tokens(snac_tokens, snac_model):
    """De-interleave and decode SNAC tokens to audio"""
    if not snac_tokens or len(snac_tokens) % 7 != 0:
        return None

    # Get the device of the SNAC model. Fixed by Shresth to run on colab notebook :)
    snac_device = next(snac_model.parameters()).device

    # De-interleave tokens into 3 hierarchical levels
    codes_lvl = [[] for _ in range(3)]
    llm_codebook_offsets = [AUDIO_CODE_BASE_OFFSET + i * 4096 for i in range(7)]

    for i in range(0, len(snac_tokens), 7):
        # Level 0: Coarse (1 token)
        codes_lvl[0].append(snac_tokens[i] - llm_codebook_offsets[0])
        # Level 1: Medium (2 tokens)
        codes_lvl[1].append(snac_tokens[i + 1] - llm_codebook_offsets[1])
        codes_lvl[1].append(snac_tokens[i + 4] - llm_codebook_offsets[4])
        # Level 2: Fine (4 tokens)
        codes_lvl[2].append(snac_tokens[i + 2] - llm_codebook_offsets[2])
        codes_lvl[2].append(snac_tokens[i + 3] - llm_codebook_offsets[3])
        codes_lvl[2].append(snac_tokens[i + 5] - llm_codebook_offsets[5])
        codes_lvl[2].append(snac_tokens[i + 6] - llm_codebook_offsets[6])

    # Convert to tensors for SNAC decoder
    hierarchical_codes = []
    for lvl_codes in codes_lvl:
        tensor = torch.tensor(
            lvl_codes, dtype=torch.int32, device=snac_device
        ).unsqueeze(0)
        if torch.any((tensor < 0) | (tensor > 4095)):
            raise ValueError("Invalid SNAC token values")
        hierarchical_codes.append(tensor)

    # Decode with SNAC
    with torch.no_grad():
        audio_hat = snac_model.decode(hierarchical_codes)

    return audio_hat.squeeze().clamp(-1, 1).cpu().numpy()


# Available speakers
speakers: list[str] = ["kavya", "agastya", "maitri", "vinaya"]


def generate_speech(
    text: str,
    file_name: str = "speech",
    speaker: str = "kavya",
    model_path: str = "model",
    verbose: bool = False,
) -> None:
    """Generate speech from text using a specified speaker voice"""

    download_model(save_path=model_path)

    prompt = f"<custom_token_3><spk_{speaker}>{text}<custom_token_4><custom_token_5><custom_token_1>"

    config = og.Config(model_path)

    if torch.cuda.is_available():
        config.append_provider("cuda")

    model = og.Model(config)

    if verbose:
        print("Model loaded")
    tokenizer = og.Tokenizer(model)
    if verbose:
        print("Tokenizer created")

    input_tokens = tokenizer.encode(prompt)
    if verbose:
        print(f"Prompt(s) encoded: {prompt}")
        print(f"tokenized: {input_tokens}")

    params = og.GeneratorParams(model)

    search_options = {}

    # search_options['num_beams'] = 3
    search_options["max_length"] = min(int(len(text) * 1.3) * 7 + 21, 700)
    # if True : print(f'Args: {args}')
    if verbose:
        print(f"Search options: {search_options}")

    params.set_search_options(**search_options)
    if verbose:
        print("GeneratorParams created")

    generator = og.Generator(model, params)
    if verbose:
        print("Generator created")

    generator.append_tokens(input_tokens)
    if verbose:
        print("Input tokens added")

    if verbose:
        print("Generating tokens ...\n")
    start_time = time.time()
    while not generator.is_done():
        generator.generate_next_token()
    run_time = time.time() - start_time

    dec = generator.get_sequence(0)
    print(tokenizer.decode(dec))

    # print("Original")
    # print(tokenizer.decode([128259, 156942, 11450, 358, 9687, 922, 264, 502, 5557, 430, 5829, 21075, 11478, 311, 7068, 3823, 12970, 24196, 13, 128260, 128261, 128257]))
    # print(dec)
    total_tokens = dec.shape[0]
    print(
        f"Tokens: {total_tokens} Time: {run_time:.2f} Tokens per second: {total_tokens / run_time:.2f}"
    )
    print()

    snac_tokens = [
        token_id
        for token_id in dec
        if AUDIO_CODE_BASE_OFFSET <= token_id < (AUDIO_CODE_BASE_OFFSET + 7 * 4096)
    ]
    if verbose:
        print(len(snac_tokens))

    if not snac_tokens:
        raise ValueError("No audio tokens generated")

    # Decode audio
    if verbose:
        print(snac_tokens)

    audio = decode_snac_tokens(snac_tokens[: 7 * (len(snac_tokens) // 7)], snac_model)
    if verbose:
        print(audio)
    sf.write(f"{file_name}_{speaker}.wav", audio, 24000)


# --- Example Usage ---

if __name__ == "__main__":
    generate_speech(
        text="आज मैंने एक नई तकनीक के बारे में सीखा जो कृत्रिम बुद्धिमत्ता का उपयोग करके मानव जैसी आवाज़ उत्पन्न कर सकती है।",
        file_name="Hindi",
        speaker="vinaya",
        verbose=True,
    )
