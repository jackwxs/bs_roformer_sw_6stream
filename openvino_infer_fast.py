# coding: utf-8
import argparse
import glob
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

# Ensure local imports work no matter where script is launched from.
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)

from models.preprocess import BS_roformer_processor
from utils import denormalize_audio, load_config, normalize_audio, prefer_target_instrument


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast OpenVINO inference for BS-Roformer and export 6 stem wav files."
    )
    parser.add_argument(
        "--openvino_model_path",
        type=str,
        required=True,
        help="Path to OpenVINO .xml model file",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="BS-Rofo-SW-Fixed.yaml",
        help="Path to model YAML config",
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Input audio file path or input folder path",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_openvino",
        help="Directory to save separated stems",
    )
    parser.add_argument("--device", type=str, default="CPU", help="OpenVINO device: CPU/GPU/AUTO")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=0,
        help="Chunk batch size. 0 means use config.inference.batch_size",
    )
    parser.add_argument(
        "--num_overlap",
        type=int,
        default=0,
        help="Overlap factor. 0 means use config.inference.num_overlap",
    )
    parser.add_argument(
        "--performance_hint",
        type=str,
        default="THROUGHPUT",
        help="OpenVINO PERFORMANCE_HINT (LATENCY/THROUGHPUT/CUMULATIVE_THROUGHPUT)",
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=0,
        help="OpenVINO INFERENCE_NUM_THREADS (0 means default)",
    )
    parser.add_argument(
        "--num_streams",
        type=str,
        default="",
        help="OpenVINO NUM_STREAMS, e.g. 6 or AUTO (empty means default)",
    )
    parser.add_argument(
        "--wav_subtype",
        type=str,
        default="PCM_24",
        choices=["PCM_16", "PCM_24", "FLOAT"],
        help="Output WAV subtype",
    )
    parser.add_argument(
        "--allow_resample",
        action="store_true",
        help="Allow resampling when input sample rate != config sample rate",
    )
    parser.add_argument(
        "--disable_pbar",
        action="store_true",
        help="Disable progress bars",
    )
    return parser.parse_args()


def collect_audio_files(input_path: str) -> List[str]:
    if os.path.isfile(input_path):
        return [input_path]

    patterns = ["*.wav", "*.flac", "*.mp3", "*.ogg", "*.m4a", "*.aac", "*.opus", "*.wma"]
    paths: List[str] = []
    for pattern in patterns:
        paths.extend(glob.glob(os.path.join(input_path, pattern)))
    return sorted(paths)


def read_audio_stereo(path: str) -> Tuple[np.ndarray, int]:
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.T  # [C, T]
    except Exception:
        import librosa

        audio, sr = librosa.load(path, sr=None, mono=False)
        if audio.ndim == 1:
            audio = np.expand_dims(audio, axis=0)
        audio = audio.astype(np.float32, copy=False)

    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    elif audio.shape[0] > 2:
        audio = audio[:2]

    return audio.astype(np.float32, copy=False), int(sr)


def maybe_resample(audio: np.ndarray, src_sr: int, dst_sr: int, allow_resample: bool) -> np.ndarray:
    if src_sr == dst_sr:
        return audio

    if not allow_resample:
        raise ValueError(
            f"Sample rate mismatch: input={src_sr}, expected={dst_sr}. "
            f"Use --allow_resample to resample automatically."
        )

    import librosa

    return librosa.resample(audio, orig_sr=src_sr, target_sr=dst_sr, axis=1).astype(np.float32, copy=False)


def build_window(chunk_size: int, fade_size: int) -> np.ndarray:
    fade_size = max(1, min(fade_size, chunk_size))
    window = np.ones(chunk_size, dtype=np.float32)
    fadein = np.linspace(0.0, 1.0, num=fade_size, dtype=np.float32)
    fadeout = np.linspace(1.0, 0.0, num=fade_size, dtype=np.float32)
    window[:fade_size] = fadein
    window[-fade_size:] = fadeout
    return window


def compile_openvino_model(
    model_path: str,
    device: str,
    performance_hint: str,
    num_threads: int,
    num_streams: str,
):
    try:
        import openvino as ov
    except Exception as e:
        raise RuntimeError(f"OpenVINO is not installed: {e}") from e

    core = ov.Core()
    dev = (device or "CPU").upper()
    compile_cfg: Dict[str, str] = {}

    if performance_hint:
        compile_cfg["PERFORMANCE_HINT"] = performance_hint.upper()
    if num_threads and num_threads > 0:
        compile_cfg["INFERENCE_NUM_THREADS"] = str(num_threads)
    if num_streams:
        compile_cfg["NUM_STREAMS"] = str(num_streams)

    if compile_cfg:
        try:
            compiled = core.compile_model(model_path, dev, compile_cfg)
            print(f"OpenVINO model loaded on {dev} with config: {compile_cfg}")
            return compiled
        except Exception as e:
            print(f"Warning: compile with custom config failed: {e}")
            print("Fallback to default OpenVINO compile settings.")

    compiled = core.compile_model(model_path, dev)
    print(f"OpenVINO model loaded on {dev} with default config.")
    return compiled


def separate_mix_openvino(
    compiled_model,
    preprocessor: BS_roformer_processor,
    mix: np.ndarray,
    num_stems: int,
    chunk_size: int,
    num_overlap: int,
    batch_size: int,
    show_pbar: bool,
) -> np.ndarray:
    if num_overlap <= 0:
        raise ValueError(f"num_overlap must be > 0, got {num_overlap}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    step = chunk_size // num_overlap
    if step <= 0:
        raise ValueError(f"Invalid step={step}. Check chunk_size={chunk_size} and num_overlap={num_overlap}")

    fade_size = max(1, chunk_size // 10)
    border = chunk_size - step
    length_init = mix.shape[-1]

    if length_init > 2 * border and border > 0:
        mix = np.pad(mix, ((0, 0), (border, border)), mode="reflect")

    total_len = mix.shape[-1]
    num_channels = mix.shape[0]

    result = np.zeros((num_stems, num_channels, total_len), dtype=np.float32)
    counter = np.zeros_like(result)
    window = build_window(chunk_size, fade_size)

    request = compiled_model.create_infer_request()
    ov_input = compiled_model.inputs[0]

    i = 0
    batch_data: List[np.ndarray] = []
    batch_locations: List[Tuple[int, int]] = []
    pbar = tqdm(total=total_len, desc="Processing audio chunks", leave=False, disable=not show_pbar)

    with torch.inference_mode():
        while i < total_len:
            part = mix[:, i:i + chunk_size]
            seg_len = part.shape[-1]

            if seg_len < chunk_size:
                if seg_len > chunk_size // 2 and seg_len > 1:
                    part = np.pad(part, ((0, 0), (0, chunk_size - seg_len)), mode="reflect")
                else:
                    part = np.pad(part, ((0, 0), (0, chunk_size - seg_len)), mode="constant")

            batch_data.append(part.astype(np.float32, copy=False))
            batch_locations.append((i, seg_len))
            i += step

            should_run = (len(batch_data) >= batch_size) or (i >= total_len)
            if not should_run:
                pbar.update(step)
                continue

            arr = np.stack(batch_data, axis=0)
            stft_input = preprocessor.stft(torch.from_numpy(arr)).cpu().numpy()
            request.infer({ov_input: stft_input})
            output_mask = request.get_output_tensor(0).data
            pred = preprocessor.istft(torch.from_numpy(output_mask)).cpu().numpy()  # [B, S, 2, T]

            for batch_idx, (start, valid_len) in enumerate(batch_locations):
                local_window = window[:valid_len].copy()
                if start == 0:
                    local_window[:fade_size] = 1.0
                if start + valid_len >= total_len:
                    local_window[-fade_size:] = 1.0

                weighted = pred[batch_idx, :, :, :valid_len] * local_window[np.newaxis, np.newaxis, :]
                result[:, :, start:start + valid_len] += weighted
                counter[:, :, start:start + valid_len] += local_window[np.newaxis, np.newaxis, :]

            batch_data.clear()
            batch_locations.clear()
            pbar.update(step)

    pbar.close()

    estimated = result / np.maximum(counter, 1e-8)
    np.nan_to_num(estimated, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    if length_init > 2 * border and border > 0:
        estimated = estimated[:, :, border:-border]

    return estimated


def process_file(
    compiled_model,
    preprocessor: BS_roformer_processor,
    config,
    stems: List[str],
    input_path: str,
    output_dir: str,
    target_sr: int,
    chunk_size: int,
    num_overlap: int,
    batch_size: int,
    wav_subtype: str,
    allow_resample: bool,
    show_pbar: bool,
) -> None:
    audio, sr = read_audio_stereo(input_path)
    audio = maybe_resample(audio, src_sr=sr, dst_sr=target_sr, allow_resample=allow_resample)

    use_normalize = bool(getattr(config.inference, "normalize", False))
    norm_params = None
    if use_normalize:
        audio, norm_params = normalize_audio(audio)

    separated = separate_mix_openvino(
        compiled_model=compiled_model,
        preprocessor=preprocessor,
        mix=audio,
        num_stems=len(stems),
        chunk_size=chunk_size,
        num_overlap=num_overlap,
        batch_size=batch_size,
        show_pbar=show_pbar,
    )

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    for stem_idx, stem_name in enumerate(stems):
        stem_audio = separated[stem_idx]
        if norm_params is not None:
            stem_audio = denormalize_audio(stem_audio, norm_params)
        out_path = os.path.join(output_dir, f"{base_name}_{stem_name}.wav")
        sf.write(out_path, stem_audio.T, target_sr, subtype=wav_subtype)


def main() -> None:
    args = parse_args()
    start_time = time.time()

    config = load_config("bs_roformer", args.config_path)
    stems = prefer_target_instrument(config)
    if len(stems) != 6:
        print(f"Warning: current config has {len(stems)} stems: {stems}")
    else:
        print(f"Stems: {stems}")

    target_sr = int(getattr(config.audio, "sample_rate", 44100))
    chunk_size = int(getattr(config.audio, "chunk_size"))
    num_overlap = int(args.num_overlap if args.num_overlap > 0 else getattr(config.inference, "num_overlap", 2))
    batch_size = int(args.batch_size if args.batch_size > 0 else getattr(config.inference, "batch_size", 1))

    compiled_model = compile_openvino_model(
        model_path=args.openvino_model_path,
        device=args.device,
        performance_hint=args.performance_hint,
        num_threads=args.num_threads,
        num_streams=args.num_streams,
    )
    preprocessor = BS_roformer_processor(**dict(config.model))

    files = collect_audio_files(args.input_path)
    if not files:
        raise FileNotFoundError(f"No audio files found in: {args.input_path}")

    print(
        f"Total files: {len(files)} | sample_rate={target_sr} | chunk_size={chunk_size} | "
        f"num_overlap={num_overlap} | batch_size={batch_size}"
    )

    file_iter = files if args.disable_pbar else tqdm(files, desc="Tracks")
    for audio_path in file_iter:
        print(f"Processing: {audio_path}")
        process_file(
            compiled_model=compiled_model,
            preprocessor=preprocessor,
            config=config,
            stems=stems,
            input_path=audio_path,
            output_dir=args.output_dir,
            target_sr=target_sr,
            chunk_size=chunk_size,
            num_overlap=num_overlap,
            batch_size=batch_size,
            wav_subtype=args.wav_subtype,
            allow_resample=args.allow_resample,
            show_pbar=not args.disable_pbar,
        )

    print(f"Done. Elapsed: {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
