import argparse
import os
from typing import Any


def _convert_onnx_to_ov_model(onnx_path: str) -> Any:
    import openvino as ov

    if hasattr(ov, "convert_model"):
        return ov.convert_model(onnx_path)

    try:
        from openvino.tools.ovc import convert_model as ovc_convert_model
        return ovc_convert_model(onnx_path)
    except Exception:
        from openvino.tools.mo import convert_model as mo_convert_model
        return mo_convert_model(onnx_path)


def _save_ov_model(ov_model: Any, output_xml_path: str, compress_to_fp16: bool) -> None:
    import openvino as ov

    os.makedirs(os.path.dirname(output_xml_path) or ".", exist_ok=True)
    if hasattr(ov, "save_model"):
        try:
            ov.save_model(ov_model, output_xml_path, compress_to_fp16=compress_to_fp16)
        except TypeError:
            ov.save_model(ov_model, output_xml_path)
    else:
        from openvino.runtime import serialize
        serialize(ov_model, output_xml_path)


def _resolve_output_xml_path(onnx_path: str, output_path: str) -> str:
    if output_path.lower().endswith(".xml"):
        return output_path
    os.makedirs(output_path, exist_ok=True)
    model_name = os.path.splitext(os.path.basename(onnx_path))[0]
    return os.path.join(output_path, f"{model_name}.xml")


def export_to_openvino(
    onnx_path: str,
    output_path: str,
    compress_to_fp16: bool = False,
    verify: bool = True,
    device: str = "CPU"
) -> str:
    try:
        import openvino as ov
    except Exception as e:
        raise RuntimeError(f"OpenVINO is not installed: {str(e)}")

    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    output_xml_path = _resolve_output_xml_path(onnx_path, output_path)
    ov_model = _convert_onnx_to_ov_model(onnx_path)
    _save_ov_model(ov_model, output_xml_path, compress_to_fp16)

    if verify:
        core = ov.Core()
        compiled_model = core.compile_model(output_xml_path, device.upper())
        print(f"Compiled on device: {device.upper()}")
        print(f"Inputs: {len(compiled_model.inputs)}, Outputs: {len(compiled_model.outputs)}")
        for idx, input_port in enumerate(compiled_model.inputs):
            print(f"Input[{idx}] name={input_port.get_any_name()} shape={list(input_port.shape)}")
        for idx, output_port in enumerate(compiled_model.outputs):
            print(f"Output[{idx}] shape={list(output_port.shape)}")

    print(f"OpenVINO IR exported: {output_xml_path}")
    print(f"OpenVINO weights: {os.path.splitext(output_xml_path)[0]}.bin")
    return output_xml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ONNX model to OpenVINO IR")
    parser.add_argument("--onnx_path", type=str, required=True, help="Path to ONNX model")
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output .xml path or output directory"
    )
    parser.add_argument(
        "--compress_to_fp16",
        action="store_true",
        help="Compress OpenVINO weights to FP16"
    )
    parser.add_argument(
        "--no_verify",
        action="store_true",
        help="Skip compile-time verification after export"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="CPU",
        help="OpenVINO device for verification: CPU/GPU/AUTO"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_to_openvino(
        onnx_path=args.onnx_path,
        output_path=args.output_path,
        compress_to_fp16=args.compress_to_fp16,
        verify=not args.no_verify,
        device=args.device
    )


if __name__ == "__main__":
    main()
