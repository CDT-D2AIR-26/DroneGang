"""Un-normalise the Lab 3 networks for CORA (Colin's normalise_network.py).

The Lab 3 networks are trained on min-max normalised data, so their inputs
and outputs are in [0, 1]. CORA flies the network inside the drone model,
which works in the simulator's units, so the network needs the normalisation
built in. Every Lab 5 CORA run calls this first, so the CORA models always
match the current Lab 3 models. Following Colin's script (SAIV_2025_Alsomitra,
python_training/normalise_network.py, by ck2049), this adds
    input:   (x - Cs) / Ss      before the first layer
    output:  y * Ss2 + Cs2      after the last layer
and saves the result as lab5/<name>_denorm.onnx, which CORA loads with
neuralNetwork.readONNXNetwork.

Changes from Colin's version: the input and output names are read from the
model (tf2onnx names them 'input' and 'Identity:0', not 'x' and 'output'),
and with no arguments it converts both Lab 3 controllers.

Usage: python lab5/normalise_network.py                 # Lab3/drone_model{,_pdt}.onnx
       python lab5/normalise_network.py model.onnx ...   # any other models
"""
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

LAB5_DIR = Path(__file__).resolve().parent
LAB3_MODELS = [LAB5_DIR.parent / "Lab3" / "drone_model.onnx", LAB5_DIR.parent / "Lab3" / "drone_model_pdt.onnx"]

# Normalisation constants from Normalise_Data.m (matlab_simulation/data/
# Normalisation_Constants.csv): centre and scale of the 6 states, then of e_x.
Cs = [0.967568147250241, -0.607397104011979, -0.356972794479088, -0.968478529510599, 0.482420778264618, -41.6814052660887]
Ss = [2.52232492135314, 0.564375712674976, 0.406153017236974, 0.900476013359655, 41.2322962227346, 45.8786387945936]
Cs2 = [0.181]
Ss2 = [0.0120]


def denormalise(model_path, out_path=None):
    """Write lab5/<model>_denorm.onnx (or out_path) and return its path."""
    model_path = Path(model_path)
    out_path = Path(out_path) if out_path else LAB5_DIR / (model_path.stem + "_denorm.onnx")
    model = onnx.load(model_path)
    graph = model.graph
    input_name = graph.input[0].name
    output_name = graph.output[0].name

    # The network's own layers now read the normalised input...
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == input_name:
                node.input[i] = "normalized_input"
    # ...and produce the normalised output.
    for node in graph.node:
        for i, name in enumerate(node.output):
            if name == output_name:
                node.output[i] = "normalized_output"

    graph.initializer.extend([
        helper.make_tensor("Cs", TensorProto.FLOAT, [6], Cs),
        helper.make_tensor("Ss", TensorProto.FLOAT, [6], Ss),
        helper.make_tensor("Cs2", TensorProto.FLOAT, [1], Cs2),
        helper.make_tensor("Ss2", TensorProto.FLOAT, [1], Ss2),
    ])
    # Normalise the input: (x - Cs) / Ss
    graph.node.insert(0, helper.make_node("Sub", [input_name, "Cs"], ["sub_output"]))
    graph.node.insert(1, helper.make_node("Div", ["sub_output", "Ss"], ["normalized_input"]))
    # Denormalise the output: y * Ss2 + Cs2
    graph.node.extend([
        helper.make_node("Mul", ["normalized_output", "Ss2"], ["mul_output"]),
        helper.make_node("Add", ["mul_output", "Cs2"], [output_name]),
    ])

    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    return out_path


if __name__ == "__main__":
    for path in sys.argv[1:] or LAB3_MODELS:
        print(f"Saved {denormalise(path)}")
