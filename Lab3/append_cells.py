import json

with open('/home/aymon/Documents/DroneGang/Lab2/DroneLab2.ipynb', 'r') as f:
    nb = json.load(f)

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "***\n",
        "# **VEHICLE ROBUSTNESS VERIFICATION**\n",
        "We formalise a $\\epsilon$-ball robustness property. Since this is a regression task, we verify that for an $\\epsilon$-perturbation on the input, the output does not deviate by more than $\\delta$."
    ]
}

code_cell_1 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "######################################\n",
        "### Export Model and Get Sample    ###\n",
        "######################################\n",
        "import tf2onnx\n",
        "\n",
        "model_proto, _ = tf2onnx.convert.from_keras(model_base, output_path=\"drone_model.onnx\")\n",
        "print(\"Model saved to drone_model.onnx\")\n",
        "\n",
        "sample_features = X[0].tolist()\n",
        "sample_label = y[0].tolist()\n",
        "print(\"Features:\", sample_features)\n",
        "print(\"Label:\", sample_label)\n"
    ]
}

code_cell_2 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "%%writefile robustness.vcl\n",
        "type Image = Tensor Real [6]\n",
        "\n",
        "@network\n",
        "model : Image -> Tensor Real [1]\n",
        "\n",
        "@parameter\n",
        "epsilon : Real\n",
        "\n",
        "@parameter\n",
        "delta : Real\n",
        "\n",
        "validImage : Image -> Bool\n",
        "validImage x = forall i . 0 <= x ! i <= 1\n",
        "\n",
        "boundedByEpsilon : Image -> Bool\n",
        "boundedByEpsilon x = forall i . -epsilon <= x ! i <= epsilon\n",
        "\n",
        "robustAround : Image -> Tensor Real [1] -> Bool\n",
        "robustAround image output =\n",
        "    forall perturbation .\n",
        "        let perturbedImage = image - perturbation in\n",
        "        boundedByEpsilon perturbation and validImage perturbedImage =>\n",
        "        -delta <= model perturbedImage ! 0 - output ! 0 <= delta\n",
        "\n",
        "@property\n",
        "robust : Bool\n",
        "robust = robustAround [0.0, 0.557841956615448, 0.21900662779808044, 1.0, 0.0, 0.9377238750457764] [0.75]\n"
    ]
}

code_cell_3 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "######################################\n",
        "### Run Vehicle Verification       ###\n",
        "######################################\n",
        "# We verify the robustness of the first point for epsilon=0.1 and delta=0.1\n",
        "!~/.local/bin/vehicle verify --specification robustness.vcl --network model:drone_model.onnx --parameter epsilon:0.1 --parameter delta:0.1 --solver Marabou\n"
    ]
}

nb['cells'].extend([md_cell, code_cell_1, code_cell_2, code_cell_3])

with open('/home/aymon/Documents/DroneGang/Lab2/DroneLab2.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)
