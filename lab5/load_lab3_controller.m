function nn = load_lab3_controller(tag)
% LOAD_LAB3_CONTROLLER  CORA network for a Lab 3 controller ('base' or 'pdt').
%
% Loads the un-normalised model written by lab5/normalise_network.py (Colin's
% script): it takes the drone's state in simulator units and returns e_x,
% as CORA's closed-loop system needs. Run denormalise_lab3_models first.
files = struct('base', 'drone_model_denorm.onnx', 'pdt', 'drone_model_pdt_denorm.onnx');
path = fullfile(fileparts(mfilename('fullpath')), files.(tag));
if ~isfile(path)
    error('%s not found: run denormalise_lab3_models (or python lab5/normalise_network.py) first.', path);
end
nn = neuralNetwork.readONNXNetwork(path);
end
