function denormalise_lab3_models()
% DENORMALISE_LAB3_MODELS  Rebuild the CORA versions of the Lab 3 controllers.
%
% Runs lab5/normalise_network.py (Colin's normalise_network.py), which adds
% the input normalisation and output denormalisation to Lab3/drone_model.onnx
% and Lab3/drone_model_pdt.onnx and saves lab5/*_denorm.onnx. Called at the
% start of every Lab 5 CORA run so CORA always uses the current Lab 3 models.
% Run from the repository root.
candidates = {fullfile('.venv', 'bin', 'python'), fullfile('.venv', 'Scripts', 'python.exe'), 'python3', 'python'};
for i = 1:numel(candidates)
    py = candidates{i};
    if contains(py, filesep) && ~isfile(py)
        continue;
    end
    [status, out] = system(sprintf('"%s" lab5/normalise_network.py', py));
    if status == 0
        fprintf('%s', out);
        return;
    end
end
error('Could not run lab5/normalise_network.py: set up the Python environment in SETUP.md (it needs onnx).');
end
