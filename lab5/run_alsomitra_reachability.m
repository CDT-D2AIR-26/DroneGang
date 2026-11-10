% RUN_ALSOMITRA_REACHABILITY  Full-flight CORA reachability, one slice at a time.
%
% Same computation as run_reach_parallel.sh, but inside one MATLAB session
% (no shell needed). It takes over 4 hours this way (about 8 minutes per
% slice, 32 slices), so prefer the shell script where possible. Run from the
% repository root, then plot with plot_alsomitra_reachability_lab5.
addpath('lab5');
setup_cora;
denormalise_lab3_models();   % Colin's normalise_network.py on the current Lab 3 models
nSlices = 16;
tFinal = 20;
for tag = ["base", "pdt"]
    for k = 1:nSlices
        alsomitra_reach_slice(char(tag), k, nSlices, tFinal);
    end
end
plot_alsomitra_reachability_lab5;
