function alsomitra_reach_slice(tag, k, nSlices, tFinal)
% ALSOMITRA_REACH_SLICE  CORA reachable set for one slice of release heights.
%
% Follows Colin's SAIV_2025 workflow (cora_reachability/Reachability/
% Alsomitra_Closed_Loop_Reachability.m): release heights 0.10-0.30 m are cut
% into nSlices narrow slices ("set slicing"), because reachability on the
% whole range at once explodes. Each slice is verified on its own and the
% results are combined by plot_alsomitra_reachability_lab5.m.
%
%   tag      'base' or 'pdt' (the Lab 3 controllers, un-normalised by
%            lab5/normalise_network.py: run denormalise_lab3_models first)
%   k        slice number, 1..nSlices
%   nSlices  number of slices (Colin used 16)
%   tFinal   flight time in seconds (Colin used 20)
%
% Saves lab5/reach_results/reach_<tag>_<k>.mat. Run from the repository root.

if ischar(k), k = str2double(k); end
if ischar(nSlices), nSlices = str2double(nSlices); end
if ischar(tFinal), tFinal = str2double(tFinal); end

here = fileparts(mfilename('fullpath'));
evalc('setup_cora');   % put CORA on the path (its toolbox report would fill every slice log)
nn = load_lab3_controller(tag);

% CORA writes generated derivative files named after the dynamics function,
% so parallel runs sharing one name can overwrite each other's files. Give
% each run its own copy of the dynamics under a unique name.
dynName = sprintf('alsomitra_dyn_%s_%d', tag, k);
dynDir = fullfile(tempdir, dynName);
if ~exist(dynDir, 'dir'), mkdir(dynDir); end
src = fileread(fullfile(here, 'alsomitra_glider_dynamics.m'));
src = regexprep(src, 'function\s+dydt\s*=\s*alsomitra_glider_dynamics\s*\(', ['function dydt = ' dynName '('], 'once');
fid = fopen(fullfile(dynDir, [dynName '.m']), 'w'); fwrite(fid, src); fclose(fid);
addpath(dynDir);

sys = neurNetContrSys(nonlinearSys(str2func(dynName), 6, 1), nn, 0.5);

% Initial set: Colin's (v_xp = 1, everything else 0), heights in chord lengths.
chord = 0.07;
heights = linspace(0.10, 0.30, nSlices + 1);
params.tFinal = tFinal;
params.R0 = polyZonotope(interval( ...
    [1; 0; 0; 0; 0; heights(k) / chord], ...
    [1; 0; 0; 0; 0; heights(k + 1) / chord]));

% Colin's reachability settings. The 0.02 s time step is what keeps the sets
% from exploding (0.05 s explodes within the first second).
options.timeStep = 0.02;
options.alg = 'lin';
options.tensorOrder = 2;
options.taylorTerms = 50;
options.zonotopeOrder = 100;
options.nn = struct();
options.evParams = struct();

% No safety condition: we only need the reachable sets themselves.
spec = specification(interval(-Inf(6, 1), Inf(6, 1)), 'safeSet', interval(tFinal));

% CORA prints a deprecation warning at every step of this analysis, which
% buries the progress output; switch warnings off for the run.
oldWarnings = warning('off', 'all');
restoreWarnings = onCleanup(@() warning(oldWarnings));

tStart = tic;
[res, R] = verify(sys, spec, params, options);
seconds = toc(tStart);

% Did the analysis reach tFinal, or stop early (set explosion)?
lastTime = R(end).timePoint.time{end};
completed = abs(lastTime - tFinal) < 1e-6;

% The full reachable sets take ~100 MB per slice, so keep only what the
% plot and verdicts need. Every quantity is computed from the sets, so it
% is a guaranteed bound for every flight released in this slice:
%   tube        union of the (x, y) projections of all time-interval sets
%   thetaRange  smallest and largest pitch over the whole flight
%   endSum      range of x + y at tFinal (distance from the line y = -x,
%               in chord lengths)
tube = polyshape();
thetaRange = [inf, -inf];
for i = 1:numel(R)
    for j = 1:numel(R(i).timeInterval.set)
        set_ij = R(i).timeInterval.set{j};
        V = vertices(zonotope(project(set_ij, [5 6])));
        tube = union(tube, polyshape(V(1, :), V(2, :)));
        th = interval(project(set_ij, 4));
        thetaRange = [min(thetaRange(1), infimum(th)), max(thetaRange(2), supremum(th))];
    end
end
tube = tube.Vertices;
endSum = [NaN, NaN];
if completed
    finalSet = R(end).timePoint.set{end};
    d = [0; 0; 0; 0; 1; 1];
    endSum = [supportFunc(finalSet, d, 'lower'), supportFunc(finalSet, d, 'upper')];
end

outDir = fullfile(here, 'reach_results');
if ~exist(outDir, 'dir'), mkdir(outDir); end
save(fullfile(outDir, sprintf('reach_%s_%d.mat', tag, k)), 'tube', 'thetaRange', 'endSum', 'res', ...
     'completed', 'lastTime', 'seconds', 'heights', 'k', 'nSlices', 'tFinal', 'tag');
fprintf('%s slice %d/%d: reached t = %.2f of %.2f s (%s) in %.0f s\n', tag, k, nSlices, lastTime, tFinal, ...
        string(res), seconds);
end
