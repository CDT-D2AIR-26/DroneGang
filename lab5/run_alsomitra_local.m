% RUN_ALSOMITRA_LOCAL
% Complete local MATLAB experiments for the Alsomitra Glider
% using CORA and the neural network models trained in Lab 3.
%
% This script is completely self-contained in lab5/ and does NOT depend
% on or reference the cora_reachability directory.

setup_cora;

fprintf('=================================================================\n');
fprintf('  ALSOMITRA GLIDER VERIFICATION IN CORA (USING LAB 3 NETWORKS)   \n');
fprintf('=================================================================\n\n');

%% 1. Load the Lab 3 neural network controllers
% Un-normalise the current Lab 3 models with Colin's normalise_network.py
% (lab5/normalise_network.py): the CORA networks take the drone's state in
% simulator units and return e_x, with the normalisation built in.
denormalise_lab3_models();
nn_base = load_lab3_controller('base');   % Lab 3 base model (MSE)
nn_pdt  = load_lab3_controller('pdt');    % Lab 3 PDT model

fprintf('[+] Loaded Baseline and PDT models from Lab 3.\n');

%% 2. Define Continuous Aerodynamic Plant Dynamics
alsomitra = nonlinearSys(@alsomitra_glider_dynamics, 6, 1);
sys_base  = neurNetContrSys(alsomitra, nn_base, 0.5);
sys_pdt   = neurNetContrSys(alsomitra, nn_pdt, 0.5);

fprintf('[+] Initialized 6D continuous closed-loop systems (sampling period = 0.5s).\n\n');

%% 3. Experiment 1: Closed-Loop Flight Simulation Comparison
fprintf('--- Running Experiment 1: Closed-Loop Flight Simulations ---\n');
initial_altitudes = [0.10, 0.15, 0.20, 0.25, 0.30]; % release heights in meters
l_chord = 0.07;
tFinal = 30.0; % Extended simulation horizon (full stable glide flight)
% Goal corridor: Colin's |x + y| <= 2, where the model's positions are in chord
% lengths (0.07 m), so the corridor is +/- 2 * 0.07 = 0.14 m in the plots below.
% (An earlier version used +/- 2 m, 14 times too wide.)
corridor = 2 * l_chord;
% Pitch and final corridor distance of every simulation, for the verdicts in section 5.
theta_range = struct('base', [inf, -inf], 'pdt', [inf, -inf]);
corridor_end = struct('base', [], 'pdt', []);

fig1 = figure('Visible', 'off');
theme(fig1, 'light');   % MATLAB otherwise follows the system's dark mode
fig1.Position = [100, 100, 1200, 500];

% Subplot 1: Baseline Model
subplot(1, 2, 1); hold on; grid on; box on;
x_target = linspace(0, 4.0, 200);
plot(x_target, -x_target, 'k--', 'LineWidth', 2.0, 'DisplayName', 'Desired Glide (y = -x)');
fill([x_target, fliplr(x_target)], [-x_target - corridor, fliplr(-x_target + corridor)], [0.8 0.95 0.8], ...
     'EdgeColor', 'none', 'FaceAlpha', 0.5, 'DisplayName', 'Goal Corridor (\pm 0.14 m)');

colors = parula(length(initial_altitudes) + 2);

for idx = 1:length(initial_altitudes)
    h0 = initial_altitudes(idx);
    params_sim.tFinal = tFinal;
    params_sim.x0 = [1; 0; 0; -0.45; 0; h0 / l_chord];
    [t, x_traj] = simulate(sys_base, params_sim);
    x_m = x_traj(5, :) * l_chord;
    y_m = x_traj(6, :) * l_chord;
    theta_range.base = [min(theta_range.base(1), min(x_traj(4, :))), max(theta_range.base(2), max(x_traj(4, :)))];
    corridor_end.base(end + 1) = abs(y_m(end) + x_m(end));
    plot(x_m, y_m, 'Color', colors(idx, :), 'LineWidth', 1.5, ...
         'DisplayName', sprintf('Release h_0 = %.2fm', h0));
end
title('Baseline NN Controller (Lab 3 MSE)', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Horizontal Position x (m)', 'FontSize', 11);
ylabel('Altitude y (m)', 'FontSize', 11);
xlim([0, 4.0]); ylim([-5.0, 0.5]);
legend('Location', 'southwest', 'FontSize', 9);

% Subplot 2: PDT Model
subplot(1, 2, 2); hold on; grid on; box on;
plot(x_target, -x_target, 'k--', 'LineWidth', 2.0, 'DisplayName', 'Desired Glide (y = -x)');
fill([x_target, fliplr(x_target)], [-x_target - corridor, fliplr(-x_target + corridor)], [0.8 0.95 0.8], ...
     'EdgeColor', 'none', 'FaceAlpha', 0.5, 'DisplayName', 'Goal Corridor (\pm 0.14 m)');

for idx = 1:length(initial_altitudes)
    h0 = initial_altitudes(idx);
    params_sim.tFinal = tFinal;
    params_sim.x0 = [1; 0; 0; -0.45; 0; h0 / l_chord];
    [t, x_traj] = simulate(sys_pdt, params_sim);
    x_m = x_traj(5, :) * l_chord;
    y_m = x_traj(6, :) * l_chord;
    theta_range.pdt = [min(theta_range.pdt(1), min(x_traj(4, :))), max(theta_range.pdt(2), max(x_traj(4, :)))];
    corridor_end.pdt(end + 1) = abs(y_m(end) + x_m(end));
    plot(x_m, y_m, 'Color', colors(idx, :), 'LineWidth', 1.5, ...
         'DisplayName', sprintf('Release h_0 = %.2fm', h0));
end
title('Property-Driven Trained (PDT) NN (Lab 3)', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Horizontal Position x (m)', 'FontSize', 11);
ylabel('Altitude y (m)', 'FontSize', 11);
xlim([0, 4.0]); ylim([-5.0, 0.5]);
legend('Location', 'southwest', 'FontSize', 9);

exportgraphics(fig1, 'lab5/alsomitra_simulations_comparison.png', 'Resolution', 300);
fprintf('[+] Saved simulation comparison plot to lab5/alsomitra_simulations_comparison.png\n\n');

%% 4. Experiment 2: CORA Continuous Reachability Analysis
fprintf('--- Running Experiment 2: CORA Reachability Analysis ---\n');

% Set up reachability options: the same as the full-flight slices
% (alsomitra_reach_slice.m, Colin's settings). Coarser settings (time step
% 0.05 s, 4 Taylor terms, zonotope order 20) let the sets explode at the
% first step for the retrained PDT network.
options.timeStep = 0.02;
options.alg = 'lin';
options.tensorOrder = 2;
options.taylorTerms = 50;
options.zonotopeOrder = 100;
options.nn = struct();
options.evParams = struct();

% Narrow slice reachability
params_reach.tFinal = 2.0;
w = 0.001; % 1 mm narrow slice
y_center = 0.20;

params_reach.R0 = polyZonotope(interval( ...
    [1; 0; 0; -0.45; 0; (y_center - w)/l_chord], ...
    [1; 0; 0; -0.45; 0; (y_center + w)/l_chord]));

fprintf('Propagating CORA reachable tube for PDT neural network controller...\n');
tic;
R_pdt = reach(sys_pdt, params_reach, options);
reach_end = R_pdt(end).timePoint.time{end};
reach_done = abs(reach_end - params_reach.tFinal) < 1e-6;
fprintf('[+] PDT Reachability reached t = %.2f of %.2f s in %.2f s.\n', reach_end, params_reach.tFinal, toc);

% Plot Reachability Sets
fig2 = figure('Visible', 'off');
theme(fig2, 'light');   % MATLAB otherwise follows the system's dark mode
fig2.Position = [100, 100, 800, 600];
hold on; grid on; box on;

% Target glide slope and goal corridor
plot(x_target, -x_target, 'k--', 'LineWidth', 2.0, 'DisplayName', 'Desired Glide (y = -x)');
fill([x_target, fliplr(x_target)], [-x_target - corridor, fliplr(-x_target + corridor)], [0.8 0.95 0.8], ...
     'EdgeColor', 'none', 'FaceAlpha', 0.4, 'DisplayName', 'Goal Corridor (\pm 0.14 m)');

% Plot initial release box
fill([-0.05, 0.05, 0.05, -0.05], [0.19, 0.19, 0.21, 0.21], [0.9 0.9 0.9], ...
     'EdgeColor', 'k', 'LineWidth', 1.2, 'DisplayName', 'Initial Set X_0 (Slice)');

% Plot reachable sets using CORA reachSet plot method
plot(R_pdt, [5, 6], 'FaceColor', [0.1, 0.45, 0.85], 'FaceAlpha', 0.35);

% Plot sample simulated trajectories (full duration)
for idx = 1:length(initial_altitudes)
    params_sim.tFinal = tFinal;
    params_sim.x0 = [1; 0; 0; -0.45; 0; initial_altitudes(idx) / l_chord];
    [t, x_traj] = simulate(sys_pdt, params_sim);
    plot(x_traj(5, :)*l_chord, x_traj(6, :)*l_chord, 'Color', [0.8 0.1 0.1], ...
         'LineWidth', 1.2, 'HandleVisibility', 'off');
end

title('CORA Reachable Flight Tube: Alsomitra Drone with Lab 3 PDT Controller', ...
      'FontSize', 12, 'FontWeight', 'bold');
xlabel('Horizontal Position x (m)', 'FontSize', 11);
ylabel('Altitude y (m)', 'FontSize', 11);
xlim([0, 4.0]); ylim([-5.0, 0.5]);
legend('Desired Glide (y = -x)', 'Goal Corridor (\pm 0.14 m)', 'Initial Set X_0', ...
       'Location', 'southwest', 'FontSize', 10);

exportgraphics(fig2, 'lab5/alsomitra_reachability_local.png', 'Resolution', 300);
fprintf('[+] Saved reachability plot to lab5/alsomitra_reachability_local.png\n\n');

%% 5. Verification Verdict Summary (computed from the runs above)
% Properties 1-2 are checked on the simulations of Experiment 1 (evidence,
% not proofs). Property 3 checks that simulations started INSIDE the
% reachability initial set are inside the reachable sets' interval hulls at
% each time point CORA returns (a point outside the hull is certainly outside
% the set). No checked points, or sets that exploded before tFinal, count as
% not passed: a check against an exploded set proves nothing.
pitch_ok = @(r) r(1) >= -0.93 && r(2) <= -0.07;
verdict = {'FAILED', 'PASSED'};

n_inside = 0; n_points = 0;
% The simulations come from an ODE solver (errors ~1e-5 here), while the sets
% start as thin as the initial box (zero width in most states): a point that
% misses a set by less than sim_tol is solver round-off, not a hole in the set.
sim_tol = 1e-4;
rng(0);
for k = 1:5
    y0 = y_center + (2 * rand - 1) * w;
    params_sim.tFinal = params_reach.tFinal;
    params_sim.x0 = [1; 0; 0; -0.45; 0; y0 / l_chord];
    [t, x_traj] = simulate(sys_pdt, params_sim);
    [t, keep] = unique(t(:));
    x_traj = x_traj(:, keep);
    % CORA returns one reachSet per control step of the closed loop.
    for r = 1:length(R_pdt)
        for j = 1:length(R_pdt(r).timePoint.set)
            tj = R_pdt(r).timePoint.time{j};
            if tj < t(1) || tj > t(end)
                continue;
            end
            xj = interp1(t, x_traj', tj)';
            hull = interval(R_pdt(r).timePoint.set{j});
            n_points = n_points + 1;
            n_inside = n_inside + contains(hull, xj, 'exact', sim_tol);
        end
    end
end

% Print the report and save it for the Lab 5 notebook.
report = [ ...
    sprintf('=================================================================\n'), ...
    sprintf('  VERIFICATION VERDICT REPORT (LOCAL CORA + LAB 3 NETWORKS)      \n'), ...
    sprintf('=================================================================\n'), ...
    sprintf('  Property 1: Pitch in [-0.93, -0.07] rad on every simulation\n'), ...
    sprintf('     Baseline: theta in [%.3f, %.3f] -> %s\n', theta_range.base, verdict{pitch_ok(theta_range.base) + 1}), ...
    sprintf('     PDT:      theta in [%.3f, %.3f] -> %s\n', theta_range.pdt, verdict{pitch_ok(theta_range.pdt) + 1}), ...
    sprintf('  Property 2: |x + y| <= %.2f m (2 chord lengths) at t = %.0f s on every simulation\n', corridor, tFinal), ...
    sprintf('     Baseline: worst %.2f m -> %s\n', max(corridor_end.base), verdict{(max(corridor_end.base) <= corridor) + 1}), ...
    sprintf('     PDT:      worst %.2f m -> %s\n', max(corridor_end.pdt), verdict{(max(corridor_end.pdt) <= corridor) + 1}), ...
    sprintf('  Property 3: PDT simulations from the initial set inside the reach tube\n'), ...
    sprintf('     reach tube up to t = %.2f of %.2f s; %d/%d simulated points inside -> %s\n', reach_end, ...
            params_reach.tFinal, n_inside, n_points, verdict{(reach_done && n_points > 0 && n_inside == n_points) + 1}), ...
    sprintf('=================================================================\n'), ...
];
fprintf('%s', report);
fid = fopen('lab5/alsomitra_verdicts.txt', 'w'); fprintf(fid, '%s', report); fclose(fid);
