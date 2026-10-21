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

%% 1. Load Lab 3 Neural Network Models & Normalization Constants
load('lab5/lab3_models.mat');
C_in  = C(1:6)';
S_in  = S(1:6)';
C_out = C(7);
S_out = S(7);

% Fold input normalization & output denormalization into native CORA layers
% Baseline Model (MSE trained in Lab 3)
W1_f_base = W1_base * diag(1 ./ S_in);
b1_f_base = b1_base - W1_base * (C_in ./ S_in);
W2_f_base = S_out * W2_base;
b2_f_base = S_out * b2_base + C_out;

nn_base = neuralNetwork({ ...
    nnLinearLayer(W1_f_base, b1_f_base, 'dense_1'); ...
    nnReLULayer('relu_1'); ...
    nnLinearLayer(W2_f_base, b2_f_base, 'output_layer') ...
});

% PDT Model (Property-Driven Trained in Lab 3)
W1_f_pdt = W1_pdt * diag(1 ./ S_in);
b1_f_pdt = b1_pdt - W1_pdt * (C_in ./ S_in);
W2_f_pdt = S_out * W2_pdt;
b2_f_pdt = S_out * b2_pdt + C_out;

nn_pdt = neuralNetwork({ ...
    nnLinearLayer(W1_f_pdt, b1_f_pdt, 'dense_1'); ...
    nnReLULayer('relu_1'); ...
    nnLinearLayer(W2_f_pdt, b2_f_pdt, 'output_layer') ...
});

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
% Pitch and final corridor distance of every simulation, for the verdicts in section 5.
theta_range = struct('base', [inf, -inf], 'pdt', [inf, -inf]);
corridor_end = struct('base', [], 'pdt', []);

fig1 = figure('Visible', 'off');
fig1.Position = [100, 100, 1200, 500];

% Subplot 1: Baseline Model
subplot(1, 2, 1); hold on; grid on; box on;
x_target = linspace(0, 4.0, 200);
plot(x_target, -x_target, 'k--', 'LineWidth', 2.0, 'DisplayName', 'Desired Glide (y = -x)');
fill([x_target, fliplr(x_target)], [-x_target - 2, fliplr(-x_target + 2)], [0.8 0.95 0.8], ...
     'EdgeColor', 'none', 'FaceAlpha', 0.5, 'DisplayName', 'Goal Corridor (\pm 2m)');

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
fill([x_target, fliplr(x_target)], [-x_target - 2, fliplr(-x_target + 2)], [0.8 0.95 0.8], ...
     'EdgeColor', 'none', 'FaceAlpha', 0.5, 'DisplayName', 'Goal Corridor (\pm 2m)');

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

% Set up reachability options
options.timeStep = 0.05;
options.alg = 'lin';
options.tensorOrder = 2;
options.taylorTerms = 4;
options.zonotopeOrder = 20;
options.intermediateOrder = 20;
options.errorOrder = 10;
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
fprintf('[+] PDT Reachability completed in %.2f s (%d sets computed).\n', toc, length(R_pdt));

% Plot Reachability Sets
fig2 = figure('Visible', 'off');
fig2.Position = [100, 100, 800, 600];
hold on; grid on; box on;

% Target glide slope and goal corridor
plot(x_target, -x_target, 'k--', 'LineWidth', 2.0, 'DisplayName', 'Desired Glide (y = -x)');
fill([x_target, fliplr(x_target)], [-x_target - 2, fliplr(-x_target + 2)], [0.8 0.95 0.8], ...
     'EdgeColor', 'none', 'FaceAlpha', 0.4, 'DisplayName', 'Goal Corridor (\pm 2m)');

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
legend('Desired Glide (y = -x)', 'Goal Corridor (\pm 2m)', 'Initial Set X_0', ...
       'Location', 'southwest', 'FontSize', 10);

exportgraphics(fig2, 'lab5/alsomitra_reachability_local.png', 'Resolution', 300);
fprintf('[+] Saved reachability plot to lab5/alsomitra_reachability_local.png\n\n');

%% 5. Verification Verdict Summary (computed from the runs above)
% Properties 1-2 are checked on the simulations of Experiment 1 (evidence,
% not proofs). Property 3 checks that simulations started INSIDE the
% reachability initial set are inside the reachable sets' interval hulls at
% each time point CORA returns (a point outside the hull is certainly outside
% the set). No checked points counts as not passed.
pitch_ok = @(r) r(1) >= -0.93 && r(2) <= -0.07;
verdict = {'FAILED', 'PASSED'};

n_inside = 0; n_points = 0;
rng(0);
for k = 1:5
    y0 = y_center + (2 * rand - 1) * w;
    params_sim.tFinal = params_reach.tFinal;
    params_sim.x0 = [1; 0; 0; -0.45; 0; y0 / l_chord];
    [t, x_traj] = simulate(sys_pdt, params_sim);
    [t, keep] = unique(t(:));
    x_traj = x_traj(:, keep);
    for j = 1:length(R_pdt.timePoint.set)
        tj = R_pdt.timePoint.time{j};
        if tj < t(1) || tj > t(end)
            continue;
        end
        xj = interp1(t, x_traj', tj)';
        hull = interval(R_pdt.timePoint.set{j});
        n_points = n_points + 1;
        n_inside = n_inside + contains(hull, xj, 'exact', 1e-9);
    end
end

fprintf('=================================================================\n');
fprintf('  VERIFICATION VERDICT REPORT (LOCAL CORA + LAB 3 NETWORKS)      \n');
fprintf('=================================================================\n');
fprintf('  Property 1: Pitch in [-0.93, -0.07] rad on every simulation\n');
fprintf('     Baseline: theta in [%.3f, %.3f] -> %s\n', theta_range.base, verdict{pitch_ok(theta_range.base) + 1});
fprintf('     PDT:      theta in [%.3f, %.3f] -> %s\n', theta_range.pdt, verdict{pitch_ok(theta_range.pdt) + 1});
fprintf('  Property 2: |y - (-x)| <= 2 m at t = %.0f s on every simulation\n', tFinal);
fprintf('     Baseline: worst %.2f m -> %s\n', max(corridor_end.base), verdict{(max(corridor_end.base) <= 2) + 1});
fprintf('     PDT:      worst %.2f m -> %s\n', max(corridor_end.pdt), verdict{(max(corridor_end.pdt) <= 2) + 1});
fprintf('  Property 3: PDT simulations from the initial set inside the reach tube\n');
fprintf('     %d/%d simulated points inside -> %s\n', n_inside, n_points, verdict{(n_points > 0 && n_inside == n_points) + 1});
fprintf('=================================================================\n');
