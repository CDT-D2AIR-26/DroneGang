function completed = cora_autonomous_car()
% CORA_AUTONOMOUS_CAR
% Lab 5: Study of Nonlinear Dynamics in CORA (Section 4.2.6 & 10.3.3)
%
% Replicates the Autonomous Car nonlinear reachability analysis benchmark
% from Section 10.3.3 of the CORA Manual:
% - System: 8-state nonlinear bicycle car model with 26 control/reference inputs.
% - Dynamics: nonlinearSys(@vmodel_A_bicycle_linear_controlled, 8, 26)
% - Algorithm: Conservative linearization ('lin') with 2nd-order Taylor terms.
% - Reference Trajectory Tracking: uTRansVec4CASreach()
%
% Output:
%   Generates and saves 'cora_autonomous_car.png' displaying position, velocity,
%   and yaw dynamics relative to the reference trajectory.

% Ensure CORA is on path
setup_cora;

is_headless = ~usejava('jvm') || isempty(getenv('DISPLAY'));
if is_headless
    fig_vis = 'off';
else
    fig_vis = 'on';
end

fprintf('\n======================================================\n');
fprintf('  Lab 5: Nonlinear Reachability (Autonomous Car Model)\n');
fprintf('======================================================\n');

%% 1. Parameters & Initial Set
params.tFinal = 4.01;

% Initial zonotope in 8 dimensions
params.R0 = zonotope([[0; 0; 0; 22; 0; 0; -2.1854; 0], ...
                      0.05 * diag([1, 1, 1, 1, 1, 1, 1, 1])]);

% Reference trajectory (26 inputs over time)
params.u = uTRansVec4CASreach();

% Uncertain inputs bounded by zonotope
params.U = zonotope([0 * params.u(:, 1), 0.05 * diag([ones(5, 1); zeros(21, 1)])]);

%% 2. Reachability Settings for Nonlinear Dynamics
options.timeStep = 0.01;
options.taylorTerms = 5;
options.zonotopeOrder = 100;
options.alg = 'lin';
options.tensorOrder = 2;

%% 3. Define Nonlinear System
% 8 states, 26 inputs
vehicle = nonlinearSys(@vmodel_A_bicycle_linear_controlled, 8, 26);

%% 4. Reachability Analysis
fprintf('Computing nonlinear reachable set with conservative linearization...\n');
timerVal = tic;
R = reach(vehicle, params, options);
tComp = toc(timerVal);
fprintf('Reachable set computation finished in %.2f seconds.\n', tComp);

%% 5. Simulation Trajectories
fprintf('Simulating random trajectories from initial set...\n');
simOpt.points = 10;
traj = simulateRandom(vehicle, params, simOpt);

%% 6. Visualization & Figure Export
fprintf('Generating visualization...\n');
f = figure('Visible', fig_vis, 'Position', [100, 100, 1200, 400]);
tiledlayout(1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

dims = {[1 2], [3 4], [5 6]};
ref  = {[17 18], [19 20], [21 22]};
titles = {'Positions ($s_x$ vs $s_y$)', 'Velocities ($v_x$ vs $v_y$)', 'Orientation & Steering ($\Psi$ vs $\delta$)'};

for k = 1:length(dims)
    nexttile; hold on; box on; grid on;
    projDim = dims{k}; projRef = ref{k};
    
    useCORAcolors('CORA:contDynamics');
    plot(R, projDim, 'DisplayName', 'Reachable set');
    plot(R(1).R0, projDim, 'DisplayName', 'Initial set');
    plot(traj, projDim, 'DisplayName', 'Simulations');
    plot(params.u(projRef(1), :), params.u(projRef(2), :), 'r', ...
        'LineWidth', 1.8, 'DisplayName', 'Reference trajectory');
    
    xlabel(['$x_{', num2str(projDim(1)), '}$'], 'Interpreter', 'latex');
    ylabel(['$x_{', num2str(projDim(2)), '}$'], 'Interpreter', 'latex');
    title(titles{k}, 'Interpreter', 'latex');
    if k == 3
        legend('Location', 'northeastoutside');
    end
end

saveas(f, 'cora_autonomous_car.png');
fprintf('[+] Saved autonomous car reachability plot to cora_autonomous_car.png\n');
fprintf('======================================================\n\n');

completed = true;
end
