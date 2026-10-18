function res = mass_spring_damper_reachability(m, b, k, tFinal, y_0, savePlot)
% MASS_SPRING_DAMPER_REACHABILITY
% Lab 5: Verification of Dynamical Systems (CORA)
%
% Replicates Figure 1 and Figure 2 from the Lab 5 handout.
% Formulates the mass-spring-damper ODE as a linear continuous system,
% computes reachable sets using Zonotope representations in CORA,
% and verifies both safety (avoidance) and goal attainment specifications.
%
% Syntax:
%   res = mass_spring_damper_reachability()
%   res = mass_spring_damper_reachability(m, b, k, tFinal, y_0, savePlot)
%
% Default Parameters (from Lab Handout Section 2):
%   m      = 1.0     (mass of block in kg)
%   b      = 2.0     (damping constant in N*s/m)
%   k      = 4.0     (spring constant in N/m)
%   tFinal = 4.0     (time horizon in seconds)
%   y_0    = -10.0   (initial position)
%   savePlot = true  (export figures to PNG)

if nargin < 1 || isempty(m),      m = 1.0;     end
if nargin < 2 || isempty(b),      b = 2.0;     end
if nargin < 3 || isempty(k),      k = 4.0;     end
if nargin < 4 || isempty(tFinal), tFinal = 4.0; end
if nargin < 5 || isempty(y_0),    y_0 = -10.0; end
if nargin < 6 || isempty(savePlot), savePlot = true; end

% Ensure CORA is on path
try
    setup_cora;
catch
    % If already set up, continue
end

% Check display availability
is_headless = ~usejava('jvm') || isempty(getenv('DISPLAY'));
if is_headless
    fig_visibility = 'off';
else
    fig_visibility = 'on';
end

fprintf('\n======================================================\n');
fprintf('  Lab 5: Mass-Spring-Damper Reachability & Verification\n');
fprintf('======================================================\n');
fprintf('  Parameters: m = %.2f, b = %.2f, k = %.2f, tFinal = %.2f, y0 = %.2f\n', ...
    m, b, k, tFinal, y_0);

%% 1. Part 1: Simulate Initial Point using ode45 (Figure 1 in Handout)
% Single point simulation: y1(0) = y_0 = -10, y2(0) = 0 until t = 10
t_ode = [0 10];
y0_point = [y_0; 0];
sys_dyn = @(t, y) [y(2); (-b/m) * y(2) - (k/m) * y(1)];
[t_sim, y_sim] = ode45(sys_dyn, t_ode, y0_point);

f1 = figure('Visible', fig_visibility, 'Position', [100, 100, 1100, 350]);
tiledlayout(1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

% Subplot 1: y1 (position) vs time
nexttile;
plot(t_sim, y_sim(:, 1), 'k', 'LineWidth', 1.2);
xlabel('t', 'Interpreter', 'latex');
ylabel('$y_1$', 'Interpreter', 'latex');
title('$y_1$ (position) vs time', 'Interpreter', 'latex');
grid on; box on;

% Subplot 2: y2 (velocity) vs time
nexttile;
plot(t_sim, y_sim(:, 2), 'k', 'LineWidth', 1.2);
xlabel('t', 'Interpreter', 'latex');
ylabel('$y_2$', 'Interpreter', 'latex');
title('$y_2$ (velocity) vs time', 'Interpreter', 'latex');
grid on; box on;

% Subplot 3: Phase portrait y1 vs y2
nexttile;
plot(y_sim(:, 1), y_sim(:, 2), 'k', 'LineWidth', 1.2);
xlabel('$y_1$', 'Interpreter', 'latex');
ylabel('$y_2$', 'Interpreter', 'latex');
title('$y_1$ vs $y_2$', 'Interpreter', 'latex');
grid on; box on;

if savePlot
    saveas(f1, 'figure_1_simulation.png');
    fprintf('[+] Saved Figure 1 simulation plot to figure_1_simulation.png\n');
end

%% 2. Part 2: Linear Continuous System Definition for CORA
% State vector: y = [y1; y2] = [x; x_dot]
% System equations:
%   y1_dot = y2
%   y2_dot = (-k/m)*y1 + (-b/m)*y2
A = [0, 1; -k/m, -b/m];
B = [0; 0];
sys = linearSys(A, B);

%% 3. Part 3: Reachability Settings
params.tFinal = tFinal;
options.timeStep = 0.01;
options.taylorTerms = 4;
options.zonotopeOrder = 20;

% Initial set X0: y1 in [y0 - 2.5, y0 + 2.5], y2 in [0, 5]
% Handout default: y1 in [-12.5, -7.5], y2 in [0, 5]
params.R0 = zonotope(interval([y_0 - 2.5; 0], [y_0 + 2.5; 5]));

% Verification specifications from Section 2 of Handout
% 1. Goal set: must be reached at t = tFinal: y1 in [-0.1, 0.1], y2 in [-0.1, 0.1]
goalSet = interval([-0.1; -0.1], [0.1; 0.1]);
% 2. Avoid (unsafe) set: must avoid for all t in [0, tFinal]: y1 in [0, 5], y2 in [10, 15]
avoidSet = interval([0; 10], [5; 15]);

specGoal  = specification(goalSet, 'safeSet', interval(params.tFinal));
specAvoid = specification(avoidSet, 'unsafeSet', interval(0, params.tFinal));
spec = add(specGoal, specAvoid);

%% 4. Reachability Computation & Formal Verification
fprintf('\n--- Computing Reachable Sets with CORA ---\n');
tic;
[R, res] = reach(sys, params, options, spec);
comp_time = toc;
fprintf('Reachable set computation completed in %.4f seconds.\n', comp_time);

% Detailed verification output
if res == true
    fprintf('==> VERIFICATION RESULT: SUCCESS (All specifications satisfied!)\n');
else
    fprintf('==> VERIFICATION RESULT: FAILURE (One or more specifications violated!)\n');
end

% Random trajectory simulations from initial set
simOpt.points = 25;
simOpt.type = 'gaussian';
simRes = simulateRandom(sys, params, simOpt);

%% 5. Part 4: Reachability Visualization (Figure 2 in Handout)
fprintf('--- Generating Reachability Plots ---\n');
f2 = figure('Visible', fig_visibility, 'Position', [100, 100, 1000, 800]);
tiledlayout(2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
dims = [1, 2];

specGoalTime = specification(goalSet, 'safeSet', interval(0, params.tFinal));

% Subplot 1: Position y1 vs time
nexttile; hold on; box on; grid on;
plotOverTime(specGoalTime, 1, 'DisplayName', 'Goal set');
title('$y_1$ (position) vs time', 'Interpreter', 'latex');
useCORAcolors('CORA:contDynamics');
plotOverTime(R, 1, 'DisplayName', 'Reachable set');
plotOverTime(R(1).R0, 1, 'DisplayName', 'Initial set');
plotOverTime(simRes, 1, 'DisplayName', 'Simulations');
xlim([0, params.tFinal]);
xlabel('$t$', 'Interpreter', 'latex');
ylabel('$y_1$', 'Interpreter', 'latex');

% Subplot 2: Velocity y2 vs time
nexttile; hold on; box on; grid on;
plotOverTime(specGoalTime, 2, 'DisplayName', 'Goal set');
title('$y_2$ (velocity) vs time', 'Interpreter', 'latex');
useCORAcolors('CORA:contDynamics');
plotOverTime(R, 2, 'DisplayName', 'Reachable set');
plotOverTime(R(1).R0, 2, 'DisplayName', 'Initial set');
plotOverTime(simRes, 2, 'DisplayName', 'Simulations');
xlim([0, params.tFinal]);
xlabel('$t$', 'Interpreter', 'latex');
ylabel('$y_2$', 'Interpreter', 'latex');

% Subplot 3: Phase portrait (y2 vs y1) with Initial, Reachable, Goal, and Unsafe sets
nexttile; hold on; box on; grid on;
plot(specGoal, dims, 'DisplayName', 'Goal set');
plot(specAvoid, dims, 'DisplayName', 'Unsafe set');
useCORAcolors('CORA:contDynamics');
plot(R, dims, 'DisplayName', 'Reachable set', 'Unify', true, 'UnifyTotalSets', 5);
plot(R(1).R0, dims, 'DisplayName', 'Initial set');
plot(simRes, dims, 'DisplayName', 'Simulations');
xlabel('$y_1$', 'Interpreter', 'latex');
ylabel('$y_2$', 'Interpreter', 'latex');
title('$y_2$ vs $y_1$', 'Interpreter', 'latex');
xlim([-15, 6]);
ylim([-6, 16]);
daspect([1 1 1]);

% Subplot 4: Zoom at final time t = tFinal
nexttile; hold on; box on; grid on;
plot(specGoal, dims, 'DisplayName', 'Goal set');
useCORAcolors('CORA:contDynamics');
if iscell(R.timePoint.set)
    final_set = R.timePoint.set{end, 1};
else
    final_set = R.timePoint.set(end);
end
plot(final_set, dims, 'DisplayName', 'Reachable set at tFinal', 'FaceAlpha', 0.8);
xlabel('$y_1$', 'Interpreter', 'latex');
ylabel('$y_2$', 'Interpreter', 'latex');
title(['$y_2$ vs $y_1$ at $t = ', num2str(params.tFinal), '$'], 'Interpreter', 'latex');
daspect([1 1 1]);

% Add global legend
lgd = legend('Location', 'northeastoutside');

if savePlot
    saveas(f2, 'figure_2_reachability.png');
    fprintf('[+] Saved Figure 2 reachability plot to figure_2_reachability.png\n');
end

fprintf('======================================================\n\n');
end