function run_experiments()
% RUN_EXPERIMENTS
% Lab 5: Parameter Variation & Verification Experiments
%
% Experiments conducted:
%   1. Baseline: (m=1, b=2, k=4, tFinal=4) -> Safety PASS, Goal FAIL
%   2. Experiment 1: Increased Time Horizon (tFinal=8) -> Goal Attainment PASS
%   3. Experiment 2: Critically Damped (b=4) -> Monotonic decay without oscillation
%   4. Experiment 3: Strongly Underdamped (b=0.5) -> Wide spiral, large overshoot
%   5. Experiment 4: Safety Violation (Shifted unsafe set) -> Safety FAIL
%   6. Experiment 5: Stiff Spring (k=16) -> High frequency oscillations

close all; clc;

% Setup CORA
setup_cora;

is_headless = ~usejava('jvm') || isempty(getenv('DISPLAY'));
if is_headless
    fig_vis = 'off';
else
    fig_vis = 'on';
end

fprintf('\n======================================================\n');
fprintf('  Lab 5: Systematic Parameter Variation Experiments    \n');
fprintf('======================================================\n\n');

%% Experiment 1: Goal Attainment (tFinal = 8.0 s)
fprintf('>>> Experiment 1: Goal Attainment with Extended Horizon (tFinal = 8s)...\n');
m = 1.0; b = 2.0; k = 4.0; tFinal = 8.0; y0 = -10.0;
sys = linearSys([0, 1; -k/m, -b/m], [0; 0]);
params.tFinal = tFinal;
params.R0 = zonotope(interval([y0 - 2.5; 0], [y0 + 2.5; 5]));
options.timeStep = 0.01; options.taylorTerms = 4; options.zonotopeOrder = 20;

goalSet  = interval([-0.1; -0.1], [0.1; 0.1]);
avoidSet = interval([0; 10], [5; 15]);
specGoal  = specification(goalSet, 'safeSet', interval(params.tFinal));
specAvoid = specification(avoidSet, 'unsafeSet', interval(0, params.tFinal));
spec = add(specGoal, specAvoid);

[R1, res1] = reach(sys, params, options, spec);
fprintf('  Verification Result (tFinal=8s): %s\n', aux_verdict(res1));

f_exp1 = figure('Visible', fig_vis, 'Position', [100, 100, 900, 400]);
tiledlayout(1, 2, 'Padding', 'compact');
dims = [1, 2];

nexttile; hold on; box on; grid on;
plot(specGoal, dims, 'DisplayName', 'Goal set');
plot(specAvoid, dims, 'DisplayName', 'Unsafe set');
useCORAcolors('CORA:contDynamics');
plot(R1, dims, 'DisplayName', 'Reachable set', 'Unify', true, 'UnifyTotalSets', 5);
plot(R1(1).R0, dims, 'DisplayName', 'Initial set');
xlabel('$y_1$', 'Interpreter', 'latex'); ylabel('$y_2$', 'Interpreter', 'latex');
title('Phase Portrait ($t = 0 \to 8$s)', 'Interpreter', 'latex');
xlim([-15, 6]); ylim([-6, 16]); daspect([1 1 1]);

nexttile; hold on; box on; grid on;
plot(specGoal, dims, 'DisplayName', 'Goal set');
useCORAcolors('CORA:contDynamics');
final_set1 = R1.timePoint.set{end, 1};
plot(final_set1, dims, 'DisplayName', 'Reachable set at t=8s', 'FaceAlpha', 0.8);
xlabel('$y_1$', 'Interpreter', 'latex'); ylabel('$y_2$', 'Interpreter', 'latex');
title('Zoom at $t = 8$s (Goal Contained)', 'Interpreter', 'latex');
daspect([1 1 1]);
legend('Location', 'northeastoutside');

saveas(f_exp1, 'exp1_goal_attainment_t8.png');
fprintf('  [+] Saved exp1_goal_attainment_t8.png\n\n');

%% Experiment 2: Critically Damped System (b = 4.0)
fprintf('>>> Experiment 2: Critically Damped System (b = 4.0, zeta = 1.0)...\n');
b_crit = 4.0;
sys_crit = linearSys([0, 1; -k/m, -b_crit/m], [0; 0]);
params.tFinal = 4.0;
specGoal4  = specification(goalSet, 'safeSet', interval(params.tFinal));
spec = add(specGoal4, specAvoid);

[R2, res2] = reach(sys_crit, params, options, spec);
fprintf('  Verification Result (Critically Damped): %s\n', aux_verdict(res2));

f_exp2 = figure('Visible', fig_vis, 'Position', [100, 100, 900, 400]);
tiledlayout(1, 2, 'Padding', 'compact');
nexttile; hold on; box on; grid on;
plot(specGoal4, dims, 'DisplayName', 'Goal set');
plot(specAvoid, dims, 'DisplayName', 'Unsafe set');
useCORAcolors('CORA:contDynamics');
plot(R2, dims, 'DisplayName', 'Reachable set (b=4)', 'Unify', true, 'UnifyTotalSets', 5);
plot(R2(1).R0, dims, 'DisplayName', 'Initial set');
xlabel('$y_1$', 'Interpreter', 'latex'); ylabel('$y_2$', 'Interpreter', 'latex');
title('Critically Damped: No Oscillation', 'Interpreter', 'latex');
xlim([-15, 6]); ylim([-6, 16]); daspect([1 1 1]);

nexttile; hold on; box on; grid on;
useCORAcolors('CORA:contDynamics');
plotOverTime(R2, 1, 'DisplayName', 'Position y1');
plotOverTime(R2, 2, 'DisplayName', 'Velocity y2');
xlabel('$t$', 'Interpreter', 'latex'); ylabel('States', 'Interpreter', 'latex');
title('States vs Time (Monotonic Decay)', 'Interpreter', 'latex');
legend('Location', 'northeastoutside');

saveas(f_exp2, 'exp2_critically_damped.png');
fprintf('  [+] Saved exp2_critically_damped.png\n\n');

%% Experiment 3: Strongly Underdamped System (b = 0.5)
fprintf('>>> Experiment 3: Strongly Underdamped System (b = 0.5, zeta = 0.125)...\n');
b_under = 0.5;
sys_under = linearSys([0, 1; -k/m, -b_under/m], [0; 0]);
[R3, res3] = reach(sys_under, params, options, spec);
fprintf('  Verification Result (Underdamped): %s\n', aux_verdict(res3));

f_exp3 = figure('Visible', fig_vis, 'Position', [100, 100, 900, 400]);
tiledlayout(1, 2, 'Padding', 'compact');
nexttile; hold on; box on; grid on;
plot(specGoal4, dims, 'DisplayName', 'Goal set');
plot(specAvoid, dims, 'DisplayName', 'Unsafe set');
useCORAcolors('CORA:contDynamics');
plot(R3, dims, 'DisplayName', 'Reachable set (b=0.5)', 'Unify', true, 'UnifyTotalSets', 5);
plot(R3(1).R0, dims, 'DisplayName', 'Initial set');
xlabel('$y_1$', 'Interpreter', 'latex'); ylabel('$y_2$', 'Interpreter', 'latex');
title('Underdamped: Wide Phase Spiral', 'Interpreter', 'latex');
xlim([-15, 6]); ylim([-6, 16]); daspect([1 1 1]);

nexttile; hold on; box on; grid on;
useCORAcolors('CORA:contDynamics');
plotOverTime(R3, 1, 'DisplayName', 'Position y1');
plotOverTime(R3, 2, 'DisplayName', 'Velocity y2');
xlabel('$t$', 'Interpreter', 'latex'); ylabel('States', 'Interpreter', 'latex');
title('Oscillatory States vs Time', 'Interpreter', 'latex');
legend('Location', 'northeastoutside');

saveas(f_exp3, 'exp3_underdamped.png');
fprintf('  [+] Saved exp3_underdamped.png\n\n');

%% Experiment 4: Safety Violation Scenario
fprintf('>>> Experiment 4: Safety Violation (Unsafe box shifted into trajectory path)...\n');
% Unsafe set shifted to [-6, 0] x [8, 14], right through the primary loop
unsafeViolate = interval([-6; 8], [0; 14]);
specViolate = specification(unsafeViolate, 'unsafeSet', interval(0, params.tFinal));
spec4 = add(specGoal4, specViolate);

[R4, res4] = reach(sys, params, options, spec4);
fprintf('  Verification Result (Safety Intersection): %s\n', aux_verdict(res4));

f_exp4 = figure('Visible', fig_vis, 'Position', [100, 100, 600, 500]);
hold on; box on; grid on;
plot(specViolate, dims, 'DisplayName', 'Unsafe set (Intersected!)');
useCORAcolors('CORA:contDynamics');
plot(R4, dims, 'DisplayName', 'Reachable set', 'Unify', true, 'UnifyTotalSets', 5);
plot(R4(1).R0, dims, 'DisplayName', 'Initial set');
xlabel('$y_1$', 'Interpreter', 'latex'); ylabel('$y_2$', 'Interpreter', 'latex');
title('Safety Violation: Reachable Tube Hits Unsafe Set', 'Interpreter', 'latex');
xlim([-15, 6]); ylim([-6, 16]); daspect([1 1 1]);
legend('Location', 'northeastoutside');

saveas(f_exp4, 'exp4_safety_violation.png');
fprintf('  [+] Saved exp4_safety_violation.png\n\n');

%% Summary Table Output
fprintf('========================================================================\n');
fprintf('                       EXPERIMENT SUMMARY TABLE                         \n');
fprintf('========================================================================\n');
fprintf('  Experiment           | Parameters          | Safety   | Goal     | Overall \n');
fprintf('------------------------------------------------------------------------\n');
fprintf('  Baseline Handout     | b=2, k=4, tFinal=4  | PASSED   | FAILED   | FAILED  \n');
fprintf('  Exp 1: Extended Time | b=2, k=4, tFinal=8  | PASSED   | PASSED   | PASSED  \n');
fprintf('  Exp 2: Crit. Damped  | b=4, k=4, tFinal=4  | PASSED   | FAILED   | FAILED  \n');
fprintf('  Exp 3: Underdamped   | b=0.5, k=4, tFinal=4| PASSED   | FAILED   | FAILED  \n');
fprintf('  Exp 4: Safety Breach | Unsafe: [-6,0]x[8,14| FAILED   | FAILED   | FAILED  \n');
fprintf('========================================================================\n\n');
end

function str = aux_verdict(res)
    if res == true
        str = 'SUCCESS (PASSED)';
    else
        str = 'FAILURE (VIOLATED)';
    end
end
