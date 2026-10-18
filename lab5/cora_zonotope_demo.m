function cora_zonotope_demo()
% CORA_ZONOTOPE_DEMO
% Lab 5: Study of Set Representations in CORA (Section 2.2.1.1 & 10.1.1)
%
% Demonstrates the fundamental geometric building blocks of Zonotopes:
% 1. Zonotope Definition: Z = c + sum(alpha_i * g_i), alpha_i in [-1, 1]
% 2. Minkowski Addition: Z_sum = Z1 + Z2
% 3. Linear Map: Z_map = M * Z1
% 4. Order Reduction: Z_red = reduce(Z_sum, 'girard', 1)
%
% Output:
%   Generates and saves 'cora_zonotope_demo.png'.

setup_cora;

is_headless = ~usejava('jvm') || isempty(getenv('DISPLAY'));
if is_headless
    fig_vis = 'off';
else
    fig_vis = 'on';
end

fprintf('\n======================================================\n');
fprintf('  Lab 5: Zonotope Geometry Demo (CORA Sec 2.2 & 10.1)  \n');
fprintf('======================================================\n');

% 1. Create two zonotopes in 2D
% Z1: center c1 = [1; 2], generators G1 = [2, 1; -1, 1]
c1 = [1; 2];
G1 = [2, 1; -1, 1];
Z1 = zonotope(c1, G1);

% Z2: center c2 = [-1; 1], generators G2 = [1, 0.5; 1, -0.5]
c2 = [-1; 1];
G2 = [1, 0.5; 1, -0.5];
Z2 = zonotope(c2, G2);

% 2. Operations
% Minkowski Addition: Z_sum = Z1 + Z2
Z_sum = Z1 + Z2;

% Linear Transformation (Rotation + Scaling)
theta = pi / 4; % 45 deg rotation
M = 1.2 * [cos(theta), -sin(theta); sin(theta), cos(theta)];
Z_map = M * Z1;

% Generator Order Reduction (reduces number of generators while overapproximating)
Z_red = reduce(Z_sum, 'girard', 1);

% 3. Visualization
f = figure('Visible', fig_vis, 'Position', [100, 100, 1000, 450]);
tiledlayout(1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');

% Plot 1: Minkowski Sum
nexttile; hold on; box on; grid on;
plot(Z_sum, [1, 2], 'FaceColor', [0.8, 0.8, 1.0], 'EdgeColor', 'b', 'DisplayName', 'Minkowski Sum $Z_1 \oplus Z_2$');
plot(Z1, [1, 2], 'FaceColor', [1.0, 0.8, 0.8], 'EdgeColor', 'r', 'DisplayName', 'Zonotope $Z_1$');
plot(Z2, [1, 2], 'FaceColor', [0.8, 1.0, 0.8], 'EdgeColor', 'g', 'DisplayName', 'Zonotope $Z_2$');
xlabel('$x_1$', 'Interpreter', 'latex'); ylabel('$x_2$', 'Interpreter', 'latex');
title('Minkowski Addition ($Z_1 \oplus Z_2$)', 'Interpreter', 'latex');
legend('Location', 'northwest', 'Interpreter', 'latex');
daspect([1 1 1]);

% Plot 2: Linear Mapping & Order Reduction
nexttile; hold on; box on; grid on;
plot(Z_red, [1, 2], 'FaceColor', [0.9, 0.9, 0.9], 'EdgeColor', 'k', 'LineStyle', '--', 'DisplayName', 'Reduced Order $Z_{sum}$ (Girard)');
plot(Z_sum, [1, 2], 'FaceColor', [0.8, 0.8, 1.0], 'EdgeColor', 'b', 'DisplayName', 'Exact Sum $Z_{sum}$');
plot(Z_map, [1, 2], 'FaceColor', [1.0, 0.9, 0.6], 'EdgeColor', [0.8, 0.5, 0.0], 'DisplayName', 'Linear Map $M \cdot Z_1$');
xlabel('$x_1$', 'Interpreter', 'latex'); ylabel('$x_2$', 'Interpreter', 'latex');
title('Linear Mapping & Order Reduction', 'Interpreter', 'latex');
legend('Location', 'northwest', 'Interpreter', 'latex');
daspect([1 1 1]);

saveas(f, 'cora_zonotope_demo.png');
fprintf('[+] Saved zonotope demonstration plot to cora_zonotope_demo.png\n');
fprintf('======================================================\n\n');
end
