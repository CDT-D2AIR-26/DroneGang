function check_dagger_rows()
% CHECK_DAGGER_ROWS  Check python_training/data/DAgger_Rows.csv with Colin's own code only.
%
% The rows are synthetic: dagger.py made them with a Python copy of Colin's model. This
% checks them against his MATLAB, without any of our code:
%   1. Calibration: his recorded PID flights (Training_Data_680.csv) replayed through his
%      nondimfreelyfallingplate3.m, the model that produced them.
%   2. Every step of every DAgger flight replayed through the same model: some legal
%      actuator command (0.181-0.193) must take each row to the next one.
%   3. Every label is his PID (Alsomitra_Control_Simulation.m) at the row's own state.
%   4. Flights start from his release state, at the training heights only.
%   5. Tamper test: one stored number changed by 0.01 must fail step 2.
% Run from the repository root:  matlab -batch "addpath('Lab3'); check_dagger_rows"
% (a few minutes).

addpath('matlab_simulation');
model = @nondimfreelyfallingplate3;
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10);
tol = 1e-5;     % a step matches if the model lands within this of the next row

% 1. Colin's recorded flights: 17 x 40 rows of [state after step j, command used in step j]
P = readmatrix(fullfile('python_training', 'data', 'Training_Data_680.csv'));
worst = 0;
for k = 1:17
    s0 = [1 0 0 0 0 (0.10 + 0.0125 * (k - 1)) / 0.07 0]';
    for j = 1:40
        i = (k - 1) * 40 + j;
        worst = max(worst, max(abs(fly(model, s0, P(i, 8), opts) - P(i, 1:7)')));
        s0 = P(i, 1:7)';
    end
end
fprintf('1. Colin''s 680 recorded steps through his model: largest mismatch %.1e\n', worst);

% 2. DAgger rows: 8 columns [state (7), PID label]; flights of 40 decisions
R = readmatrix(fullfile('python_training', 'data', 'DAgger_Rows.csv'));
nf = size(R, 1) / 40;
res = zeros(nf, 39);
for k = 1:nf
    for j = 1:39
        i = (k - 1) * 40 + j;
        res(k, j) = best_fit(model, R(i, 1:7)', R(i + 1, 1:7)', opts);
    end
end
fprintf('2. %d DAgger steps through his model: largest mismatch %.1e (median %.1e); over %.0e: %d\n', ...
        numel(res), max(res(:)), median(res(:)), tol, sum(res(:) > tol));

% 3. labels: ex = 0.19 + 0.05 error - 0.5 (previous error - error), clipped to [0.181, 0.193]
e = reshape(R(:, 7), 40, nf);
pid = min(max(0.19 + 0.05 * e - 0.5 * ([zeros(1, nf); e(1:end-1, :)] - e), 0.181), 0.193);
fprintf('3. labels: largest difference from his PID %.1e\n', max(abs(pid(:) - R(:, 8))));

% 4. release states [1 0 0 theta0 0 h0/0.07 0]
first = R(1:40:end, :);
h0 = round(first(:, 6) * 0.07, 4);
held_out = [0.125 0.175 0.225 0.275 0.15 0.25];          % test and validation flights
fprintf('4. %d flights from heights %s m, pitches %s rad; release state as his: %d; from held-out heights: %d\n', ...
        nf, mat2str(unique(h0)'), mat2str(unique(first(:, 4))'), ...
        all(all(abs(first(:, [1 2 3 5 7]) - [1 0 0 0 0]) < 1e-12)), sum(ismember(h0, held_out)));

% 5. tamper test
s1 = R(2, 1:7)'; s1(1) = s1(1) + 0.01;
fprintf('5. tamper test (one value + 0.01): mismatch %.1e\n', best_fit(model, R(1, 1:7)', s1, opts));

verdicts = ["FAIL", "PASS"];
ok = worst < tol && all(res(:) < tol) && max(abs(pid(:) - R(:, 8))) < 1e-12 && ~any(ismember(h0, held_out));
fprintf('\nDAgger rows: %s\n', verdicts(ok + 1));
end

function r = best_fit(model, s0, s1, opts)
% Smallest mismatch any legal actuator command gives for one 0.5 s step.
[~, r] = fminbnd(@(ex) max(abs(fly(model, s0, ex, opts) - s1)), 0.181, 0.193, optimset('TolX', 1e-10));
end

function s = fly(model, s0, ex, opts)
[~, Y] = ode45(@(t, y) model(y, ex), [0 0.5], s0, opts);
s = Y(end, :)';
end
