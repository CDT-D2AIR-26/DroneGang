% PLOT_ALSOMITRA_REACHABILITY_LAB5  Plot the full-flight CORA reachable tubes.
%
% Combines the slices saved by alsomitra_reach_slice.m into one reachable
% tube per controller and plots them like Fig. 7 of Colin's paper (SAIV_2025
% repository, cora_reachability/): the whole flight on the left, the end of
% the flight enlarged on the right. Also prints guaranteed bounds computed
% from the sets. Run from the repository root; saves
% lab5/alsomitra_reach_tubes.png.

chord = 0.07;                 % metres per chord length (the model's length unit)
yStar = 2;                    % Colin's target region: |x + y| <= 2 chord lengths
controllers = ["base", "pdt"];
names = ["Base NN (Lab 3, MSE)", "PDT NN (Lab 3)"];
colours = {[0.80 0.49 0.74], [0.98 0.82 0.60]};   % Colin's naive / adversarial colours

tubes = cell(1, 2);
reached = zeros(1, 2);   % time up to which each controller's sets are available
summary = strings(0);
for c = 1:2
    files = dir(fullfile('lab5', 'reach_results', sprintf('reach_%s_*.mat', controllers(c))));
    if isempty(files)
        error('No results for %s: run lab5/run_reach_parallel.sh first.', controllers(c));
    end
    tube = polyshape();
    theta = [inf, -inf]; endSum = [inf, -inf];
    nDone = 0; stops = []; tFinal = NaN; nSlices = NaN;
    for f = files'
        s = load(fullfile(f.folder, f.name));
        tFinal = s.tFinal; nSlices = s.nSlices;
        tube = union(tube, polyshape(s.tube(:, 1) * chord, s.tube(:, 2) * chord));
        theta = [min(theta(1), s.thetaRange(1)), max(theta(2), s.thetaRange(2))];
        if s.completed
            nDone = nDone + 1;
            endSum = [min(endSum(1), s.endSum(1)), max(endSum(2), s.endSum(2))];
        else
            stops(end + 1) = s.lastTime; %#ok<AGROW>
        end
    end
    tubes{c} = tube;
    reached(c) = ifelse(nDone == nSlices, tFinal, min(stops));
    line = string(sprintf('%s: %d/%d slices reached t = %g s', names(c), nDone, nSlices, tFinal));
    if nDone < nSlices
        line = line + sprintf('; %d stopped early at t = %.2f-%.2f s (set explosion)', numel(stops), min(stops), max(stops));
    end
    if numel(files) < nSlices
        line = line + sprintf(' [only %d of %d slice files found]', numel(files), nSlices);
    end
    summary(end + 1) = line; %#ok<SAGROW>
    % No pass/fail here: the initial set starts at theta = 0 (Colin's), so the
    % [-0.93, -0.07] glide band of run_alsomitra_local.m does not apply from t = 0.
    summary(end + 1) = sprintf('   pitch while the sets are available: theta in [%.3f, %.3f] rad', theta(1), theta(2)); %#ok<SAGROW>
    if nDone == nSlices
        summary(end + 1) = sprintf('   x + y at t = %g s: [%.2f, %.2f] chord lengths -> %s for |x + y| <= %g', tFinal, ...
            endSum(1), endSum(2), string(ifelse(max(abs(endSum)) <= yStar, 'PASSED', 'FAILED')), yStar); %#ok<SAGROW>
    else
        summary(end + 1) = sprintf('   x + y at t = %g s: not available (not every slice reached the end)', tFinal); %#ok<SAGROW>
    end
end

% ---- Figure: whole flight (left) and the end of the flight (right) ----
% Both panels use equal axis scales, so the figure is shaped close to their content.
fig = figure('Visible', 'off', 'Position', [100, 100, 1200, 700]);
theme(fig, 'light');   % MATLAB otherwise follows the system's dark mode
tiledlayout(1, 2, 'TileSpacing', 'compact');
allTubes = union(tubes{1}, tubes{2});
[xLim, yLim] = boundingbox(allTubes);
% Zoom on the last quarter of the tubes, with the target region next to them.
zoomX = [xLim(2) - 0.25 * diff(xLim), xLim(2)] + [-0.03, 0.03];
V = allTubes.Vertices; V = V(~any(isnan(V), 2) & V(:, 1) >= zoomX(1), :);
zoomY = [min([V(:, 2); -zoomX(2) - yStar * chord]), max([V(:, 2); -zoomX(1) + yStar * chord])] + [-0.03, 0.03];
labels = arrayfun(@(c) sprintf('%s: sets up to t = %.1f s', names(c), reached(c)), 1:2, 'UniformOutput', false);
for panel = 1:2
    ax(panel) = nexttile; hold on; box on; grid on;
    xs = linspace(-1, 10, 200);
    h(1) = plot(xs, -xs, 'k--', 'LineWidth', 1.2);
    plot(xs, -xs + yStar * chord, 'k:', 'LineWidth', 1.0);
    h(2) = plot(xs, -xs - yStar * chord, 'k:', 'LineWidth', 1.0);
    % PDT first, base on top, so the shorter base tube stays visible.
    for c = [2, 1]
        h(2 + c) = plot(tubes{c}, 'FaceColor', colours{c}, 'FaceAlpha', 0.85, 'EdgeColor', 'k', 'LineWidth', 0.5);
    end
    axis equal;
    if panel == 1
        xlim([0, xLim(2) + 0.05]); ylim([yLim(1) - 0.05, max(yLim(2), 0) + 0.05]);
        title('CORA reachable sets, release heights 0.10-0.30 m');
        h1 = h;   % this panel's handles, for its legend
    else
        xlim(zoomX); ylim(zoomY);
        title('Far end of the reachable sets');
    end
    xlabel('x (m)'); ylabel('y (m)');
end
% One legend, one column, no box, in the first panel's empty lower-left corner.
% Without a display, MATLAB can measure text at the wrong size: a two-column legend
% overlapped, and a box need not fit its text.
legend(ax(1), h1, ["Target trajectory (y = -x)", sprintf('Target region (|x + y| \\leq %g chord lengths)', yStar), ...
                   string(labels)], 'Location', 'southwest', 'Box', 'off');
exportgraphics(fig, fullfile('lab5', 'alsomitra_reach_tubes.png'), 'Resolution', 200);

report = sprintf('%s\n', "FULL-FLIGHT REACHABILITY (CORA, guaranteed bounds)", summary);
fprintf('\n%s', report);
fid = fopen(fullfile('lab5', 'alsomitra_reach_summary.txt'), 'w'); fprintf(fid, '%s', report); fclose(fid);
fprintf('Saved lab5/alsomitra_reach_tubes.png and lab5/alsomitra_reach_summary.txt\n');

function out = ifelse(cond, a, b)
    if cond, out = a; else, out = b; end
end
