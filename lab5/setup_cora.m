%% Setup CORA & Verify Toolboxes for Lab 5
% Reference: CORA Manual Section 1.3 "Installation"
% Checks required MathWorks toolboxes and third-party packages (YALMIP, SDP solver).

% Avoid clearing caller variables if called as a function/helper
if ~isdeployed
    % clc;
end
fprintf('====================================================\n');
fprintf('  CORA & Toolbox Verification (CORA Manual Sec 1.3)  \n');
fprintf('====================================================\n\n');

%% 1. Locate and Add CORA to MATLAB Path
home_dir = char(java.lang.System.getProperty('user.home'));
possible_paths = {
    fullfile(home_dir, 'CORA'),
    fullfile(home_dir, 'Documents', 'CORA'),
    fullfile(fileparts(mfilename('fullpath')), '..', '..', 'CORA'),
    fullfile(fileparts(mfilename('fullpath')), '..', 'CORA'),
    fullfile(fileparts(mfilename('fullpath')), 'CORA')
};

cora_path = '';
for i = 1:length(possible_paths)
    p = possible_paths{i};
    if exist(fullfile(p, 'installCORA.m'), 'file') || exist(fullfile(p, 'contDynamics'), 'dir')
        cora_path = p;
        break;
    end
end

% CORA may already be on the MATLAB path (e.g. added by startup.m) from
% another folder; use that installation instead of failing.
if isempty(cora_path) && exist('installCORA', 'file')
    cora_path = fileparts(which('installCORA'));
end

if isempty(cora_path)
    error('CORA folder not found! Expected at ~/CORA, or CORA on the MATLAB path');
end

fprintf('[+] Found CORA at: %s\n', cora_path);
addpath(genpath(cora_path));

% Add thirdParty (YALMIP and SeDuMi)
thirdparty_path = fullfile(cora_path, 'thirdParty');
if exist(thirdparty_path, 'dir')
    addpath(genpath(thirdparty_path));
    fprintf('[+] Added third-party toolboxes (YALMIP, SeDuMi) from: %s\n', thirdparty_path);
end

% CORA vendors gptips2, whose extract.m shadows MATLAB's string extract() and makes
% MATLAB's graphics start-up fail at the first figure (text in figures is then laid
% out wrongly). Only CORA's nonlinearARX identification uses it, so remove it again.
gptips_path = fullfile(cora_path, 'global', 'thirdparty', 'gptips2');
if exist(gptips_path, 'dir')
    rmpath(genpath(gptips_path));
end

% Add current lab directory
addpath(fileparts(mfilename('fullpath')));

%% 2. Check Required MATLAB Toolboxes (Chapter 1.3)
fprintf('\n--- 1. MathWorks Required Toolboxes ---\n');

% 1. Symbolic Math Toolbox
has_symbolic = logical(license('test', 'Symbolic_Toolbox'));
fprintf('  • Symbolic Math Toolbox:               [%s]\n', aux_status(has_symbolic));

% 2. Optimization Toolbox
has_optim = logical(license('test', 'Optimization_Toolbox'));
fprintf('  • Optimization Toolbox:                [%s]\n', aux_status(has_optim));

% 3. Statistics and Machine Learning Toolbox
has_stats = logical(license('test', 'Statistics_Toolbox'));
fprintf('  • Statistics and Machine Learning:     [%s]\n', aux_status(has_stats));

% (Optional) Deep Learning (for neural network verification)
has_dl = logical(license('test', 'Neural_Network_Toolbox'));
fprintf('  • Deep Learning Toolbox (Optional):    [%s]\n', aux_status(has_dl));

%% 3. Check Third-Party Toolboxes (Chapter 1.3)
fprintf('\n--- 2. Third-Party Toolboxes & Solvers ---\n');

% YALMIP
has_yalmip = exist('sdpvar', 'file') > 0;
fprintf('  • YALMIP Toolbox:                      [%s]\n', aux_status(has_yalmip));

% Supported SDP Solvers: SeDuMi, SDPT3, MOSEK, Gurobi, or coneprog
has_sedumi  = exist('sedumi', 'file') > 0;
has_sdpt3   = exist('sdpt3', 'file') > 0;
has_mosek   = exist('mosekopt', 'file') > 0;
has_gurobi  = exist('gurobi', 'file') > 0;
has_coneprog = exist('coneprog', 'file') > 0;
has_solver  = has_sedumi || has_sdpt3 || has_mosek || has_gurobi || has_coneprog;

solver_names = {};
if has_sedumi,  solver_names{end+1} = 'SeDuMi'; end
if has_sdpt3,   solver_names{end+1} = 'SDPT3'; end
if has_mosek,   solver_names{end+1} = 'MOSEK'; end
if has_gurobi,  solver_names{end+1} = 'Gurobi'; end
if has_coneprog, solver_names{end+1} = 'coneprog (built-in)'; end

if isempty(solver_names)
    solver_str = 'None';
else
    solver_str = strjoin(solver_names, ', ');
end
fprintf('  • Supported SDP Solver:                [%s] (%s)\n', aux_status(has_solver), solver_str);

%% 4. Run CORA Built-in Verification Function
fprintf('\n--- 3. Running CORA test_requiredToolboxes() ---\n');
try
    if exist('test_requiredToolboxes', 'file')
        test_requiredToolboxes();
        fprintf('  ==> test_requiredToolboxes() passed successfully!\n');
    else
        fprintf('  test_requiredToolboxes.m not found on path.\n');
    end
catch ME
    fprintf('  ==> Verification Notice: %s\n', ME.message);
end

fprintf('\n====================================================\n');
if has_symbolic && has_optim && has_stats && has_yalmip && has_solver
    fprintf('  STATUS: All required toolboxes are fully verified!\n');
else
    fprintf('  STATUS: Some toolboxes or licenses require activation in this MATLAB instance.\n');
end
fprintf('====================================================\n');

function s = aux_status(flag)
    if flag
        s = 'INSTALLED / ACTIVE';
    else
        s = 'MISSING / NOT LICENSED';
    end
end
