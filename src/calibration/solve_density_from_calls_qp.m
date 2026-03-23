function [q_opt, info] = solve_density_from_calls_qp(xgrid, K, C, F, q_prior, opts)
% Solve a convex density recovery problem:
%
%   min_q ||W(Aq-C)||^2 + lam_c ||D2 q||^2 + lam_p ||q-q_prior||^2
%
% s.t.
%   q >= 0,
%   integral q = 1,
%   integral x q = F,
%   optional integral L_F(x) q = target_log_moment
%
% where
%   L_F(x) = -(2/tau) * log(x/F_log)
%
% Inputs:
%   xgrid   : state grid
%   K, C    : strikes and undiscounted call prices
%   F       : forward (mean constraint)
%   q_prior : prior density on xgrid

xgrid = xgrid(:);
K = K(:);
C = C(:);
q_prior = q_prior(:);
Nx = numel(xgrid);

w = trap_weights(xgrid);

% Call-pricing matrix: C(K_i) = \int (x-K_i)^+ q(x) dx
A = max(xgrid' - K, 0) .* w';

if isfield(opts, 'strike_weight_power') && ~isempty(opts.strike_weight_power)
    strike_scale = (F ./ max(K,1e-8)) .^ opts.strike_weight_power;
else
    
    strike_scale = ones(size(K));
end
switch lower(opts.weight_type)
    case 'rel'
        ws = strike_scale ./ max(C, 1e-8);
    otherwise
        ws = strike_scale .* ones(size(C));
end
W2 = spdiags(ws.^2, 0, numel(C), numel(C));

D2 = diff(speye(Nx), 2);

H = 2 * (A' * W2 * A + opts.reg_curv * (D2' * D2) + opts.reg_prior * speye(Nx));
H = 0.5 * (H + H');   % enforce symmetry explicitly

f = -2 * (A' * W2 * C + opts.reg_prior * q_prior);

Aeq = [w'; (w .* xgrid)'];
beq = [1; F];

if isfield(opts, 'target_log_moment') && ~isempty(opts.target_log_moment)
    tau = opts.log_contract_tau;

    if isfield(opts, 'log_contract_forward') && ~isempty(opts.log_contract_forward)
        F_log = opts.log_contract_forward;
    else
        F_log = F;
    end

    L = -(2 / tau) * log(max(xgrid, 1e-12) / F_log);

    Aeq = [Aeq; (w .* L)'];
    beq = [beq; opts.target_log_moment];
end

lb = zeros(Nx,1);

q0 = max(q_prior, 1e-12);
q0 = q0 / trapz(xgrid, q0);

use_quadprog = exist('quadprog', 'file') == 2;
exitflag = NaN;
output = struct();

if use_quadprog
    try
        qp_opts = optimoptions('quadprog', ...
            'Display', 'off', ...
            'OptimalityTolerance', 1e-10, ...
            'ConstraintTolerance', 1e-10');

        [q_opt, ~, exitflag, output] = quadprog(H, f, [], [], Aeq, beq, lb, [], q0, qp_opts);
    catch
        use_quadprog = false;
    end
end

if ~use_quadprog
    obj = @(q) objective(q, A, C, ws, D2, q_prior, opts.reg_curv, opts.reg_prior);

    fmc_opts = optimoptions('fmincon', ...
        'Algorithm', 'interior-point', ...
        'Display', 'off', ...
        'MaxFunctionEvaluations', 1e6, ...
        'MaxIterations', 2e3, ...
        'StepTolerance', 1e-12, ...
        'OptimalityTolerance', 1e-10, ...
        'ConstraintTolerance', 1e-10);

    [q_opt, ~, exitflag, output] = fmincon(obj, q0, [], [], Aeq, beq, lb, [], [], fmc_opts);
end

if any(~isfinite(q_opt))
    error('Density solver failed: non-finite q_opt.');
end

repriced = A * q_opt;

info = struct();
info.exitflag = exitflag;
info.output = output;
info.max_call_abs_err = max(abs(repriced - C));
info.mass = w' * q_opt;
info.mean = (w .* xgrid)' * q_opt;

if isfield(opts, 'target_log_moment') && ~isempty(opts.target_log_moment)
    tau = opts.log_contract_tau;
    if isfield(opts, 'log_contract_forward') && ~isempty(opts.log_contract_forward)
        F_log = opts.log_contract_forward;
    else
        F_log = F;
    end
    L = -(2 / tau) * log(max(xgrid, 1e-12) / F_log);
    info.log_moment = (w .* L)' * q_opt;
    info.log_moment_target = opts.target_log_moment;
end

end

function val = objective(q, A, C, ws, D2, q_prior, reg_curv, reg_prior)
res = ws .* (A * q - C);
d2 = D2 * q;
qp = q - q_prior;
val = sum(res.^2) + reg_curv * sum(d2.^2) + reg_prior * sum(qp.^2);
end