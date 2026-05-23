function out = guyon_phi_functions(prior, theta)
% GUYON_PHI_FUNCTIONS - vectorized, no inner loops

    if nargin < 2
        error('Need both prior and theta.');
    end

    required_fields = {'s1_grid','v_grid','s2_grid','joint_mass','F12','delta','L_grid'};
    for i = 1:numel(required_fields)
        if ~isfield(prior, required_fields{i})
            error('prior.%s is missing.', required_fields{i});
        end
    end

    s1     = prior.s1_grid(:);
    v      = prior.v_grid(:);
    s2     = prior.s2_grid;        % [nS1 x nV x nZ]
    mu_bar = prior.joint_mass;     % [nS1 x nV x nZ]
    F12    = prior.F12;
    Lratio = prior.L_grid;         % [nS1 x nV x nZ] - precomputed

    nS1 = numel(s1);
    nV  = numel(v);

    if ~isequal(size(mu_bar), size(s2))
        error('prior.joint_mass and prior.s2_grid must have same size.');
    end

    theta = fill_theta_defaults(theta, nS1, nV);

    S1 = reshape(s1, [nS1, 1, 1]);
    V  = reshape(v,  [1, nV,  1]);

    % theta tensor (fully vectorized). Keep the uncapped tensor for numerical
    % audits, but use the clipped copy when explicitly exponentiating.
    theta_tensor_uncapped = build_theta_tensor(theta, S1, V, s2, Lratio, F12);
    theta_tensor = min(max(theta_tensor_uncapped, -700), 700);

    exp_theta = exp(theta_tensor);

    log_mu = -inf(size(mu_bar));
    positive_mass = mu_bar > 0;
    log_mu(positive_mass) = log(mu_bar(positive_mass));
    log_weighted_mass = log_mu + theta_tensor_uncapped;

    weighted_mass = zeros(size(mu_bar));
    finite_log_weight = isfinite(log_weighted_mass);
    weighted_mass(finite_log_weight) = exp(min(log_weighted_mass(finite_log_weight), ...
        log(realmax('double'))));

    % scalar Phi functions 
    Phi_c   = theta.c - log(max(sum(weighted_mass, 'all'), eps));
    Phi_dS0 = sum(weighted_mass .* S1, 'all');
    Phi_dV0 = sum(weighted_mass .* V,  'all');

    % marginals for option-price Phis
    W_s1 = reshape(sum(weighted_mass, [2, 3]), [], 1);   % [nS1 x 1]
    W_v  = reshape(sum(weighted_mass, [1, 3]), [], 1);   % [nV  x 1]

    % Phi1 (SPX T1 option targets; calls or puts)
    if ~isempty(theta.K1)
        payoff1 = option_payoff_matrix(s1(:), theta.K1(:), theta.Type1);
        Phi1_vals = payoff1' * W_s1;  % [nK1 x 1]
    else
        Phi1_vals = [];
    end

    % PhiV (VIX calls)
    if ~isempty(theta.KV)
        PhiV_vals = max(v(:) - theta.KV(:)', 0)' * W_v;    % [nKV x 1]
    else
        PhiV_vals = [];
    end

    % Phi2 (SPX T2 option targets; calls or puts)
    if ~isempty(theta.K2)
        wm_flat = weighted_mass(:);
        s2_flat = s2(:);
        payoff2 = option_payoff_matrix(s2_flat, theta.K2(:), theta.Type2);
        Phi2_vals = payoff2' * wm_flat;
    else
        Phi2_vals = [];
    end

    % PhiDeltaS / PhiDeltaL
    [PhiDeltaS, PhiDeltaL] = phi_delta_pointwise(prior, theta, Lratio, s2, mu_bar, F12, S1, V);

    % Assemble output
    out = struct();
    out.theta_tensor  = theta_tensor;
    out.theta_tensor_uncapped = theta_tensor_uncapped;
    out.theta_tensor_clip_frac = mean(theta_tensor_uncapped(:) ~= theta_tensor(:));
    out.exp_theta     = exp_theta;
    out.log_weighted_mass = log_weighted_mass;
    out.weighted_mass = weighted_mass;

    out.Phi_c   = Phi_c;
    out.Phi_dS0 = Phi_dS0;
    out.Phi_dV0 = Phi_dV0;

    out.Phi1_vals = Phi1_vals;
    out.PhiV_vals = PhiV_vals;
    out.Phi2_vals = Phi2_vals;

    % Function handles - consistent with sinkhorn_step interface
    out.Phi1_fun = @(K) max(s1(:) - K, 0)' * W_s1;
    out.PhiV_fun = @(K) max(v(:)  - K, 0)' * W_v;
    out.Phi2_fun = @(K) sum(weighted_mass(:) .* max(s2(:) - K, 0));

    out.PhiDeltaS = PhiDeltaS;
    out.PhiDeltaL = PhiDeltaL;
end


% Aux Functions

function theta = fill_theta_defaults(theta, nS1, nV)
    if ~isfield(theta,'c')      || isempty(theta.c),      theta.c      = 0; end
    if ~isfield(theta,'dS0')    || isempty(theta.dS0),    theta.dS0    = 0; end
    if ~isfield(theta,'dV0')    || isempty(theta.dV0),    theta.dV0    = 0; end
    if ~isfield(theta,'K1')     || isempty(theta.K1),     theta.K1     = []; end
    if ~isfield(theta,'KV')     || isempty(theta.KV),     theta.KV     = []; end
    if ~isfield(theta,'K2')     || isempty(theta.K2),     theta.K2     = []; end
    if ~isfield(theta,'Type1')  || isempty(theta.Type1),  theta.Type1  = repmat({'c'}, numel(theta.K1), 1); end
    if ~isfield(theta,'Type2')  || isempty(theta.Type2),  theta.Type2  = repmat({'c'}, numel(theta.K2), 1); end
    if ~isfield(theta,'a1')     || isempty(theta.a1),     theta.a1     = zeros(numel(theta.K1),1); end
    if ~isfield(theta,'aV')     || isempty(theta.aV),     theta.aV     = zeros(numel(theta.KV),1); end
    if ~isfield(theta,'a2')     || isempty(theta.a2),     theta.a2     = zeros(numel(theta.K2),1); end
    if ~isfield(theta,'DeltaS') || isempty(theta.DeltaS), theta.DeltaS = zeros(nS1,nV); end
    if ~isfield(theta,'DeltaL') || isempty(theta.DeltaL), theta.DeltaL = zeros(nS1,nV); end

    theta.K1 = theta.K1(:);  theta.KV = theta.KV(:);  theta.K2 = theta.K2(:);
    theta.Type1 = normalize_option_types(theta.Type1, numel(theta.K1), 'Type1');
    theta.Type2 = normalize_option_types(theta.Type2, numel(theta.K2), 'Type2');
    theta.a1 = theta.a1(:);  theta.aV = theta.aV(:);  theta.a2 = theta.a2(:);

    if numel(theta.a1) ~= numel(theta.K1), error('theta.a1 / K1 length mismatch.'); end
    if numel(theta.aV) ~= numel(theta.KV), error('theta.aV / KV length mismatch.'); end
    if numel(theta.a2) ~= numel(theta.K2), error('theta.a2 / K2 length mismatch.'); end
    if numel(theta.Type1) ~= numel(theta.K1), error('theta.Type1 / K1 length mismatch.'); end
    if numel(theta.Type2) ~= numel(theta.K2), error('theta.Type2 / K2 length mismatch.'); end
    if ~isequal(size(theta.DeltaS), [nS1,nV]), error('theta.DeltaS must be [nS1 x nV].'); end
    if ~isequal(size(theta.DeltaL), [nS1,nV]), error('theta.DeltaL must be [nS1 x nV].'); end
end


function theta_tensor = build_theta_tensor(theta, S1, V, s2, Lratio, F12)

    theta_tensor = theta.c + theta.dS0 .* S1 + theta.dV0 .* V;

    % sum_K a1_K g_K(S1) where g is a call or put payoff.
    if ~isempty(theta.K1)
        s1_vec   = S1(:);
        payoff1  = option_payoff_matrix(s1_vec, theta.K1, theta.Type1) * theta.a1;     % [nS1 x 1]
        theta_tensor = theta_tensor + reshape(payoff1, [numel(s1_vec), 1, 1]);
    end

    % sum_K aV_K (V-K)^+ -> [nV x 1]
    if ~isempty(theta.KV)
        v_vec    = V(:);
        payoffV  = max(v_vec - theta.KV', 0) * theta.aV;      % [nV x 1]
        theta_tensor = theta_tensor + reshape(payoffV, [1, numel(v_vec), 1]);
    end

    % sum_K a2_K g_K(S2) where g is a call or put payoff.
    if ~isempty(theta.K2)
        a2r = reshape(theta.a2, [1, 1, 1, numel(theta.a2)]);
        theta_tensor = theta_tensor + sum(option_payoff_grid(s2, theta.K2, theta.Type2) .* a2r, 4);
    end

    % DeltaS(j,l) * (S2 - F12*S1) - DeltaS is [nS1 x nV], broadcasts over nZ
    theta_tensor = theta_tensor + theta.DeltaS .* (s2 - F12 .* S1);

    % DeltaL(j,l) * (L - V^2)
    theta_tensor = theta_tensor + theta.DeltaL .* (Lratio - V.^2);
end



function [PhiDeltaS, PhiDeltaL] = phi_delta_pointwise(prior, theta, Lratio, s2, mu_bar, F12, S1, V)

    % Conditional theta: only z-varying terms (given s1,v)
    [nS1, nV, nZ] = size(s2);
    cond_theta = zeros(nS1, nV, nZ);

    if ~isempty(theta.K2)
        a2r = reshape(theta.a2, [1, 1, 1, numel(theta.a2)]);
        cond_theta = cond_theta + sum(option_payoff_grid(s2, theta.K2, theta.Type2) .* a2r, 4);
    end

    cond_theta = cond_theta ...
               + theta.DeltaS .* (s2 - F12 .* S1) ...
               + theta.DeltaL .* (Lratio - V.^2);

    theta_shift = cond_theta - max(cond_theta, [], 3);
    exp_cond = exp(min(max(theta_shift, -700), 700));

    % Normalize mu_bar along k-dim: vectorized, no loop.
    cond_w = prior.wz_k;

    % Report the actual conditional residuals:
    %   E[S2 - F12*S1 | S1,V] and E[L - V^2 | S1,V].
    % The zero numerator has the same root, but the normalized residual is the
    % quantity shown in Guyon/Maffei diagnostic plots.
    denom = sum(cond_w .* exp_cond, 3);
    PhiDeltaS = sum(cond_w .* (s2 - F12 .* S1) .* exp_cond, 3) ./ max(denom, realmin('double'));
    PhiDeltaL = sum(cond_w .* (Lratio - V.^2)  .* exp_cond, 3) ./ max(denom, realmin('double'));
end

function types = normalize_option_types(types, n, field_name)
    if n == 0
        types = cell(0, 1);
        return;
    end

    types = cellstr(lower(strtrim(string(types(:)))));

    if numel(types) == 1 && n > 1
        types = repmat(types, n, 1);
    end
    if numel(types) ~= n
        error('theta.%s must have length %d.', field_name, n);
    end
    if any(~ismember(types, {'c', 'p'}))
        error('theta.%s must contain only ''c'' or ''p''.', field_name);
    end
end

function payoff = option_payoff_matrix(x, K, types)
    x = x(:);
    K = K(:);
    types = normalize_option_types(types, numel(K), 'option_type');

    payoff = zeros(numel(x), numel(K));
    is_call = strcmp(types, 'c');
    if any(is_call)
        payoff(:, is_call) = max(bsxfun(@minus, x, K(is_call)'), 0);
    end
    if any(~is_call)
        payoff(:, ~is_call) = max(bsxfun(@minus, K(~is_call)', x), 0);
    end
end

function payoff = option_payoff_grid(x, K, types)
    K = K(:);
    types = normalize_option_types(types, numel(K), 'option_type');
    payoff = zeros([size(x), numel(K)]);
    is_call = strcmp(types, 'c');

    if any(is_call)
        Kc = reshape(K(is_call), [1, 1, 1, sum(is_call)]);
        payoff(:,:,:,is_call) = max(bsxfun(@minus, x, Kc), 0);
    end
    if any(~is_call)
        Kp = reshape(K(~is_call), [1, 1, 1, sum(~is_call)]);
        payoff(:,:,:,~is_call) = max(bsxfun(@minus, Kp, x), 0);
    end
end
