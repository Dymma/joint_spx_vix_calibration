function prior = build_guyon_prior_from_marginals( ...
    xgrid_s1, q_s1, ...          % from SPX T calibration
    xgrid_v, q_v, ...            % from VIX calibration, in decimal VIX units
    F1, F2, T1, T2, opts)

% BUILD_GUYON_PRIOR_FROM_MARGINALS
%
% Constructs the discrete prior measure mu_bar on the Guyon grid:
%   G1 x GV x Z
% where:
%   S1 ~ mu1
%   V  ~ muV   with V interpreted as the forward variance-vol level used in
%              the Guyon methodology, i.e. the decimal VIX state entering
%              S2 = F12*S1*exp(V*sqrt(delta)*Z - 0.5*V^2*delta)
%   Z  ~ N(0,1) approximated by Gauss-Hermite
% and
%   S2 = F12 * S1 * exp( v*sqrt(delta)*Z - 0.5*v^2*delta )
% following the methodology note literally.
%
% Inputs
%   xgrid_s1 : grid for S1 marginal
%   q_s1     : density for S1 on xgrid_s1
%   xgrid_v  : grid for the V-state marginal in decimal VIX units
%   q_v      : density for the V-state marginal on xgrid_v
%   F1       : forward F(t,T)
%   F2       : forward F(t,T+delta)
%   T1       : first maturity
%   T2       : second maturity
%   opts     : optional struct
%
% Options
%   opts.alpha = 1e-3      % 0.1% endpoint truncation, per note
%   opts.nS1   = 45        % Gauss-Legendre nodes for S1
%   opts.nV    = 45        % Gauss-Legendre nodes for V
%   opts.nZ    = 25        % Gauss-Hermite nodes for Z
%   opts.verbose = true
%
% Output: struct 'prior' with fields
%   .alpha, .delta, .F12
%   .s1_grid, .v_grid
%   .mu1_at_grid, .muV_at_grid
%   .ws_tilde, .wv_tilde
%   .z_nodes, .z_weights
%   .base_weight      % nS1 x nV x nZ tensor = mu1*muV*GL*GH prefactor
%   .s2_grid          % nS1 x nV x nZ tensor
%   .joint_mass       % same as base_weight, useful naming
%   .meta             % diagnostics
%

    if nargin < 7, opts = struct(); end
    if ~isfield(opts,'alpha'),   opts.alpha = 1e-3; end
    if ~isfield(opts,'nS1'),     opts.nS1 = 45; end
    if ~isfield(opts,'nV'),      opts.nV  = 45; end
    if ~isfield(opts,'nZ'),      opts.nZ  = 25; end
    if ~isfield(opts,'verbose'), opts.verbose = true; end

    % grid checks
    xgrid_s1 = xgrid_s1(:);
    q_s1     = q_s1(:);
    xgrid_v = xgrid_v(:);
    q_v     = q_v(:);

    if numel(xgrid_s1) ~= numel(q_s1)
        error('xgrid_s1 and q_s1 must have same length.');
    end
    if numel(xgrid_v) ~= numel(q_v)
        error('xgrid_v and q_v must have same length.');
    end
    if any(diff(xgrid_s1) <= 0) || any(diff(xgrid_v) <= 0)
        error('Input grids must be strictly increasing.');
    end
    if T2 <= T1
        error('Need T2 > T1 so delta = T2 - T1 > 0.');
    end


    if min(xgrid_s1) < 0.0
        error('xgrid_s1 has negative values.');
    end

    if min(xgrid_v) < 0.0
        error('xgrid_v has negative values.');
    end

    if min(q_s1) < 0.0
        error('q_s1 has negative values.');
    end

    if min(q_v) < 0.0
        error('q_v has negative values.');
    end



    delta = T2 - T1;
    F12   = F2 / F1;

    area_s1 = trapz(xgrid_s1, q_s1);
    area_v = trapz(xgrid_v, q_v);


    if area_s1 < 0.99 || area_s1 > 1.01 || area_v < 0.99 || area_v > 1.01
        error('Input densities must integrate to 1.0.');
    end

    % The methodology uses the V-state directly in the lognormal bridge
    % for S2 and in the dispersion constraint V^2. The pipeline therefore
    % passes the VIX marginal already converted into decimal VIX units.
    v_raw_unique = xgrid_v;
    q_v_raw_unique = q_v;

    % CDFs for quantile truncation
    cdf_s1 = cumtrapz(xgrid_s1, q_s1);
    cdf_s1 = cdf_s1 / cdf_s1(end);

    cdf_v = cumtrapz(v_raw_unique, q_v_raw_unique);
    cdf_v = cdf_v / cdf_v(end);

    alpha = opts.alpha;

    s1_lo = inverse_cdf_quantile(cdf_s1, xgrid_s1, alpha);
    s1_hi = inverse_cdf_quantile(cdf_s1, xgrid_s1, 1-alpha);

    v_lo  = inverse_cdf_quantile(cdf_v, v_raw_unique, alpha);
    v_hi  = inverse_cdf_quantile(cdf_v, v_raw_unique, 1-alpha);

    % Cap v_hi at 1.5 (150% VIX in decimal). The (1-alpha) quantile of the
    % tilted VIX density can exceed 1.0 once the prior is pre-tilted to
    % satisfy E[V^2] = E[L]. Above ~1.5 the lognormal bridge generates S2
    % values orders of magnitude beyond physical SPX at extreme Hermite
    % nodes, making a2*(s2-K)+ tilts numerically explosive.
    v_hi = min(v_hi, 1.5);

    if ~(isfinite(s1_lo) && isfinite(s1_hi) && s1_hi > s1_lo)
        error('Bad S1 truncation interval.');
    end
    if ~(isfinite(v_lo) && isfinite(v_hi) && v_hi > v_lo)
        error('Bad V truncation interval.');
    end


    % 2) Gauss-Legendre nodes/weights for S1 and V on truncated domains
    [eta_s, ws] = gauss_legendre_unit(opts.nS1);
    [eta_v, wv] = gauss_legendre_unit(opts.nV);

    s1_grid = 0.5*(s1_hi - s1_lo)*eta_s + 0.5*(s1_hi + s1_lo);
    v_grid  = 0.5*(v_hi  - v_lo )*eta_v + 0.5*(v_hi  + v_lo );

    ws_tilde = 0.5*(s1_hi - s1_lo) * ws;
    wv_tilde = 0.5*(v_hi  - v_lo ) * wv;

    % 3) Evaluate marginal densities at Gauss-Legendre nodes
    mu1_at_grid = interp1(xgrid_s1, q_s1, s1_grid, 'pchip', 0);
    muV_at_grid = interp1(v_raw_unique, q_v_raw_unique, v_grid, 'pchip', 0);


    if min(mu1_at_grid) < 0.0
        error('mu1_at_grid has negative values.');
    end

    if min(muV_at_grid) < 0.0
        error('muV_at_grid has negative values.');
    end


    % 4) Gauss-Hermite nodes/weights for the Z integral
    %    The note writes:
    %      sum_k w_k exp(z_k^2/2) (...) / sqrt(2*pi)
    %    when the quadrature is defined for exp(-z^2).

    [z_nodes, z_weights] = gauss_hermite(opts.nZ);

    % 5) Build the prior tensor:
    %
    %    mu_bar weight at (j,l,k) =
    %      mu1(s1_j) * w~s_j * muV(v_l) * w~v_l * w_k / sqrt(2*pi) * exp(z_k^2/2)
    %
    % and
    %      s2(j,l,k) = F12 * s1_j * exp(v_l*sqrt(delta)*z_k - 0.5*v_l^2*delta)
    %
    % This follows equations (12)-(13)
    nS1 = opts.nS1;
    nV  = opts.nV;
    nZ  = opts.nZ;

    S1_j = reshape(s1_grid, [nS1, 1,  1]);
    V_l  = reshape(v_grid,  [1,   nV, 1]);
    Z_k  = reshape(z_nodes, [1,   1,  nZ]);

    s2_grid = F12 .* S1_j .* exp(V_l .* sqrt(delta) .* Z_k ...
              - 0.5 .* V_l.^2 .* delta);

    pref_jl = (mu1_at_grid .* ws_tilde) * (muV_at_grid .* wv_tilde)';
    wz_k    = reshape(z_weights .* exp(z_nodes.^2 / 2) / sqrt(2*pi), [1, 1, nZ]);
    base_weight = pref_jl .* wz_k;

    total_mass = sum(base_weight(:));
    joint_mass = base_weight ;

    % diagnosticos
    E_s1 = sum(joint_mass .* reshape(s1_grid, [nS1,1,1]), 'all');
    E_v  = sum(joint_mass .* reshape(v_grid,  [1,nV,1]), 'all');
    E_s2 = sum(joint_mass .* s2_grid, 'all');

    ratio_grid = s2_grid ./ max(F12 .* S1_j, eps);
    L_grid     = -(2/delta) .* log(max(ratio_grid, eps));  % [nS1 x nV x nZ]

    prior = struct();
    prior.alpha      = alpha;
    prior.delta      = delta;
    prior.F12        = F12;

    prior.s1_grid    = s1_grid;
    prior.v_grid     = v_grid;
    prior.mu1_at_grid = mu1_at_grid;
    prior.muV_at_grid = muV_at_grid;
    prior.ws_tilde   = ws_tilde;
    prior.wv_tilde   = wv_tilde;

    prior.z_nodes    = z_nodes;
    prior.z_weights  = z_weights;

    prior.base_weight = base_weight;
    prior.joint_mass  = joint_mass;
    prior.s2_grid     = s2_grid;
    prior.L_grid     = L_grid;
    prior.wz_k       = wz_k;

    prior.meta = struct();
    prior.meta.s1_lo = s1_lo;
    prior.meta.s1_hi = s1_hi;
    prior.meta.v_lo  = v_lo;
    prior.meta.v_hi  = v_hi;
    prior.meta.mass_before_normalization = total_mass;
    prior.meta.E_s1_prior = E_s1;
    prior.meta.E_v_prior  = E_v;
    prior.meta.E_s2_prior = E_s2;

    if opts.verbose
        fprintf('\n=== Guyon prior built ===\n');
        fprintf('delta = %.8f\n', delta);
        fprintf('F12   = %.8f\n', F12);
        fprintf('S1 truncation: [%.8f, %.8f]\n', s1_lo, s1_hi);
        fprintf('V  truncation: [%.8f, %.8f]\n', v_lo, v_hi);
        fprintf('Grid sizes: nS1=%d, nV=%d, nZ=%d\n', nS1, nV, nZ);
        fprintf('Prior total mass on truncated grid = %.12f\n', sum(joint_mass(:)));
        fprintf('E_prior[S1] = %.8f\n', E_s1);
        fprintf('E_prior[V]  = %.8f\n', E_v);
        fprintf('E_prior[S2] = %.8f\n', E_s2);
    end
end

% AUXILIARY FUNCTIONS

function xq = inverse_cdf_quantile(cdf_vals, x_vals, p)
%INVERSE_CDF_QUANTILE Robust inverse CDF for densities with flat regions.
% cumtrapz can produce repeated CDF levels when the fitted density is zero
% over part of the grid. MATLAB interp1 requires unique sample points, so
% remove duplicate probability levels before inverting the CDF.
    cdf_vals = cdf_vals(:);
    x_vals = x_vals(:);

    valid = isfinite(cdf_vals) & isfinite(x_vals);
    cdf_vals = cdf_vals(valid);
    x_vals = x_vals(valid);

    [cdf_unique, ia] = unique(cdf_vals, 'stable');
    x_unique = x_vals(ia);

    if numel(cdf_unique) < 2
        error('CDF inversion failed: fewer than two unique CDF levels.');
    end

    p = min(max(p, cdf_unique(1)), cdf_unique(end));
    xq = interp1(cdf_unique, x_unique, p, 'linear', 'extrap');
end

function [x, w] = gauss_legendre_unit(n)
% Nodes/weights on [-1,1] using Golub-Welsch
    i = (1:n-1)';
    beta = i ./ sqrt(4*i.^2 - 1);
    J = diag(beta,1) + diag(beta,-1);
    [V,D] = eig(J);
    x = diag(D);
    [x, idx] = sort(x);
    V = V(:,idx);
    w = 2 * (V(1,:).^2)';
end

function [x, w] = gauss_hermite(n)
% Physicists' Hermite quadrature for \int exp(-x^2) f(x) dx
% via Golub-Welsch
    i = (1:n-1)';
    beta = sqrt(i/2);
    J = diag(beta,1) + diag(beta,-1);
    [V,D] = eig(J);
    x = diag(D);
    [x, idx] = sort(x);
    V = V(:,idx);
    w = sqrt(pi) * (V(1,:).^2)';
end
