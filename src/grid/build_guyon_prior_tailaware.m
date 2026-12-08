function prior = build_guyon_prior_tailaware( ...
    xgrid_s1, q_s1, ...          % from SPX T calibration
    xgrid_v, q_v, ...            % from VIX calibration, in decimal VIX units
    F1, F2, T1, T2, opts)
%BUILD_GUYON_PRIOR_TAILAWARE  Tail-aware variant of build_guyon_prior_from_marginals.
%
%   IDENTICAL to build_guyon_prior_from_marginals (same Gauss-Legendre/Gauss-
%   Hermite quadrature, same bridge, same outputs) EXCEPT the marginal endpoint
%   truncation is controlled SEPARATELY per marginal:
%       opts.alpha_s1   S1 endpoint truncation (default opts.alpha)
%       opts.alpha_v    V  endpoint truncation (default opts.alpha)
%       opts.v_hi_cap   cap on the upper V bound in decimal (default 1.5)
%
%   This exists because the single shared alpha=1e-3 truncates the (extreme,
%   fat-tailed) 2018-08-01 VIX density at its 99.9th pctile (~68 pts) while the
%   density extends to ~126 pts. That drops the tail mass that prices OTM VIX
%   calls -> the discrete muV is ~7 vol pts under-dispersed and 15-42 vol pts
%   below the market VIX smile. Using a much smaller alpha_v (~1e-5) with a
%   larger nV recovers the full vol-of-vol while keeping S1 at alpha_s1=1e-3.
%
%   The original shared function is NOT modified (per project rule). All other
%   behaviour, field names, and the auxiliary quadrature helpers are copied
%   verbatim so the two builders are drop-in compatible.

    if nargin < 7, opts = struct(); end
    if ~isfield(opts,'alpha'),    opts.alpha = 1e-3; end
    if ~isfield(opts,'alpha_s1'), opts.alpha_s1 = opts.alpha; end
    if ~isfield(opts,'alpha_v'),  opts.alpha_v  = opts.alpha; end
    if ~isfield(opts,'v_hi_cap'), opts.v_hi_cap = 1.5; end
    % Floor on the LOW VIX bound (decimal). Without it, a small alpha_v drags v_lo
    % down to ~0 vol; those near-zero-vol cells give an S2 bridge that is a near
    % point mass, so L-V^2 ~ 0 for all Z and the consistency constraint is met by
    % ANY DeltaL -> DeltaL is unidentified, blows up (|DeltaL|~400), never settles
    % (theta-step pinned), and its exp(DeltaL*(L-V^2)) tilt corrupts the ATM S2
    % mass. The VIX never approaches 0, so flooring v_lo at a realistic level
    % removes these degenerate cells at no loss of real mass.
    if ~isfield(opts,'v_lo_floor'), opts.v_lo_floor = 0; end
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
    if min(xgrid_s1) < 0.0, error('xgrid_s1 has negative values.'); end
    if min(xgrid_v) < 0.0,  error('xgrid_v has negative values.');  end
    if min(q_s1) < 0.0, error('q_s1 has negative values.'); end
    if min(q_v) < 0.0,  error('q_v has negative values.');  end

    delta = T2 - T1;
    F12   = F2 / F1;

    area_s1 = trapz(xgrid_s1, q_s1);
    area_v = trapz(xgrid_v, q_v);
    if area_s1 < 0.99 || area_s1 > 1.01 || area_v < 0.99 || area_v > 1.01
        error('Input densities must integrate to 1.0.');
    end

    v_raw_unique = xgrid_v;
    q_v_raw_unique = q_v;

    cdf_s1 = cumtrapz(xgrid_s1, q_s1); cdf_s1 = cdf_s1 / cdf_s1(end);
    cdf_v  = cumtrapz(v_raw_unique, q_v_raw_unique); cdf_v = cdf_v / cdf_v(end);

    % ---- per-marginal endpoint truncation (the ONLY change vs the original) ----
    alpha = opts.alpha;
    s1_lo = inverse_cdf_quantile(cdf_s1, xgrid_s1, opts.alpha_s1);
    s1_hi = inverse_cdf_quantile(cdf_s1, xgrid_s1, 1-opts.alpha_s1);
    v_lo  = inverse_cdf_quantile(cdf_v,  v_raw_unique, opts.alpha_v);
    v_hi  = inverse_cdf_quantile(cdf_v,  v_raw_unique, 1-opts.alpha_v);
    v_hi  = min(v_hi, opts.v_hi_cap);
    v_lo  = max(v_lo, opts.v_lo_floor);   % kill degenerate near-zero-vol cells (unidentified DeltaL)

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

    if min(mu1_at_grid) < 0.0, error('mu1_at_grid has negative values.'); end
    if min(muV_at_grid) < 0.0, error('muV_at_grid has negative values.'); end

    % 4) Gauss-Hermite nodes/weights for the Z integral
    [z_nodes, z_weights] = gauss_hermite(opts.nZ);

    % 5) Build the prior tensor
    nS1 = opts.nS1; nV = opts.nV; nZ = opts.nZ;
    S1_j = reshape(s1_grid, [nS1, 1,  1]);
    V_l  = reshape(v_grid,  [1,   nV, 1]);
    Z_k  = reshape(z_nodes, [1,   1,  nZ]);

    s2_grid = F12 .* S1_j .* exp(V_l .* sqrt(delta) .* Z_k - 0.5 .* V_l.^2 .* delta);

    pref_jl = (mu1_at_grid .* ws_tilde) * (muV_at_grid .* wv_tilde)';
    wz_k    = reshape(z_weights .* exp(z_nodes.^2 / 2) / sqrt(2*pi), [1, 1, nZ]);
    base_weight = pref_jl .* wz_k;

    total_mass = sum(base_weight(:));
    joint_mass = base_weight;

    E_s1 = sum(joint_mass .* reshape(s1_grid, [nS1,1,1]), 'all');
    E_v  = sum(joint_mass .* reshape(v_grid,  [1,nV,1]), 'all');
    E_s2 = sum(joint_mass .* s2_grid, 'all');

    ratio_grid = s2_grid ./ max(F12 .* S1_j, eps);
    L_grid     = -(2/delta) .* log(max(ratio_grid, eps));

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
    prior.meta.s1_lo = s1_lo; prior.meta.s1_hi = s1_hi;
    prior.meta.v_lo  = v_lo;  prior.meta.v_hi  = v_hi;
    prior.meta.alpha_s1 = opts.alpha_s1; prior.meta.alpha_v = opts.alpha_v;
    prior.meta.mass_before_normalization = total_mass;
    prior.meta.E_s1_prior = E_s1;
    prior.meta.E_v_prior  = E_v;
    prior.meta.E_s2_prior = E_s2;

    if opts.verbose
        fprintf('\n=== Guyon prior (tail-aware) built ===\n');
        fprintf('S1 truncation (alpha_s1=%.1e): [%.6f, %.6f]\n', opts.alpha_s1, s1_lo, s1_hi);
        fprintf('V  truncation (alpha_v=%.1e):  [%.6f, %.6f]\n', opts.alpha_v, v_lo, v_hi);
        fprintf('Grid sizes: nS1=%d, nV=%d, nZ=%d\n', nS1, nV, nZ);
        fprintf('E_prior[S1]=%.6f  E_prior[V]=%.6f  E_prior[S2]=%.6f\n', E_s1, E_v, E_s2);
    end
end

% ===================== AUXILIARY FUNCTIONS (verbatim from the original) =====================

function xq = inverse_cdf_quantile(cdf_vals, x_vals, p)
    cdf_vals = cdf_vals(:); x_vals = x_vals(:);
    valid = isfinite(cdf_vals) & isfinite(x_vals);
    cdf_vals = cdf_vals(valid); x_vals = x_vals(valid);
    [cdf_unique, ia] = unique(cdf_vals, 'stable');
    x_unique = x_vals(ia);
    if numel(cdf_unique) < 2
        error('CDF inversion failed: fewer than two unique CDF levels.');
    end
    p = min(max(p, cdf_unique(1)), cdf_unique(end));
    xq = interp1(cdf_unique, x_unique, p, 'linear', 'extrap');
end

function [x, w] = gauss_legendre_unit(n)
    i = (1:n-1)';
    beta = i ./ sqrt(4*i.^2 - 1);
    J = diag(beta,1) + diag(beta,-1);
    [V,D] = eig(J);
    x = diag(D); [x, idx] = sort(x); V = V(:,idx);
    w = 2 * (V(1,:).^2)';
end

function [x, w] = gauss_hermite(n)
    i = (1:n-1)';
    beta = sqrt(i/2);
    J = diag(beta,1) + diag(beta,-1);
    [V,D] = eig(J);
    x = diag(D); [x, idx] = sort(x); V = V(:,idx);
    w = sqrt(pi) * (V(1,:).^2)';
end
