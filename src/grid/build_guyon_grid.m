function G = build_guyon_grid(xgrid_v, mu_V, xgrid_s1, mu1, xgrid_s2, mu2, nT, nv, nz, alpha)
% Guyon/Bourgey-style grid builder with mean-preserving node-mass tilt.
%
% Main idea:
%   1. choose [alpha,1-alpha] quantile endpoints
%   2. place Gauss-Legendre nodes on truncated intervals
%   3. assign node masses from marginal CDF cell boundaries
%   4. apply a minimal exponential tilt so node masses preserve:
%        - total mass = 1
%        - mean = target forward
%
%
% Conventions:
%   xgrid_v contains VIX in DECIMAL (e.g. 0.228 for 22.8%)
%   mu_V is continuous VIX density on xgrid_v
%
% Inputs:
%   xgrid_v, mu_V   : continuous VIX density
%   xgrid_s1, mu1   : continuous SPX T1 density
%   xgrid_s2, mu2   : continuous SPX T2 density (stored for reference only)
%
% Outputs:
%   G: grid structure for sinkhorn algorithm

    if nargin < 7,  nT = 45;     end
    if nargin < 8,  nv = 45;     end
    if nargin < 9,  nz = 25;     end
    if nargin < 10, alpha = 0.001; end

    xgrid_v  = xgrid_v(:);
    mu_V     = mu_V(:);
    xgrid_s1 = xgrid_s1(:);
    mu1      = mu1(:);
    xgrid_s2 = xgrid_s2(:);
    mu2      = mu2(:);

    if max(xgrid_v) > 5
        warning('build_guyon_grid:VIXUnits', ...
            'xgrid_v looks too large. Expected VIX in decimal, not points or VIX^2.');
    end

    % normalize the continuous densities
    mu1 = max(mu1, 0);
    mu_V = max(mu_V, 0);

    z1 = trapz(xgrid_s1, mu1);
    zv = trapz(xgrid_v,  mu_V);

    if z1 <= 0 || zv <= 0
        error('Input marginal density has zero mass.');
    end

    mu1 = mu1 / z1;
    mu_V = mu_V / zv;

    % Continuous means = target forwards to preserve on discrete grid
    F1_target = trapz(xgrid_s1, xgrid_s1 .* mu1);
    FV_target = trapz(xgrid_v,  xgrid_v  .* mu_V);

    % Build CDFs
    cdf_s1 = cumtrapz(xgrid_s1, mu1);
    cdf_s1 = cdf_s1 / cdf_s1(end);
    [cdf_s1_u, iu_s1] = unique(cdf_s1, 'stable');

    cdf_V = cumtrapz(xgrid_v, mu_V);
    cdf_V = cdf_V / cdf_V(end);
    [cdf_V_u, iu_V] = unique(cdf_V, 'stable');

    % Quantile Endpoints
    s1_lo = interp1(cdf_s1_u, xgrid_s1(iu_s1), alpha,     'linear', xgrid_s1(1));
    s1_hi = interp1(cdf_s1_u, xgrid_s1(iu_s1), 1 - alpha, 'linear', xgrid_s1(end));

    v_lo  = interp1(cdf_V_u,  xgrid_v(iu_V),   alpha,     'linear', xgrid_v(1));
    v_hi  = interp1(cdf_V_u,  xgrid_v(iu_V),   1 - alpha, 'linear', xgrid_v(end));
    v_lo  = max(v_lo, 1e-6);

    fprintf('Grid endpoints (JPN masses + mean tilt):\n');
    fprintf('  S1:  [%.2f, %.2f]\n', s1_lo, s1_hi);
    fprintf('  VIX: [%.4f, %.4f] = [%.2f%%, %.2f%%]\n', v_lo, v_hi, 100*v_lo, 100*v_hi);

    % Gauss-legendre nodes/weights
    [eta_s, ws_raw] = gausslegendre(nT);
    [eta_v, wv_raw] = gausslegendre(nv);

    s1_nodes = (s1_hi - s1_lo)/2 * eta_s + (s1_hi + s1_lo)/2;
    ws_tilde = (s1_hi - s1_lo)/2 * ws_raw;

    v_nodes  = (v_hi - v_lo)/2 * eta_v + (v_hi + v_lo)/2;
    wv_tilde = (v_hi - v_lo)/2 * wv_raw;

    % raw nodes masses from cdf cell boundaries
    m1 = node_masses_from_cdf(s1_nodes, s1_lo, s1_hi, xgrid_s1, cdf_s1);
    mV = node_masses_from_cdf(v_nodes,  v_lo,  v_hi,  xgrid_v,  cdf_V);

    m1 = max(m1, 0);
    mV = max(mV, 0);

    m1 = m1 / sum(m1);
    mV = mV / sum(mV);

    % mean-preserving expontential tilt
    [m1, lam1] = tilt_masses_to_mean(s1_nodes, m1, F1_target);
    [mV, lamV] = tilt_masses_to_mean(v_nodes,  mV, FV_target);

    % convert node masses to pseudo-densities expected sinkhorn algo
    mu1_nodes = m1 ./ max(ws_tilde(:), 1e-300);
    muV_nodes = mV ./ max(wv_tilde(:), 1e-300);

    % gauss-hermite nodes
    [z_nodes, wz_raw] = gausshermite(nz);
    wz_eff = wz_raw .* exp(z_nodes.^2 / 2) / sqrt(2 * pi);

    % pack everything
    G.s1       = s1_nodes(:);
    G.v        = v_nodes(:);
    G.z        = z_nodes(:);
    G.ws       = ws_tilde(:);
    G.wv       = wv_tilde(:);
    G.wz       = wz_eff(:);

    G.mu1      = mu1_nodes(:);
    G.muV      = muV_nodes(:);

    G.mass1    = m1(:);
    G.massV    = mV(:);

    G.nT       = nT;
    G.nv       = nv;
    G.nz       = nz;

    G.s1_range = [s1_lo, s1_hi];
    G.v_range  = [v_lo, v_hi];

    G.xgrid_v  = xgrid_v;
    G.muV_cont = mu_V;
    G.xgrid_s1 = xgrid_s1;
    G.mu1_cont = mu1;
    G.xgrid_s2 = xgrid_s2;
    G.mu2_cont = mu2;

    % Diagnostics
    mean_s1_disc = sum(G.s1 .* G.mu1 .* G.ws);
    mean_v_disc  = sum(G.v  .* G.muV .* G.wv);

    fprintf('Grid: nT=%d, nv=%d, nz=%d  (%d triplets)\n', nT, nv, nz, nT*nv*nz);
    fprintf('  S1 mass sum: %.12f\n', sum(G.mu1 .* G.ws));
    fprintf('  V  mass sum: %.12f\n', sum(G.muV .* G.wv));
    fprintf('  S1 mean target/grid: %.8f / %.8f   [lambda=%.6g]\n', F1_target, mean_s1_disc, lam1);
    fprintf('  V  mean target/grid: %.8f / %.8f   [lambda=%.6g]\n', FV_target, mean_v_disc, lamV);
    fprintf('  V nodes with mass>1e-10: %d/%d\n', sum(mV > 1e-10), nv);
end

% Aux Fuctions
function m = node_masses_from_cdf(nodes, lo, hi, xgrid, cdf)
    nodes = nodes(:);
    N = numel(nodes);

    b = zeros(N+1,1);
    b(1)   = lo;
    b(end) = hi;
    for i = 2:N
        b(i) = 0.5 * (nodes(i-1) + nodes(i));
    end

    F_left  = interp1(xgrid, cdf, b(1:end-1), 'linear', 'extrap');
    F_right = interp1(xgrid, cdf, b(2:end),   'linear', 'extrap');

    F_left  = min(max(F_left,  0), 1);
    F_right = min(max(F_right, 0), 1);

    m = F_right - F_left;
    m = max(m, 0);
end

function [m_tilt, lambda] = tilt_masses_to_mean(nodes, m, target_mean)
% Apply minimal exponential tilt:
%   m_tilt(i) ∝ m(i) * exp(lambda * nodes(i))
% so that:
%   sum(m_tilt)=1, sum(nodes .* m_tilt)=target_mean

    nodes = nodes(:);
    m = m(:);
    m = max(m, 1e-300);
    m = m / sum(m);

    current_mean = sum(nodes .* m);
    if abs(current_mean - target_mean) < 1e-12 * max(1, abs(target_mean))
        lambda = 0;
        m_tilt = m;
        return;
    end

    g = @(lam) tilted_mean(nodes, m, lam) - target_mean;

    % bracket
    a = -100;
    b =  100;
    ga = g(a);
    gb = g(b);

    if ~(isfinite(ga) && isfinite(gb) && ga * gb < 0)
        found = false;
        grid_try = [-50 -20 -10 -5 -2 -1 -0.5 -0.1 0.1 0.5 1 2 5 10 20 50];
        vals = nan(size(grid_try));
        for i = 1:numel(grid_try)
            vals(i) = g(grid_try(i));
        end
        for i = 1:numel(grid_try)-1
            if isfinite(vals(i)) && isfinite(vals(i+1)) && vals(i)*vals(i+1) < 0
                a = grid_try(i);
                b = grid_try(i+1);
                found = true;
                break;
            end
        end
        if ~found
            warning('tilt_masses_to_mean: could not bracket lambda, leaving masses unchanged.');
            lambda = 0;
            m_tilt = m;
            return;
        end
    end

    for it = 1:200
        c = 0.5 * (a + b);
        gc = g(c);
        if abs(gc) < 1e-14 || abs(b-a) < 1e-14
            break;
        end
        ga = g(a);
        if ga * gc <= 0
            b = c;
        else
            a = c;
        end
    end
    lambda = 0.5 * (a + b);

    logw = log(m) + lambda * nodes;
    logw = logw - max(logw);
    w = exp(logw);
    m_tilt = w / sum(w);
end

function mt = tilted_mean(nodes, m, lambda)
    logw = log(m) + lambda * nodes;
    c = max(logw);
    w = exp(logw - c);
    w = w / sum(w);
    mt = sum(nodes .* w);
end