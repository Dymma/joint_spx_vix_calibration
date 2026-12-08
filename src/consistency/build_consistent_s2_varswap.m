function [q2c, info] = build_consistent_s2_varswap(xg2, q2, xg1, q1, vg, qv, F1, F2, delta, opts)
%BUILD_CONSISTENT_S2_VARSWAP  Minimal S2 reshape enforcing eq-(4.2) consistency.
%   Guyon (2020) section 4.1 idea: the joint SPX/VIX calibration needs the
%   marginals to satisfy the scalar consistency condition (eq-39/4.2)
%       E2[L(S2)] - E1[L(F12*S1)] = E^V[V^2],   L(x) = -(2/delta) log(x).
%   The fitted S2 marginal generally misses this by a few percent. This routine
%   applies the SMALLEST exponential-family tilt to the S2 density that restores
%   it, holding S1 and VIX fixed:
%
%       q2c(x) proportional to  q2(x) * exp(a*x + b*log x)  =  q2(x) * x^b * e^{a x}
%
%   The two parameters (a,b) are chosen by Newton's method to match TWO moments
%   of the tilted density exactly:
%       (i)  E[S2c]    = F2                     -> preserves the martingale mean
%       (ii) E[log S2c]= ElogS1 + log F12 - (delta/2) E^V[V^2]   -> closes eq-4.2
%   so q2c stays a valid density, keeps the SPX-T2 forward, and is the
%   maximum-entropy (least-distorting) reshape consistent with VIX variance.
%
%   INPUTS
%     xg2,q2 : S2 price grid and fitted density (column or row)
%     xg1,q1 : S1 price grid and fitted density
%     vg,qv  : VIX grid (DECIMAL, e.g. 0.15) and density
%     F1,F2  : SPX forwards at T1,T2
%     delta  : T2 - T1 (years)
%     opts   : .xfloor   (default 1e-3*F2) lower floor for the log-contract
%                         integration (kills the log(s->0) singularity)
%              .max_newton (default 50), .tol (default 1e-12), .verbose (false)
%
%   OUTPUTS
%     q2c  : consistent S2 density on the same grid xg2 (integrates to 1)
%     info : struct with sigma12_sq (E[V^2]), gap0/gap_after (eq-4.2 LHS before/
%            after), rel_before/rel_after (relative error vs E[V^2]), a,b (tilt),
%            mean_after (E[S2c], should equal F2), ElogS2_target/ElogS2_after,
%            body_deviation (max|q2c-q2|/max q2 = how much the smile moved).

    if nargin < 10, opts = struct(); end
    xfloor   = getfield_or(opts,'xfloor', 1e-3*F2);
    maxN     = getfield_or(opts,'max_newton', 50);
    tol      = getfield_or(opts,'tol', 1e-12);
    verbose  = getfield_or(opts,'verbose', false);

    xg2=xg2(:); q2=q2(:); xg1=xg1(:); q1=q1(:); vg=vg(:); qv=qv(:);
    q2 = q2 / trapz(xg2,q2);
    q1 = q1 / trapz(xg1,q1);
    qv = qv / trapz(vg,qv);
    F12 = F2/F1;

    % ---- targets -------------------------------------------------------------
    sigma12_sq = trapz(vg, vg.^2 .* qv);                       % E^V[V^2]
    lx1 = safelog(xg1, xfloor);
    ElogS1 = trapz(xg1, lx1 .* q1);
    ElogS2_target = ElogS1 + log(F12) - (delta/2)*sigma12_sq;  % closes eq-4.2

    gap0 = fitted_forward_log_contract_gap(xg1,q1,xg2,q2,F12,delta,xfloor);
    rel_before = (gap0 - sigma12_sq)/sigma12_sq;

    % ---- 2-moment exponential tilt: solve (a,b) by Newton --------------------
    lx2 = safelog(xg2, xfloor);     % log x with the s<=xfloor nodes neutralised
    x   = xg2;
    a = 0; b = 0;
    for it = 1:maxN
        w  = exp(a.*x + b.*lx2);
        qc = q2 .* w;  Z = trapz(x, qc);  qc = qc / Z;
        m1 = trapz(x, x   .* qc);          % E[S2c]
        ml = trapz(x, lx2 .* qc);          % E[log S2c]
        r  = [m1 - F2; ml - ElogS2_target];
        if max(abs(r)./[max(F2,1); max(abs(ElogS2_target),1)]) < tol, break; end
        % Jacobian = covariances under qc:  dE[f]/da=Cov(f,x), dE[f]/db=Cov(f,logx)
        Exx = trapz(x, x.*x.*qc);  Exl = trapz(x, x.*lx2.*qc);  Ell = trapz(x, lx2.*lx2.*qc);
        Cxx = Exx - m1*m1;  Cxl = Exl - m1*ml;  Cll = Ell - ml*ml;
        J = [Cxx Cxl; Cxl Cll];
        step = J \ r;
        a = a - step(1);  b = b - step(2);
    end

    w  = exp(a.*x + b.*lx2);
    q2c = q2 .* w;  q2c = q2c / trapz(x, q2c);

    % ---- diagnostics ---------------------------------------------------------
    gap_after = fitted_forward_log_contract_gap(xg1,q1,xg2,q2c,F12,delta,xfloor);
    info = struct();
    info.sigma12_sq    = sigma12_sq;
    info.gap0          = gap0;
    info.gap_after     = gap_after;
    info.rel_before    = rel_before;
    info.rel_after     = (gap_after - sigma12_sq)/sigma12_sq;
    info.a = a;  info.b = b;
    info.mean_after    = trapz(x, x.*q2c);
    info.ElogS2_target = ElogS2_target;
    info.ElogS2_after  = trapz(x, lx2.*q2c);
    info.body_deviation= max(abs(q2c - q2))/max(q2);
    info.n_newton      = it;

    if verbose
        fprintf('[consistent S2] eq-4.2 rel: %+.3f%% -> %+.3f%%  (tilt a=%.3e b=%.3e, %d Newton)\n', ...
            100*info.rel_before, 100*info.rel_after, a, b, it);
        fprintf('                E[S2c]=%.4f (F2=%.4f)  body move=%.2e\n', info.mean_after, F2, info.body_deviation);
    end
end

function l = safelog(x, xfloor)
    l = log(max(x, realmin('double')));
    l(x <= xfloor) = 0;     % take the s->0 limit; neutralise the singular node
end

function v = getfield_or(s,f,d), if isfield(s,f)&&~isempty(s.(f)), v=s.(f); else, v=d; end, end
