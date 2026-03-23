function q_adj = mean_tilt_density(xgrid, q0, target_mean)
% Exponential tilt q ~ q0 * exp(lambda x) to match mean under trap weights.
xgrid = xgrid(:); q0 = q0(:);
w = trap_weights(xgrid);
mean0 = w' * (xgrid .* q0);
if abs(mean0 - target_mean) <= 1e-12 * max(1,target_mean)
    q_adj = q0 / (w' * q0);
    return;
end
g = @(lam) tilted_mean(lam) - target_mean;
a = -100; b = 100; ga = g(a); gb = g(b);
tries = [1 5 10 20 50 100 200 500];
found = isfinite(ga) && isfinite(gb) && ga*gb < 0;
for t = tries
    if found, break; end
    a = -t; b = t; ga = g(a); gb = g(b);
    found = isfinite(ga) && isfinite(gb) && ga*gb < 0;
end
if ~found
    q_adj = q0 / max(w' * q0, 1e-300);
    return;
end
for it = 1:200
    c = 0.5*(a+b); gc = g(c);
    if abs(gc) < 1e-12 || (b-a) < 1e-12, break; end
    if ga*gc <= 0, b = c; gb = gc; else, a = c; ga = gc; end
end
lam = 0.5*(a+b);
logw = log(max(q0,1e-300)) + lam * xgrid;
logw = logw - max(logw);
q_adj = exp(logw);
q_adj = q_adj / max(w' * q_adj, 1e-300);

    function m = tilted_mean(lam)
        lw = log(max(q0,1e-300)) + lam * xgrid;
        lw = lw - max(lw);
        qq = exp(lw);
        Z = w' * qq;
        m = (w' * (xgrid .* qq)) / Z;
    end
end
