function q = lognormal_prior_mean_F(xgrid, F, sigT)
% Lognormal prior on xgrid with mean F and lognormal std parameter sigT.
xgrid = xgrid(:);
sigT = max(sigT, 1e-4);
mu = log(F) - 0.5 * sigT^2;
q = zeros(size(xgrid));
pos = xgrid > 0;
q(pos) = exp(-0.5 * ((log(xgrid(pos)) - mu)/sigT).^2) ./ (xgrid(pos) * sigT * sqrt(2*pi));
w = trap_weights(xgrid);
q = q / max(w' * q, 1e-300);
end
