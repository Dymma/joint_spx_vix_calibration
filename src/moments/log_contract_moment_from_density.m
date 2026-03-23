function EL = log_contract_moment_from_density(xgrid, q, tau, F)
% LOG_CONTRACT_MOMENT_FROM_DENSITY
% Compute
%   E[L_F(S)]
% where
%   L_F(x) = -(2/tau) * log(x/F)
%
% Inputs:
%   xgrid : state grid
%   q     : density on xgrid
%   tau   : maturity
%   F     : forward used in the log-contract normalization
%
% Output:
%   EL    : expected log-contract value

xgrid = xgrid(:);
q = q(:);

L = -(2 / tau) * log(max(xgrid, 1e-12) / F);
EL = trapz(xgrid, L .* q);
end